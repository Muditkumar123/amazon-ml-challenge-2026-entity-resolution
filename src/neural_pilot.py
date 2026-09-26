"""Track C pilot (DEC-026): do embedding similarities add information to feat-v1?

Pilot population (fixed): the 250k nested FIT sample (``fit_rank < 250000``) for
training and LEGACY_DEV_V1 for evaluation; candidate pairs are exactly the all-S1 cache
rows of those S1s. Baseline and augmented models use identical LightGBM settings (the
EXP-005F reference parameters and 10,000-round cap, 32 threads) and the identical
early-stopping entities; the only difference is the embedding-cosine columns.
AUDIT_V2 and FINAL_GATE_V2 are never read.

    python -m src.neural_pilot embed    --model e5-small --device cuda:0
    python -m src.neural_pilot features --model e5-small
    python -m src.neural_pilot train    --variant baseline            # or a model key
    python -m src.neural_pilot loco     --variant baseline --source US # train+tune on US, score India
    python -m src.neural_pilot analyze  --embed e5-small
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, PipelineConfig
from .conflict_study import paired_bootstrap
from .embeddings import FIELDS, MODELS, EmbeddingCache, Encoder, pair_cosines, signature
from .experiment import _entity_hash_fraction, evaluate_validation
from .inference import score_candidates
from .ladder import META, _feature_names, _manifest_v2, _per_s1_f, _universe, _vm_gb
from .metrics import evaluate_entity_level
from .pair_cache import load_pairs, pair_signature
from .preprocessing import load_normalized
from .split import ROLE_LEGACY_DEV, fit_sample_ids, role_ids
from .train import save_model, train_model

PILOT_TRAIN_S1 = 250_000
ROUNDS = 10_000  # EXP-005F reference cap
THREADS = 32
EMB_COLUMNS = {"name": "emb_name_cos", "addr": "emb_addr_cos", "combined": "emb_comb_cos"}
OUT = "models/EXP-007A"


def _config() -> PipelineConfig:
    config = PipelineConfig()
    config.model.num_boost_round = ROUNDS
    config.model.params["num_threads"] = THREADS
    return config


def pilot_ids(config: PipelineConfig) -> tuple[set[str], set[str]]:
    manifest, _ = _manifest_v2(config)
    return fit_sample_ids(manifest, PILOT_TRAIN_S1), role_ids(manifest, ROLE_LEGACY_DEV)


def _pairs(config: PipelineConfig, ids: set[str], features: list[str]) -> pd.DataFrame:
    return load_pairs(config, ids, columns=[*META, *features])


def pilot_records(config: PipelineConfig) -> pd.DataFrame:
    """entity_id, name_raw, addr_raw for every S1 and candidate target of the pilot."""

    fit_ids, legacy_ids = pilot_ids(config)
    s1_ids = fit_ids | legacy_ids
    keys = load_pairs(config, s1_ids, columns=["source1_entity_id", "target_id"])
    targets = set(keys["target_id"].unique())
    frames = []
    s1 = load_normalized("train", 1, config.paths, columns=["entity_id", "name_raw", "addr_raw"])
    frames.append(s1[s1["entity_id"].isin(s1_ids)])
    for source in (2, 3):
        corpus = load_normalized("train", source, config.paths, columns=["entity_id", "name_raw", "addr_raw"])
        frames.append(corpus[corpus["entity_id"].isin(targets)])
    records = pd.concat(frames, ignore_index=True)
    if len(records) != len(s1_ids) + len(targets):
        raise ValueError("pilot record count mismatch")
    return records


def cmd_embed(model_key: str, device: str) -> dict:
    config = _config()
    records = pilot_records(config)
    cache = EmbeddingCache(config, MODELS[model_key])
    encoder = Encoder(MODELS[model_key], device)
    stats = {"model": model_key, "signature": signature(MODELS[model_key]), "records": int(len(records)), "fields": {}}
    for field in FIELDS:
        stats["fields"][field] = cache.ensure(records, field, encoder)
        print(json.dumps({field: stats["fields"][field]}), flush=True)
    stats["cache_bytes"] = int(sum(p.stat().st_size for p in cache.root.rglob("*") if p.is_file()))
    (cache.root / "pilot_embed_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def features_path(config: PipelineConfig, model_key: str) -> Path:
    return config.paths.cache / "embedding_features" / f"{signature(MODELS[model_key])}__{pair_signature(config)}" / "pilot.parquet"


def cmd_features(model_key: str) -> dict:
    """Pair cosines for all pilot pairs; addr cosine is NaN when either address is empty."""

    config = _config()
    fit_ids, legacy_ids = pilot_ids(config)
    keys = load_pairs(config, fit_ids | legacy_ids, columns=["source1_entity_id", "target_id"])
    records = pilot_records(config).set_index("entity_id")
    cache = EmbeddingCache(config, MODELS[model_key])
    started = time.perf_counter()
    out = keys.copy()
    q, d = keys["source1_entity_id"].to_numpy(), keys["target_id"].to_numpy()
    for field in FIELDS:
        index, matrix = cache.lookup(field)
        values = pair_cosines(q, d, index, matrix)
        if field == "addr":
            empty = records["addr_raw"].fillna("").str.strip().eq("")
            missing = empty.reindex(q).to_numpy() | empty.reindex(d).to_numpy()
            values[missing] = np.nan
        out[EMB_COLUMNS[field]] = values
        del index, matrix
        gc.collect()
    path = features_path(config, model_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    info = {"model": model_key, "pairs": int(len(out)), "seconds": round(time.perf_counter() - started, 1),
            "path": str(path.relative_to(ROOT)),
            "nan_rate": {c: float(out[c].isna().mean()) for c in EMB_COLUMNS.values()}}
    print(json.dumps(info), flush=True)
    return info


def _attach(frame: pd.DataFrame, config: PipelineConfig, variant: str) -> tuple[pd.DataFrame, list[str]]:
    base = _feature_names(config)
    if variant == "baseline":
        return frame, base
    emb = pd.read_parquet(features_path(config, variant))
    merged = frame.merge(emb, on=["source1_entity_id", "target_id"], how="left", validate="one_to_one")
    if merged[EMB_COLUMNS["name"]].isna().any():
        raise ValueError("embedding features missing for some pilot pairs")
    return merged, [*base, *EMB_COLUMNS.values()]


def _train(frame: pd.DataFrame, features: list[str], config: PipelineConfig):
    es = _entity_hash_fraction(frame["source1_entity_id"], config.split.seed) < config.model.early_stopping_fraction
    x = frame[features].to_numpy(np.float32)
    y = frame["label"].to_numpy(np.int8)
    record: dict = {}
    started = time.perf_counter()
    booster = train_model(x[~es], y[~es], x[es], y[es], config.model, feature_names=features, record=record)
    info = {"rows": int(len(y)), "positive_pairs": int(y.sum()), "s1": int(frame["source1_entity_id"].nunique()),
            "early_stopping_s1": int(frame.loc[es, "source1_entity_id"].nunique()),
            "best_iteration": int(booster.best_iteration), "rounds_run": int(record.get("last_iteration", 0)),
            "stop_reason": "early_stopping" if record.get("last_iteration", 0) < config.model.num_boost_round else "round_cap",
            "train_seconds": round(time.perf_counter() - started, 1)}
    return booster, info


def cmd_train(variant: str) -> dict:
    config = _config()
    name = "baseline" if variant == "baseline" else variant
    out_dir = ROOT / OUT / name
    if (out_dir / "report.json").exists():
        raise SystemExit(f"{out_dir} exists; refusing to overwrite")
    fit_ids, legacy_ids = pilot_ids(config)
    base = _feature_names(config)
    train, features = _attach(_pairs(config, fit_ids, base), config, variant)
    booster, training = _train(train, features, config)
    del train
    gc.collect()
    val, _ = _attach(_pairs(config, legacy_ids, base), config, variant)
    val["score"] = score_candidates(booster, val, features)
    universe = _universe(config, legacy_ids)
    validation, sweep = evaluate_validation(val, universe, config)
    report = {"experiment_id": f"EXP-007A/{name}", "variant": variant, "pilot_train_s1": PILOT_TRAIN_S1,
              "features": features, "training": training, "validation": validation,
              "pair_signature": pair_signature(config),
              "embedding_signature": None if variant == "baseline" else signature(MODELS[variant]),
              "peak_ram_gb": _vm_gb("VmHWM"), "evaluation_population": ROLE_LEGACY_DEV}
    save_model(booster, out_dir, {"experiment_id": report["experiment_id"], "feature_names": features,
                                  "threshold": validation["threshold"], "pair_signature": pair_signature(config),
                                  "config": json.loads(config.to_json()), "report": report})
    sweep.to_csv(out_dir / "threshold_sweep.csv", index=False)
    val[[*META, "score"]].to_parquet(out_dir / "legacy_dev_predictions.parquet", index=False)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    m = validation["at_tuned_threshold"]
    print(json.dumps({"variant": variant, "threshold": validation["threshold"], "macro_f0_5": m["macro_f0_5"],
                      "by_country": validation["macro_f0_5_by_country"], "training": training}), flush=True)
    return report


def cmd_loco(variant: str, source: str) -> dict:
    """Train + early-stop + tune threshold on ``source``-country S1s only; score the other country."""

    config = _config()
    out_dir = ROOT / OUT / "loco" / f"{variant}__{source}"
    if (out_dir / "report.json").exists():
        raise SystemExit(f"{out_dir} exists; refusing to overwrite")
    fit_ids, legacy_ids = pilot_ids(config)
    manifest, _ = _manifest_v2(config)
    country = dict(zip(manifest["source1_entity_id"], manifest["country"]))
    target = "India" if source == "US" else "US"
    base = _feature_names(config)
    train_ids = {s for s in fit_ids if country[s] == source}
    train, features = _attach(_pairs(config, train_ids, base), config, variant)
    booster, training = _train(train, features, config)
    del train
    gc.collect()
    val, _ = _attach(_pairs(config, legacy_ids, base), config, variant)
    val["score"] = score_candidates(booster, val, features)
    universe = _universe(config, legacy_ids)
    result = {"variant": variant, "source": source, "target": target, "training": training}
    for role, ctry in (("source", source), ("target", target)):
        u = universe[universe["country"] == ctry].reset_index(drop=True)
        v = val[val["source1_entity_id"].isin(set(u["source1_entity_id"]))]
        tuned, _ = evaluate_validation(v, u, config)
        result[f"{role}_tuned"] = {"threshold": tuned["threshold"], "macro_f0_5": tuned["at_tuned_threshold"]["macro_f0_5"]}
        if role == "source":
            threshold = tuned["threshold"]
        else:
            s1_index = pd.Index(u["source1_entity_id"]).get_indexer(v["source1_entity_id"])
            keep = v["score"].to_numpy() >= threshold
            transferred = evaluate_entity_level(u["n_true"].to_numpy(), s1_index[keep], v["label"].to_numpy().astype(bool)[keep])
            result["target_at_source_threshold"] = {"threshold": threshold, **transferred}
            out_dir.mkdir(parents=True, exist_ok=True)
            v[[*META, "score"]].to_parquet(out_dir / "target_predictions.parquet", index=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"variant": variant, "source": source, "target": target,
                      "target_f0_5_at_source_threshold": result["target_at_source_threshold"]["macro_f0_5"],
                      "target_f0_5_target_tuned": result["target_tuned"]["macro_f0_5"],
                      "best_iteration": training["best_iteration"]}), flush=True)
    return result


# ---- segment analysis ------------------------------------------------------------------

def _segments(val: pd.DataFrame, base_scores: np.ndarray, base_t: float, universe: pd.DataFrame) -> tuple[dict, dict]:
    """Pair-level and S1-level segment masks (defined from features / baseline only)."""

    label = val["label"].to_numpy().astype(bool)
    q_nl, d_nl = val["name_nonlatin_q"].to_numpy() == 1, val["name_nonlatin_d"].to_numpy() == 1
    cross = q_nl != d_nl
    both_nl = q_nl & d_nl
    same_noise = ~cross & (val["name_exact"].to_numpy() == 0) & (val["name_ratio"].to_numpy() < 90)
    missing_addr = (val["addr_missing_d"].to_numpy() == 1) | (val["addr_len_q"].to_numpy() == 0)
    below = label & (base_scores < base_t)
    uncertain = (base_scores > 0.1) & (base_scores < 0.9)
    s1 = val["source1_entity_id"].to_numpy()
    ambiguous_s1 = set(pd.Series(s1[uncertain]).value_counts().loc[lambda s: s >= 2].index)
    ambiguous = pd.Series(s1).isin(ambiguous_s1).to_numpy()
    country = pd.Series(s1).map(dict(zip(universe["source1_entity_id"], universe["country"]))).to_numpy()
    singleton_ids = set(universe.loc[universe["n_true"] == 0, "source1_entity_id"])
    singleton = pd.Series(s1).isin(singleton_ids).to_numpy()
    pair = {
        "India": country == "India", "US": country == "US",
        "indic_latin_cross_script": cross, "indic_both_nonlatin": both_nl,
        "same_script_typo_noise": same_noise, "missing_address": missing_addr,
        "true_below_baseline_threshold": below, "ambiguous_neighbourhood": ambiguous,
        "singleton_s1": singleton,
    }

    def s1_with(mask: np.ndarray, true_only: bool) -> np.ndarray:
        m = mask & label if true_only else mask
        ids = set(s1[m])
        return universe["source1_entity_id"].isin(ids).to_numpy()

    s1_level = {
        "India": (universe["country"] == "India").to_numpy(), "US": (universe["country"] == "US").to_numpy(),
        "s1_name_nonlatin": universe["source1_entity_id"].isin(set(s1[q_nl])).to_numpy(),
        "s1_name_latin": ~universe["source1_entity_id"].isin(set(s1[q_nl])).to_numpy(),
        "transliteration_like_true_pair": s1_with(cross, True),
        "same_script_typo_noise_true_pair": s1_with(same_noise, True),
        "missing_address_true_pair": s1_with(missing_addr, True),
        "true_below_baseline_threshold": s1_with(below, False),
        "ambiguous_neighbourhood": universe["source1_entity_id"].isin(ambiguous_s1).to_numpy(),
        "singleton": (universe["n_true"] == 0).to_numpy(),
    }
    return pair, s1_level


def cmd_analyze(embed_variant: str) -> dict:
    config = _config()
    _, legacy_ids = pilot_ids(config)
    universe = _universe(config, legacy_ids)
    base_rep = json.loads((ROOT / OUT / "baseline" / "report.json").read_text())
    emb_rep = json.loads((ROOT / OUT / embed_variant / "report.json").read_text())
    base_pred = pd.read_parquet(ROOT / OUT / "baseline" / "legacy_dev_predictions.parquet")
    emb_pred = pd.read_parquet(ROOT / OUT / embed_variant / "legacy_dev_predictions.parquet")
    feats = load_pairs(config, legacy_ids, columns=["source1_entity_id", "target_id", "name_nonlatin_q", "name_nonlatin_d",
                                                    "name_exact", "name_ratio", "addr_missing_d", "addr_len_q"])
    val = base_pred.merge(feats, on=["source1_entity_id", "target_id"], validate="one_to_one")
    val = val.merge(emb_pred[["source1_entity_id", "target_id", "score"]].rename(columns={"score": "emb_score"}),
                    on=["source1_entity_id", "target_id"], validate="one_to_one")
    bt, et = base_rep["validation"]["threshold"], emb_rep["validation"]["threshold"]
    bs, es = val["score"].to_numpy(), val["emb_score"].to_numpy()
    label = val["label"].to_numpy().astype(bool)
    b_ok, e_ok = (bs >= bt) == label, (es >= et) == label
    pair_seg, s1_seg = _segments(val, bs, bt, universe)
    f_base = _per_s1_f(universe, val, bs >= bt)
    f_emb = _per_s1_f(universe, val, es >= et)
    delta = f_emb - f_base
    report = {"baseline": base_rep["validation"]["at_tuned_threshold"]["macro_f0_5"],
              "embed": emb_rep["validation"]["at_tuned_threshold"]["macro_f0_5"],
              "delta": float(delta.mean()), "bootstrap": paired_bootstrap(delta, 10_000, config.split.seed + 41),
              "thresholds": {"baseline": bt, "embed": et}, "s1_segments": {}, "pair_segments": {}}
    for name, m in s1_seg.items():
        report["s1_segments"][name] = {
            "s1": int(m.sum()), "baseline_f0_5": float(f_base[m].mean()), "embed_f0_5": float(f_emb[m].mean()),
            "delta": float(delta[m].mean()),
            "ci95": paired_bootstrap(delta[m], 2_000, config.split.seed + 43)["ci95"] if m.sum() > 50 else None,
        }
    for name, m in {"all": np.ones(len(val), bool), **pair_seg}.items():
        report["pair_segments"][name] = {
            "pairs": int(m.sum()), "true_pairs": int((m & label).sum()),
            "BASELINE_CORRECT_EMBED_WRONG": int((m & b_ok & ~e_ok).sum()),
            "EMBED_CORRECT_BASELINE_WRONG": int((m & e_ok & ~b_ok).sum()),
            "BOTH_CORRECT": int((m & b_ok & e_ok).sum()), "BOTH_WRONG": int((m & ~b_ok & ~e_ok).sum()),
        }
    path = ROOT / OUT / embed_variant / "segment_analysis.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("baseline", "embed", "delta", "thresholds")}), flush=True)
    return report


def cmd_loco_summary(variants: list[str]) -> dict:
    """Neural vs classical LOCO deltas, paired over the target country's LEGACY_DEV_V1 S1s."""

    config = _config()
    _, legacy_ids = pilot_ids(config)
    universe = _universe(config, legacy_ids)
    out = {}
    for source in ("US", "India"):
        target = "India" if source == "US" else "US"
        u = universe[universe["country"] == target].reset_index(drop=True)
        runs = {}
        for variant in ["baseline", *variants]:
            d = ROOT / OUT / "loco" / f"{variant}__{source}"
            rep = json.loads((d / "report.json").read_text())
            pred = pd.read_parquet(d / "target_predictions.parquet")
            scores = pred["score"].to_numpy()
            runs[variant] = {
                "report": rep,
                "f_transfer": _per_s1_f(u, pred, scores >= rep["target_at_source_threshold"]["threshold"]),
                "f_target_tuned": _per_s1_f(u, pred, scores >= rep["target_tuned"]["threshold"]),
            }
        key = f"{source}_to_{target}"
        out[key] = {"target_s1": int(len(u)), "classical": {
            "source_threshold": runs["baseline"]["report"]["target_at_source_threshold"]["threshold"],
            "transfer_f0_5": float(runs["baseline"]["f_transfer"].mean()),
            "target_tuned_f0_5": float(runs["baseline"]["f_target_tuned"].mean()),
            "source_in_country_f0_5": runs["baseline"]["report"]["source_tuned"]["macro_f0_5"]}, "neural": {}}
        for variant in variants:
            r = runs[variant]
            d_transfer = r["f_transfer"] - runs["baseline"]["f_transfer"]
            d_tuned = r["f_target_tuned"] - runs["baseline"]["f_target_tuned"]
            out[key]["neural"][variant] = {
                "source_threshold": r["report"]["target_at_source_threshold"]["threshold"],
                "transfer_f0_5": float(r["f_transfer"].mean()),
                "delta_transfer": float(d_transfer.mean()),
                "delta_transfer_ci95": paired_bootstrap(d_transfer, 10_000, config.split.seed + 47)["ci95"],
                "target_tuned_f0_5": float(r["f_target_tuned"].mean()),
                "delta_target_tuned": float(d_tuned.mean()),
                "delta_target_tuned_ci95": paired_bootstrap(d_tuned, 10_000, config.split.seed + 53)["ci95"],
                "source_in_country_f0_5": r["report"]["source_tuned"]["macro_f0_5"],
            }
    path = ROOT / OUT / "loco" / "summary.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("embed"); e.add_argument("--model", required=True, choices=sorted(MODELS)); e.add_argument("--device", default="cuda:0")
    f = sub.add_parser("features"); f.add_argument("--model", required=True, choices=sorted(MODELS))
    t = sub.add_parser("train"); t.add_argument("--variant", required=True, choices=["baseline", *sorted(MODELS)])
    lo = sub.add_parser("loco"); lo.add_argument("--variant", required=True, choices=["baseline", *sorted(MODELS)]); lo.add_argument("--source", required=True, choices=["US", "India"])
    a = sub.add_parser("analyze"); a.add_argument("--embed", required=True, choices=sorted(MODELS))
    sub.add_parser("records")
    ls = sub.add_parser("loco-summary"); ls.add_argument("--variants", nargs="+", required=True)
    args = parser.parse_args()
    if args.command == "records":
        r = pilot_records(_config())
        print(json.dumps({"records": int(len(r)), "s1": int(r["entity_id"].str.startswith("S1-").sum()),
                          "s2": int(r["entity_id"].str.startswith("S2-").sum()), "s3": int(r["entity_id"].str.startswith("S3-").sum())}))
    elif args.command == "loco-summary":
        cmd_loco_summary(args.variants)
    elif args.command == "embed":
        cmd_embed(args.model, args.device)
    elif args.command == "features":
        cmd_features(args.model)
    elif args.command == "train":
        cmd_train(args.variant)
    elif args.command == "loco":
        cmd_loco(args.variant, args.source)
    else:
        cmd_analyze(args.embed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
