"""Hybrid ensemble ablations on the ret-v2 cache (DEC-028/029): EXP-R4, EXP-C1, ...

Ablation protocol (DEC-028): 250k nested FIT sample for training, LEGACY_DEV_V1 for
evaluation, EXP-005F LightGBM parameters, 10,000-round cap, 32 threads, identical
early-stopping entities, DEC-012 threshold procedure, paired S1 bootstrap vs control.

Side-feature files (e.g. competition features) are stored per cache file, row-aligned,
under ``<cache>/side/<name>/`` and attached by position.

    python -m src.hybrid competition                      # build C1 side features
    python -m src.hybrid train --exp R4a --features base
    python -m src.hybrid train --exp R4b --features base retrieval
    python -m src.hybrid train --exp C1B --features base retrieval competition
    python -m src.hybrid compare --control R4b --treatment C1B
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .config import ROOT, PipelineConfig
from .conflict_study import paired_bootstrap
from .experiment import _entity_hash_fraction, evaluate_validation
from .inference import score_candidates
from .ladder import _manifest_v2, _per_s1_f, _universe, _vm_gb
import os

if os.environ.get("HYB_CACHE", "v2") == "v3":  # ret-v3 cache (DEC-035); results under models/HYB3
    from .pair_cache_v3 import RETRIEVAL_FEATURES, cache_dir
else:
    from .pair_cache_v2 import RETRIEVAL_FEATURES, cache_dir
from .split import ROLE_LEGACY_DEV, fit_sample_ids, role_ids
from .train import save_model, train_model

ABLATION_S1 = 250_000
ROUNDS = 10_000
THREADS = 32
META = ["source1_entity_id", "target_id", "source", "label"]
OUT = "models/HYB3" if os.environ.get("HYB_CACHE", "v2") == "v3" else "models/HYB"
COMPETITION_FEATURES = [
    "tgt_cand_count", "tgt_best_sim", "tgt_second_sim", "tgt_sim_margin", "tgt_sim_rank", "tgt_sim_gap",
    "tgt_best_name", "tgt_name_margin", "tgt_name_rank", "tgt_best_addr", "tgt_addr_margin", "tgt_addr_rank",
    "tgt_n_high_competitors", "tgt_ambiguity",
]


def _config() -> PipelineConfig:
    config = PipelineConfig()
    config.model.num_boost_round = ROUNDS
    config.model.params["num_threads"] = THREADS
    return config


def _files(config: PipelineConfig) -> list[Path]:
    return sorted(cache_dir(config).glob("*.parquet"))


def base_features(config: PipelineConfig) -> list[str]:
    names = pq.read_schema(_files(config)[0]).names
    return [c for c in names if c not in META and c not in RETRIEVAL_FEATURES]


NEURAL_SIDES = {"bge_name": "emb_name_cos", "bge_addr": "emb_addr_cos", "bge_comb": "emb_comb_cos"}
ADDRQ_FEATURES = ["rev_rank_name_char3", "rev_score_name_char3", "rev_rank_name_word", "rev_score_name_word",
                  "addr_poor", "name_strength_addr_poor", "emb_name_addr_poor", "rev_name_rank_addr_poor"]


def feature_set(config: PipelineConfig, groups: list[str]) -> list[str]:
    features = []
    for group in groups:
        features += {"base": base_features(config), "retrieval": RETRIEVAL_FEATURES,
                     "competition": COMPETITION_FEATURES, "neural": list(NEURAL_SIDES.values()),
                     "addrq": ADDRQ_FEATURES, "ce": ["ce_score"], **_v3_groups()}[group]
    return features


def _v3_groups() -> dict:
    from .features_v3 import CROSSFIELD_FEATURES, RETDERIVED_FEATURES, SEMCOMP_FEATURES

    return {"semcomp": SEMCOMP_FEATURES, "retderived": RETDERIVED_FEATURES, "crossfield": CROSSFIELD_FEATURES}


V3_SIDES = {"semcomp": "competition_sem", "retderived": "retderived", "crossfield": "crossfield"}


def sides_for(groups: list[str]) -> list[str]:
    sides = []
    if "competition" in groups:
        sides.append("competition")
    if "neural" in groups:
        sides += list(NEURAL_SIDES)
    if "addrq" in groups:
        sides.append("addrq")
    sides += [V3_SIDES[g] for g in groups if g in V3_SIDES]
    return sides


SIDE_FEATURES = (set(COMPETITION_FEATURES) | set(NEURAL_SIDES.values()) | set(ADDRQ_FEATURES) | {"ce_score"}
                 | {f for fs in _v3_groups().values() for f in fs})


def side_dir(config: PipelineConfig, name: str) -> Path:
    return cache_dir(config) / "side" / name


def load(config: PipelineConfig, s1_ids: set[str], columns: list[str], sides: list[str]) -> pd.DataFrame:
    value_set = pa.array(sorted(s1_ids), type=pa.string())
    frames = []
    for part in _files(config):
        table = pq.read_table(part, columns=columns)
        mask = pc.is_in(table["source1_entity_id"], value_set=value_set)
        extras = []
        for side in sides:
            s = pq.read_table(side_dir(config, side) / part.name)
            if s.num_rows != table.num_rows:
                raise ValueError(f"{side}/{part.name} misaligned")
            extras.append(s.filter(mask))
        table = table.filter(mask)
        if table.num_rows:
            frame = table.to_pandas()
            for s in extras:
                for column in s.column_names:
                    frame[column] = s[column].to_numpy()
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


# ---- EXP-C1 target competition features ------------------------------------------------------

def _group_stats(target_codes: np.ndarray, values: np.ndarray):
    """Per-row: best, second best of its target group, and this row's descending rank."""

    v = np.nan_to_num(values, nan=-1.0).astype(np.float32)
    order = np.lexsort((-v, target_codes))
    t_sorted, v_sorted = target_codes[order], v[order]
    start = np.r_[0, np.flatnonzero(np.diff(t_sorted)) + 1]
    size = np.diff(np.r_[start, len(order)])
    pos = np.arange(len(order)) - np.repeat(start, size)
    best = np.repeat(v_sorted[start], size)
    second_first = np.where(size > 1, v_sorted[np.minimum(start + 1, len(order) - 1)], np.nan)
    second = np.repeat(second_first, size)
    out_best, out_second, out_rank, out_count = (np.empty(len(order), np.float32) for _ in range(4))
    out_best[order], out_second[order] = best, second
    out_rank[order], out_count[order] = pos + 1, np.repeat(size, size)
    return out_best, out_second, out_rank, out_count


def build_competition(config: PipelineConfig) -> dict:
    """Label-free, transductive over ALL train S1s (test: all test S1s)."""

    started = time.perf_counter()
    parts = _files(config)
    cols = ["target_id", "cos_name_char3", "cos_addr_word"]
    tables = [pq.read_table(p, columns=cols) for p in parts]
    sizes = [t.num_rows for t in tables]
    frame = pa.concat_tables(tables).to_pandas()
    del tables
    codes = pd.factorize(frame["target_id"])[0]
    name = frame["cos_name_char3"].to_numpy(np.float32)
    addr = frame["cos_addr_word"].to_numpy(np.float32)
    sim = np.where(np.isnan(addr), name, 0.5 * name + 0.5 * np.nan_to_num(addr)).astype(np.float32)
    best, second, rank, count = _group_stats(codes, sim)
    nbest, nsecond, nrank, _ = _group_stats(codes, name)
    abest, asecond, arank, _ = _group_stats(codes, addr)
    high = (sim >= 0.8).astype(np.int32)
    high_per_target = np.bincount(codes, weights=high)[codes]
    out = pd.DataFrame({
        "tgt_cand_count": count, "tgt_best_sim": best, "tgt_second_sim": second, "tgt_sim_margin": best - second,
        "tgt_sim_rank": rank, "tgt_sim_gap": sim - best,
        "tgt_best_name": nbest, "tgt_name_margin": nbest - nsecond, "tgt_name_rank": nrank,
        "tgt_best_addr": abest, "tgt_addr_margin": abest - asecond, "tgt_addr_rank": arank,
        "tgt_n_high_competitors": (high_per_target - high).astype(np.float32),
        "tgt_ambiguity": np.where(best > 0, second / np.maximum(best, 1e-6), np.nan).astype(np.float32),
    }).astype(np.float32)
    directory = side_dir(config, "competition")
    directory.mkdir(parents=True, exist_ok=True)
    offset = 0
    for part, n in zip(parts, sizes):
        pq.write_table(pa.Table.from_pandas(out.iloc[offset:offset + n], preserve_index=False),
                       directory / part.name, compression="zstd")
        offset += n
    info = {"rows": int(len(out)), "targets": int(codes.max() + 1), "seconds": round(time.perf_counter() - started, 1),
            "mean_candidates_per_target": float(np.bincount(codes).mean())}
    (directory / "INFO.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)
    return info


# ---- training / evaluation ------------------------------------------------------------------

def hard_negative_mask(frame: pd.DataFrame) -> np.ndarray:
    """EXP-D1 hard negatives (label-free definition applied to label-0 rows): this S1 is the
    target's most similar candidate or its reverse top-1, or name token-set >= 90, or
    address cosine >= 0.9."""

    hard = ((frame["tgt_sim_rank"].to_numpy() == 1) | (frame["rev_top1"].to_numpy() == 1)
            | (frame["name_token_set"].to_numpy() >= 90) | (np.nan_to_num(frame["cos_addr_word"].to_numpy()) >= 0.9))
    return hard & (frame["label"].to_numpy() == 0)


def train_eval(exp: str, groups: list[str], train_s1: int = ABLATION_S1, hard_neg_weight: float = 1.0) -> dict:
    config = _config()
    out_dir = ROOT / OUT / exp
    if (out_dir / "report.json").exists():
        raise SystemExit(f"{out_dir} exists; refusing to overwrite")
    manifest, manifest_sha = _manifest_v2(config)
    features = feature_set(config, groups)
    sides = sides_for(groups)
    stored = [f for f in features if f not in SIDE_FEATURES]
    fit_ids = fit_sample_ids(manifest, train_s1)
    started = time.perf_counter()
    rows = load(config, fit_ids, ["source1_entity_id", "label", *stored], sides)
    es = _entity_hash_fraction(rows["source1_entity_id"], config.split.seed) < config.model.early_stopping_fraction
    x = rows[features].to_numpy(np.float32)
    y = rows["label"].to_numpy(np.int8)
    weight, hard_count = None, 0
    if hard_neg_weight != 1.0:
        hard = hard_negative_mask(rows)
        hard_count = int(hard.sum())
        weight = np.where(hard, np.float32(hard_neg_weight), np.float32(1.0))[~es]
    del rows
    gc.collect()
    record: dict = {}
    t0 = time.perf_counter()
    booster = train_model(x[~es], y[~es], x[es], y[es], config.model, feature_names=features, record=record, weight=weight)
    training = {"train_s1": len(fit_ids), "rows": int(len(y)), "positive_pairs": int(y.sum()),
                "hard_neg_weight": hard_neg_weight, "hard_negatives": hard_count,
                "best_iteration": int(booster.best_iteration), "rounds_run": int(record.get("last_iteration", 0)),
                "train_seconds": round(time.perf_counter() - t0, 1)}
    del x, y
    gc.collect()
    legacy = role_ids(manifest, ROLE_LEGACY_DEV)
    val = load(config, legacy, [*META, *stored], sides)
    val["score"] = score_candidates(booster, val, features)
    universe = _universe(config, legacy)
    validation, sweep = evaluate_validation(val, universe, config)
    true_total = int(universe["n_true"].sum())
    report = {"experiment": exp, "groups": groups, "features": features, "cache_signature": cache_dir(config).name,
              "manifest_v2_sha256": manifest_sha, "training": training, "validation": validation,
              "legacy_candidate_pairs": int(len(val)), "legacy_candidates_per_s1": float(len(val) / len(universe)),
              "legacy_candidate_recall": float(val["label"].sum() / true_total),
              "peak_ram_gb": _vm_gb("VmHWM"), "seconds": round(time.perf_counter() - started, 1)}
    save_model(booster, out_dir, {"experiment_id": f"HYB/{exp}", "feature_names": features,
                                  "threshold": validation["threshold"], "report": report,
                                  "config": json.loads(config.to_json())})
    sweep.to_csv(out_dir / "threshold_sweep.csv", index=False)
    val[[*META, "score"]].to_parquet(out_dir / "legacy_dev_predictions.parquet", index=False)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    m = validation["at_tuned_threshold"]
    print(json.dumps({"exp": exp, "threshold": validation["threshold"], "macro_f0_5": m["macro_f0_5"],
                      "by_country": validation["macro_f0_5_by_country"], "recall": report["legacy_candidate_recall"],
                      "cands": report["legacy_candidates_per_s1"], "training": training}), flush=True)
    return report


def loco(exp: str, groups: list[str], source: str, train_s1: int = ABLATION_S1) -> dict:
    """Train + early-stop on the ``source`` country's S1s of the ablation sample, tune the
    threshold on LEGACY_DEV_V1 ``source`` S1s, score LEGACY_DEV_V1 S1s of the other country."""

    from .metrics import evaluate_entity_level

    config = _config()
    out_dir = ROOT / OUT / "LOCO" / f"{exp}__{source}"
    if (out_dir / "report.json").exists():
        raise SystemExit(f"{out_dir} exists; refusing to overwrite")
    manifest, _ = _manifest_v2(config)
    country = dict(zip(manifest["source1_entity_id"], manifest["country"]))
    target = "India" if source == "US" else "US"
    features = feature_set(config, groups)
    sides = sides_for(groups) + ([f"ce_loco_{source}"] if "ce" in groups else [])  # source-only CE (DEC-038)
    stored = [f for f in features if f not in SIDE_FEATURES]
    train_ids = {s for s in fit_sample_ids(manifest, train_s1) if country[s] == source}
    rows = load(config, train_ids, ["source1_entity_id", "label", *stored], sides)
    es = _entity_hash_fraction(rows["source1_entity_id"], config.split.seed) < config.model.early_stopping_fraction
    x = rows[features].to_numpy(np.float32)
    y = rows["label"].to_numpy(np.int8)
    del rows
    gc.collect()
    booster = train_model(x[~es], y[~es], x[es], y[es], config.model, feature_names=features, record={})
    del x, y
    legacy = role_ids(manifest, ROLE_LEGACY_DEV)
    val = load(config, legacy, [*META, *stored], sides)
    val["score"] = score_candidates(booster, val, features)
    universe = _universe(config, legacy)
    result = {"exp": exp, "groups": groups, "source": source, "target": target,
              "train_s1": len(train_ids), "best_iteration": int(booster.best_iteration)}
    out_dir.mkdir(parents=True, exist_ok=True)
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
            result["target_at_source_threshold"] = {"threshold": threshold, **evaluate_entity_level(
                u["n_true"].to_numpy(), s1_index[keep], v["label"].to_numpy().astype(bool)[keep])}
            v[[*META, "score"]].to_parquet(out_dir / "target_predictions.parquet", index=False)
    (out_dir / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"exp": exp, "source": source, "transfer_f0_5": result["target_at_source_threshold"]["macro_f0_5"],
                      "target_tuned_f0_5": result["target_tuned"]["macro_f0_5"]}), flush=True)
    return result


def _load_pred(path_dir: Path) -> tuple[pd.DataFrame, float]:
    report = json.loads((path_dir / "report.json").read_text())
    return pd.read_parquet(path_dir / "legacy_dev_predictions.parquet"), report["validation"]["threshold"]


def compare(control: str, treatment: str) -> dict:
    """Paired S1 bootstrap; control may be an HYB exp or a path under models/."""

    config = _config()
    manifest, _ = _manifest_v2(config)
    universe = _universe(config, role_ids(manifest, ROLE_LEGACY_DEV))
    country = universe["country"].to_numpy()
    resolve = lambda name: (ROOT / OUT / name) if (ROOT / OUT / name).exists() else (ROOT / "models" / name)
    f = {}
    for name in (control, treatment):
        pred, threshold = _load_pred(resolve(name))
        f[name] = _per_s1_f(universe, pred, pred["score"].to_numpy() >= threshold)
    delta = f[treatment] - f[control]
    boot = paired_bootstrap(delta, 10_000, config.split.seed + 71)
    singleton = (universe["n_true"] == 0).to_numpy()
    result = {"control": control, "treatment": treatment, "control_f0_5": float(f[control].mean()),
              "treatment_f0_5": float(f[treatment].mean()), "delta": float(delta.mean()), "ci95": boot["ci95"],
              "delta_india": float(delta[country == "India"].mean()), "delta_us": float(delta[country == "US"].mean()),
              "delta_singleton": float(delta[singleton].mean()), "improved": int((delta > 0).sum()),
              "worsened": int((delta < 0).sum())}
    path = ROOT / OUT / "comparisons.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as handle:
        handle.write(json.dumps(result) + "\n")
    print(json.dumps(result), flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("competition")
    t = sub.add_parser("train")
    t.add_argument("--exp", required=True)
    t.add_argument("--features", nargs="+", required=True, choices=["base", "retrieval", "competition", "neural", "addrq", "ce", "semcomp", "retderived", "crossfield"])
    t.add_argument("--train-s1", type=int, default=ABLATION_S1)
    t.add_argument("--hard-neg-weight", type=float, default=1.0)
    lo = sub.add_parser("loco")
    lo.add_argument("--exp", required=True)
    lo.add_argument("--features", nargs="+", required=True, choices=["base", "retrieval", "competition", "neural", "addrq", "ce", "semcomp", "retderived", "crossfield"])
    lo.add_argument("--source", required=True, choices=["US", "India"])
    c = sub.add_parser("compare")
    c.add_argument("--control", required=True)
    c.add_argument("--treatment", required=True)
    args = parser.parse_args()
    if args.command == "competition":
        build_competition(_config())
    elif args.command == "loco":
        loco(args.exp, args.features, args.source)
    elif args.command == "train":
        train_eval(args.exp, args.features, args.train_s1, args.hard_neg_weight)
    else:
        compare(args.control, args.treatment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
