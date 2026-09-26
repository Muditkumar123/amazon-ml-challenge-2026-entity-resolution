"""Track C phase C2 (DEC-027): bge-m3 cosine features for the whole all-S1 cache and the
full-FIT_POOL model EXP-007B-FULL (EXP-005F + 3 embedding cosines, nothing else changed).

Embedding cosines are stored per all-S1-cache file, row-aligned with it; a manifest keeps
a hash of each file's (S1, target) keys so misalignment is detected on load. Evaluation
is LEGACY_DEV_V1 only (AUDIT_V2 closed, FINAL_GATE_V2 sealed).

    python -m src.neural_full embed    --fields name addr --device cuda:0
    python -m src.neural_full features
    python -m src.neural_full train    --exp EXP-007B-FULL
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .config import PipelineConfig
from .embeddings import MODELS, EmbeddingCache, Encoder, pair_cosines, signature
from .experiment import _entity_hash_fraction, evaluate_validation
from .inference import score_candidates
from .ladder import META, _feature_names, _manifest_v2, _universe, _vm_gb
from .neural_pilot import EMB_COLUMNS
from .pair_cache import cache_dir, pair_signature
from .preprocessing import load_normalized
from .split import ROLE_LEGACY_DEV, fit_sample_ids, role_ids
from .train import save_model, train_model

MODEL_KEY = "bge-m3"
ROUNDS = 10_000
THREADS = 32


def _config() -> PipelineConfig:
    config = PipelineConfig()
    config.model.num_boost_round = ROUNDS
    config.model.params["num_threads"] = THREADS
    return config


def features_dir(config: PipelineConfig) -> Path:
    return (config.paths.cache / "embedding_features"
            / f"{signature(MODELS[MODEL_KEY])}__{pair_signature(config)}" / "full")


def _cache_files(config: PipelineConfig) -> list[Path]:
    return sorted(cache_dir(config).glob("*.parquet"))


def full_records(config: PipelineConfig) -> pd.DataFrame:
    """All train S1 records + every candidate target in the all-S1 cache (raw text)."""

    targets = set()
    for part in _cache_files(config):
        targets.update(pq.read_table(part, columns=["target_id"])["target_id"].to_pylist())
    frames = [load_normalized("train", 1, config.paths, columns=["entity_id", "name_raw", "addr_raw"])]
    for source in (2, 3):
        corpus = load_normalized("train", source, config.paths, columns=["entity_id", "name_raw", "addr_raw"])
        frames.append(corpus[corpus["entity_id"].isin(targets)])
    return pd.concat(frames, ignore_index=True)


def cmd_embed(fields: list[str], device: str) -> dict:
    config = _config()
    records = full_records(config)
    cache = EmbeddingCache(config, MODELS[MODEL_KEY])
    encoder = Encoder(MODELS[MODEL_KEY], device)
    stats = {"records": int(len(records)), "fields": {}}
    for field in fields:
        stats["fields"][field] = cache.ensure(records, field, encoder)
        print(json.dumps({field: stats["fields"][field]}), flush=True)
    (cache.root / f"full_embed_stats_{'_'.join(fields)}.json").write_text(json.dumps(stats, indent=2))
    return stats


def _keys_hash(s1: np.ndarray, target: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update("\n".join(s1.tolist()).encode())
    digest.update("\n".join(target.tolist()).encode())
    return digest.hexdigest()


def cmd_features() -> dict:
    config = _config()
    out_dir = features_dir(config)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = _cache_files(config)
    keys = {p.name: pq.read_table(p, columns=["source1_entity_id", "target_id"]).to_pandas() for p in files}
    records = full_records(config).set_index("entity_id")
    empty_addr = records["addr_raw"].fillna("").str.strip().eq("")
    del records
    gc.collect()
    cache = EmbeddingCache(config, MODELS[MODEL_KEY])
    values = {name: {} for name in keys}
    started = time.perf_counter()
    for field, column in EMB_COLUMNS.items():
        index, matrix = cache.lookup(field)
        matrix = np.ascontiguousarray(matrix)  # load once into RAM for random gathers
        for name, frame in keys.items():
            q, d = frame["source1_entity_id"].to_numpy(), frame["target_id"].to_numpy()
            cos = pair_cosines(q, d, index, matrix)
            if field == "addr":
                cos[empty_addr.reindex(q).to_numpy() | empty_addr.reindex(d).to_numpy()] = np.nan
            values[name][column] = cos
        print(json.dumps({"field": field, "seconds": round(time.perf_counter() - started, 1)}), flush=True)
        del index, matrix
        gc.collect()
    manifest = {"model": MODEL_KEY, "embedding_signature": signature(MODELS[MODEL_KEY]),
                "pair_signature": pair_signature(config), "columns": list(EMB_COLUMNS.values()), "files": {}}
    for name, frame in keys.items():
        table = pa.table({c: values[name][c] for c in EMB_COLUMNS.values()})
        pq.write_table(table, out_dir / name, compression="zstd")
        manifest["files"][name] = {
            "rows": int(len(frame)),
            "keys_sha256": _keys_hash(frame["source1_entity_id"].to_numpy(), frame["target_id"].to_numpy()),
        }
    manifest["seconds"] = round(time.perf_counter() - started, 1)
    manifest["rows"] = int(sum(f["rows"] for f in manifest["files"].values()))
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}), flush=True)
    return manifest


def load_pairs_with_embeddings(config: PipelineConfig, s1_ids: set[str], columns: list[str]) -> pd.DataFrame:
    """all-S1 cache rows of ``s1_ids`` with the 3 embedding cosines attached by row position."""

    emb_dir = features_dir(config)
    manifest = json.loads((emb_dir / "MANIFEST.json").read_text())
    value_set = pa.array(sorted(s1_ids), type=pa.string())
    frames = []
    for part in _cache_files(config):
        table = pq.read_table(part, columns=columns)
        emb = pq.read_table(emb_dir / part.name)
        if emb.num_rows != table.num_rows or manifest["files"][part.name]["rows"] != table.num_rows:
            raise ValueError(f"{part.name}: embedding feature rows do not align with the pair cache")
        mask = pc.is_in(table["source1_entity_id"], value_set=value_set)
        table, emb = table.filter(mask), emb.filter(mask)
        if table.num_rows:
            frame = table.to_pandas()
            for column in emb.column_names:
                frame[column] = emb[column].to_numpy()
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def verify_alignment(config: PipelineConfig) -> bool:
    manifest = json.loads((features_dir(config) / "MANIFEST.json").read_text())
    for part in _cache_files(config):
        frame = pq.read_table(part, columns=["source1_entity_id", "target_id"]).to_pandas()
        digest = _keys_hash(frame["source1_entity_id"].to_numpy(), frame["target_id"].to_numpy())
        if digest != manifest["files"][part.name]["keys_sha256"]:
            return False
    return True


def cmd_train(exp_id: str) -> dict:
    config = _config()
    config.experiment_id = exp_id
    model_dir = config.paths.models / exp_id
    if model_dir.exists():
        raise SystemExit(f"{model_dir} exists; refusing to overwrite")
    if not verify_alignment(config):
        raise ValueError("embedding feature files are not aligned with the pair cache")
    manifest_v2, manifest_sha = _manifest_v2(config)
    base = _feature_names(config)
    features = [*base, *EMB_COLUMNS.values()]
    started = time.perf_counter()
    fit_ids = fit_sample_ids(manifest_v2, None)
    rows = load_pairs_with_embeddings(config, fit_ids, ["source1_entity_id", "label", *base])
    load_seconds = time.perf_counter() - started
    es = _entity_hash_fraction(rows["source1_entity_id"], config.split.seed) < config.model.early_stopping_fraction
    y = rows["label"].to_numpy(np.int8)
    x = rows[features].to_numpy(np.float32)
    s1_fit = int(rows.loc[~es, "source1_entity_id"].nunique())
    s1_es = int(rows.loc[es, "source1_entity_id"].nunique())
    del rows
    gc.collect()
    record: dict = {}
    t0 = time.perf_counter()
    booster = train_model(x[~es], y[~es], x[es], y[es], config.model, feature_names=features, record=record)
    train_seconds = time.perf_counter() - t0
    last = int(record.get("last_iteration", 0))
    training = {
        "sample_s1": len(fit_ids), "booster_fit_s1": s1_fit, "early_stopping_s1": s1_es, "rows": int(len(y)),
        "positive_pairs": int(y.sum()), "negative_pairs": int(len(y) - y.sum()),
        "best_iteration": int(booster.best_iteration), "rounds_run": last,
        "stop_reason": "early_stopping" if last < ROUNDS else "round_cap", "round_cap": ROUNDS,
        "best_score": {k: dict(v) for k, v in booster.best_score.items()},
        "load_seconds": round(load_seconds, 1), "train_seconds": round(train_seconds, 1),
    }
    del x, y
    gc.collect()
    legacy_ids = role_ids(manifest_v2, ROLE_LEGACY_DEV)
    val = load_pairs_with_embeddings(config, legacy_ids, [*META, *base])
    val["score"] = score_candidates(booster, val, features)
    validation, sweep = evaluate_validation(val, _universe(config, legacy_ids), config)
    report = {
        "experiment_id": exp_id, "evaluation_population": ROLE_LEGACY_DEV, "pair_signature": pair_signature(config),
        "embedding_model": MODEL_KEY, "embedding_signature": signature(MODELS[MODEL_KEY]),
        "manifest_v2_sha256": manifest_sha, "features": features, "training": training, "validation": validation,
        "peak_ram_gb": _vm_gb("VmHWM"), "threads": {"lightgbm": THREADS}, "host": platform.node(),
        "runtime_seconds": {"total": round(time.perf_counter() - started, 1)},
    }
    save_model(booster, model_dir, {
        "experiment_id": exp_id, "feature_names": features, "threshold": validation["threshold"],
        "pair_signature": pair_signature(config), "embedding_signature": signature(MODELS[MODEL_KEY]),
        "manifest_v2_sha256": manifest_sha, "config": json.loads(config.to_json()), "report": report,
    })
    sweep.to_csv(model_dir / "threshold_sweep.csv", index=False)
    val[[*META, "score"]].to_parquet(model_dir / "legacy_dev_predictions.parquet", index=False)
    (model_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"training": training, "threshold": validation["threshold"],
                      "macro_f0_5": validation["at_tuned_threshold"]["macro_f0_5"],
                      "by_country": validation["macro_f0_5_by_country"]}, indent=2), flush=True)
    return report


def cmd_loco(variant: str, source: str) -> dict:
    """Full-scale LOCO: train + early-stop on FIT_POOL S1s of ``source`` only, tune the threshold
    on LEGACY_DEV_V1 ``source`` S1s, score LEGACY_DEV_V1 S1s of the other country."""

    from .metrics import evaluate_entity_level

    config = _config()
    out_dir = config.paths.models / "EXP-007B-FULL-LOCO" / f"{variant}__{source}"
    if (out_dir / "report.json").exists():
        raise SystemExit(f"{out_dir} exists; refusing to overwrite")
    manifest_v2, _ = _manifest_v2(config)
    country = dict(zip(manifest_v2["source1_entity_id"], manifest_v2["country"]))
    target = "India" if source == "US" else "US"
    base = _feature_names(config)
    features = base if variant == "classical" else [*base, *EMB_COLUMNS.values()]
    train_ids = {s for s in fit_sample_ids(manifest_v2, None) if country[s] == source}
    rows = load_pairs_with_embeddings(config, train_ids, ["source1_entity_id", "label", *base])
    es = _entity_hash_fraction(rows["source1_entity_id"], config.split.seed) < config.model.early_stopping_fraction
    y = rows["label"].to_numpy(np.int8)
    x = rows[features].to_numpy(np.float32)
    del rows
    gc.collect()
    record: dict = {}
    t0 = time.perf_counter()
    booster = train_model(x[~es], y[~es], x[es], y[es], config.model, feature_names=features, record=record)
    training = {"train_s1": len(train_ids), "rows": int(len(y)), "best_iteration": int(booster.best_iteration),
                "rounds_run": int(record.get("last_iteration", 0)), "train_seconds": round(time.perf_counter() - t0, 1)}
    del x, y
    gc.collect()
    legacy_ids = role_ids(manifest_v2, ROLE_LEGACY_DEV)
    val = load_pairs_with_embeddings(config, legacy_ids, [*META, *base])
    val["score"] = score_candidates(booster, val, features)
    universe = _universe(config, legacy_ids)
    result = {"variant": variant, "source": source, "target": target, "training": training}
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
    print(json.dumps({"variant": variant, "source": source,
                      "target_f0_5_at_source_threshold": result["target_at_source_threshold"]["macro_f0_5"],
                      "target_f0_5_target_tuned": result["target_tuned"]["macro_f0_5"], **training}), flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--fields", nargs="+", required=True)
    e.add_argument("--device", default="cuda:0")
    sub.add_parser("features")
    t = sub.add_parser("train")
    t.add_argument("--exp", default="EXP-007B-FULL")
    lo = sub.add_parser("loco")
    lo.add_argument("--variant", required=True, choices=["classical", "bge-m3"])
    lo.add_argument("--source", required=True, choices=["US", "India"])
    args = parser.parse_args()
    if args.command == "embed":
        cmd_embed(args.fields, args.device)
    elif args.command == "features":
        cmd_features()
    elif args.command == "loco":
        cmd_loco(args.variant, args.source)
    else:
        cmd_train(args.exp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
