"""Training-scale ladder (EXP-005) and frozen AUDIT_V2 promotion evaluation (DEC-019).

Each ladder point trains on a nested FIT_POOL sample (``fit_rank < n``) read from the
all-S1 pair cache, early-stops on a 10% entity-hash subset of that same sample, and is
evaluated on LEGACY_DEV_V1 with the unchanged DEC-012 threshold procedure. AUDIT_V2 is
scored only with frozen model directories (model, threshold, blocking and features
fixed; nothing is tuned on it). FINAL_GATE_V2 is never read here.

    python -m src.ladder train --exp EXP-005A --train-s1 100000 --rounds 6000
    python -m src.ladder audit --models models/EXP-005A models/EXP-005D --out models/AUDIT_V2-001
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import ROOT, PipelineConfig
from .conflict_study import paired_bootstrap
from .experiment import _entity_hash_fraction, evaluate_validation
from .inference import score_candidates
from .metrics import entity_f_beta, evaluate_entity_level
from .pair_cache import load_pairs, pair_signature
from .split import (
    ROLE_AUDIT,
    ROLE_LEGACY_DEV,
    fit_sample_ids,
    make_split_manifest,
    role_ids,
    split_manifest_v2_path,
    write_split_manifest_v2,
)
from .train import load_model, save_model, train_model

META = ["source1_entity_id", "target_id", "source", "label"]


def _vm_gb(field: str) -> float:
    with open("/proc/self/status") as handle:
        for line in handle:
            if line.startswith(field):
                return round(int(line.split()[1]) / 1024**2, 2)
    return float("nan")


def _feature_names(config: PipelineConfig) -> list[str]:
    import pyarrow.parquet as pq

    from .pair_cache import cache_dir

    first = sorted(cache_dir(config).glob("*.parquet"))[0]
    return [c for c in pq.read_schema(first).names if c not in META]


def _manifest_v2(config: PipelineConfig) -> tuple[pd.DataFrame, str]:
    write_split_manifest_v2(config)  # verifies immutability + checksum
    path = split_manifest_v2_path(config)
    return pd.read_parquet(path), hashlib.sha256(path.read_bytes()).hexdigest()


def _universe(config: PipelineConfig, ids: set[str]) -> pd.DataFrame:
    v1 = make_split_manifest(config)
    return v1[v1["source1_entity_id"].isin(ids)][["source1_entity_id", "country", "n_true"]].reset_index(drop=True)


def train_point(exp_id: str, train_s1: int | None, rounds: int, threads: int) -> dict:
    config = PipelineConfig()
    config.experiment_id = exp_id
    config.model.num_boost_round = rounds
    config.model.params["num_threads"] = threads
    model_dir = config.paths.models / exp_id
    if model_dir.exists():
        raise SystemExit(f"{model_dir} exists; refusing to overwrite")
    manifest, manifest_sha = _manifest_v2(config)
    features = _feature_names(config)

    started = time.perf_counter()
    fit_ids = fit_sample_ids(manifest, train_s1)
    rows = load_pairs(config, fit_ids, columns=["source1_entity_id", "label", *features])
    load_seconds = time.perf_counter() - started
    if rows["source1_entity_id"].nunique() > len(fit_ids):
        raise ValueError("loaded rows outside the training sample")
    es = _entity_hash_fraction(rows["source1_entity_id"], config.split.seed) < config.model.early_stopping_fraction
    y = rows["label"].to_numpy(np.int8)
    x = rows[features].to_numpy(np.float32)
    s1_train = int(rows.loc[~es, "source1_entity_id"].nunique())
    s1_es = int(rows.loc[es, "source1_entity_id"].nunique())
    del rows
    gc.collect()
    rss_loaded = _vm_gb("VmRSS")

    train_started = time.perf_counter()
    record: dict = {}
    booster = train_model(x[~es], y[~es], x[es], y[es], config.model, feature_names=features, record=record)
    train_seconds = time.perf_counter() - train_started
    last_iteration = int(record.get("last_iteration", 0))
    stop_reason = "early_stopping" if last_iteration < rounds else "round_cap"
    training = {
        "train_s1_requested": train_s1,
        "sample_s1": len(fit_ids),
        "booster_fit_s1": s1_train,
        "early_stopping_s1": s1_es,
        "rows": int(len(y)),
        "positive_pairs": int(y.sum()),
        "negative_pairs": int(len(y) - y.sum()),
        "early_stopping_rows": int(es.sum()),
        "best_iteration": int(booster.best_iteration),
        "round_cap": rounds,
        # lgb.train returns the booster truncated to best_iteration, so the number of
        # rounds run is inferred: early stopping needs `early_stopping_rounds` rounds
        # without improvement, so a best iteration within that window of the cap means
        # training ran to the cap without stopping.
        "rounds_run": last_iteration,
        "stop_reason": stop_reason,
        "hit_round_cap": stop_reason == "round_cap",
        "best_score": {k: dict(v) for k, v in booster.best_score.items()},
        "load_seconds": round(load_seconds, 1),
        "train_seconds": round(train_seconds, 1),
        "rss_after_load_gb": rss_loaded,
    }
    del x, y
    gc.collect()

    score_started = time.perf_counter()
    legacy_ids = role_ids(manifest, ROLE_LEGACY_DEV)
    val = load_pairs(config, legacy_ids, columns=[*META, *features])
    val["score"] = score_candidates(booster, val, features)
    universe = _universe(config, legacy_ids)
    validation, sweep = evaluate_validation(val, universe, config)
    score_seconds = time.perf_counter() - score_started

    report = {
        "experiment_id": exp_id,
        "evaluation_population": ROLE_LEGACY_DEV,
        "pair_signature": pair_signature(config),
        "manifest_v2_sha256": manifest_sha,
        "training": training,
        "validation": validation,
        "legacy_dev_candidate_pairs": int(len(val)),
        "runtime_seconds": {
            "load": round(load_seconds, 1),
            "train": round(train_seconds, 1),
            "legacy_dev_score_and_eval": round(score_seconds, 1),
            "total": round(time.perf_counter() - started, 1),
        },
        "peak_ram_gb": _vm_gb("VmHWM"),
        "threads": {"lightgbm": threads},
        "host": platform.node(),
    }
    metadata = {
        "experiment_id": exp_id,
        "feature_names": features,
        "threshold": validation["threshold"],
        "pair_signature": pair_signature(config),
        "manifest_v2_sha256": manifest_sha,
        "train_s1": train_s1,
        "config": json.loads(config.to_json()),
        "versions": {"python": platform.python_version(), "lightgbm": lgb.__version__, "numpy": np.__version__},
        "report": report,
    }
    save_model(booster, model_dir, metadata)
    sweep.to_csv(model_dir / "threshold_sweep.csv", index=False)
    val[[*META, "score"]].to_parquet(model_dir / "legacy_dev_predictions.parquet", index=False)
    (model_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"training": training, "validation": validation, "peak_ram_gb": report["peak_ram_gb"]}, indent=2), flush=True)
    return report


def _per_s1_f(universe: pd.DataFrame, pairs: pd.DataFrame, keep: np.ndarray) -> np.ndarray:
    s1_index = pd.Index(universe["source1_entity_id"]).get_indexer(pairs["source1_entity_id"])[keep]
    labels = pairs["label"].to_numpy().astype(bool)[keep]
    n = len(universe)
    n_pred = np.bincount(s1_index, minlength=n)
    tp = np.bincount(s1_index, weights=labels.astype(np.float64), minlength=n)
    return entity_f_beta(tp, n_pred, universe["n_true"].to_numpy())


def audit(model_dirs: list[Path], out_dir: Path, reps: int) -> dict:
    """Score frozen models on AUDIT_V2 at their stored thresholds; no tuning."""

    config = PipelineConfig()
    manifest, manifest_sha = _manifest_v2(config)
    audit_ids = role_ids(manifest, ROLE_AUDIT)
    universe = _universe(config, audit_ids)
    features = _feature_names(config)
    pairs = load_pairs(config, audit_ids, columns=[*META, *features])
    s1_index = pd.Index(universe["source1_entity_id"]).get_indexer(pairs["source1_entity_id"])
    labels = pairs["label"].to_numpy().astype(bool)
    n_true = universe["n_true"].to_numpy()
    country = universe["country"].to_numpy()

    results, per_s1 = {}, {}
    for model_dir in model_dirs:
        sha_before = hashlib.sha256((model_dir / "model.txt").read_bytes()).hexdigest()
        booster, metadata = load_model(model_dir)
        if metadata.get("pair_signature") != pair_signature(config):
            raise ValueError(f"{model_dir}: pair signature differs from the current cache")
        if metadata["feature_names"] != features:
            raise ValueError(f"{model_dir}: feature list differs")
        threshold = float(metadata["threshold"])
        started = time.perf_counter()
        scores = score_candidates(booster, pairs, features)
        keep = scores >= threshold
        metrics = evaluate_entity_level(n_true, s1_index[keep], labels[keep])
        f = _per_s1_f(universe, pairs, keep)
        by_country = {c: float(f[country == c].mean()) for c in sorted(set(country))}
        sha_after = hashlib.sha256((model_dir / "model.txt").read_bytes()).hexdigest()
        name = model_dir.name
        results[name] = {
            "model_dir": str(model_dir.relative_to(ROOT)),
            "frozen_threshold": threshold,
            "model_sha256": sha_after,
            "model_unchanged_during_audit": sha_before == sha_after,
            "metrics": metrics,
            "macro_f0_5_by_country": by_country,
            "score_seconds": round(time.perf_counter() - started, 1),
        }
        per_s1[name] = f
        pd.DataFrame({"source1_entity_id": pairs["source1_entity_id"], "target_id": pairs["target_id"],
                      "label": pairs["label"], "score": scores}).to_parquet(
            model_dir / "audit_v2_predictions.parquet", index=False)
        (model_dir / "audit_v2.json").write_text(json.dumps(results[name], indent=2))

    comparison = {}
    names = list(per_s1)
    for a in names:
        for b in names:
            if a >= b:
                continue
            delta = per_s1[b] - per_s1[a]
            comparison[f"{b} - {a}"] = {
                "delta_macro_f0_5": float(delta.mean()),
                "bootstrap": paired_bootstrap(delta, reps, config.split.seed + 13),
                "by_country": {c: float(delta[country == c].mean()) for c in sorted(set(country))},
            }
    report = {
        "population": ROLE_AUDIT,
        "audit_s1": int(len(universe)),
        "candidate_pairs": int(len(pairs)),
        "manifest_v2_sha256": manifest_sha,
        "pair_signature": pair_signature(config),
        "models": results,
        "paired_comparisons": comparison,
        "final_gate_touched": False,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return report


def summarize(exp_ids: list[str], base: str, out: Path) -> pd.DataFrame:
    """Ladder table on LEGACY_DEV_V1 with deltas versus ``base`` (per-S1 paired bootstrap)."""

    config = PipelineConfig()
    manifest, _ = _manifest_v2(config)
    universe = _universe(config, role_ids(manifest, ROLE_LEGACY_DEV))
    country = universe["country"].to_numpy()
    per_s1, rows = {}, []
    for exp in exp_ids:
        model_dir = config.paths.models / exp
        report = json.loads((model_dir / "report.json").read_text())
        pred = pd.read_parquet(model_dir / "legacy_dev_predictions.parquet")
        per_s1[exp] = _per_s1_f(universe, pred, pred["score"].to_numpy() >= report["validation"]["threshold"])
        tr, val = report["training"], report["validation"]
        m = val["at_tuned_threshold"]
        rows.append({
            "exp": exp, "train_s1": tr["sample_s1"], "positive_pairs": tr["positive_pairs"],
            "negative_pairs": tr["negative_pairs"], "best_iteration": tr["best_iteration"],
            "rounds_run": min(tr["round_cap"], tr["best_iteration"] + config.model.early_stopping_rounds),
            "hit_round_cap": tr["best_iteration"] > tr["round_cap"] - config.model.early_stopping_rounds,
            "round_cap": tr["round_cap"], "threshold": val["threshold"],
            "pair_precision": m["pair_precision"], "pair_recall": m["pair_recall"],
            "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
            "macro_f0_5": m["macro_f0_5"], "cross_fitted_f0_5": val["cross_fitted"]["macro_f0_5"],
            "singleton_accuracy": m["singleton_accuracy"],
            "india_f0_5": val["macro_f0_5_by_country"].get("India"), "us_f0_5": val["macro_f0_5_by_country"].get("US"),
            "train_seconds": tr["train_seconds"], "total_seconds": report["runtime_seconds"]["total"],
            "peak_ram_gb": report["peak_ram_gb"],
        })
    table = pd.DataFrame(rows)
    deltas = {}
    for exp in exp_ids:
        delta = per_s1[exp] - per_s1[base]
        deltas[exp] = {
            "delta_macro_f0_5": float(delta.mean()),
            "bootstrap": paired_bootstrap(delta, 10_000, config.split.seed + 17) if exp != base else None,
            "delta_by_country": {c: float(delta[country == c].mean()) for c in sorted(set(country))},
        }
    table["delta_vs_base"] = [deltas[e]["delta_macro_f0_5"] for e in exp_ids]
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".json").write_text(json.dumps({"base": base, "rows": rows, "deltas": deltas}, indent=2))
    print(table.to_string(index=False), flush=True)
    return table


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--exp", required=True)
    tr.add_argument("--train-s1", type=int, default=None, help="nested FIT_POOL sample size (omit = full pool)")
    tr.add_argument("--rounds", type=int, default=6000)
    tr.add_argument("--threads", type=int, default=32)
    au = sub.add_parser("audit")
    au.add_argument("--models", nargs="+", required=True)
    au.add_argument("--out", required=True)
    au.add_argument("--reps", type=int, default=10_000)
    su = sub.add_parser("summarize")
    su.add_argument("--exps", nargs="+", required=True)
    su.add_argument("--base", default="EXP-005A")
    su.add_argument("--out", default="artifacts/benchmarks/exp005_ladder")
    args = parser.parse_args()
    if args.command == "train":
        train_point(args.exp, args.train_s1, args.rounds, args.threads)
    elif args.command == "audit":
        audit([ROOT / m for m in args.models], ROOT / args.out, args.reps)
    else:
        summarize(args.exps, args.base, ROOT / args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
