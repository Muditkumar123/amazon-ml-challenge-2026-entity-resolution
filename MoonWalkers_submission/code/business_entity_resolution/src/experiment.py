"""Development experiment: candidates -> features -> model -> threshold -> metrics.

Scope: the seeded fit-dev and val-dev S1 subsets of the split manifest. Every query
searches the FULL Source-2/3 corpus of its country. Candidate pairs + features are
cached under a signature of (normalization, split, blocking) so model-only
experiments reuse them.
"""

from __future__ import annotations

import gc
import hashlib
import json
import platform
import re
import time
from dataclasses import asdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import NORMALIZATION_VERSION, PipelineConfig
from .inference import score_candidates
from .metrics import entity_f_beta, evaluate_entity_level, threshold_sweep
from .pairs import iter_unit_pairs
from .preprocessing import load_normalized
from .split import make_split_manifest
from .train import feature_columns, save_model, train_model

TEXT_COLUMNS = ["entity_id", "name_norm", "addr_norm"]
RECALL_AT = [1, 2, 3, 5, 10, 15, 20]


BLOCKING_CODE_VERSION = "blk-v2"  # v2: deterministic (score desc, doc asc) tie order
FEATURE_VERSION = "feat-v1"
# Performance-only settings: results do not depend on them.
_SIGNATURE_EXCLUDED = ("query_block", "shard_docs")


def candidate_signature(config: PipelineConfig) -> str:
    blocking = {k: v for k, v in asdict(config.blocking).items() if k not in _SIGNATURE_EXCLUDED}
    payload = json.dumps(
        {
            "normalization": NORMALIZATION_VERSION,
            "split": asdict(config.split),
            "blocking": blocking,
            "blocking_code": BLOCKING_CODE_VERSION,
            "features": FEATURE_VERSION,
        },
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def _safe(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", value) or "blank"


def _truth_owner(config: PipelineConfig, scope_ids: set[str]) -> dict[str, str]:
    """target_id -> owning S1 id, for S1 ids in scope (each target has <= 1 owner)."""

    gt = pd.read_csv(
        config.paths.ground_truth_tsv(), sep="\t", dtype=str, keep_default_na=False, na_filter=False
    )
    gt = gt[gt["source1_entity_id"].isin(scope_ids)]
    owner: dict[str, str] = {}
    for s1_id, raw in zip(gt["source1_entity_id"], gt["matched_entity_ids"]):
        for target in raw.split(","):
            target = target.strip()
            if target:
                if target in owner and owner[target] != s1_id:
                    raise ValueError(f"target {target} linked to several S1 ids")
                owner[target] = s1_id
    return owner


def build_candidate_pairs(config: PipelineConfig) -> Path:
    signature = candidate_signature(config)
    out_dir = config.paths.cache / "pairs" / signature
    done = out_dir / "DONE.json"
    if done.is_file():
        print(f"[candidates] reusing cached pairs {out_dir}", flush=True)
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.parquet"):
        stale.unlink()

    manifest = make_split_manifest(config)
    scope = manifest[manifest["fit_dev"] | manifest["val_dev"]]
    scope_ids = set(scope["source1_entity_id"])
    fold_of = dict(zip(scope["source1_entity_id"], scope["fold"]))
    owner = _truth_owner(config, scope_ids)

    started = time.perf_counter()
    diagnostics = {}
    for country in sorted(scope["country"].unique()):
        s1 = load_normalized("train", 1, config.paths, columns=TEXT_COLUMNS, country=country)
        queries = s1[s1["entity_id"].isin(scope_ids)].reset_index(drop=True)
        del s1
        for source in (2, 3):
            corpus = load_normalized("train", source, config.paths, columns=TEXT_COLUMNS, country=country)
            for block, (pairs, diag) in enumerate(
                iter_unit_pairs(queries, corpus, source, config.blocking, config.n_jobs, f"[candidates] {country}")
            ):
                if diag:
                    diagnostics[f"{country}|S{source}"] = diag
                if pairs.empty:
                    continue
                pairs["source"] = np.int8(source)
                pairs["label"] = (
                    pairs["target_id"].map(owner).to_numpy(object) == pairs["source1_entity_id"].to_numpy(object)
                ).astype(np.int8)
                pairs["fold"] = pairs["source1_entity_id"].map(fold_of)
                pairs.to_parquet(out_dir / f"{_safe(country)}_s{source}_{block:03d}.parquet", index=False)
                del pairs
            del corpus
            gc.collect()
    diagnostics["total_seconds"] = round(time.perf_counter() - started, 1)
    done.write_text(json.dumps({"signature": signature, "config": json.loads(config.to_json()), "units": diagnostics}, indent=2))
    return out_dir


def _read_parts(pair_dir: Path, columns: list[str] | None = None, fold: str | None = None) -> pd.DataFrame:
    frames = []
    for part in sorted(pair_dir.glob("*.parquet")):
        frame = pd.read_parquet(part, columns=columns, filters=[("fold", "==", fold)] if fold else None)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def _quantiles(counts: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(counts.mean()),
        "median": float(np.median(counts)),
        "p90": float(np.percentile(counts, 90)),
        "p95": float(np.percentile(counts, 95)),
        "max": int(counts.max()),
    }


def candidate_diagnostics(pair_dir: Path, manifest: pd.DataFrame, config: PipelineConfig) -> dict:
    rank_columns = [f"rank_{c.name}" for c in config.blocking.channels if c.top_k > 0]
    frame = _read_parts(pair_dir, ["source1_entity_id", "source", "label", "fold", *rank_columns])
    owner_counts = _true_counts_by_source(config, manifest)
    report = {}
    for subset, flag in (("val_dev", "val_dev"), ("fit_dev", "fit_dev")):
        universe = manifest[manifest[flag]]
        fold = universe["fold"].iloc[0]
        rows = frame[frame["fold"] == fold]
        n_true = universe["n_true"].to_numpy()
        total_true = int(n_true.sum())
        found = int(rows["label"].sum())
        counts = rows.groupby("source1_entity_id").size().reindex(universe["source1_entity_id"], fill_value=0).to_numpy()
        per_source = {}
        for source in (2, 3):
            src_rows = rows[rows["source"] == source]
            src_true = int(owner_counts.loc[universe["source1_entity_id"], f"S{source}"].sum())
            src_counts = src_rows.groupby("source1_entity_id").size().reindex(universe["source1_entity_id"], fill_value=0).to_numpy()
            per_source[f"S{source}"] = {
                "true_pairs": src_true,
                "recall": float(src_rows["label"].sum() / src_true) if src_true else None,
                "candidates_per_s1": _quantiles(src_counts),
            }
        per_country = {}
        for country, group in universe.groupby("country"):
            c_rows = rows[rows["source1_entity_id"].isin(set(group["source1_entity_id"]))]
            per_country[country] = float(c_rows["label"].sum() / max(int(group["n_true"].sum()), 1))
        recall_at = {}
        ranks = rows[rank_columns].to_numpy()
        labels = rows["label"].to_numpy().astype(bool)
        best_rank = np.nanmin(np.where(np.isnan(ranks), np.inf, ranks), axis=1)
        for k in RECALL_AT:
            recall_at[f"union@{k}"] = float((labels & (best_rank <= k)).sum() / total_true)
            for column in rank_columns:
                recall_at[f"{column[5:]}@{k}"] = float((labels & (rows[column].to_numpy() <= k)).sum() / total_true)
        # Oracle: predict exactly the true pairs present among candidates.
        s1_index = pd.Index(universe["source1_entity_id"])
        tp = np.bincount(s1_index.get_indexer(rows.loc[labels, "source1_entity_id"]), minlength=len(universe))
        oracle = entity_f_beta(tp, tp, n_true).mean()
        non_singleton = n_true > 0
        report[subset] = {
            "s1_entities": int(len(universe)),
            "true_pairs": total_true,
            "candidate_pairs": int(len(rows)),
            "blocking_recall": found / total_true,
            "candidate_pair_precision": found / max(len(rows), 1),
            "candidates_per_s1": _quantiles(counts),
            "per_source": per_source,
            "recall_by_country": per_country,
            "recall_at_k": recall_at,
            "oracle_macro_f0_5": float(oracle),
            "non_singletons_fully_covered": float((tp[non_singleton] == n_true[non_singleton]).mean()),
            "zero_candidate_rate_singletons": float((counts[~non_singleton] == 0).mean()),
            "zero_candidate_rate_non_singletons": float((counts[non_singleton] == 0).mean()),
        }
    return report


def _true_counts_by_source(config: PipelineConfig, manifest: pd.DataFrame) -> pd.DataFrame:
    scope = manifest[manifest["fit_dev"] | manifest["val_dev"]]
    gt = pd.read_csv(
        config.paths.ground_truth_tsv(), sep="\t", dtype=str, keep_default_na=False, na_filter=False
    )
    gt = gt[gt["source1_entity_id"].isin(set(scope["source1_entity_id"]))].set_index("source1_entity_id")
    return pd.DataFrame(
        {
            "S2": gt["matched_entity_ids"].str.count(r"(?:^|,)S2-"),
            "S3": gt["matched_entity_ids"].str.count(r"(?:^|,)S3-"),
        }
    )


def _load_training_rows(pair_dir: Path, config: PipelineConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.split.seed)
    frames = []
    for part in sorted(pair_dir.glob("*.parquet")):
        frame = pd.read_parquet(part, filters=[("fold", "==", "fit")])
        keep = (frame["label"].to_numpy() == 1) | (rng.random(len(frame)) < config.model.train_negative_rate)
        frames.append(frame[keep])
    return pd.concat(frames, ignore_index=True)


def _entity_hash_fraction(ids: pd.Series, seed: int) -> np.ndarray:
    hashed = pd.util.hash_pandas_object(ids, index=False, hash_key=f"{seed:016d}"[:16]).to_numpy()
    return (hashed % 10_000) / 10_000.0


def run_experiment(config: PipelineConfig, stage: str = "all") -> dict:
    started = time.perf_counter()
    model_dir = config.paths.models / config.experiment_id
    manifest = make_split_manifest(config)
    pair_dir = build_candidate_pairs(config)
    candidate_seconds = time.perf_counter() - started

    report = {"experiment_id": config.experiment_id, "candidate_signature": candidate_signature(config)}
    report["candidates"] = candidate_diagnostics(pair_dir, manifest, config)
    print(json.dumps(report["candidates"]["val_dev"], indent=2), flush=True)
    if stage == "candidates":
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "report.json").write_text(json.dumps(report, indent=2))
        return report

    # ---- training -------------------------------------------------------------
    train_started = time.perf_counter()
    rows = _load_training_rows(pair_dir, config)
    features = feature_columns(rows)
    es_mask = _entity_hash_fraction(rows["source1_entity_id"], config.split.seed) < config.model.early_stopping_fraction
    booster = train_model(
        rows.loc[~es_mask, features], rows.loc[~es_mask, "label"].to_numpy(),
        rows.loc[es_mask, features], rows.loc[es_mask, "label"].to_numpy(),
        config.model,
    )
    train_summary = {
        "rows": int(len(rows)),
        "positives": int(rows["label"].sum()),
        "early_stopping_rows": int(es_mask.sum()),
        "best_iteration": int(booster.best_iteration),
        "seconds": round(time.perf_counter() - train_started, 1),
    }
    del rows
    gc.collect()

    # ---- validation scoring ------------------------------------------------------
    val = _read_parts(pair_dir, fold="val")
    val["score"] = score_candidates(booster, val, features)
    universe = manifest[manifest["val_dev"]].reset_index(drop=True)
    validation, sweep = evaluate_validation(val, universe, config)
    threshold = validation["threshold"]

    report["training"] = train_summary
    report["validation"] = validation
    report["runtime_seconds"] = {
        "candidates_and_features": round(candidate_seconds, 1),
        "total": round(time.perf_counter() - started, 1),
    }

    metadata = {
        "experiment_id": config.experiment_id,
        "feature_names": features,
        "threshold": threshold,
        "candidate_signature": candidate_signature(config),
        "config": json.loads(config.to_json()),
        "versions": {
            "python": platform.python_version(),
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "report": report,
    }
    save_model(booster, model_dir, metadata)
    sweep.to_csv(model_dir / "threshold_sweep.csv", index=False)
    val[["source1_entity_id", "target_id", "source", "label", "score"]].to_parquet(
        model_dir / "val_predictions.parquet", index=False
    )
    (model_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["validation"], indent=2), flush=True)
    print(json.dumps(report["runtime_seconds"], indent=2), flush=True)
    return report


def evaluate_validation(val: pd.DataFrame, universe: pd.DataFrame, config: PipelineConfig) -> tuple[dict, pd.DataFrame]:
    """Threshold sweep, tuned-threshold metrics, cross-fitted estimate and per-country F0.5.

    ``val`` holds every scored candidate (source1_entity_id, label, score) of the S1s in
    ``universe`` (columns source1_entity_id, n_true, country). The threshold is tuned
    on this same universe (DEC-012); the cross-fitted estimate tunes on one entity half
    and scores the other.
    """

    s1_index = pd.Index(universe["source1_entity_id"]).get_indexer(val["source1_entity_id"])
    if (s1_index < 0).any():
        raise ValueError("validation candidates reference S1 ids outside the universe")
    n_true = universe["n_true"].to_numpy()
    labels = val["label"].to_numpy().astype(bool)
    scores = val["score"].to_numpy()
    grid = np.round(np.arange(config.threshold.grid_start, config.threshold.grid_stop + 1e-9, config.threshold.grid_step), 4)
    sweep = threshold_sweep(n_true, s1_index, labels, scores, grid)
    best = sweep.loc[sweep["macro_f0_5"].idxmax()]
    threshold = float(best["threshold"])

    # Cross-fitted threshold estimate: tune on one half of val entities, score the other.
    half = _entity_hash_fraction(universe["source1_entity_id"], config.split.seed + 1) < 0.5
    cross = []
    for tune_half in (True, False):
        tune_entities = half == tune_half
        pair_tune = tune_entities[s1_index]
        tune_sweep = threshold_sweep(
            n_true[tune_entities], _reindex(s1_index[pair_tune], tune_entities), labels[pair_tune], scores[pair_tune], grid
        )
        chosen = float(tune_sweep.loc[tune_sweep["macro_f0_5"].idxmax(), "threshold"])
        eval_entities = ~tune_entities
        pair_eval = eval_entities[s1_index] & (scores >= chosen)
        metrics = evaluate_entity_level(
            n_true[eval_entities], _reindex(s1_index[pair_eval], eval_entities), labels[pair_eval]
        )
        cross.append({"threshold": chosen, "macro_f0_5": metrics["macro_f0_5"], "entities": metrics["entities"]})
    cross_fit_f = sum(c["macro_f0_5"] * c["entities"] for c in cross) / sum(c["entities"] for c in cross)

    at_best = evaluate_entity_level(n_true, s1_index[scores >= threshold], labels[scores >= threshold])
    at_half = evaluate_entity_level(n_true, s1_index[scores >= 0.5], labels[scores >= 0.5])
    validation = {
        "threshold": threshold,
        "at_tuned_threshold": at_best,
        "at_threshold_0_5": at_half,
        "cross_fitted": {"macro_f0_5": cross_fit_f, "halves": cross},
        "macro_f0_5_by_country": evaluate_by_country(val, universe, threshold),
    }
    return validation, sweep


def evaluate_by_country(val: pd.DataFrame, universe: pd.DataFrame, threshold: float) -> dict:
    s1_index = pd.Index(universe["source1_entity_id"]).get_indexer(val["source1_entity_id"])
    n_true = universe["n_true"].to_numpy()
    labels = val["label"].to_numpy().astype(bool)
    scores = val["score"].to_numpy()
    by_country = {}
    for country in sorted(universe["country"].unique()):
        mask_entities = (universe["country"] == country).to_numpy()
        pair_mask = mask_entities[s1_index] & (scores >= threshold)
        by_country[country] = evaluate_entity_level(
            n_true[mask_entities], _reindex(s1_index[pair_mask], mask_entities), labels[pair_mask]
        )["macro_f0_5"]
    return by_country


def _reindex(global_index: np.ndarray, entity_mask: np.ndarray) -> np.ndarray:
    """Map universe indices to indices within the masked sub-universe."""

    position = np.cumsum(entity_mask) - 1
    return position[global_index]
