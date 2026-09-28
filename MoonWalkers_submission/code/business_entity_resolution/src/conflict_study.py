"""EXP-004A: unique-target conflict resolution screened on existing validation predictions.

Rule under test (post-processing only, no retraining): among the pairs predicted at the
model's threshold, every S2/S3 target predicted for more than one S1 is kept only for
its highest-scoring S1 (ties: lower S1 id, deterministic); competing pairs are removed.

Scope caveat: validation predictions exist only for the val-dev S1 subset, so only
S1s inside that subset compete for a target. At test time every S1 of a country
competes, so conflict frequency here is a lower bound of the test-time frequency.

    python -m src.conflict_study --model-dir models/EXP-003 --out models/EXP-004A
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, PipelineConfig
from .metrics import entity_f_beta, evaluate_entity_level
from .split import make_split_manifest


def resolve_conflicts(s1_ids: np.ndarray, target_ids: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Boolean keep-mask: each target keeps only its best (score desc, S1 id asc) pair."""

    order = np.lexsort((s1_ids, -scores.astype(np.float64), target_ids))
    sorted_targets = target_ids[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = sorted_targets[1:] != sorted_targets[:-1]
    keep = np.zeros(len(order), dtype=bool)
    keep[order[first]] = True
    return keep


def _per_s1(n_true: np.ndarray, s1_index: np.ndarray, labels: np.ndarray) -> np.ndarray:
    universe = n_true.shape[0]
    n_pred = np.bincount(s1_index, minlength=universe)
    tp = np.bincount(s1_index, weights=labels.astype(np.float64), minlength=universe)
    return entity_f_beta(tp, n_pred, n_true)


def paired_bootstrap(delta: np.ndarray, reps: int, seed: int, chunk: int = 250) -> dict:
    rng = np.random.default_rng(seed)
    n = delta.shape[0]
    means = []
    for start in range(0, reps, chunk):
        size = min(chunk, reps - start)
        idx = rng.integers(0, n, size=(size, n))
        means.append(delta[idx].mean(axis=1))
    means = np.concatenate(means)
    return {
        "reps": reps,
        "seed": seed,
        "mean": float(means.mean()),
        "std": float(means.std(ddof=1)),
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "p_delta_le_0": float((means <= 0).mean()),
    }


def run(model_dir: Path, out_dir: Path, reps: int) -> dict:
    config = PipelineConfig()
    metadata = json.loads((model_dir / "metadata.json").read_text())
    threshold = float(metadata["threshold"])
    manifest = make_split_manifest(config)
    universe = manifest[manifest["val_dev"]].reset_index(drop=True)
    n_true = universe["n_true"].to_numpy()
    country = universe["country"].to_numpy()

    val = pd.read_parquet(model_dir / "val_predictions.parquet")
    s1_index_all = pd.Index(universe["source1_entity_id"]).get_indexer(val["source1_entity_id"])
    if (s1_index_all < 0).any():
        raise ValueError("predictions reference S1 ids outside val_dev")
    predicted = val["score"].to_numpy() >= threshold
    pred = val.loc[predicted].reset_index(drop=True)
    s1_index = s1_index_all[predicted]
    labels = pred["label"].to_numpy().astype(bool)
    s1_ids = pred["source1_entity_id"].to_numpy().astype(str)
    targets = pred["target_id"].to_numpy().astype(str)
    scores = pred["score"].to_numpy()

    keep = resolve_conflicts(s1_ids, targets, scores)
    removed = ~keep
    multiplicity = pred.groupby("target_id")["source1_entity_id"].transform("size").to_numpy()
    in_conflict = multiplicity > 1

    # Ties at the top score of a conflicting target (rule falls back to S1 id order).
    top = pred.loc[in_conflict].groupby("target_id")["score"].transform("max").to_numpy()
    tied_targets = int(pred.loc[in_conflict].loc[pred.loc[in_conflict, "score"].to_numpy() == top].groupby("target_id").size().gt(1).sum())

    before = evaluate_entity_level(n_true, s1_index, labels)
    after = evaluate_entity_level(n_true, s1_index[keep], labels[keep])
    f_before = _per_s1(n_true, s1_index, labels)
    f_after = _per_s1(n_true, s1_index[keep], labels[keep])
    delta = f_after - f_before

    affected = np.zeros(len(universe), dtype=bool)
    affected[np.unique(s1_index[removed])] = True
    n_pred_after = np.bincount(s1_index[keep], minlength=len(universe))
    n_pred_before = np.bincount(s1_index, minlength=len(universe))
    became_empty = (n_pred_before > 0) & (n_pred_after == 0)

    by_source = {}
    for source in (2, 3):
        mask = pred["source"].to_numpy() == source
        conflict_targets = pred.loc[mask & in_conflict, "target_id"].nunique()
        by_source[f"S{source}"] = {
            "predicted_pairs": int(mask.sum()),
            "distinct_predicted_targets": int(pred.loc[mask, "target_id"].nunique()),
            "conflicting_targets": int(conflict_targets),
            "pairs_in_conflict": int((mask & in_conflict).sum()),
            "pairs_removed": int((mask & removed).sum()),
            "removed_true_pairs": int((mask & removed & labels).sum()),
            "removed_false_pairs": int((mask & removed & ~labels).sum()),
            "conflict_winner_is_true": int((mask & in_conflict & keep & labels).sum()),
            "conflict_winner_is_false": int((mask & in_conflict & keep & ~labels).sum()),
        }

    by_country = {}
    for c in sorted(set(country)):
        m = country == c
        by_country[c] = {
            "entities": int(m.sum()),
            "macro_f0_5_before": float(f_before[m].mean()),
            "macro_f0_5_after": float(f_after[m].mean()),
            "delta": float(delta[m].mean()),
            "affected_s1": int(affected[m].sum()),
            "bootstrap": paired_bootstrap(delta[m], reps, config.split.seed + 11),
        }

    # Diagnostic only (NOT a tuned result): the same rule applied at every threshold.
    grid = np.round(np.arange(0.30, 0.951, 0.01), 4)
    all_scores = val["score"].to_numpy()
    all_labels = val["label"].to_numpy().astype(bool)
    all_s1 = val["source1_entity_id"].to_numpy().astype(str)
    all_targets = val["target_id"].to_numpy().astype(str)
    sweep = []
    for t in grid:
        m = all_scores >= t
        k = resolve_conflicts(all_s1[m], all_targets[m], all_scores[m])
        base = evaluate_entity_level(n_true, s1_index_all[m], all_labels[m])["macro_f0_5"]
        excl = evaluate_entity_level(n_true, s1_index_all[m][k], all_labels[m][k])["macro_f0_5"]
        sweep.append({"threshold": float(t), "macro_f0_5_independent": base, "macro_f0_5_exclusive": excl,
                      "pairs_removed": int((~k).sum())})
    sweep = pd.DataFrame(sweep)

    keys = ["macro_f0_5", "macro_precision", "macro_recall", "pair_precision", "pair_recall",
            "singleton_accuracy", "non_singleton_f0_5", "empty_prediction_rate", "predicted_pairs"]
    report = {
        "experiment_id": "EXP-004A",
        "model_dir": str(model_dir.relative_to(ROOT)),
        "threshold": threshold,
        "universe": "val_dev",
        "val_dev_s1": int(len(universe)),
        "predicted_pairs_before": int(len(pred)),
        "conflicting_targets": int(pred.loc[in_conflict, "target_id"].nunique()),
        "targets_with_tied_top_score": tied_targets,
        "pairs_in_conflict": int(in_conflict.sum()),
        "pairs_removed": int(removed.sum()),
        "removed_true_pairs": int((removed & labels).sum()),
        "removed_false_pairs": int((removed & ~labels).sum()),
        "max_s1_per_target": int(multiplicity.max()) if len(multiplicity) else 0,
        "affected_s1": int(affected.sum()),
        "affected_s1_rate": float(affected.mean()),
        "affected_s1_became_empty": int(became_empty.sum()),
        "affected_s1_became_empty_singletons": int((became_empty & (n_true == 0)).sum()),
        "per_s1_delta": {
            "improved": int((delta > 0).sum()),
            "worsened": int((delta < 0).sum()),
            "unchanged": int((delta == 0).sum()),
            "sum_gain": float(delta[delta > 0].sum()),
            "sum_loss": float(delta[delta < 0].sum()),
        },
        "before": {k: before[k] for k in keys},
        "after": {k: after[k] for k in keys},
        "delta_macro_f0_5": after["macro_f0_5"] - before["macro_f0_5"],
        "bootstrap": paired_bootstrap(delta, reps, config.split.seed + 7),
        "by_source": by_source,
        "by_country": by_country,
        "threshold_diagnostic": {
            "best_independent": sweep.loc[sweep["macro_f0_5_independent"].idxmax()].to_dict(),
            "best_exclusive": sweep.loc[sweep["macro_f0_5_exclusive"].idxmax()].to_dict(),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    sweep.to_csv(out_dir / "threshold_sweep_exclusive.csv", index=False)
    pd.DataFrame({
        "source1_entity_id": universe["source1_entity_id"], "country": country, "n_true": n_true,
        "f0_5_before": f_before, "f0_5_after": f_after, "delta": delta,
    }).to_parquet(out_dir / "per_s1_delta.parquet", index=False)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/EXP-003")
    parser.add_argument("--out", default="models/EXP-004A")
    parser.add_argument("--reps", type=int, default=10_000)
    args = parser.parse_args()
    run(ROOT / args.model_dir, ROOT / args.out, args.reps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
