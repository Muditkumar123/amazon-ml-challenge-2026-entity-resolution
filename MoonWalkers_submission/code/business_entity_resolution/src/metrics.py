"""Entity-level macro F0.5 (competition metric) and supporting diagnostics.

Semantics are identical to ``validation/metrics.py`` (owned by the audit); a unit test
cross-checks the two. This module is vectorized for threshold sweeps over millions
of candidate rows and is kept inside ``src/`` so the submission package is
self-contained.

Per S1 entity: empty truth & empty prediction -> 1.0; exactly one side empty -> 0.0;
otherwise F_beta of set precision and recall. Macro average over the whole S1
universe (entities without any candidate row count as empty predictions).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd


def entity_f_beta(tp: np.ndarray, n_pred: np.ndarray, n_true: np.ndarray, beta: float = 0.5) -> np.ndarray:
    tp = tp.astype(np.float64)
    n_pred = n_pred.astype(np.float64)
    n_true = n_true.astype(np.float64)
    b2 = beta * beta
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(n_pred > 0, tp / n_pred, 0.0)
        recall = np.where(n_true > 0, tp / n_true, 0.0)
        denom = b2 * precision + recall
        f = np.where(denom > 0, (1 + b2) * precision * recall / denom, 0.0)
    both_empty = (n_true == 0) & (n_pred == 0)
    return np.where(both_empty, 1.0, f)


def evaluate_entity_level(
    n_true: np.ndarray,
    pred_s1_index: np.ndarray,
    pred_is_true: np.ndarray,
    beta: float = 0.5,
) -> dict[str, float]:
    """Metrics for one prediction set.

    n_true: true-match count per S1 in the evaluation universe (length U).
    pred_s1_index: universe index of each predicted (S1, target) pair (unique pairs).
    pred_is_true: whether each predicted pair is a true match.
    """

    universe = n_true.shape[0]
    n_pred = np.bincount(pred_s1_index, minlength=universe)
    tp = np.bincount(pred_s1_index, weights=pred_is_true.astype(np.float64), minlength=universe)
    f = entity_f_beta(tp, n_pred, n_true, beta)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(n_pred > 0, tp / np.maximum(n_pred, 1), 0.0)
        recall = np.where(n_true > 0, tp / np.maximum(n_true, 1), 0.0)
    both_empty = (n_true == 0) & (n_pred == 0)
    precision = np.where(both_empty, 1.0, precision)
    recall = np.where(both_empty, 1.0, recall)
    singleton = n_true == 0
    total_pred = float(n_pred.sum())
    total_true = float(n_true.sum())
    return {
        "entities": int(universe),
        "macro_f0_5": float(f.mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "pair_precision": float(tp.sum() / total_pred) if total_pred else 0.0,
        "pair_recall": float(tp.sum() / total_true) if total_true else 0.0,
        "singleton_entities": int(singleton.sum()),
        "singleton_accuracy": float((n_pred[singleton] == 0).mean()) if singleton.any() else 0.0,
        "non_singleton_f0_5": float(f[~singleton].mean()) if (~singleton).any() else 0.0,
        "empty_prediction_rate": float((n_pred == 0).mean()),
        "predicted_pairs": int(total_pred),
    }


def threshold_sweep(
    n_true: np.ndarray,
    cand_s1_index: np.ndarray,
    cand_is_true: np.ndarray,
    cand_score: np.ndarray,
    thresholds: Iterable[float],
    beta: float = 0.5,
) -> pd.DataFrame:
    rows = []
    for threshold in thresholds:
        keep = cand_score >= threshold
        metrics = evaluate_entity_level(n_true, cand_s1_index[keep], cand_is_true[keep], beta)
        rows.append({"threshold": float(threshold), **metrics})
    return pd.DataFrame(rows)


def evaluate_predictions(
    truth_by_s1: Mapping[str, Iterable[str]],
    prediction_by_s1: Mapping[str, Iterable[str]],
    beta: float = 0.5,
) -> dict[str, float]:
    """Dict-based convenience wrapper over the exact truth universe."""

    s1_ids = list(truth_by_s1)
    position = {s1: i for i, s1 in enumerate(s1_ids)}
    n_true = np.array([len(set(truth_by_s1[s1])) for s1 in s1_ids], dtype=np.int64)
    pred_index, pred_true = [], []
    for s1, predicted in prediction_by_s1.items():
        if s1 not in position:
            continue
        truth = set(truth_by_s1[s1])
        for target in set(predicted):
            pred_index.append(position[s1])
            pred_true.append(target in truth)
    return evaluate_entity_level(
        n_true, np.array(pred_index, dtype=np.int64), np.array(pred_true, dtype=bool), beta
    )
