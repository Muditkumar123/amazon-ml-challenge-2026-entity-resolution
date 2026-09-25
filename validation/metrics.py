"""Competition-aligned entity-level metrics for controlled validation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class EntityScore:
    precision: float
    recall: float
    f_beta: float


def score_entity(
    truth: Iterable[str], prediction: Iterable[str], beta: float = 0.5
) -> EntityScore:
    """Score one S1 entity, including the competition's singleton convention."""

    true_ids = set(truth)
    predicted_ids = set(prediction)
    if not true_ids and not predicted_ids:
        return EntityScore(precision=1.0, recall=1.0, f_beta=1.0)
    if not true_ids or not predicted_ids:
        return EntityScore(precision=0.0, recall=0.0, f_beta=0.0)

    true_positives = len(true_ids & predicted_ids)
    precision = true_positives / len(predicted_ids)
    recall = true_positives / len(true_ids)
    beta_squared = beta * beta
    denominator = beta_squared * precision + recall
    f_beta = (
        (1.0 + beta_squared) * precision * recall / denominator
        if denominator
        else 0.0
    )
    return EntityScore(precision=precision, recall=recall, f_beta=f_beta)


def score_predictions(
    truth_by_s1: Mapping[str, Iterable[str]],
    prediction_by_s1: Mapping[str, Iterable[str]],
    beta: float = 0.5,
) -> dict[str, float | int]:
    """Return macro/entity metrics over the exact S1 universe in ground truth."""

    if not truth_by_s1:
        raise ValueError("truth_by_s1 must contain at least one Source-1 entity")

    entity_scores = []
    total_tp = total_predicted = total_true = 0
    singleton_total = singleton_correct = 0
    non_singleton_f = []

    for s1_id, truth in truth_by_s1.items():
        true_ids = set(truth)
        predicted_ids = set(prediction_by_s1.get(s1_id, ()))
        score = score_entity(true_ids, predicted_ids, beta=beta)
        entity_scores.append(score)
        total_tp += len(true_ids & predicted_ids)
        total_predicted += len(predicted_ids)
        total_true += len(true_ids)
        if not true_ids:
            singleton_total += 1
            singleton_correct += int(not predicted_ids)
        else:
            non_singleton_f.append(score.f_beta)

    macro_precision = sum(item.precision for item in entity_scores) / len(entity_scores)
    macro_recall = sum(item.recall for item in entity_scores) / len(entity_scores)
    macro_f_beta = sum(item.f_beta for item in entity_scores) / len(entity_scores)
    return {
        "entities": len(entity_scores),
        "pair_precision": total_tp / total_predicted if total_predicted else 0.0,
        "pair_recall": total_tp / total_true if total_true else 0.0,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f_beta": macro_f_beta,
        "singleton_accuracy": (
            singleton_correct / singleton_total if singleton_total else 0.0
        ),
        "singleton_entities": singleton_total,
        "non_singleton_f_beta": (
            sum(non_singleton_f) / len(non_singleton_f) if non_singleton_f else 0.0
        ),
    }


def entity_score_as_dict(
    truth: Iterable[str], prediction: Iterable[str], beta: float = 0.5
) -> dict[str, float]:
    return asdict(score_entity(truth, prediction, beta=beta))
