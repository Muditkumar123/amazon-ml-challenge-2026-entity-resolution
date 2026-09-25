"""Independent audit of the saved EXP-003 validation artifacts.

This script deliberately does not import either project metric implementation. It
rebuilds labels from the raw ground-truth TSV, recomputes entity metrics, evaluates
blocking on the fit-dev S1 sample that was outside the blocking-study sample, checks
the target-ownership invariant, and summarizes EXP-003 false-negative patterns.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz


THRESHOLD = 0.72
PAIR_KEY = ["source1_entity_id", "target_id"]
RANK_COLUMNS = ["rank_addr_word", "rank_name_addr_word", "rank_char3_addr"]


def _json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value))


def _truth_pairs(ground_truth: pd.DataFrame, s1_ids: pd.Series) -> pd.DataFrame:
    selected = ground_truth[
        ground_truth["source1_entity_id"].isin(set(s1_ids))
    ][["source1_entity_id", "matched_entity_ids"]].copy()
    selected["target_id"] = selected["matched_entity_ids"].str.split(",")
    pairs = selected.explode("target_id", ignore_index=True)
    pairs["target_id"] = pairs["target_id"].str.strip()
    return pairs.loc[pairs["target_id"].ne(""), PAIR_KEY].reset_index(drop=True)


def _relabel(candidates: pd.DataFrame, truth_pairs: pd.DataFrame) -> pd.DataFrame:
    marked = truth_pairs.assign(_true=np.int8(1))
    relabeled = candidates.merge(marked, on=PAIR_KEY, how="left", validate="one_to_one")
    relabeled["_true"] = relabeled["_true"].fillna(0).astype(np.int8)
    return relabeled


def _independent_metrics(
    universe: pd.DataFrame,
    candidates: pd.DataFrame,
    truth_pairs: pd.DataFrame,
    threshold: float,
) -> tuple[dict, pd.DataFrame]:
    ids = universe["source1_entity_id"]
    relabeled = _relabel(candidates, truth_pairs)
    n_true = (
        truth_pairs.groupby("source1_entity_id")
        .size()
        .reindex(ids, fill_value=0)
        .to_numpy(np.int64)
    )
    selected = relabeled.loc[relabeled["score"].ge(threshold)]
    n_pred = (
        selected.groupby("source1_entity_id")
        .size()
        .reindex(ids, fill_value=0)
        .to_numpy(np.int64)
    )
    tp = (
        selected.loc[selected["_true"].eq(1)]
        .groupby("source1_entity_id")
        .size()
        .reindex(ids, fill_value=0)
        .to_numpy(np.int64)
    )

    both_empty = (n_true == 0) & (n_pred == 0)
    precision = np.divide(tp, n_pred, out=np.zeros(len(ids)), where=n_pred > 0)
    recall = np.divide(tp, n_true, out=np.zeros(len(ids)), where=n_true > 0)
    precision[both_empty] = 1.0
    recall[both_empty] = 1.0
    denominator = 0.25 * precision + recall
    f_score = np.divide(
        1.25 * precision * recall,
        denominator,
        out=np.zeros(len(ids)),
        where=denominator > 0,
    )
    f_score[both_empty] = 1.0

    metrics = {
        "entities": len(ids),
        "macro_f0_5": f_score.mean(),
        "pair_precision": tp.sum() / n_pred.sum(),
        "pair_recall": tp.sum() / n_true.sum(),
        "macro_precision": precision.mean(),
        "macro_recall": recall.mean(),
        "singleton_accuracy": (n_pred[n_true == 0] == 0).mean(),
        "predicted_pairs": n_pred.sum(),
        "true_positives": tp.sum(),
        "false_positives": n_pred.sum() - tp.sum(),
        "false_negatives": n_true.sum() - tp.sum(),
        "true_pairs": n_true.sum(),
        "blocking_found": relabeled["_true"].sum(),
        "blocking_recall": relabeled["_true"].sum() / n_true.sum(),
        "label_mismatches": (relabeled["label"].astype(np.int8) != relabeled["_true"]).sum(),
        "candidate_pairs": len(relabeled),
        "duplicate_candidate_pairs": relabeled.duplicated(PAIR_KEY).sum(),
    }
    return metrics, relabeled


def _load_pair_columns(pair_dir: Path, columns: list[str], fold: str) -> pd.DataFrame:
    parts = []
    for path in sorted(pair_dir.glob("*.parquet")):
        part = pd.read_parquet(path, columns=columns, filters=[("fold", "==", fold)])
        if len(part):
            parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _blocking_audit(
    manifest: pd.DataFrame,
    ground_truth: pd.DataFrame,
    pair_dir: Path,
) -> dict:
    universe = manifest.loc[
        manifest["fit_dev"], ["source1_entity_id", "country", "n_true"]
    ].reset_index(drop=True)
    truth = _truth_pairs(ground_truth, universe["source1_entity_id"])
    truth["source"] = truth["target_id"].str[1].astype(np.int8)
    country_of = universe.set_index("source1_entity_id")["country"]
    truth["country"] = truth["source1_entity_id"].map(country_of)

    candidates = _load_pair_columns(
        pair_dir,
        ["source1_entity_id", "target_id", "source", "label", "fold"],
        "fit",
    )
    candidates = _relabel(candidates, truth[PAIR_KEY])
    candidates["country"] = candidates["source1_entity_id"].map(country_of)
    counts = (
        candidates.groupby("source1_entity_id")
        .size()
        .reindex(universe["source1_entity_id"], fill_value=0)
        .to_numpy()
    )

    def recall(mask_candidates, mask_truth) -> float:
        return candidates.loc[mask_candidates, "_true"].sum() / mask_truth.sum()

    return {
        "selection_status": "fit_dev was outside the 50,000-S1 blocking-study sample",
        "entities": len(universe),
        "candidate_pairs": len(candidates),
        "found_true_pairs": candidates["_true"].sum(),
        "true_pairs": len(truth),
        "global_blocking_recall": candidates["_true"].sum() / len(truth),
        "India_blocking_recall": recall(
            candidates["country"].eq("India"), truth["country"].eq("India")
        ),
        "US_blocking_recall": recall(
            candidates["country"].eq("US"), truth["country"].eq("US")
        ),
        "S2_blocking_recall": recall(
            candidates["source"].eq(2), truth["source"].eq(2)
        ),
        "S3_blocking_recall": recall(
            candidates["source"].eq(3), truth["source"].eq(3)
        ),
        "mean_candidates": counts.mean(),
        "median_candidates": np.median(counts),
        "p95_candidates": np.percentile(counts, 95),
        "max_candidates": counts.max(),
        "label_mismatches": (
            candidates["label"].astype(np.int8) != candidates["_true"]
        ).sum(),
        "duplicate_candidate_pairs": candidates.duplicated(PAIR_KEY).sum(),
    }


def _ownership_invariant(path: Path) -> dict:
    owners: dict[str, set[str]] = defaultdict(set)
    total_edges = 0
    duplicate_ids_within_rows = 0
    rows = 0
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            rows += 1
            targets = [item.strip() for item in row["matched_entity_ids"].split(",") if item.strip()]
            total_edges += len(targets)
            duplicate_ids_within_rows += len(targets) - len(set(targets))
            for target in set(targets):
                owners[target].add(row["source1_entity_id"])
    return {
        "ground_truth_rows": rows,
        "total_match_edges": total_edges,
        "unique_s2_s3_target_ids": len(owners),
        "target_ids_linked_to_multiple_s1": sum(len(value) > 1 for value in owners.values()),
        "max_s1_per_target": max(map(len, owners.values()), default=0),
        "duplicate_ids_within_rows": duplicate_ids_within_rows,
    }


def _prediction_collisions(path: Path) -> dict:
    first_owner: dict[str, str] = {}
    counts: dict[str, int] = {}
    affected_s1: set[str] = set()
    rows = 0
    predicted_pairs = 0
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            rows += 1
            s1_id = row["source1_entity_id"]
            for target in filter(None, row["matched_entity_ids"].split(",")):
                predicted_pairs += 1
                if target in counts:
                    counts[target] += 1
                    affected_s1.add(first_owner[target])
                    affected_s1.add(s1_id)
                else:
                    counts[target] = 1
                    first_owner[target] = s1_id
    collisions = [count for count in counts.values() if count > 1]
    excess = sum(count - 1 for count in collisions)
    return {
        "rows": rows,
        "predicted_pairs": predicted_pairs,
        "unique_predicted_targets": len(counts),
        "colliding_target_ids": len(collisions),
        "excess_assignments": excess,
        "assignments_involving_colliding_targets": sum(collisions),
        "max_predicted_s1_per_target": max(counts.values(), default=0),
        "affected_s1": len(affected_s1),
        "minimum_false_pair_rate": excess / predicted_pairs,
    }


def _selected_records(path: Path, ids: set[str]) -> pd.DataFrame:
    columns = ["entity_id", "business_name", "business_address", "country"]
    parts = []
    for chunk in pd.read_csv(
        path,
        sep="\t",
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        usecols=columns,
        chunksize=500_000,
    ):
        selected = chunk[chunk["entity_id"].isin(ids)]
        if len(selected):
            parts.append(selected)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def _script(text: str) -> str:
    counts = defaultdict(int)
    indic_names = (
        "DEVANAGARI",
        "BENGALI",
        "GURMUKHI",
        "GUJARATI",
        "ORIYA",
        "TAMIL",
        "TELUGU",
        "KANNADA",
        "MALAYALAM",
    )
    for char in text:
        if not char.isalpha():
            continue
        name = unicodedata.name(char, "")
        if "LATIN" in name:
            counts["Latin"] += 1
        elif any(script in name for script in indic_names):
            counts["Indic"] += 1
        else:
            counts["Other"] += 1
    return max(counts, key=counts.get) if counts else "None"


def _tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)


def _numbers(text: str) -> set[str]:
    return {token.lstrip("0") or "0" for token in re.findall(r"\d+", text)}


def _abbreviation_signal(left: str, right: str) -> bool:
    expansions = {
        "pvt": "private",
        "ltd": "limited",
        "co": "company",
        "corp": "corporation",
        "inc": "incorporated",
        "intl": "international",
        "svc": "services",
        "svcs": "services",
        "assoc": "associates",
        "assn": "association",
        "ctr": "center",
    }
    left_tokens, right_tokens = _tokens(left), _tokens(right)
    expanded_left = [expansions.get(token, token) for token in left_tokens]
    expanded_right = [expansions.get(token, token) for token in right_tokens]
    if left_tokens != right_tokens and expanded_left == expanded_right:
        return True
    for short, long in ((left_tokens, right_tokens), (right_tokens, left_tokens)):
        if len(short) != 1 or len(long) < 2:
            continue
        acronym = "".join(token[0] for token in long if token)
        if len(acronym) >= 2 and short[0] == acronym:
            return True
    return False


def _add_text_signals(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in frame.itertuples(index=False):
        q_name = row.q_name
        d_name = row.d_name
        q_addr = row.q_addr
        d_addr = row.d_addr
        q_script, d_script = _script(q_name), _script(d_name)
        name_ratio = fuzz.ratio(q_name, d_name)
        name_sort = fuzz.token_sort_ratio(q_name, d_name)
        name_set = fuzz.token_set_ratio(q_name, d_name)
        name_partial = fuzz.partial_ratio(q_name, d_name)
        addr_ratio = fuzz.ratio(q_addr, d_addr)
        addr_set = fuzz.token_set_ratio(q_addr, d_addr)
        q_addr_tokens, d_addr_tokens = set(_tokens(q_addr)), set(_tokens(d_addr))
        overlap = len(q_addr_tokens & d_addr_tokens)
        containment = overlap / max(min(len(q_addr_tokens), len(d_addr_tokens)), 1)
        addr_len_ratio = min(len(q_addr), len(d_addr)) / max(len(q_addr), len(d_addr), 1)
        q_numbers, d_numbers = _numbers(q_addr), _numbers(d_addr)
        cross_script = {q_script, d_script} == {"Indic", "Latin"}
        abbreviation = _abbreviation_signal(q_name, d_name)
        rows.append(
            {
                "q_script": q_script,
                "d_script": d_script,
                "name_ratio_audit": name_ratio,
                "name_token_sort_audit": name_sort,
                "name_token_set_audit": name_set,
                "name_partial_audit": name_partial,
                "addr_ratio_audit": addr_ratio,
                "addr_token_set_audit": addr_set,
                "indic_latin_name_mismatch": cross_script,
                "business_name_abbreviation": abbreviation,
                "same_script_typo_noise": (
                    q_script == d_script
                    and q_script != "None"
                    and q_name.casefold() != d_name.casefold()
                    and not abbreviation
                    and max(name_ratio, name_sort, name_set) >= 65
                ),
                "severe_name_corruption": (
                    not cross_script
                    and name_ratio < 40
                    and name_set < 40
                    and name_partial < 55
                ),
                "partial_address": (
                    bool(q_addr and d_addr)
                    and overlap >= 2
                    and containment >= 0.60
                    and addr_len_ratio <= 0.65
                ),
                "address_reordering": (
                    bool(q_addr and d_addr)
                    and addr_set >= 75
                    and addr_set - addr_ratio >= 20
                ),
                "numeric_token_disagreement": (
                    bool(q_numbers and d_numbers) and not (q_numbers & d_numbers)
                ),
                "one_address_missing": bool(q_addr) != bool(d_addr),
            }
        )
    return pd.concat([frame.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def _signal_summary(frame: pd.DataFrame) -> dict:
    signals = [
        "indic_latin_name_mismatch",
        "business_name_abbreviation",
        "same_script_typo_noise",
        "severe_name_corruption",
        "partial_address",
        "address_reordering",
        "numeric_token_disagreement",
        "one_address_missing",
    ]
    result = {name: int(frame[name].sum()) for name in signals}
    result["other_or_unclear"] = int((~frame[signals].any(axis=1)).sum())
    result["total"] = len(frame)
    return result


def _error_analysis(
    root: Path,
    manifest: pd.DataFrame,
    ground_truth: pd.DataFrame,
    relabeled_validation: pd.DataFrame,
    validation_truth: pd.DataFrame,
    pair_dir: Path,
) -> dict:
    country_of = manifest.set_index("source1_entity_id")["country"]
    found = relabeled_validation.loc[relabeled_validation["_true"].eq(1), PAIR_KEY]
    group_a = relabeled_validation.loc[
        relabeled_validation["_true"].eq(1) & relabeled_validation["score"].lt(THRESHOLD),
        [*PAIR_KEY, "source", "score"],
    ].copy()
    group_a["failure_group"] = "A_retrieved_below_threshold"

    group_b = validation_truth.merge(found.assign(_found=True), on=PAIR_KEY, how="left")
    group_b = group_b.loc[group_b["_found"].isna(), PAIR_KEY].copy()
    group_b["source"] = group_b["target_id"].str[1].astype(np.int8)
    group_b["score"] = np.nan
    group_b["failure_group"] = "B_not_retrieved"
    failures = pd.concat(
        [group_a.drop(columns="score"), group_b.drop(columns="score")],
        ignore_index=True,
    )
    failures["country"] = failures["source1_entity_id"].map(country_of)

    # Candidate-neighborhood diagnostics for retrieved false negatives.
    false_max = (
        relabeled_validation.loc[relabeled_validation["_true"].eq(0)]
        .groupby(["source1_entity_id", "source"])["score"]
        .max()
        .rename("max_false_candidate_score")
    )
    group_a = group_a.join(false_max, on=["source1_entity_id", "source"])
    group_a["false_candidate_scores_higher"] = (
        group_a["max_false_candidate_score"] >= group_a["score"]
    )
    group_a["false_candidate_above_threshold"] = (
        group_a["max_false_candidate_score"] >= THRESHOLD
    )

    feature_columns = [
        *PAIR_KEY,
        "label",
        "fold",
        *RANK_COLUMNS,
        "group_size",
        "cos_name_char3_grank",
        "cos_name_word_grank",
        "cos_addr_word_grank",
        "name_token_set_grank",
        "addr_token_set_grank",
    ]
    true_val_features = _load_pair_columns(pair_dir, feature_columns, "val")
    true_val_features = true_val_features.loc[true_val_features["label"].eq(1)]
    group_a = group_a.merge(true_val_features.drop(columns=["label", "fold"]), on=PAIR_KEY, how="left")
    group_a["best_retrieval_rank"] = group_a[RANK_COLUMNS].min(axis=1, skipna=True)

    # Counterfactuals isolate where the current validation score is being lost.
    val_ids = manifest.loc[manifest["val_dev"], "source1_entity_id"]
    n_true = (
        validation_truth.groupby("source1_entity_id")
        .size()
        .reindex(val_ids, fill_value=0)
        .to_numpy(np.int64)
    )

    def macro_f0_5(predicted: pd.DataFrame) -> float:
        n_pred = (
            predicted.groupby("source1_entity_id")
            .size()
            .reindex(val_ids, fill_value=0)
            .to_numpy(np.int64)
        )
        tp = (
            predicted.loc[predicted["_true"].eq(1)]
            .groupby("source1_entity_id")
            .size()
            .reindex(val_ids, fill_value=0)
            .to_numpy(np.int64)
        )
        both_empty = (n_true == 0) & (n_pred == 0)
        precision = np.divide(tp, n_pred, out=np.zeros(len(val_ids)), where=n_pred > 0)
        recall = np.divide(tp, n_true, out=np.zeros(len(val_ids)), where=n_true > 0)
        precision[both_empty] = 1.0
        recall[both_empty] = 1.0
        denominator = 0.25 * precision + recall
        score = np.divide(
            1.25 * precision * recall,
            denominator,
            out=np.zeros(len(val_ids)),
            where=denominator > 0,
        )
        score[both_empty] = 1.0
        return float(score.mean())

    current = relabeled_validation.loc[relabeled_validation["score"].ge(THRESHOLD)]
    retrieved_below = relabeled_validation.loc[
        relabeled_validation["_true"].eq(1)
        & relabeled_validation["score"].lt(THRESHOLD)
    ]
    missing_true = group_b[PAIR_KEY].assign(_true=np.int8(1))
    current_score = macro_f0_5(current)
    counterfactual_scores = {
        "current": current_score,
        "remove_all_current_false_positives": macro_f0_5(current.loc[current["_true"].eq(1)]),
        "recover_all_retrieved_true_below_threshold": macro_f0_5(
            pd.concat([current, retrieved_below], ignore_index=True)
        ),
        "recover_all_unretrieved_true": macro_f0_5(
            pd.concat([current, missing_true], ignore_index=True)
        ),
        "perfect_within_current_candidates": macro_f0_5(
            relabeled_validation.loc[relabeled_validation["_true"].eq(1)]
        ),
    }
    counterfactual_deltas = {
        key: value - current_score for key, value in counterfactual_scores.items()
    }

    # Load only raw records needed for the two failure groups.
    q_ids = set(failures["source1_entity_id"])
    target_ids = set(failures["target_id"])
    s1 = _selected_records(root / "dataset/train/train_source1.tsv", q_ids)
    s2 = _selected_records(
        root / "dataset/train/train_source2.tsv",
        {value for value in target_ids if value.startswith("S2-")},
    )
    s3 = _selected_records(
        root / "dataset/train/train_source3.tsv",
        {value for value in target_ids if value.startswith("S3-")},
    )
    targets = pd.concat([s2, s3], ignore_index=True)
    if len(s1) != len(q_ids) or len(targets) != len(target_ids):
        raise ValueError(
            f"raw record lookup incomplete: S1 {len(s1)}/{len(q_ids)}, "
            f"targets {len(targets)}/{len(target_ids)}"
        )
    q = s1.rename(
        columns={"entity_id": "source1_entity_id", "business_name": "q_name", "business_address": "q_addr"}
    )[["source1_entity_id", "q_name", "q_addr"]]
    d = targets.rename(
        columns={"entity_id": "target_id", "business_name": "d_name", "business_address": "d_addr"}
    )[["target_id", "d_name", "d_addr"]]
    detailed = failures.merge(q, on="source1_entity_id", how="left", validate="many_to_one")
    detailed = detailed.merge(d, on="target_id", how="left", validate="many_to_one")
    detailed = _add_text_signals(detailed)

    group_a_details = detailed[detailed["failure_group"].eq("A_retrieved_below_threshold")]
    group_b_details = detailed[detailed["failure_group"].eq("B_not_retrieved")]

    def by_segment(frame: pd.DataFrame) -> dict:
        return {
            "overall": _signal_summary(frame),
            "India": _signal_summary(frame.loc[frame["country"].eq("India")]),
            "US": _signal_summary(frame.loc[frame["country"].eq("US")]),
        }

    count_table = (
        detailed.groupby(["failure_group", "country", "source"])
        .size()
        .rename("count")
        .reset_index()
        .to_dict(orient="records")
    )
    score_bins = pd.cut(
        group_a["score"],
        bins=[-np.inf, 0.10, 0.50, 0.65, THRESHOLD],
        labels=["<0.10", "0.10-<0.50", "0.50-<0.65", "0.65-<0.72"],
        right=False,
    )

    examples = {}
    for group_name, group in (
        ("A_retrieved_below_threshold", group_a_details),
        ("B_not_retrieved", group_b_details),
    ):
        chosen = group.sort_values(["country", "source", "source1_entity_id"]).groupby("country").head(3)
        examples[group_name] = chosen[
            ["source1_entity_id", "target_id", "country", "q_name", "d_name", "q_addr", "d_addr"]
        ].to_dict(orient="records")

    return {
        "counts": {
            "group_a_retrieved_below_threshold": len(group_a),
            "group_b_not_retrieved": len(group_b),
            "total_false_negatives": len(failures),
            "by_country_source": count_table,
        },
        "group_a_classifier_diagnostics": {
            "score_bins": {str(key): int(value) for key, value in score_bins.value_counts(sort=False).items()},
            "score_quantiles": group_a["score"].quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).to_dict(),
            "false_candidate_scores_higher": int(group_a["false_candidate_scores_higher"].sum()),
            "false_candidate_above_threshold": int(group_a["false_candidate_above_threshold"].sum()),
            "best_retrieval_rank_quantiles": group_a["best_retrieval_rank"].quantile([0, 0.5, 0.9, 0.95, 1]).to_dict(),
            "retrieved_only_by_char3_rank_6_to_10": int(
                (
                    group_a["rank_addr_word"].isna()
                    & group_a["rank_name_addr_word"].isna()
                    & group_a["rank_char3_addr"].between(6, 10)
                ).sum()
            ),
        },
        "error_budget_counterfactual_macro_f0_5": counterfactual_scores,
        "error_budget_counterfactual_delta": counterfactual_deltas,
        "textual_signals_are_nonexclusive": True,
        "group_a_textual_signals": by_segment(group_a_details),
        "group_b_textual_signals": by_segment(group_b_details),
        "transliteration_note": (
            "No transliteration label is assigned without an independent transliteration comparison; "
            "Indic/Latin name mismatches are reported separately as the evidence-backed proxy."
        ),
        "examples": examples,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().with_name("independent_exp003_audit.json"),
    )
    args = parser.parse_args()
    root = args.root.resolve()

    manifest = pd.read_parquet(root / "artifacts/cache/splits/split_seed2026.parquet")
    ground_truth = pd.read_csv(
        root / "dataset/train/train_ground_truth.tsv",
        sep="\t",
        dtype=str,
        keep_default_na=False,
        na_filter=False,
    )
    validation = pd.read_parquet(root / "models/EXP-003/val_predictions.parquet")
    pipeline_report = json.loads((root / "models/EXP-003/report.json").read_text())
    pair_dir = root / "artifacts/cache/pairs/b1ce91b4dd87"

    val_universe = manifest.loc[manifest["val_dev"]].reset_index(drop=True)
    val_truth = _truth_pairs(ground_truth, val_universe["source1_entity_id"])
    metrics, relabeled = _independent_metrics(val_universe, validation, val_truth, THRESHOLD)
    claimed = pipeline_report["validation"]["at_tuned_threshold"]
    discrepancy = {
        key: metrics[key] - claimed[key]
        for key in (
            "macro_f0_5",
            "pair_precision",
            "pair_recall",
            "macro_precision",
            "macro_recall",
            "singleton_accuracy",
        )
    }

    fit_ids = manifest.loc[manifest["fit_dev"], "source1_entity_id"].reset_index(drop=True)
    hashes = pd.util.hash_pandas_object(
        fit_ids, index=False, hash_key=f"{2026:016d}"[:16]
    ).to_numpy()
    early_stop = (hashes % 10_000) / 10_000.0 < 0.10
    s1_accounting = {
        "total_train_s1": len(manifest),
        "full_fit_fold_s1": manifest["fold"].eq("fit").sum(),
        "full_val_fold_s1": manifest["fold"].eq("val").sum(),
        "fit_dev_s1": manifest["fit_dev"].sum(),
        "booster_fit_s1": (~early_stop).sum(),
        "early_stopping_s1": early_stop.sum(),
        "threshold_tuning_s1": manifest["val_dev"].sum(),
        "final_scored_s1": manifest["val_dev"].sum(),
        "unused_s1": len(manifest) - manifest["fit_dev"].sum() - manifest["val_dev"].sum(),
        "threshold_tuning_and_final_scoring_use_same_s1": True,
    }

    report = {
        "independent_validation": metrics,
        "metric_discrepancy_independent_minus_pipeline": discrepancy,
        "s1_accounting": s1_accounting,
        "out_of_selection_blocking": _blocking_audit(manifest, ground_truth, pair_dir),
        "ground_truth_ownership": _ownership_invariant(
            root / "dataset/train/train_ground_truth.tsv"
        ),
        "test_prediction_collisions": _prediction_collisions(
            root / "output/matching_results.tsv"
        ),
        "error_analysis": _error_analysis(
            root, manifest, ground_truth, relabeled, val_truth, pair_dir
        ),
    }
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=_json_value) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False, default=_json_value))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
