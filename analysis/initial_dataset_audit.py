#!/usr/bin/env python3
"""Stream the full challenge dataset and write a reproducible initial audit.

The script intentionally uses only pandas plus the Python standard library.  It
keeps Source-1 normalized fields and labelled target IDs in memory, but reads all
large TSVs in chunks.  No test labels or external data are used.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


SOURCE_COLUMNS = ["entity_id", "business_name", "business_address", "country"]
GROUND_TRUTH_COLUMNS = ["source1_entity_id", "matched_entity_ids"]
SOURCE_PREFIXES = {"source1": "S1-", "source2": "S2-", "source3": "S3-"}
EMPTY = ""


def normalize_text(value: str) -> str:
    """Generic, country-agnostic normalization for exact-match diagnostics."""

    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join("".join(ch if ch.isalnum() else " " for ch in value).split())


def safe_rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def percentile_from_counter(counts: Counter[int], quantile: float) -> int | None:
    total = sum(counts.values())
    if not total:
        return None
    rank = max(1, math.ceil(quantile * total))
    cumulative = 0
    for value in sorted(counts):
        cumulative += counts[value]
        if cumulative >= rank:
            return value
    raise AssertionError("unreachable")


def iter_tsv(path: Path, chunksize: int) -> Iterable[pd.DataFrame]:
    yield from pd.read_csv(
        path,
        sep="\t",
        dtype="string",
        keep_default_na=False,
        na_filter=False,
        chunksize=chunksize,
    )


def init_file_stats(path: Path) -> dict[str, Any]:
    return {
        "path": path.as_posix(),
        "bytes": path.stat().st_size,
        "rows": 0,
        "columns": None,
        "dtypes": None,
        "missing": Counter(),
        "countries": Counter(),
        "invalid_entity_id_prefix": 0,
    }


def update_file_stats(
    stats: dict[str, Any],
    chunk: pd.DataFrame,
    expected_columns: list[str],
    entity_column: str,
    expected_prefix: str,
) -> None:
    columns = list(chunk.columns)
    if columns != expected_columns:
        raise ValueError(
            f"{stats['path']}: expected columns {expected_columns}, found {columns}"
        )
    if stats["columns"] is None:
        stats["columns"] = columns
        stats["dtypes"] = {column: str(dtype) for column, dtype in chunk.dtypes.items()}
    stats["rows"] += len(chunk)
    for column in columns:
        values = chunk[column].astype("string")
        stats["missing"][column] += int(values.str.strip().eq(EMPTY).sum())
    if "country" in columns:
        stats["countries"].update(chunk["country"].astype(str).tolist())
    stats["invalid_entity_id_prefix"] += int(
        (~chunk[entity_column].astype(str).str.startswith(expected_prefix)).sum()
    )


def finalize_file_stats(stats: dict[str, Any]) -> dict[str, Any]:
    rows = stats["rows"]
    missing = {
        column: {
            "count": int(count),
            "percentage": safe_rate(int(count) * 100, rows),
        }
        for column, count in stats["missing"].items()
    }
    result = dict(stats)
    result["missing"] = missing
    result["countries"] = dict(sorted(stats["countries"].items()))
    return result


def record_exact_match(
    accumulator: dict[str, Counter[str]],
    source_label: str,
    field: str,
    left: str,
    right: str,
) -> None:
    for label in ("all", source_label):
        counter = accumulator[field][label]
        counter["pairs"] += 1
        if left and right:
            counter["both_present"] += 1
            if left == right:
                counter["exact"] += 1


def summarize_exact(counter: Counter[str]) -> dict[str, Any]:
    pairs = counter["pairs"]
    both = counter["both_present"]
    exact = counter["exact"]
    return {
        "true_pairs": pairs,
        "both_present": both,
        "both_present_percentage": safe_rate(both * 100, pairs),
        "exact_matches": exact,
        "exact_rate_among_both_present": safe_rate(exact, both),
        "exact_rate_over_all_true_pairs": safe_rate(exact, pairs),
    }


def audit_dataset(root: Path, chunksize: int) -> dict[str, Any]:
    started = time.perf_counter()
    paths = {
        "train_source1": root / "dataset/train/train_source1.tsv",
        "train_source2": root / "dataset/train/train_source2.tsv",
        "train_source3": root / "dataset/train/train_source3.tsv",
        "train_ground_truth": root / "dataset/train/train_ground_truth.tsv",
        "test_source1": root / "dataset/test/test_source1.tsv",
        "test_source2": root / "dataset/test/test_source2.tsv",
        "test_source3": root / "dataset/test/test_source3.tsv",
    }
    missing_paths = [path.as_posix() for path in paths.values() if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError("Missing required dataset files: " + ", ".join(missing_paths))

    files: dict[str, dict[str, Any]] = {}
    source1_records: dict[str, tuple[str, str]] = {}
    source1_duplicate_rows = 0

    # Source 1 must be available before labelled pairs are evaluated.
    key = "train_source1"
    stats = init_file_stats(paths[key])
    for chunk in iter_tsv(paths[key], chunksize):
        update_file_stats(stats, chunk, SOURCE_COLUMNS, "entity_id", "S1-")
        for entity_id, name, address in zip(
            chunk["entity_id"].astype(str),
            chunk["business_name"].astype(str),
            chunk["business_address"].astype(str),
        ):
            if entity_id in source1_records:
                source1_duplicate_rows += 1
            source1_records[entity_id] = (normalize_text(name), normalize_text(address))
    files[key] = finalize_file_stats(stats)

    # Parse ground truth and retain only the target-to-S1 mapping needed later.
    gt_stats = init_file_stats(paths["train_ground_truth"])
    gt_s1_seen: set[str] = set()
    gt_duplicate_s1_rows = 0
    duplicated_ids_within_rows = 0
    invalid_target_prefixes = Counter()
    match_count_distribution: Counter[int] = Counter()
    s2_count_distribution: Counter[int] = Counter()
    s3_count_distribution: Counter[int] = Counter()
    match_source_pattern: Counter[str] = Counter()
    target_to_s1: dict[str, str | tuple[str, ...]] = {}
    cross_s1_target_collisions = 0
    total_true_pairs = 0

    for chunk in iter_tsv(paths["train_ground_truth"], chunksize):
        update_file_stats(
            gt_stats, chunk, GROUND_TRUTH_COLUMNS, "source1_entity_id", "S1-"
        )
        for s1_id, raw_matches in zip(
            chunk["source1_entity_id"].astype(str),
            chunk["matched_entity_ids"].astype(str),
        ):
            if s1_id in gt_s1_seen:
                gt_duplicate_s1_rows += 1
            gt_s1_seen.add(s1_id)
            matches = [item.strip() for item in raw_matches.split(",") if item.strip()]
            duplicated_ids_within_rows += len(matches) - len(set(matches))
            # Duplicate IDs in a row are invalid ground truth; count them once for
            # distribution and pair comparisons while reporting the anomaly.
            matches = list(dict.fromkeys(matches))
            s2_ids = [item for item in matches if item.startswith("S2-")]
            s3_ids = [item for item in matches if item.startswith("S3-")]
            for item in matches:
                if not item.startswith(("S2-", "S3-")):
                    invalid_target_prefixes[item.split("-", 1)[0]] += 1
            total = len(matches)
            total_true_pairs += total
            match_count_distribution[total] += 1
            s2_count_distribution[len(s2_ids)] += 1
            s3_count_distribution[len(s3_ids)] += 1
            pattern = (
                "both"
                if s2_ids and s3_ids
                else "s2_only"
                if s2_ids
                else "s3_only"
                if s3_ids
                else "none"
            )
            match_source_pattern[pattern] += 1
            for target_id in matches:
                previous = target_to_s1.get(target_id)
                if previous is None:
                    target_to_s1[target_id] = s1_id
                elif isinstance(previous, tuple):
                    if s1_id not in previous:
                        target_to_s1[target_id] = previous + (s1_id,)
                        cross_s1_target_collisions += 1
                elif previous != s1_id:
                    target_to_s1[target_id] = (previous, s1_id)
                    cross_s1_target_collisions += 1
    files["train_ground_truth"] = finalize_file_stats(gt_stats)

    exact: dict[str, dict[str, Counter[str]]] = {
        "business_name": {label: Counter() for label in ("all", "S2", "S3")},
        "business_address": {label: Counter() for label in ("all", "S2", "S3")},
    }
    resolved_target_ids: set[str] = set()

    # Audit labelled noisy sources and evaluate every true pair found in them.
    for key, source_label, prefix in (
        ("train_source2", "S2", "S2-"),
        ("train_source3", "S3", "S3-"),
    ):
        stats = init_file_stats(paths[key])
        for chunk in iter_tsv(paths[key], chunksize):
            update_file_stats(stats, chunk, SOURCE_COLUMNS, "entity_id", prefix)
            for target_id, name, address in zip(
                chunk["entity_id"].astype(str),
                chunk["business_name"].astype(str),
                chunk["business_address"].astype(str),
            ):
                linked = target_to_s1.get(target_id)
                if linked is None:
                    continue
                resolved_target_ids.add(target_id)
                linked_s1_ids = linked if isinstance(linked, tuple) else (linked,)
                target_name = normalize_text(name)
                target_address = normalize_text(address)
                for s1_id in linked_s1_ids:
                    reference = source1_records.get(s1_id)
                    if reference is None:
                        continue
                    record_exact_match(
                        exact,
                        source_label,
                        "business_name",
                        reference[0],
                        target_name,
                    )
                    record_exact_match(
                        exact,
                        source_label,
                        "business_address",
                        reference[1],
                        target_address,
                    )
        files[key] = finalize_file_stats(stats)

    # Test files are audited but never used to select or score a method.
    for key, prefix in (
        ("test_source1", "S1-"),
        ("test_source2", "S2-"),
        ("test_source3", "S3-"),
    ):
        stats = init_file_stats(paths[key])
        for chunk in iter_tsv(paths[key], chunksize):
            update_file_stats(stats, chunk, SOURCE_COLUMNS, "entity_id", prefix)
        files[key] = finalize_file_stats(stats)

    gt_rows = files["train_ground_truth"]["rows"]
    singleton_count = match_count_distribution[0]
    missing_gt_s1 = set(source1_records) - gt_s1_seen
    unknown_gt_s1 = gt_s1_seen - set(source1_records)
    unresolved_targets = set(target_to_s1) - resolved_target_ids
    unresolved_pairs = sum(
        len(target_to_s1[target]) if isinstance(target_to_s1[target], tuple) else 1
        for target in unresolved_targets
    )

    exact_summary = {
        field: {label: summarize_exact(counter) for label, counter in groups.items()}
        for field, groups in exact.items()
    }
    ground_truth = {
        "rows": gt_rows,
        "unique_source1_ids": len(gt_s1_seen),
        "duplicate_source1_rows": gt_duplicate_s1_rows,
        "source1_rows_missing_from_ground_truth": len(missing_gt_s1),
        "ground_truth_source1_ids_absent_from_source1": len(unknown_gt_s1),
        "singleton_entities": singleton_count,
        "singleton_percentage": safe_rate(singleton_count * 100, gt_rows),
        "non_singleton_entities": gt_rows - singleton_count,
        "total_true_pairs": total_true_pairs,
        "mean_true_matches_per_s1": safe_rate(total_true_pairs, gt_rows),
        "median_true_matches_per_s1": percentile_from_counter(
            match_count_distribution, 0.5
        ),
        "p90_true_matches_per_s1": percentile_from_counter(match_count_distribution, 0.9),
        "p95_true_matches_per_s1": percentile_from_counter(match_count_distribution, 0.95),
        "max_true_matches_per_s1": max(match_count_distribution, default=None),
        "true_match_count_distribution": {
            str(k): v for k, v in sorted(match_count_distribution.items())
        },
        "s2_match_count_distribution": {
            str(k): v for k, v in sorted(s2_count_distribution.items())
        },
        "s3_match_count_distribution": {
            str(k): v for k, v in sorted(s3_count_distribution.items())
        },
        "source_pattern_by_s1": dict(sorted(match_source_pattern.items())),
        "true_pairs_by_source": {
            "S2": sum(k * v for k, v in s2_count_distribution.items()),
            "S3": sum(k * v for k, v in s3_count_distribution.items()),
        },
        "duplicate_target_ids_within_rows": duplicated_ids_within_rows,
        "target_ids_linked_to_multiple_s1": cross_s1_target_collisions,
        "invalid_target_prefixes": dict(invalid_target_prefixes),
        "unresolved_target_ids": len(unresolved_targets),
        "unresolved_true_pairs": unresolved_pairs,
    }

    return {
        "audit_version": 1,
        "normalization": (
            "Unicode NFKC, casefold, replace every non-alphanumeric character "
            "with a space, and collapse whitespace; empty-empty is not an exact match"
        ),
        "files": files,
        "source1_duplicate_rows": source1_duplicate_rows,
        "ground_truth": ground_truth,
        "exact_normalized_true_pair_matches": exact_summary,
        "runtime_seconds": time.perf_counter() - started,
    }


def render_markdown(audit: dict[str, Any]) -> str:
    lines = [
        "# Initial Dataset Audit",
        "",
        "Generated from a full streaming pass over all seven provided TSV files.",
        "",
        "## File schema and shape",
        "",
        "| File | Rows | Columns | Dtypes |",
        "| --- | ---: | --- | --- |",
    ]
    for name, stats in audit["files"].items():
        columns = ", ".join(stats["columns"] or [])
        dtypes = ", ".join(f"{k}: {v}" for k, v in (stats["dtypes"] or {}).items())
        lines.append(f"| {name} | {stats['rows']:,} | {columns} | {dtypes} |")

    lines.extend(["", "## Missing values", ""])
    for name, stats in audit["files"].items():
        rendered = ", ".join(
            f"{column}={value['count']:,} ({value['percentage']:.4f}%)"
            for column, value in stats["missing"].items()
        )
        lines.append(f"- **{name}:** {rendered}")

    lines.extend(["", "## Country distributions", ""])
    for name, stats in audit["files"].items():
        if stats["countries"]:
            rendered = ", ".join(
                f"{country or '<blank>'}={count:,}"
                for country, count in stats["countries"].items()
            )
            lines.append(f"- **{name}:** {rendered}")

    gt = audit["ground_truth"]
    lines.extend(
        [
            "",
            "## Ground truth",
            "",
            f"- Rows: {gt['rows']:,}; unique S1 IDs: {gt['unique_source1_ids']:,}.",
            f"- Singletons: {gt['singleton_entities']:,} ({gt['singleton_percentage']:.4f}%).",
            f"- Total true pairs: {gt['total_true_pairs']:,}; mean per S1: {gt['mean_true_matches_per_s1']:.6f}.",
            f"- Median / p90 / p95 / max: {gt['median_true_matches_per_s1']} / {gt['p90_true_matches_per_s1']} / {gt['p95_true_matches_per_s1']} / {gt['max_true_matches_per_s1']}.",
            f"- True match-count distribution: {gt['true_match_count_distribution']}.",
            f"- S1 source patterns: {gt['source_pattern_by_s1']}.",
            f"- True pairs by source: {gt['true_pairs_by_source']}.",
            f"- Integrity checks: duplicate GT S1 rows={gt['duplicate_source1_rows']:,}; missing S1 rows={gt['source1_rows_missing_from_ground_truth']:,}; unknown GT S1 IDs={gt['ground_truth_source1_ids_absent_from_source1']:,}; repeated target IDs within rows={gt['duplicate_target_ids_within_rows']:,}; targets linked to multiple S1={gt['target_ids_linked_to_multiple_s1']:,}; unresolved true-pair targets={gt['unresolved_true_pairs']:,}.",
        ]
    )

    lines.extend(["", "## Exact normalized equality on true pairs", ""])
    lines.append(f"Normalization: {audit['normalization']}.")
    lines.append("")
    lines.append("| Field | Source | Exact / both present | Rate | Exact / all true pairs | Rate |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for field, groups in audit["exact_normalized_true_pair_matches"].items():
        for label, values in groups.items():
            conditional = values["exact_rate_among_both_present"]
            overall = values["exact_rate_over_all_true_pairs"]
            lines.append(
                f"| {field} | {label} | {values['exact_matches']:,} / {values['both_present']:,} | "
                f"{conditional:.6f} | {values['exact_matches']:,} / {values['true_pairs']:,} | {overall:.6f} |"
            )

    lines.extend(
        [
            "",
            f"Runtime: {audit['runtime_seconds']:.2f} seconds.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument(
        "--json-output", type=Path, default=Path(__file__).with_name("initial_dataset_audit.json")
    )
    parser.add_argument(
        "--markdown-output", type=Path, default=Path(__file__).with_name("initial_dataset_audit.md")
    )
    args = parser.parse_args()
    audit = audit_dataset(args.root.resolve(), args.chunksize)
    args.json_output.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    args.markdown_output.write_text(render_markdown(audit), encoding="utf-8")
    print(json.dumps({
        "json_output": str(args.json_output),
        "markdown_output": str(args.markdown_output),
        "runtime_seconds": audit["runtime_seconds"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
