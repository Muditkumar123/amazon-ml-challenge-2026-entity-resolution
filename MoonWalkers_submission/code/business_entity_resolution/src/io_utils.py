"""Reading challenge TSVs and writing submission-format TSVs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

SOURCE_COLUMNS = ["entity_id", "business_name", "business_address", "country"]


def read_source_tsv(path: Path) -> pd.DataFrame:
    """Read one source file with every field as a non-null string.

    The files use CSV-style quoting for fields that contain double quotes, so the
    default pandas quoting mode is correct; row counts were checked against line
    counts.
    """

    frame = pd.read_csv(
        path, sep="\t", dtype=str, keep_default_na=False, na_filter=False
    )
    if list(frame.columns) != SOURCE_COLUMNS:
        raise ValueError(f"{path}: unexpected columns {list(frame.columns)}")
    return frame


def parse_id_list(value: str) -> list[str]:
    """Split a comma-separated ID list, dropping blanks and duplicates, keeping order."""

    return list(dict.fromkeys(item.strip() for item in value.split(",") if item.strip()))


def read_ground_truth(path: Path) -> dict[str, list[str]]:
    frame = pd.read_csv(
        path, sep="\t", dtype=str, keep_default_na=False, na_filter=False
    )
    if list(frame.columns) != ["source1_entity_id", "matched_entity_ids"]:
        raise ValueError(f"{path}: unexpected columns {list(frame.columns)}")
    truth = {}
    for s1_id, raw in zip(frame["source1_entity_id"], frame["matched_entity_ids"]):
        if s1_id in truth:
            raise ValueError(f"duplicate ground-truth row for {s1_id}")
        truth[s1_id] = parse_id_list(raw)
    return truth


def ground_truth_pairs(truth: Mapping[str, Iterable[str]]) -> pd.DataFrame:
    """Explode ground truth into one (source1_entity_id, target_id) row per true pair."""

    s1_ids, targets = [], []
    for s1_id, matches in truth.items():
        for target in matches:
            s1_ids.append(s1_id)
            targets.append(target)
    return pd.DataFrame({"source1_entity_id": s1_ids, "target_id": targets})


def write_id_list_tsv(
    path: Path,
    s1_ids: Iterable[str],
    ids_by_s1: Mapping[str, Iterable[str]],
    list_column: str,
) -> int:
    """Write one row per S1 id (in the given order) with a comma-joined ID list.

    IDs are de-duplicated preserving order. Rows for S1 ids absent from
    ``ids_by_s1`` are written with an empty list. Returns the number of rows.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    rows = 0
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"source1_entity_id\t{list_column}\n")
        for s1_id in s1_ids:
            if s1_id in seen:
                raise ValueError(f"duplicate S1 id in output order: {s1_id}")
            seen.add(s1_id)
            ids = list(dict.fromkeys(ids_by_s1.get(s1_id, ())))
            handle.write(f"{s1_id}\t{','.join(ids)}\n")
            rows += 1
    return rows
