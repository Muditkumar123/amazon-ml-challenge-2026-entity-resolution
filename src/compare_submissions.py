"""Diagnostics-only comparison of two submission directories (no labels involved).

    python -m src.compare_submissions --old output --new output/EXP-005E --out output/EXP-005E/compare_vs_EXP-003.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, PipelineConfig
from .preprocessing import load_normalized


def _read(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_filter=False)
    frame.columns = ["source1_entity_id", "ids"]
    return frame


def _edges(frame: pd.DataFrame) -> pd.DataFrame:
    exploded = frame.assign(target=frame["ids"].str.split(",")).explode("target")
    return exploded.loc[exploded["target"] != "", ["source1_entity_id", "target"]]


def _counts(frame: pd.DataFrame) -> np.ndarray:
    return np.where(frame["ids"] == "", 0, frame["ids"].str.count(",") + 1)


def _summary(counts: np.ndarray) -> dict:
    return {
        "s1": int(len(counts)),
        "empty": int((counts == 0).sum()),
        "empty_rate": float((counts == 0).mean()),
        "non_empty": int((counts > 0).sum()),
        "edges": int(counts.sum()),
        "mean": float(counts.mean()),
        "median": float(np.median(counts)),
        "p95": float(np.percentile(counts, 95)),
        "max": int(counts.max()),
    }


def _collisions(edges: pd.DataFrame) -> dict:
    per_target = edges.groupby("target").size()
    multi = per_target[per_target > 1]
    return {"targets_with_multiple_s1": int(len(multi)), "excess_assignments": int((multi - 1).sum())}


def compare(old_dir: Path, new_dir: Path) -> dict:
    config = PipelineConfig()
    country = load_normalized("test", 1, config.paths, columns=["entity_id", "country"]).set_index("entity_id")["country"]
    old, new = _read(old_dir / "matching_results.tsv"), _read(new_dir / "matching_results.tsv")
    if list(old["source1_entity_id"]) != list(new["source1_entity_id"]):
        new = new.set_index("source1_entity_id").reindex(old["source1_entity_id"]).reset_index()
    c_old, c_new = _counts(old), _counts(new)
    s1_country = old["source1_entity_id"].map(country).to_numpy()
    result = {"old": str(old_dir.relative_to(ROOT)), "new": str(new_dir.relative_to(ROOT)), "overall": {}, "by_country": {}}
    result["overall"] = {"old": _summary(c_old), "new": _summary(c_new)}
    for name in sorted(set(s1_country)):
        m = s1_country == name
        result["by_country"][name] = {"old": _summary(c_old[m]), "new": _summary(c_new[m]),
                                      "s1_prediction_changed": int((old["ids"].to_numpy()[m] != new["ids"].to_numpy()[m]).sum())}
    e_old, e_new = _edges(old), _edges(new)
    k_old = set(zip(e_old["source1_entity_id"], e_old["target"]))
    k_new = set(zip(e_new["source1_entity_id"], e_new["target"]))
    result["edges"] = {"old": len(k_old), "new": len(k_new), "common": len(k_old & k_new),
                       "only_old": len(k_old - k_new), "only_new": len(k_new - k_old),
                       "jaccard": len(k_old & k_new) / max(len(k_old | k_new), 1)}
    result["s1_prediction_changed"] = int((old["ids"].to_numpy() != new["ids"].to_numpy()).sum())
    result["empty_transitions"] = {
        "empty_to_nonempty": int(((c_old == 0) & (c_new > 0)).sum()),
        "nonempty_to_empty": int(((c_old > 0) & (c_new == 0)).sum()),
    }
    result["collisions"] = {"old": _collisions(e_old), "new": _collisions(e_new)}
    digest = {name: hashlib.sha256((d / "candidate_pairs.tsv").read_bytes()).hexdigest() for name, d in (("old", old_dir), ("new", new_dir))}
    result["candidate_pairs_identical"] = digest["old"] == digest["new"]
    result["candidate_pairs_sha256"] = digest
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", default="output")
    parser.add_argument("--new", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = compare(ROOT / args.old, ROOT / args.new)
    (ROOT / args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
