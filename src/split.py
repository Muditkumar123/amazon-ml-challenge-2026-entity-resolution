"""Deterministic Source-1 entity-level validation split (DEC-001).

Every candidate pair of one S1 entity lives in exactly one fold. The split is
stratified by country, match-count band, and matched-source pattern (singletons form
their own band). Two seeded fixed-size development subsets are drawn from each fold.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .io_utils import read_ground_truth
from .preprocessing import load_normalized


def _count_band(n: int) -> str:
    if n == 0:
        return "0"
    if n <= 2:
        return "1-2"
    if n <= 4:
        return "3-4"
    if n <= 6:
        return "5-6"
    return "7+"


def _pattern(matches: list[str]) -> str:
    has_s2 = any(m.startswith("S2-") for m in matches)
    has_s3 = any(m.startswith("S3-") for m in matches)
    return "both" if has_s2 and has_s3 else "s2" if has_s2 else "s3" if has_s3 else "none"


def make_split_manifest(config: PipelineConfig, force: bool = False) -> pd.DataFrame:
    path = config.paths.split_manifest(config.split.seed)
    if path.is_file() and not force:
        return pd.read_parquet(path)

    truth = read_ground_truth(config.paths.ground_truth_tsv())
    s1 = load_normalized("train", 1, config.paths, columns=["entity_id", "country"])
    if set(s1["entity_id"]) != set(truth):
        raise ValueError("train Source 1 ids and ground-truth ids differ")

    frame = s1.rename(columns={"entity_id": "source1_entity_id"})
    frame = frame.sort_values("source1_entity_id", kind="stable").reset_index(drop=True)
    matches = frame["source1_entity_id"].map(truth)
    frame["n_true"] = matches.map(len).astype(np.int32)
    frame["stratum"] = (
        frame["country"]
        + "|"
        + frame["n_true"].map(_count_band)
        + "|"
        + matches.map(_pattern)
    )

    rng = np.random.default_rng(config.split.seed)
    frame["_u"] = rng.random(len(frame))
    frame["_rank"] = frame.groupby("stratum")["_u"].rank(method="first") - 1
    stratum_size = frame.groupby("stratum")["stratum"].transform("size")
    n_val = np.round(stratum_size * config.split.validation_fraction)
    frame["fold"] = np.where(frame["_rank"] < n_val, "val", "fit")

    frame["_v"] = rng.random(len(frame))
    for fold, flag, size in (
        ("fit", "fit_dev", config.split.fit_dev_size),
        ("val", "val_dev", config.split.val_dev_size),
    ):
        in_fold = frame["fold"] == fold
        chosen = frame.loc[in_fold, "_v"].nsmallest(size).index
        frame[flag] = False
        frame.loc[chosen, flag] = True

    frame = frame.drop(columns=["_u", "_rank", "_v"])
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)

    summary = {
        "seed": config.split.seed,
        "folds": frame["fold"].value_counts().to_dict(),
        "fit_dev": int(frame["fit_dev"].sum()),
        "val_dev": int(frame["val_dev"].sum()),
        "singleton_rate_by_fold": frame.groupby("fold")["n_true"].apply(lambda s: float((s == 0).mean())).to_dict(),
        "country_by_subset": {
            name: frame.loc[mask, "country"].value_counts(normalize=True).round(4).to_dict()
            for name, mask in (
                ("fit", frame["fold"] == "fit"),
                ("val", frame["fold"] == "val"),
                ("fit_dev", frame["fit_dev"]),
                ("val_dev", frame["val_dev"]),
            )
        },
        "singleton_rate_val_dev": float((frame.loc[frame["val_dev"], "n_true"] == 0).mean()),
        "mean_true_val_dev": float(frame.loc[frame["val_dev"], "n_true"].mean()),
    }
    path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return frame
