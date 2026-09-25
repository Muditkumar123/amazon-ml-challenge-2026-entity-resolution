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


# ---- Validation protocol v2 (DEC-018) --------------------------------------------------

V1_MANIFEST_SHA256 = "71bbcc5c4d1f26eafdb5202a1846278cb547401aecf055d09e89df72fcba464e"
ROLE_FIT = "FIT_POOL"
ROLE_LEGACY_DEV = "LEGACY_DEV_V1"
ROLE_AUDIT = "AUDIT_V2"
ROLE_FINAL_GATE = "FINAL_GATE_V2"
AUDIT_V2_SIZE = 100_000


def _stratified_positions(frame: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Systematic stratified order key in [0, 1): any prefix of the rows sorted by this
    key is (to within one entity per stratum) a proportional stratified sample."""

    u = pd.Series(rng.random(len(frame)), index=frame.index)
    rank = u.groupby(frame["stratum"]).rank(method="first") - 1
    size = frame.groupby("stratum")["stratum"].transform("size")
    return (rank + 0.5) / size + u * 1e-9


def _proportional_quota(sizes: pd.Series, total: int) -> pd.Series:
    """Largest-remainder allocation of ``total`` over strata proportional to ``sizes``."""

    exact = sizes * total / sizes.sum()
    quota = np.floor(exact).astype(int)
    remainder = (exact - quota).sort_values(ascending=False, kind="stable")
    quota[remainder.index[: total - int(quota.sum())]] += 1
    return quota


def build_split_manifest_v2(config: PipelineConfig) -> pd.DataFrame:
    """Roles FIT_POOL / LEGACY_DEV_V1 / AUDIT_V2 / FINAL_GATE_V2 plus a nested fit order.

    Folds and val-dev are taken unchanged from the v1 manifest (checksum-verified).
    AUDIT_V2 is a stratified 100,000-S1 sample of the val-fold S1s outside val-dev;
    the rest of them are FINAL_GATE_V2. ``fit_rank`` orders FIT_POOL so that every
    training sample of size n is ``fit_rank < n`` (nested): the historical fit-dev
    100k S1s come first, then the remaining fit-fold S1s in stratified order.
    """

    import hashlib

    v1_path = config.paths.split_manifest(config.split.seed)
    digest = hashlib.sha256(v1_path.read_bytes()).hexdigest()
    if digest != V1_MANIFEST_SHA256:
        raise ValueError(f"v1 manifest checksum changed: {digest}")
    v1 = pd.read_parquet(v1_path)
    frame = v1[["source1_entity_id", "country", "stratum", "fold", "fit_dev", "val_dev"]].copy()

    rng = np.random.default_rng([config.split.seed, 2])
    untouched = (frame["fold"] == "val") & ~frame["val_dev"]
    pool = frame[untouched]
    quota = _proportional_quota(pool.groupby("stratum").size(), AUDIT_V2_SIZE)
    key = pd.Series(rng.random(len(pool)), index=pool.index)
    order = key.groupby(pool["stratum"]).rank(method="first")
    audit = order <= pool["stratum"].map(quota)

    frame["role"] = ROLE_FIT
    frame.loc[frame["val_dev"], "role"] = ROLE_LEGACY_DEV
    frame.loc[pool.index[audit.to_numpy()], "role"] = ROLE_AUDIT
    frame.loc[pool.index[~audit.to_numpy()], "role"] = ROLE_FINAL_GATE

    fit = frame[frame["role"] == ROLE_FIT]
    position = _stratified_positions(fit, rng)
    ordered = pd.DataFrame({"first": (~fit["fit_dev"]).astype(int), "position": position}).sort_values(
        ["first", "position"], kind="stable"
    )
    frame["fit_rank"] = np.int32(-1)
    frame.loc[ordered.index, "fit_rank"] = np.arange(len(ordered), dtype=np.int32)
    return frame[["source1_entity_id", "country", "stratum", "role", "fit_rank"]].reset_index(drop=True)


def split_manifest_v2_path(config: PipelineConfig):
    return config.paths.root / "manifests" / f"split_v2_seed{config.split.seed}.parquet"


def write_split_manifest_v2(config: PipelineConfig) -> dict:
    """Write the v2 manifest once; afterwards only verify it (it is immutable)."""

    import hashlib

    frame = build_split_manifest_v2(config)
    path = split_manifest_v2_path(config)
    sha_path = path.with_suffix(".sha256")
    if path.is_file():
        stored = pd.read_parquet(path)
        if not stored.equals(frame):
            raise ValueError(f"{path} differs from a fresh rebuild; the v2 manifest is immutable")
        expected = sha_path.read_text().split()[0]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{path} checksum mismatch")
        return json.loads(path.with_suffix(".summary.json").read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, compression="zstd", compression_level=19)
    sha_path.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    v1 = pd.read_parquet(config.paths.split_manifest(config.split.seed))
    joined = frame.merge(v1[["source1_entity_id", "n_true"]], on="source1_entity_id")
    summary = {"seed": config.split.seed, "v1_manifest_sha256": V1_MANIFEST_SHA256, "roles": {}}
    for role, group in joined.groupby("role"):
        summary["roles"][role] = {
            "s1": int(len(group)),
            "country_share": group["country"].value_counts(normalize=True).round(4).to_dict(),
            "singleton_rate": round(float((group["n_true"] == 0).mean()), 5),
            "mean_true": round(float(group["n_true"].mean()), 4),
            "stratum_share": group["stratum"].value_counts(normalize=True).round(4).sort_index().to_dict(),
        }
    ladder = joined[joined["role"] == ROLE_FIT].sort_values("fit_rank")
    summary["fit_ladder"] = {
        str(n): {
            "country_share": ladder.head(n)["country"].value_counts(normalize=True).round(4).to_dict(),
            "singleton_rate": round(float((ladder.head(n)["n_true"] == 0).mean()), 5),
        }
        for n in (100_000, 250_000, 500_000, 1_000_000, len(ladder))
    }
    path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def role_ids(manifest_v2: pd.DataFrame, role: str, allow_final_gate: bool = False) -> set[str]:
    """S1 ids of one role. FINAL_GATE_V2 is sealed unless explicitly unlocked."""

    if role == ROLE_FINAL_GATE and not allow_final_gate:
        raise PermissionError("FINAL_GATE_V2 is reserved for near-final evaluation (DEC-018)")
    return set(manifest_v2.loc[manifest_v2["role"] == role, "source1_entity_id"])


def fit_sample_ids(manifest_v2: pd.DataFrame, size: int | None) -> set[str]:
    """Nested FIT_POOL training sample: the first ``size`` S1s of ``fit_rank`` (None = all)."""

    fit = manifest_v2[manifest_v2["role"] == ROLE_FIT]
    if size is not None:
        if size > len(fit):
            raise ValueError(f"requested {size} > FIT_POOL {len(fit)}")
        fit = fit[fit["fit_rank"] < size]
    return set(fit["source1_entity_id"])
