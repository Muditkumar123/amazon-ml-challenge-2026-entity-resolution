"""Split-independent candidate + feature cache for ALL training S1 entities (DEC-019).

Candidates and features of one S1 depend only on that S1's record and the (country,
source) corpus: IDF is fitted on the corpus, top-k is per query, and context features
are computed within the S1's own candidate group. One cache therefore serves every
training sample, validation role and protocol; subsets are row filters. The signature
covers normalization, blocking and feature versions only, never split sizes.

    python -m src.pair_cache build  [--n-jobs 32]
    python -m src.pair_cache verify [--reference b1ce91b4dd87]
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import resource
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .config import NORMALIZATION_VERSION, PipelineConfig
from .experiment import BLOCKING_CODE_VERSION, FEATURE_VERSION, TEXT_COLUMNS, _SIGNATURE_EXCLUDED, _safe
from .io_utils import read_ground_truth
from .pairs import iter_unit_pairs
from .preprocessing import load_normalized

CACHE_LAYOUT_VERSION = "pairs-all-v1"
ID_COLUMNS = ["source1_entity_id", "target_id"]


def pair_signature(config: PipelineConfig) -> str:
    blocking = {k: v for k, v in asdict(config.blocking).items() if k not in _SIGNATURE_EXCLUDED}
    payload = json.dumps(
        {
            "layout": CACHE_LAYOUT_VERSION,
            "normalization": NORMALIZATION_VERSION,
            "blocking": blocking,
            "blocking_code": BLOCKING_CODE_VERSION,
            "features": FEATURE_VERSION,
        },
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def cache_dir(config: PipelineConfig) -> Path:
    return config.paths.cache / "pairs_all" / pair_signature(config)


def _peak_rss_gb() -> dict:
    to_gb = 1024**2
    return {
        "self_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / to_gb, 2),
        "children_gb": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / to_gb, 2),
    }


def build_all_s1_cache(config: PipelineConfig) -> Path:
    out_dir = cache_dir(config)
    done = out_dir / "DONE.json"
    if done.is_file():
        print(f"[pair_cache] reusing {out_dir}", flush=True)
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.parquet"):
        stale.unlink()

    owner = {}
    for s1_id, targets in read_ground_truth(config.paths.ground_truth_tsv()).items():
        for target in targets:
            owner[target] = s1_id

    started = time.perf_counter()
    units, rows_total, files = {}, 0, []
    s1_countries = load_normalized("train", 1, config.paths, columns=["country"])["country"]
    for country in sorted(s1_countries.unique()):
        queries = load_normalized("train", 1, config.paths, columns=TEXT_COLUMNS, country=country)
        queries = queries.sort_values("entity_id", kind="stable").reset_index(drop=True)
        for source in (2, 3):
            corpus = load_normalized("train", source, config.paths, columns=TEXT_COLUMNS, country=country)
            unit_started = time.perf_counter()
            unit_rows = 0
            for block, (pairs, diag) in enumerate(
                iter_unit_pairs(queries, corpus, source, config.blocking, config.n_jobs, f"[pair_cache] {country}")
            ):
                if diag:
                    units[f"{country}|S{source}"] = diag
                if pairs.empty:
                    continue
                pairs["source"] = np.int8(source)
                pairs["label"] = (
                    pairs["target_id"].map(owner).to_numpy(object) == pairs["source1_entity_id"].to_numpy(object)
                ).astype(np.int8)
                name = f"{_safe(country)}_s{source}_{block:03d}.parquet"
                pq.write_table(
                    pa.Table.from_pandas(pairs, preserve_index=False), out_dir / name,
                    compression="zstd", compression_level=3, row_group_size=500_000,
                )
                files.append(name)
                unit_rows += len(pairs)
                del pairs
            units[f"{country}|S{source}"]["rows"] = unit_rows
            units[f"{country}|S{source}"]["unit_seconds"] = round(time.perf_counter() - unit_started, 1)
            rows_total += unit_rows
            del corpus
            gc.collect()
        del queries
        gc.collect()

    summary = {
        "signature": pair_signature(config),
        "layout": CACHE_LAYOUT_VERSION,
        "s1_queries": int(len(s1_countries)),
        "rows": int(rows_total),
        "files": files,
        "disk_bytes": int(sum((out_dir / f).stat().st_size for f in files)),
        "seconds": round(time.perf_counter() - started, 1),
        "n_jobs": config.n_jobs,
        "peak_rss": _peak_rss_gb(),
        "config": json.loads(config.to_json()),
        "units": units,
    }
    done.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("config", "units", "files")}, indent=2), flush=True)
    return out_dir


def load_pairs(
    config: PipelineConfig,
    s1_ids: set[str],
    columns: list[str] | None = None,
    feature_dtype=np.float32,
) -> pd.DataFrame:
    """Rows of the all-S1 cache whose S1 is in ``s1_ids`` (callers obtain ids through
    ``split.role_ids`` / ``split.fit_sample_ids``, which seal FINAL_GATE_V2)."""

    directory = cache_dir(config)
    if not (directory / "DONE.json").is_file():
        raise FileNotFoundError(f"all-S1 pair cache missing: {directory}")
    value_set = pa.array(sorted(s1_ids), type=pa.string())
    frames = []
    for part in sorted(directory.glob("*.parquet")):
        table = pq.read_table(part, columns=columns)
        if "source1_entity_id" not in table.column_names:
            raise ValueError("columns must include source1_entity_id for filtering")
        table = table.filter(pc.is_in(table["source1_entity_id"], value_set=value_set))
        if table.num_rows:
            frames.append(table.to_pandas())
        del table
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
    del frames
    return frame


def verify_against(config: PipelineConfig, reference_signature: str) -> dict:
    """Rows of the historical (EXP-003) subset cache must be reproduced exactly."""

    ref_dir = config.paths.cache / "pairs" / reference_signature
    new_dir = cache_dir(config)
    result = {"reference": str(ref_dir), "cache": str(new_dir), "units": {}}
    new_parts = sorted(new_dir.glob("*.parquet"))
    for ref_part in sorted(ref_dir.glob("*.parquet")):
        ref = pd.read_parquet(ref_part)
        unit_prefix = ref_part.name.rsplit("_", 1)[0]  # e.g. India_s2
        ids = pa.array(sorted(set(ref["source1_entity_id"])), type=pa.string())
        parts = []
        for part in new_parts:
            if part.name.rsplit("_", 1)[0] != unit_prefix:
                continue
            table = pq.read_table(part)
            table = table.filter(pc.is_in(table["source1_entity_id"], value_set=ids))
            parts.append(table.to_pandas())
        new = pd.concat(parts, ignore_index=True)
        ref = ref.sort_values(ID_COLUMNS, kind="stable").reset_index(drop=True)
        new = new.sort_values(ID_COLUMNS, kind="stable").reset_index(drop=True)
        entry = {"rows_ref": int(len(ref)), "rows_new": int(len(new))}
        same_keys = len(ref) == len(new) and all((ref[c].to_numpy() == new[c].to_numpy()).all() for c in ID_COLUMNS)
        entry["identical_pair_keys"] = bool(same_keys)
        if same_keys:
            differing = []
            for column in ref.columns:
                if column == "fold":
                    continue
                a, b = ref[column].to_numpy(), new[column].to_numpy()
                if a.dtype.kind == "f":
                    equal = ((a == b) | (np.isnan(a) & np.isnan(b))).all()
                else:
                    equal = (a == b).all()
                if not equal:
                    differing.append(column)
            entry["columns_compared"] = int(len(ref.columns) - 1)
            entry["columns_differing"] = differing
        result["units"][ref_part.name] = entry
    result["identical"] = all(
        u.get("identical_pair_keys") and not u.get("columns_differing") for u in result["units"].values()
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--n-jobs", type=int, default=32)
    verify = sub.add_parser("verify")
    verify.add_argument("--reference", default="b1ce91b4dd87")
    args = parser.parse_args()
    config = PipelineConfig()
    if args.command == "build":
        config.n_jobs = args.n_jobs
        build_all_s1_cache(config)
    else:
        result = verify_against(config, args.reference)
        (cache_dir(config) / "verify_exp003.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
