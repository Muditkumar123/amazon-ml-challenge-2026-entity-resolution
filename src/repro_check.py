"""Cross-machine reproducibility check of a recorded experiment (EXP-003-SERVER-CHECK).

Stages (each writes only to a scratch cache root or a new model directory; the
reference caches and model directory are read-only here):

    model     retrain + rescore on the reference candidate/feature cache under a new
              experiment id, and compare validation predictions and metrics with the
              reference model directory.
    rebuild   re-run normalization, the split manifest and candidate/feature
              generation from the raw TSVs into a scratch cache root, and compare each
              stage with the reference cache.

    python -m src.repro_check model   --exp EXP-003-SERVER-CHECK --reference models/EXP-003
    python -m src.repro_check rebuild --scratch /dev/shm/ber_repro --n-jobs 16
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, PipelineConfig


def machine_info(n_jobs: int, lgb_threads: int) -> dict:
    cpu = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu = platform.processor()
    import lightgbm, numba, rapidfuzz, sklearn, scipy, pyarrow

    return {
        "host": platform.node(),
        "platform": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "n_jobs": n_jobs,
        "lightgbm_threads": lgb_threads,
        "numba_threads": int(os.environ.get("NUMBA_NUM_THREADS", 0)) or numba.config.NUMBA_NUM_THREADS,
        "versions": {
            "numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pyarrow.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__, "numba": numba.__version__,
            "rapidfuzz": rapidfuzz.__version__, "lightgbm": lightgbm.__version__,
        },
    }


def _key_sort(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(["source1_entity_id", "target_id"], kind="stable").reset_index(drop=True)


def compare_predictions(new: pd.DataFrame, ref: pd.DataFrame) -> dict:
    new, ref = _key_sort(new), _key_sort(ref)
    same_keys = len(new) == len(ref) and bool(
        (new["source1_entity_id"].to_numpy() == ref["source1_entity_id"].to_numpy()).all()
        and (new["target_id"].to_numpy() == ref["target_id"].to_numpy()).all()
    )
    out = {"rows_new": int(len(new)), "rows_ref": int(len(ref)), "identical_pair_keys": same_keys}
    if same_keys:
        diff = np.abs(new["score"].to_numpy(np.float64) - ref["score"].to_numpy(np.float64))
        out.update(
            {
                "labels_identical": bool((new["label"].to_numpy() == ref["label"].to_numpy()).all()),
                "scores_bitwise_identical": bool((diff == 0).all()),
                "score_abs_diff_max": float(diff.max()),
                "score_abs_diff_mean": float(diff.mean()),
                "score_pearson": float(np.corrcoef(new["score"], ref["score"])[0, 1]),
            }
        )
    return out


def run_model_check(exp_id: str, reference: Path, lgb_threads: int) -> dict:
    from .experiment import run_experiment

    config = PipelineConfig()
    config.experiment_id = exp_id
    config.model.params["num_threads"] = lgb_threads
    model_dir = config.paths.models / exp_id
    if model_dir.exists():
        raise SystemExit(f"{model_dir} exists; refusing to overwrite")
    started = time.perf_counter()
    report = run_experiment(config)
    seconds = time.perf_counter() - started

    ref_report = json.loads((reference / "report.json").read_text())
    ref_meta = json.loads((reference / "metadata.json").read_text())
    new_meta = json.loads((model_dir / "metadata.json").read_text())
    pred = compare_predictions(
        pd.read_parquet(model_dir / "val_predictions.parquet"),
        pd.read_parquet(reference / "val_predictions.parquet"),
    )
    keys = ["macro_f0_5", "macro_precision", "macro_recall", "pair_precision", "pair_recall",
            "singleton_accuracy", "non_singleton_f0_5", "empty_prediction_rate", "predicted_pairs"]
    side = {}
    for name, rep in (("reference", ref_report), ("server", report)):
        val = rep["validation"]
        side[name] = {
            "threshold": val["threshold"],
            "at_tuned_threshold": {k: val["at_tuned_threshold"][k] for k in keys},
            "at_threshold_0_5": val["at_threshold_0_5"]["macro_f0_5"],
            "cross_fitted": val["cross_fitted"]["macro_f0_5"],
            "by_country": val["macro_f0_5_by_country"],
            "blocking_recall": rep["candidates"]["val_dev"]["blocking_recall"],
            "candidate_pairs": rep["candidates"]["val_dev"]["candidate_pairs"],
            "candidates_per_s1": rep["candidates"]["val_dev"]["candidates_per_s1"]["mean"],
            "oracle_macro_f0_5": rep["candidates"]["val_dev"]["oracle_macro_f0_5"],
            "best_iteration": rep["training"]["best_iteration"],
            "train_seconds": rep["training"]["seconds"],
            "train_plus_score_seconds": round(rep["runtime_seconds"]["total"] - rep["runtime_seconds"]["candidates_and_features"], 1),
        }
    model_text_identical = (model_dir / "model.txt").read_bytes() == (reference / "model.txt").read_bytes()
    result = {
        "experiment_id": exp_id,
        "reference": str(reference.relative_to(ROOT)),
        "reference_machine": ref_meta.get("versions"),
        "server_machine": machine_info(config.n_jobs, lgb_threads),
        "same_candidate_signature": new_meta["candidate_signature"] == ref_meta["candidate_signature"],
        "model_txt_identical": model_text_identical,
        "val_predictions": pred,
        "metrics": side,
        "wall_seconds": round(seconds, 1),
    }
    (model_dir / "repro_check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    return result


def _compare_frames(new: pd.DataFrame, ref: pd.DataFrame) -> dict:
    if list(new.columns) != list(ref.columns) or len(new) != len(ref):
        return {"identical": False, "columns_new": list(new.columns), "rows_new": len(new), "rows_ref": len(ref)}
    mismatched = {c: int((new[c].to_numpy() != ref[c].to_numpy()).sum()) for c in new.columns}
    return {"identical": all(v == 0 for v in mismatched.values()), "rows": int(len(new)),
            "mismatched_values": {c: v for c, v in mismatched.items() if v}}


def compare_pair_dirs(new_dir: Path, ref_dir: Path) -> dict:
    out = {}
    for ref_part in sorted(ref_dir.glob("*.parquet")):
        new_part = new_dir / ref_part.name
        if not new_part.is_file():
            out[ref_part.name] = {"missing": True}
            continue
        new, ref = _key_sort(pd.read_parquet(new_part)), _key_sort(pd.read_parquet(ref_part))
        entry = {"rows_new": int(len(new)), "rows_ref": int(len(ref))}
        new_keys = set(zip(new["source1_entity_id"], new["target_id"]))
        ref_keys = set(zip(ref["source1_entity_id"], ref["target_id"]))
        entry["pairs_only_new"] = len(new_keys - ref_keys)
        entry["pairs_only_ref"] = len(ref_keys - new_keys)
        if entry["pairs_only_new"] == 0 and entry["pairs_only_ref"] == 0 and len(new) == len(ref):
            worst, exact_cols = {}, 0
            for column in ref.columns:
                if column in ("source1_entity_id", "target_id", "fold"):
                    exact_cols += bool((new[column].to_numpy() == ref[column].to_numpy()).all())
                    continue
                a = new[column].to_numpy(np.float64)
                b = ref[column].to_numpy(np.float64)
                nan_mismatch = int((np.isnan(a) != np.isnan(b)).sum())
                both = ~np.isnan(a) & ~np.isnan(b)
                diff = np.abs(a[both] - b[both])
                if nan_mismatch or (diff.size and diff.max() > 0):
                    worst[column] = {"nan_mismatch": nan_mismatch, "max_abs_diff": float(diff.max()) if diff.size else 0.0,
                                     "n_diff": int((diff > 0).sum())}
                else:
                    exact_cols += 1
            entry["columns_bitwise_identical"] = exact_cols
            entry["columns_total"] = int(len(ref.columns))
            entry["columns_differing"] = worst
        out[ref_part.name] = entry
    return out


def run_rebuild(scratch: Path, n_jobs: int) -> dict:
    from .experiment import build_candidate_pairs, candidate_signature
    from .preprocessing import preprocess_split
    from .split import make_split_manifest

    ref = PipelineConfig()
    config = PipelineConfig()
    config.n_jobs = n_jobs
    config.paths.cache = scratch / "cache"
    result = {"machine": machine_info(n_jobs, 0), "scratch": str(scratch), "seconds": {}}

    started = time.perf_counter()
    for split in ("train", "test"):
        preprocess_split(split, config.paths, n_jobs=n_jobs)
    result["seconds"]["normalize"] = round(time.perf_counter() - started, 1)
    norm = {}
    for split in ("train", "test"):
        for source in (1, 2, 3):
            norm[f"{split}/source{source}"] = _compare_frames(
                pd.read_parquet(config.paths.normalized(split, source)),
                pd.read_parquet(ref.paths.normalized(split, source)),
            )
    result["normalization"] = norm
    print(json.dumps({"normalization": norm}, indent=2), flush=True)

    started = time.perf_counter()
    manifest = make_split_manifest(config, force=True)
    result["seconds"]["split"] = round(time.perf_counter() - started, 1)
    result["split_manifest"] = _compare_frames(manifest, pd.read_parquet(ref.paths.split_manifest(ref.split.seed)))
    print(json.dumps({"split_manifest": result["split_manifest"]}, indent=2), flush=True)

    started = time.perf_counter()
    new_dir = build_candidate_pairs(config)
    result["seconds"]["candidates_and_features"] = round(time.perf_counter() - started, 1)
    result["signature_new"] = candidate_signature(config)
    result["signature_ref"] = candidate_signature(ref)
    ref_dir = ref.paths.cache / "pairs" / result["signature_ref"]
    result["pairs"] = compare_pair_dirs(new_dir, ref_dir)
    result["unit_timings_new"] = {
        unit: {k: v for k, v in diag.items() if k in ("queries", "corpus", "pairs", "candidate_seconds", "first_block_feature_seconds")}
        for unit, diag in json.loads((new_dir / "DONE.json").read_text())["units"].items() if isinstance(diag, dict)
    }
    result["unit_timings_ref"] = {
        unit: {k: v for k, v in diag.items() if k in ("queries", "corpus", "pairs", "candidate_seconds", "first_block_feature_seconds")}
        for unit, diag in json.loads((ref_dir / "DONE.json").read_text())["units"].items() if isinstance(diag, dict)
    }
    result["total_seconds_ref"] = json.loads((ref_dir / "DONE.json").read_text())["units"].get("total_seconds")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    model = sub.add_parser("model")
    model.add_argument("--exp", default="EXP-003-SERVER-CHECK")
    model.add_argument("--reference", default="models/EXP-003")
    model.add_argument("--lgb-threads", type=int, default=8)
    rebuild = sub.add_parser("rebuild")
    rebuild.add_argument("--scratch", default="/dev/shm/ber_repro")
    rebuild.add_argument("--n-jobs", type=int, default=16)
    rebuild.add_argument("--out", default="models/EXP-003-SERVER-CHECK/repro_rebuild.json")
    args = parser.parse_args()
    if args.command == "model":
        run_model_check(args.exp, ROOT / args.reference, args.lgb_threads)
    else:
        result = run_rebuild(Path(args.scratch), args.n_jobs)
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
