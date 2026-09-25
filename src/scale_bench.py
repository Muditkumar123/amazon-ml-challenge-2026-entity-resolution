"""Training-scale benchmarks on the server (no model or cache is written).

    lgb   LightGBM Dataset construction + fixed-round training time for several thread
          counts and row multiples of the cached fit-dev candidate rows.
    unit  Candidate generation + pair features for one (country, source) unit with
          several thread counts and query counts.

    python -m src.scale_bench lgb  --threads 8 16 32 64 --rounds 100 --replicate 1 4 8
    python -m src.scale_bench unit --country US --source 3 --threads 8 16 32 --queries 90000
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import time

import numpy as np
import pandas as pd

from .config import ROOT, PipelineConfig


def _rss_gb() -> float:
    with open("/proc/self/status") as handle:
        for line in handle:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024**2
    return float("nan")


def _peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def bench_lgb(threads: list[int], rounds: int, replicate: list[int]) -> dict:
    import lightgbm as lgb

    from .experiment import _entity_hash_fraction, _load_training_rows, candidate_signature
    from .train import feature_columns

    config = PipelineConfig()
    pair_dir = config.paths.cache / "pairs" / candidate_signature(config)
    started = time.perf_counter()
    rss0 = _rss_gb()
    rows = _load_training_rows(pair_dir, config)
    load_seconds = time.perf_counter() - started
    features = feature_columns(rows)
    frame_bytes = rows.memory_usage(deep=True)
    out = {
        "rows": int(len(rows)),
        "features": len(features),
        "load_seconds": round(load_seconds, 1),
        "rss_after_load_gb": round(_rss_gb() - rss0, 2),
        "frame_gb_deep": round(frame_bytes.sum() / 1024**3, 3),
        "frame_gb_features_only": round(frame_bytes[features].sum() / 1024**3, 3),
        "feature_dtypes": rows[features].dtypes.astype(str).value_counts().to_dict(),
        "runs": [],
    }
    es = _entity_hash_fraction(rows["source1_entity_id"], config.split.seed) < config.model.early_stopping_fraction
    x = rows.loc[~es, features].to_numpy(np.float32)
    y = rows.loc[~es, "label"].to_numpy()
    del rows
    gc.collect()
    params = dict(config.model.params)
    params["metric"] = []
    for mult in replicate:
        xm = np.concatenate([x] * mult) if mult > 1 else x
        ym = np.concatenate([y] * mult) if mult > 1 else y
        for n in threads:
            params["num_threads"] = n
            gc.collect()
            rss_before = _rss_gb()
            t0 = time.perf_counter()
            dataset = lgb.Dataset(xm, label=ym, free_raw_data=False, params={"verbose": -1, "num_threads": n})
            dataset.construct()
            t1 = time.perf_counter()
            booster = lgb.train(params, dataset, num_boost_round=rounds)
            t2 = time.perf_counter()
            run = {
                "replicate": mult,
                "rows": int(xm.shape[0]),
                "threads": n,
                "dataset_seconds": round(t1 - t0, 2),
                "train_seconds": round(t2 - t1, 2),
                "seconds_per_round": round((t2 - t1) / rounds, 4),
                "rss_delta_gb": round(_rss_gb() - rss_before, 2),
                "raw_matrix_gb": round(xm.nbytes / 1024**3, 3),
            }
            out["runs"].append(run)
            print(json.dumps(run), flush=True)
            del booster, dataset
        del xm, ym
    out["peak_rss_gb"] = round(_peak_gb(), 2)
    return out


def bench_unit(country: str, source: int, threads: list[int], queries_n: list[int]) -> dict:
    import numba

    from .experiment import TEXT_COLUMNS
    from .pairs import iter_unit_pairs
    from .preprocessing import load_normalized

    config = PipelineConfig()
    manifest = pd.read_parquet(config.paths.split_manifest(config.split.seed), columns=["source1_entity_id", "country", "fold"])
    s1 = load_normalized("train", 1, config.paths, columns=TEXT_COLUMNS, country=country)
    fit_ids = set(manifest.loc[(manifest["fold"] == "fit") & (manifest["country"] == country), "source1_entity_id"])
    s1 = s1[s1["entity_id"].isin(fit_ids)].sample(frac=1.0, random_state=0).reset_index(drop=True)
    corpus = load_normalized("train", source, config.paths, columns=TEXT_COLUMNS, country=country)
    out = {"country": country, "source": source, "corpus": int(len(corpus)), "runs": []}
    for n_q in queries_n:
        queries = s1.iloc[:n_q].reset_index(drop=True)
        for n in threads:
            numba.set_num_threads(min(n, numba.config.NUMBA_NUM_THREADS))
            gc.collect()
            t0 = time.perf_counter()
            pairs_total, diag0 = 0, None
            for pairs, diag in iter_unit_pairs(queries, corpus, source, config.blocking, n, f"[bench {n}t]"):
                if diag:
                    diag0 = diag
                pairs_total += len(pairs)
                del pairs
            total = time.perf_counter() - t0
            search = sum(c.get("search_seconds", 0.0) for c in diag0["channels"].values())
            vector = sum(c.get("vectorize_seconds", 0.0) for c in diag0["channels"].values())
            run = {
                "queries": int(n_q),
                "threads": n,
                "numba_threads": numba.get_num_threads(),
                "pairs": int(pairs_total),
                "total_seconds": round(total, 1),
                "candidate_stage_seconds": diag0["candidate_seconds"],
                "search_seconds": round(search, 1),
                "vectorize_seconds": round(vector, 1),
                "feature_seconds": round(total - diag0["candidate_seconds"], 1),
                "peak_rss_gb": round(_peak_gb(), 2),
            }
            out["runs"].append(run)
            print(json.dumps(run), flush=True)
    return out


def estimate(threads: int = 32) -> dict:
    """Extrapolate cost per training-S1 count from the saved benchmark files.

    Per-S1 volumes come from the EXP-003 fit-dev cache; timings are linear fits of the
    measured runs at ``threads`` (two query counts / two row multiples).
    """

    bench_dir = ROOT / "artifacts" / "benchmarks"
    lgb_runs = [r for r in json.loads((bench_dir / "lgb_scaling.json").read_text())["runs"] if r["threads"] == threads]
    unit_runs = [r for r in json.loads((bench_dir / "unit_scaling.json").read_text())["runs"] if r["threads"] == threads]
    big = sorted(lgb_runs, key=lambda r: r["rows"])[-2:]
    lgb_slope = (big[1]["seconds_per_round"] - big[0]["seconds_per_round"]) / (big[1]["rows"] - big[0]["rows"])
    lgb_icpt = big[0]["seconds_per_round"] - lgb_slope * big[0]["rows"]
    u = sorted(unit_runs, key=lambda r: r["queries"])
    unit_slope = (u[1]["total_seconds"] - u[0]["total_seconds"]) / (u[1]["queries"] - u[0]["queries"])
    unit_icpt = u[0]["total_seconds"] - unit_slope * u[0]["queries"]
    feat_per_pair = u[1]["feature_seconds"] / u[1]["pairs"]

    config = PipelineConfig()
    report = json.loads((config.paths.models / "EXP-003" / "report.json").read_text())
    fit = report["candidates"]["fit_dev"]
    pos_per_s1 = report["training"]["positives"] / fit["s1_entities"]
    rows_per_s1 = fit["candidate_pairs"] / fit["s1_entities"]
    cache_bytes = sum(p.stat().st_size for p in (config.paths.cache / "pairs" / "b1ce91b4dd87").glob("*.parquet"))
    cache_rows = report["candidates"]["fit_dev"]["candidate_pairs"] + report["candidates"]["val_dev"]["candidate_pairs"]
    bytes_per_row_disk = cache_bytes / cache_rows
    load = json.loads((bench_dir / "lgb_scaling.json").read_text())
    rss_per_row_load = load["rss_after_load_gb"] * 1024**3 / load["rows"]
    n_units = 4  # (country, source) units in training data

    sizes = {"100k": 100_000, "250k": 250_000, "500k": 500_000, "1M": 1_000_000,
             "full_fit_fold": 1_765_458, "all_train_s1": 2_206_821}
    out = {"threads": threads, "assumptions": {
        "rows_per_s1": rows_per_s1, "positives_per_s1": pos_per_s1,
        "lgb_seconds_per_round": f"{lgb_icpt:.4f} + {lgb_slope * 1e6:.4f} * rows/1e6",
        "unit_seconds": f"{unit_icpt:.1f} + {unit_slope * 1e3:.4f} ms * queries (US S3, largest unit)",
        "feature_seconds_per_pair": feat_per_pair, "disk_bytes_per_row": bytes_per_row_disk,
        "rss_bytes_per_row_after_load": rss_per_row_load,
        "early_stopping_fraction": config.model.early_stopping_fraction,
    }, "sizes": {}}
    for name, n in sizes.items():
        rows = rows_per_s1 * n
        train_rows = rows * (1 - config.model.early_stopping_fraction)
        per_round = lgb_icpt + lgb_slope * train_rows
        pairs_total = rows
        feature_s = feat_per_pair * pairs_total
        candidate_total = n_units * unit_icpt + 2 * n * unit_slope  # each S1 queries S2 and S3
        out["sizes"][name] = {
            "s1": n,
            "positive_pairs_m": round(pos_per_s1 * n / 1e6, 2),
            "negative_pairs_m": round((rows_per_s1 - pos_per_s1) * n / 1e6, 2),
            "feature_matrix_gb_float32": round(rows * 52 * 4 / 1024**3, 2),
            "pandas_frame_gb_after_load": round(rows * rss_per_row_load / 1024**3, 1),
            "train_peak_ram_gb_est": round(rows * (rss_per_row_load + 2 * 52 * 4 + 64) / 1024**3, 1),
            "cache_disk_gb": round(rows * bytes_per_row_disk / 1024**3, 2),
            "candidate_seconds": round(candidate_total - feature_s),
            "feature_seconds": round(feature_s),
            "lgb_seconds_per_round": round(per_round, 3),
            "lgb_minutes_2000_rounds": round(per_round * 2000 / 60, 1),
            "lgb_minutes_6000_rounds": round(per_round * 6000 / 60, 1),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    est = sub.add_parser("estimate")
    est.add_argument("--at-threads", type=int, default=32)
    lg = sub.add_parser("lgb")
    lg.add_argument("--threads", type=int, nargs="+", default=[8, 16, 32])
    lg.add_argument("--rounds", type=int, default=100)
    lg.add_argument("--replicate", type=int, nargs="+", default=[1])
    un = sub.add_parser("unit")
    un.add_argument("--country", default="US")
    un.add_argument("--source", type=int, default=3)
    un.add_argument("--threads", type=int, nargs="+", default=[8, 16, 32])
    un.add_argument("--queries", type=int, nargs="+", default=[90_000])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "estimate":
        result = estimate(args.at_threads)
        print(json.dumps(result, indent=2))
    elif args.command == "lgb":
        result = bench_lgb(args.threads, args.rounds, args.replicate)
    else:
        result = bench_unit(args.country, args.source, args.threads, args.queries)
    result["host_cpus"] = os.cpu_count()
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
