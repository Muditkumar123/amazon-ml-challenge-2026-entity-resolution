"""Test-set inference for the frozen hybrid stack HYB-FULL-1 (DEC-040; user-approved test run).

Frozen components reused as-is: norm-v1 records, ret-v2 retrieval (Config A forward + reverse +
name-only fallback + tmap-v1 FIT-learned token map), feat-v1 pair features, target-competition
features, bge-m3 cosines, Stage-1 LightGBM fold models and the Stage-2 LightGBM of
models/HYB/STACK_FULL, threshold 0.71 (tuned on LEGACY_DEV_V1). Test labels do not exist; nothing
here is fitted on test data (reverse retrieval and competition features are unsupervised
per-target statistics over the test S1 population, exactly as they are over the train S1s).

The train-side builders (retrieval_v2, pair_cache_v2, hybrid, neural_v2) read the "train" split;
``_test_mode`` re-points their loaders and cache directories at the test split so the exact same
code produces the test cache (the train modules stay byte-identical). Test caches live in
artifacts/cache/{retrieval_v2_test, pairs_test_v2}; nothing under the train caches is touched.

    python -m src.test_hybrid embed --fields combined --device cuda:0   (shootout env)
    python -m src.test_hybrid retrieve | cache | competition | neural --field name | stage1 | stage2 | write
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import ROOT, PipelineConfig
from .preprocessing import load_normalized

STACK = ROOT / "models" / "HYB" / "STACK_FULL"
OUT_DIR = ROOT / "output" / "HYB-FULL-1"
THRESHOLD = 0.71  # HYB-FULL-1 Stage-2 threshold tuned on LEGACY_DEV_V1 (DEC-039)
NEURAL_SIDES = {"bge_name": "emb_name_cos", "bge_addr": "emb_addr_cos", "bge_comb": "emb_comb_cos"}


def test_records(config: PipelineConfig) -> pd.DataFrame:
    frames = [load_normalized("test", s, config.paths, columns=["entity_id", "name_raw", "addr_raw"]) for s in (1, 2, 3)]
    return pd.concat(frames, ignore_index=True)


def cmd_embed(fields: list[str], device: str) -> dict:
    from .embeddings import MODELS, EmbeddingCache, Encoder

    config = PipelineConfig()
    model = MODELS["bge-m3"]
    records = test_records(config)
    cache, encoder, out = EmbeddingCache(config, model), Encoder(model, device), {}
    for field in fields:
        out[field] = cache.ensure(records, field, encoder)
        print(json.dumps({field: out[field]}), flush=True)
    return out


def _test_load(split, *args, **kwargs):
    if split != "train":
        raise ValueError(split)
    return load_normalized("test", *args, **kwargs)


def _test_mode(n_jobs: int = 32) -> tuple[PipelineConfig, Path]:
    """Point the train-side builders at the test split; returns (config, test cache dir)."""

    from . import hybrid, neural_v2, pair_cache_v2, retrieval_v2

    config = PipelineConfig()
    config.n_jobs = n_jobs
    train_map = retrieval_v2.map_path(config)  # tmap-v1, learned from FIT_POOL only; never re-learned
    test_dir = config.paths.cache / "pairs_test_v2" / pair_cache_v2.cache_dir(config).name
    retrieval_root = config.paths.cache / "retrieval_v2_test" / retrieval_v2.RETRIEVAL_VERSION
    retrieval_v2.load_normalized = pair_cache_v2.load_normalized = neural_v2.load_normalized = _test_load
    retrieval_v2.out_dir = pair_cache_v2.out_dir = lambda c, family: retrieval_root / family
    retrieval_v2.map_path = pair_cache_v2.map_path = lambda c: train_map
    pair_cache_v2.read_ground_truth = lambda path: {}  # no test labels: every label column is 0
    hybrid.cache_dir = lambda c: test_dir
    return config, test_dir


def cmd_retrieve() -> None:
    from . import retrieval_v2

    config, _ = _test_mode()
    for run in (retrieval_v2.run_reverse, retrieval_v2.run_fallback, retrieval_v2.run_mapped):
        run(config)


def cmd_cache() -> None:
    from . import pair_cache_v2

    config, test_dir = _test_mode()
    pair_cache_v2.build(config, directory=test_dir)


def cmd_competition() -> None:
    from . import hybrid

    config, _ = _test_mode()
    hybrid.build_competition(config)


def cmd_neural(field: str) -> dict:
    """neural_v2.build_field on the test cache with only the test embedding chunks in memory."""

    from . import neural_v2
    from .embeddings import EmbeddingCache

    config, _ = _test_mode()
    test_ids = set(test_records(config)["entity_id"])

    def lookup(self, name):
        parts = [p for p in sorted(self._dir(name).glob("chunk_*.ids.parquet"))
                 if pd.read_parquet(p)["entity_id"].iloc[:1000].isin(test_ids).any()]
        ids = pd.concat([pd.read_parquet(p)["entity_id"] for p in parts], ignore_index=True)
        if not ids.isin(test_ids).all():
            raise ValueError("mixed train/test embedding chunk")
        mats = [np.load(str(p).replace(".ids.parquet", ".npy"), mmap_mode="r") for p in parts]
        return pd.Index(ids), np.concatenate(mats)

    EmbeddingCache.lookup = lookup
    return neural_v2.build_field(field)


def _frame(config, part: Path, features: list[str], sides: dict[str, list[str]]) -> pd.DataFrame:
    from .hybrid import side_dir

    stored = [f for f in features if f in pq.read_schema(part).names]
    frame = pq.read_table(part, columns=["source1_entity_id", "target_id", "source", *stored]).to_pandas()
    for side, cols in sides.items():
        s = pq.read_table(side_dir(config, side) / part.name, columns=cols)
        if s.num_rows != len(frame):
            raise ValueError(f"{side}/{part.name} misaligned")
        for c in cols:
            frame[c] = s[c].to_numpy()
    return frame


def _base_sides() -> dict[str, list[str]]:
    from .hybrid import COMPETITION_FEATURES

    return {"competition": list(COMPETITION_FEATURES), **{s: [c] for s, c in NEURAL_SIDES.items()}}


def cmd_stage1() -> dict:
    """p_lgb = mean of the 3 HYB-FULL-1 Stage-1 fold models (as for every non-FIT train S1)."""

    import lightgbm as lgb

    from .hybrid import _files, side_dir

    config, _ = _test_mode()
    models = [lgb.Booster(model_file=str(STACK / f"lgb_fold{f}.txt")) for f in range(3)]
    features = models[0].feature_name()
    if any(m.feature_name() != features for m in models):
        raise ValueError("fold models disagree on features")
    out = side_dir(config, "stage1_full")
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for part in _files(config):
        frame = _frame(config, part, features, _base_sides())
        x = frame[features].to_numpy(np.float32)
        p = np.mean([m.predict(x, num_threads=48) for m in models], axis=0).astype(np.float32)
        pq.write_table(pa.table({"p_lgb": p}), out / part.name, compression="zstd")
        print(f"[stage1] {part.name} {len(frame):,} rows {time.perf_counter() - started:.0f}s", flush=True)
        del frame, x
        gc.collect()
    return {"seconds": round(time.perf_counter() - started, 1)}


def cmd_stage2() -> dict:
    """LightGBM-only collective features (DEC-038 definitions, 'mean' = LightGBM) + Stage-2 full model."""

    import lightgbm as lgb

    from .hybrid import _files, side_dir
    from .stacking import _group_best_second

    config, _ = _test_mode()
    parts = _files(config)
    sizes = [pq.read_metadata(p).num_rows for p in parts]
    keys = pa.concat_tables([pq.read_table(p, columns=["source1_entity_id", "target_id", "source"]) for p in parts]).to_pandas()
    pl = pa.concat_tables([pq.read_table(side_dir(config, "stage1_full") / p.name) for p in parts])["p_lgb"].to_numpy().astype(np.float32)
    t_codes = pd.factorize(keys["target_id"])[0]
    s_codes = pd.factorize(keys["source1_entity_id"])[0]
    src = keys["source"].to_numpy()
    del keys
    f = {"p_lgb": pl}
    b, s, r = _group_best_second(t_codes, pl)
    f.update(t_best_lgb=b, t_second_lgb=s, t_margin_lgb=b - s, t_rank_lgb=r, t_gap_mean=pl - b)
    f["t_n_above_0_5"] = np.bincount(t_codes, weights=(pl >= 0.5))[t_codes]
    b, s, r = _group_best_second(s_codes, pl)
    f.update(s_best_mean=b, s_second_mean=s, s_margin_mean=b - s, s_gap_mean=pl - b, s_rank_mean=r)
    for thr, name in ((0.5, "s_n_above_0_5"), (0.8, "s_n_above_0_8"), (0.95, "s_n_above_0_95")):
        f[name] = np.bincount(s_codes, weights=(pl >= thr))[s_codes]
    f["s_sibling_max"] = np.where(pl >= b, s, b)
    conf = pl >= 0.5
    n_conf = np.bincount(s_codes, weights=conf)[s_codes]
    sum_conf = np.bincount(s_codes, weights=np.where(conf, pl, 0.0))[s_codes]
    f["s_sibling_mean_conf"] = np.where(n_conf - conf > 0, (sum_conf - np.where(conf, pl, 0.0)) / np.maximum(n_conf - conf, 1), 0.0)
    has2 = np.bincount(s_codes, weights=conf & (src == 2))[s_codes] > 0
    has3 = np.bincount(s_codes, weights=conf & (src == 3))[s_codes] > 0
    f["s_sources_confident"] = has2.astype(np.float32) + has3.astype(np.float32)
    model = lgb.Booster(model_file=str(STACK / "stage2_full.txt"))
    features = model.feature_name()
    s2_cols = [c for c in features if c in f]
    if len(s2_cols) != 18:
        raise ValueError(f"unexpected Stage-2 collective columns: {s2_cols}")
    s2 = pd.DataFrame({k: np.asarray(f[k], np.float32) for k in s2_cols})
    del f
    gc.collect()
    out = side_dir(config, "stage2_full")
    out.mkdir(parents=True, exist_ok=True)
    offset, started = 0, time.perf_counter()
    for part, n in zip(parts, sizes):
        frame = _frame(config, part, features, _base_sides())
        for c in s2_cols:
            frame[c] = s2[c].to_numpy()[offset:offset + n]
        p = model.predict(frame[features].to_numpy(np.float32), num_threads=48).astype(np.float32)
        pq.write_table(pa.table({"p_stage2": p}), out / part.name, compression="zstd")
        offset += n
        print(f"[stage2] {part.name} {time.perf_counter() - started:.0f}s", flush=True)
        del frame
        gc.collect()
    return {"rows": int(offset)}


def cmd_write(threshold: float = THRESHOLD) -> dict:
    from .hybrid import _files, side_dir
    from .submission import run_validator

    config, test_dir = _test_mode()
    parts = _files(config)
    keys = pa.concat_tables([pq.read_table(p, columns=["source1_entity_id", "target_id"]) for p in parts]).to_pandas()
    keys["p"] = pa.concat_tables([pq.read_table(side_dir(config, "stage2_full") / p.name) for p in parts])["p_stage2"].to_numpy()
    keys = keys.sort_values(["source1_entity_id", "p"], ascending=[True, False], kind="stable")
    s1_all = load_normalized("test", 1, config.paths, columns=["entity_id", "country"])
    unknown = set(keys["source1_entity_id"].unique()) - set(s1_all["entity_id"])
    if unknown:
        raise ValueError(f"{len(unknown)} cache S1 ids not in test Source 1")
    cands = keys.groupby("source1_entity_id", sort=False)["target_id"].agg(",".join)
    kept = keys[keys["p"] >= threshold]
    matches = kept.groupby("source1_entity_id", sort=False)["target_id"].agg(",".join)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    order = s1_all["entity_id"]
    match_col = matches.reindex(order).fillna("")
    cand_col = cands.reindex(order).fillna("")
    pd.DataFrame({"source1_entity_id": order.to_numpy(), "matched_entity_ids": match_col.to_numpy()}).to_csv(
        OUT_DIR / "matching_results.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame({"source1_entity_id": order.to_numpy(), "candidate_entity_ids": cand_col.to_numpy()}).to_csv(
        OUT_DIR / "candidate_pairs.tsv", sep="\t", index=False, lineterminator="\n")
    counts = np.where(match_col.to_numpy() == "", 0, pd.Series(match_col.to_numpy()).str.count(",").to_numpy() + 1)
    country = s1_all["country"].to_numpy()
    top = keys.groupby("source1_entity_id", sort=False)["p"].max().reindex(order).to_numpy()
    stats = {"model": "HYB-FULL-1 (models/HYB/STACK_FULL: lgb_fold0-2 mean -> stage2_full)", "threshold": threshold,
             "test_cache": str(test_dir.relative_to(ROOT)), "rows": int(len(order)), "candidate_pairs": int(len(keys)),
             "candidates_per_s1": float(len(keys) / len(order)), "s1_without_candidates": int(np.isnan(top).sum()),
             "predicted_pairs": int(counts.sum()), "empty_prediction_rate": float((counts == 0).mean()),
             "matches_per_s1": {"mean": float(counts.mean()), "p95": float(np.percentile(counts, 95)), "max": int(counts.max())},
             "by_country": {c: {"s1": int((country == c).sum()), "empty_rate": float((counts[country == c] == 0).mean()),
                                "mean_matches": float(counts[country == c].mean())} for c in sorted(set(country))}}
    stats["validator_exit_code"] = run_validator(config.paths, OUT_DIR / "matching_results.tsv", OUT_DIR / "candidate_pairs.tsv",
                                                 check_ids=True)
    (OUT_DIR / "inference_report.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=1), flush=True)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["embed", "retrieve", "cache", "competition", "neural", "stage1", "stage2", "write"])
    parser.add_argument("--fields", nargs="+", default=["name", "addr", "combined"])
    parser.add_argument("--field", default="name")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.command == "embed":
        cmd_embed(args.fields, args.device)
    elif args.command == "neural":
        print(json.dumps(cmd_neural(args.field)))
    else:
        result = {"retrieve": cmd_retrieve, "cache": cmd_cache, "competition": cmd_competition, "stage1": cmd_stage1,
                  "stage2": cmd_stage2, "write": cmd_write}[args.command]()
        if result:
            print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
