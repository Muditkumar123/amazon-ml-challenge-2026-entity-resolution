"""HYB-FULL-V3 (DEC-039): full-scale hybrid stack on the ret-v3 cache.

Memory-lean (≈45 GB per Stage-1 process instead of ≈105 GB): the loader fills one float32
matrix column by column from the needed parquet columns and side files, computing S1 fold /
early-stopping hash fractions per file, so no per-row ID strings are kept; LightGBM builds ONE
binned Dataset and trains each fold on Dataset.subset(...) views (no float copies).

Stage-1: LightGBM only (XGBoost dropped, DEC-038). 3-fold S1-level OOF over FIT_POOL; every
non-FIT S1 is scored by the mean of the 3 fold models. Run with HYB_CACHE=v3.

    python -m src.stack_v3 stage1-train --groups base retrieval competition neural semcomp retderived --folds 0
    python -m src.stack_v3 stage1-predict --groups ...
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .config import ROOT
from .experiment import _entity_hash_fraction
from .hybrid import _config, _files, side_dir
from .ladder import _manifest_v2, _vm_gb
from .split import fit_sample_ids

FOLDS = 3
FOLD_SEED = 2026 + 99
OUT = ROOT / "models" / "HYB-FULL-V3"
META = {"source1_entity_id", "target_id", "source", "label"}


def group_columns(config, groups: list[str]) -> list[tuple[str | None, list[str]]]:
    """[(side name or None for the main cache file, [columns])] for the requested groups."""

    from .features_v3 import CROSSFIELD_FEATURES, RETDERIVED_FEATURES, SEMCOMP_FEATURES
    from .hybrid import COMPETITION_FEATURES, NEURAL_SIDES, RETRIEVAL_FEATURES

    schema = pq.read_schema(_files(config)[0]).names
    base = [c for c in schema if c not in META and c not in RETRIEVAL_FEATURES]
    out = []
    for g in groups:
        if g == "base":
            out.append((None, base))
        elif g == "retrieval":
            out.append((None, list(RETRIEVAL_FEATURES)))
        elif g == "competition":
            out.append(("competition", list(COMPETITION_FEATURES)))
        elif g == "neural":
            out += [(side, [col]) for side, col in NEURAL_SIDES.items()]
        elif g == "semcomp":
            out.append(("competition_sem", list(SEMCOMP_FEATURES)))
        elif g == "retderived":
            out.append(("retderived", list(RETDERIVED_FEATURES)))
        elif g == "crossfield":
            out.append(("crossfield", list(CROSSFIELD_FEATURES)))
        else:
            raise ValueError(g)
    return out


def feature_names(spec) -> list[str]:
    return [c for _, cols in spec for c in cols]


def load_matrix(config, s1_ids: set[str], spec, want_keys: bool = False):
    """X float32 (rows x features), y int8, es_frac, fold_frac [, keys DataFrame]."""

    value_set = pa.array(sorted(s1_ids), type=pa.string())
    parts = _files(config)
    masks, total = [], 0
    for part in parts:
        ids = pq.read_table(part, columns=["source1_entity_id"])["source1_entity_id"]
        m = pc.is_in(ids, value_set=value_set).to_numpy(zero_copy_only=False)
        masks.append(m)
        total += int(m.sum())
    features = feature_names(spec)
    X = np.empty((total, len(features)), np.float32)
    y = np.empty(total, np.int8)
    es_frac = np.empty(total, np.float32)
    fold_frac = np.empty(total, np.float32)
    keys = [] if want_keys else None
    offset = 0
    for part, m in zip(parts, masks):
        n = int(m.sum())
        if n == 0:
            continue
        idx = np.flatnonzero(m)
        col = 0
        for side, cols in spec:
            table = pq.read_table(part if side is None else side_dir(config, side) / part.name, columns=cols)
            for c in cols:
                X[offset:offset + n, col] = table[c].to_numpy(zero_copy_only=False)[idx]
                col += 1
            del table
        meta = pq.read_table(part, columns=["source1_entity_id", "target_id", "label"]).to_pandas().iloc[idx]
        y[offset:offset + n] = meta["label"].to_numpy(np.int8)
        es_frac[offset:offset + n] = _entity_hash_fraction(meta["source1_entity_id"], 2026)
        fold_frac[offset:offset + n] = _entity_hash_fraction(meta["source1_entity_id"], FOLD_SEED)
        if want_keys:
            keys.append(meta[["source1_entity_id", "target_id"]].reset_index(drop=True))
        offset += n
        del meta
    out = (X, y, es_frac, fold_frac)
    return out + (pd.concat(keys, ignore_index=True),) if want_keys else out


def stage1_train(groups: list[str], folds: list[int], threads: int, tag: str = "stage1") -> dict:
    from .train import _recorder

    config = _config()
    config.model.params["num_threads"] = threads
    manifest, manifest_sha = _manifest_v2(config)
    fit_ids = fit_sample_ids(manifest, None)
    spec = group_columns(config, groups)
    features = feature_names(spec)
    t0 = time.perf_counter()
    X, y, es_frac, fold_frac = load_matrix(config, fit_ids, spec)
    load_seconds = time.perf_counter() - t0
    fold = np.clip((fold_frac * FOLDS).astype(np.int64), 0, FOLDS - 1)
    es = es_frac < config.model.early_stopping_fraction
    params = dict(config.model.params)
    params.setdefault("metric", ["binary_logloss", "auc"])
    full = lgb.Dataset(X, label=y, feature_name=features, params=params, free_raw_data=True)
    full.construct()
    del X
    gc.collect()
    OUT.mkdir(parents=True, exist_ok=True)
    info = {"groups": groups, "features": features, "rows": int(len(y)), "load_seconds": round(load_seconds, 1),
            "manifest_v2_sha256": manifest_sha, "threads": threads, "folds": {}}
    for f in folds:
        train_idx = np.flatnonzero((fold != f) & ~es)
        valid_idx = np.flatnonzero((fold != f) & es)
        dtrain, dvalid = full.subset(train_idx), full.subset(valid_idx)
        record: dict = {}
        t1 = time.perf_counter()
        booster = lgb.train(params, dtrain, num_boost_round=config.model.num_boost_round, valid_sets=[dvalid],
                            valid_names=["early_stopping"],
                            callbacks=[lgb.early_stopping(config.model.early_stopping_rounds, verbose=False),
                                       lgb.log_evaluation(500), _recorder(record)])
        booster.save_model(str(OUT / f"{tag}_lgb_fold{f}.txt"), num_iteration=booster.best_iteration)
        info["folds"][f] = {"train_rows": int(len(train_idx)), "es_rows": int(len(valid_idx)),
                            "best_iteration": int(booster.best_iteration), "rounds_run": int(record.get("last_iteration", 0)),
                            "seconds": round(time.perf_counter() - t1, 1)}
        print(json.dumps({f: info["folds"][f]}), flush=True)
        del dtrain, dvalid, booster
        gc.collect()
    info["peak_ram_gb"] = _vm_gb("VmHWM")
    (OUT / f"{tag}_train_folds{''.join(map(str, folds))}.json").write_text(json.dumps(info, indent=2))
    return info


def stage1_predict(groups: list[str], tag: str = "stage1") -> dict:
    """Side '<tag>_v3' with p_lgb for every pair: OOF for FIT rows, fold mean otherwise."""

    config = _config()
    manifest, _ = _manifest_v2(config)
    fit_ids = fit_sample_ids(manifest, None)
    spec = group_columns(config, groups)
    models = [lgb.Booster(model_file=str(OUT / f"{tag}_lgb_fold{f}.txt")) for f in range(FOLDS)]
    out = side_dir(config, f"{tag}_v3")
    out.mkdir(parents=True, exist_ok=True)
    value_set = pa.array(sorted(fit_ids), type=pa.string())
    started = time.perf_counter()
    for part in _files(config):
        ids = pq.read_table(part, columns=["source1_entity_id"])["source1_entity_id"]
        in_fit = pc.is_in(ids, value_set=value_set).to_numpy(zero_copy_only=False)
        cols = []
        for side, names in spec:
            table = pq.read_table(part if side is None else side_dir(config, side) / part.name, columns=names)
            cols += [table[c].to_numpy(zero_copy_only=False) for c in names]
        X = np.column_stack(cols).astype(np.float32)
        del cols
        fold = np.clip((_entity_hash_fraction(ids.to_pandas(), FOLD_SEED) * FOLDS).astype(np.int64), 0, FOLDS - 1)
        p = np.empty(len(X), np.float32)
        ext = ~in_fit
        if ext.any():
            p[ext] = np.mean([m.predict(X[ext], num_threads=48) for m in models], axis=0)
        for f in range(FOLDS):
            sel = in_fit & (fold == f)
            if sel.any():
                p[sel] = models[f].predict(X[sel], num_threads=48)
        pq.write_table(pa.table({"p_lgb": p, "oof": in_fit}), out / part.name, compression="zstd")
        print(f"[{tag} predict] {part.name} {time.perf_counter() - started:.0f}s", flush=True)
        del X
        gc.collect()
    return {"seconds": round(time.perf_counter() - started, 1)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["stage1-train", "stage1-predict"])
    parser.add_argument("--groups", nargs="+", required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--threads", type=int, default=21)
    parser.add_argument("--tag", default="stage1")
    args = parser.parse_args()
    if args.command == "stage1-train":
        stage1_train(args.groups, args.folds, args.threads, args.tag)
    else:
        stage1_predict(args.groups, args.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
