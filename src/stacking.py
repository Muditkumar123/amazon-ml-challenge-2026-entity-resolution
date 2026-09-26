"""Hybrid ensemble Phases 4-7 (DEC-031): Stage-1 LightGBM + XGBoost, 3-fold OOF, Stage-2
collective features, Stage-2 LightGBM — at the 250k ablation scale on the ret-v2 cache.

Out-of-sample scores for EVERY pair (needed because target-level features and global
assignment involve competitor S1s from the whole train population):
  * S1 in the 250k FIT sample: 3-fold OOF (entity folds), each fold model never saw them;
  * every other S1 (FIT remainder, LEGACY_DEV_V1, AUDIT/FINAL_GATE as unlabeled
    competitors only): the model trained on the full 250k sample, which never saw them.
Labels are read only for the 250k training sample and LEGACY_DEV_V1 evaluation.

Side files (row-aligned with the ret-v2 cache): stage1 (p_lgb, p_xgb), stage2feat, stage2.

    python -m src.stacking stage1-train      # fold + full XGB models, LGB fold models
    python -m src.stacking stage1-predict
    python -m src.stacking stage2-features
    python -m src.stacking stage2-train
    python -m src.stacking evaluate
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
from .experiment import _entity_hash_fraction, evaluate_validation
from .hybrid import META, OUT, SIDE_FEATURES, _config, _files, feature_set, load, side_dir, sides_for
from .ladder import _manifest_v2, _per_s1_f, _universe, _vm_gb
from .split import ROLE_LEGACY_DEV, fit_sample_ids, role_ids
from .train import save_model, train_model

FOLDS = 3
FOLD_SEED = 2026 + 99
VARIANTS = {
    # classical stack-v1: feat-v2; Stage-1 LightGBM full-sample model = HYB/C1B
    "v1": {"groups": ["base", "retrieval", "competition"], "dir": "STACK", "ref": "C1B", "suffix": ""},
    # neural: feat-v2 + bge-m3 cosines; Stage-1 LightGBM full-sample model = HYB/N1
    "n": {"groups": ["base", "retrieval", "competition", "neural"], "dir": "STACK_N", "ref": "N1", "suffix": "_n"},
    # XGBoost ablation (Phase-2 Step 1): reuse the neural Stage-1 OOF scores (side stage1_n),
    # Stage-2 collective features built from LightGBM only, all XGBoost-derived columns removed.
    "nl": {"groups": ["base", "retrieval", "competition", "neural"], "dir": "STACK_NL", "ref": "N1", "suffix": "_nl",
           "stage1_suffix": "_n", "use_xgb": False},
}
# Full-scale hybrid (HYB-FULL-1): FIT_POOL sample, fold-average for non-FIT S1s, Stage-2 fit once on
# all FIT OOF-derived rows. use_xgb is set from the Step-1 ablation (DEC-035).
VARIANTS["full"] = {"groups": ["base", "retrieval", "competition", "neural"], "dir": "STACK_FULL", "ref": None,
                    "suffix": "_full", "sample": None, "external": "fold_avg", "use_xgb": True}
# Cross-encoder ablation (Phase-2 Step 5): neural stack + CE side features; Stage-1 OOF scores and Stage-2
# collective features reused from variant "n"; one Stage-2 model on the 250k sample (as stack-n's LEGACY scores).
VARIANTS["nce"] = {"groups": ["base", "retrieval", "competition", "neural"], "dir": "STACK_NCE", "ref": "N1",
                   "suffix": "_nce", "stage1_suffix": "_n", "stage2feat_suffix": "_n", "stage2_single": True,
                   "extra_sides": ["ce"], "extra_features": ["ce_score", "ce_vs_lgb", "ce_vs_stage2"]}
XGB_COLUMNS = {"p_xgb", "p_diff", "p_mean", "p_min", "p_max", "t_best_xgb", "t_second_xgb", "t_margin_xgb",
               "t_best_mean", "t_second_mean", "t_margin_mean"}


def stage2_columns() -> list[str]:
    if VARIANT.get("use_xgb", True):
        return STAGE2_EXTRA
    return [c for c in STAGE2_EXTRA if c not in XGB_COLUMNS]


def _stage1_side() -> str:
    return "stage1" + VARIANT.get("stage1_suffix", VARIANT["suffix"])
VARIANT = VARIANTS["v1"]
STACK = ROOT / OUT / VARIANT["dir"]
STAGE1_REFERENCE = ROOT / OUT / VARIANT["ref"]


def set_variant(name: str) -> None:
    global VARIANT, STACK, STAGE1_REFERENCE
    VARIANT = VARIANTS[name]
    STACK = ROOT / OUT / VARIANT["dir"]
    STAGE1_REFERENCE = (ROOT / OUT / VARIANT["ref"]) if VARIANT["ref"] else None


def _side(name: str) -> str:
    return name + VARIANT["suffix"]
STAGE2_EXTRA = [
    "p_lgb", "p_xgb", "p_diff", "p_mean", "p_min", "p_max",
    "t_best_lgb", "t_second_lgb", "t_margin_lgb", "t_rank_lgb",
    "t_best_xgb", "t_second_xgb", "t_margin_xgb",
    "t_best_mean", "t_second_mean", "t_margin_mean", "t_gap_mean", "t_n_above_0_5",
    "s_best_mean", "s_second_mean", "s_margin_mean", "s_gap_mean", "s_rank_mean",
    "s_n_above_0_5", "s_n_above_0_8", "s_n_above_0_95", "s_sibling_max", "s_sibling_mean_conf",
    "s_sources_confident",
]


def _sample(config):
    manifest, _ = _manifest_v2(config)
    sample = fit_sample_ids(manifest, VARIANT.get("sample", 250_000))
    return manifest, sample


def fold_of(ids: pd.Series) -> np.ndarray:
    return (_entity_hash_fraction(ids, FOLD_SEED) * FOLDS).astype(np.int64).clip(0, FOLDS - 1)


def _xgb_fit(x, y, es, features, device="cuda"):
    import xgboost as xgb

    params = {"objective": "binary:logistic", "eval_metric": ["logloss", "auc"], "tree_method": "hist", "device": device,
              "eta": 0.05, "grow_policy": "lossguide", "max_leaves": 63, "max_depth": 0, "subsample": 0.8,
              "colsample_bytree": 0.8, "lambda": 1.0, "seed": 2026, "max_bin": 256, "nthread": 16}
    dtrain = xgb.QuantileDMatrix(x[~es], label=y[~es], feature_names=features)
    dvalid = xgb.QuantileDMatrix(x[es], label=y[es], feature_names=features, ref=dtrain)
    booster = xgb.train(params, dtrain, num_boost_round=10_000, evals=[(dvalid, "es")], early_stopping_rounds=50,
                        verbose_eval=500)
    return booster


def stage1_train(device: str = "cuda", folds: list[int] | None = None, lgb_threads: int | None = None) -> dict:
    import xgboost as xgb

    config = _config()
    manifest, sample = _sample(config)
    features = feature_set(config, VARIANT["groups"])
    stored = [f for f in features if f not in SIDE_FEATURES]
    rows = load(config, sample, ["source1_entity_id", "label", *stored], sides_for(VARIANT["groups"]))
    x = rows[features].to_numpy(np.float32)
    y = rows["label"].to_numpy(np.int8)
    fold = fold_of(rows["source1_entity_id"])
    es_all = _entity_hash_fraction(rows["source1_entity_id"], config.split.seed) < config.model.early_stopping_fraction
    del rows
    gc.collect()
    STACK.mkdir(parents=True, exist_ok=True)
    info = {"features": features, "folds": {}}
    use_xgb = VARIANT.get("use_xgb", True)
    if lgb_threads:
        config.model.params["num_threads"] = lgb_threads
    started = time.perf_counter()
    if use_xgb and VARIANT.get("external") != "fold_avg" and folds is None:
        booster = _xgb_fit(x, y, es_all, features, device)
        booster.save_model(str(STACK / "xgb_full.json"))
        info["xgb_full"] = {"best_iteration": int(booster.best_iteration) + 1, "seconds": round(time.perf_counter() - started, 1)}
    for f in (folds if folds is not None else range(FOLDS)):
        train = fold != f
        es = es_all[train]
        t0 = time.perf_counter()
        xb = None
        if use_xgb:
            xb = _xgb_fit(x[train], y[train], es, features, device)
            xb.save_model(str(STACK / f"xgb_fold{f}.json"))
        t1 = time.perf_counter()
        record: dict = {}
        if not VARIANT.get("use_lgb", True):
            info["folds"][f] = {"rows": int(train.sum()), "xgb_best_iteration": int(xb.best_iteration) + 1 if xb else None,
                                "xgb_seconds": round(t1 - t0, 1)}
            print(json.dumps({f: info["folds"][f]}), flush=True)
            continue
        lb = train_model(x[train][~es], y[train][~es], x[train][es], y[train][es], config.model,
                         feature_names=features, record=record)
        lb.save_model(str(STACK / f"lgb_fold{f}.txt"), num_iteration=lb.best_iteration)
        info["folds"][f] = {"rows": int(train.sum()), "xgb_best_iteration": int(xb.best_iteration) + 1 if xb else None,
                            "xgb_seconds": round(t1 - t0, 1), "lgb_best_iteration": int(lb.best_iteration),
                            "lgb_rounds_run": int(record.get("last_iteration", 0)),
                            "lgb_seconds": round(time.perf_counter() - t1, 1)}
        print(json.dumps({f: info["folds"][f]}), flush=True)
    info["peak_ram_gb"] = _vm_gb("VmHWM")
    tag = ("" if folds is None else "_folds" + "".join(map(str, folds))) + ("" if VARIANT.get("use_lgb", True) else "_xgb") + ("" if VARIANT.get("use_xgb", True) else "_lgb")
    (STACK / f"stage1_train{tag}.json").write_text(json.dumps(info, indent=2))
    return info


def _read_all(part: Path, config, features: list[str], extra_sides: list[str]) -> pd.DataFrame:
    stored = [f for f in features if f in pq.read_schema(part).names]
    frame = pq.read_table(part, columns=["source1_entity_id", "target_id", "source", *stored]).to_pandas()
    for side in extra_sides:
        s = pq.read_table(side_dir(config, side) / part.name).to_pandas()
        if len(s) != len(frame):
            raise ValueError(f"{side}/{part.name} misaligned")
        for column in s.columns:
            frame[column] = s[column].to_numpy()
    return frame


def stage1_predict(device: str = "cuda") -> dict:
    import xgboost as xgb

    config = _config()
    _, sample = _sample(config)
    features = feature_set(config, VARIANT["groups"])
    use_xgb = VARIANT.get("use_xgb", True)
    fold_avg = VARIANT.get("external") == "fold_avg"
    lgb_folds = [lgb.Booster(model_file=str(STACK / f"lgb_fold{f}.txt")) for f in range(FOLDS)]
    lgb_full = None if fold_avg else lgb.Booster(model_file=str(STAGE1_REFERENCE / "model.txt"))
    xgb_full, xgb_folds = None, []
    if use_xgb:
        if not fold_avg:
            xgb_full = xgb.Booster(); xgb_full.load_model(str(STACK / "xgb_full.json")); xgb_full.set_param({"device": device})
        for f in range(FOLDS):
            b = xgb.Booster(); b.load_model(str(STACK / f"xgb_fold{f}.json")); b.set_param({"device": device}); xgb_folds.append(b)
    out = side_dir(config, _side("stage1"))
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for part in _files(config):
        frame = _read_all(part, config, features, sides_for(VARIANT["groups"]))
        x = frame[features].to_numpy(np.float32)
        in_sample = frame["source1_entity_id"].isin(sample).to_numpy()
        fold = np.full(len(frame), -1)
        fold[in_sample] = fold_of(frame.loc[in_sample, "source1_entity_id"])
        p_lgb = np.empty(len(frame), np.float32)
        p_xgb = np.empty(len(frame), np.float32)
        ext = ~in_sample
        if ext.any():
            if fold_avg:  # non-sample S1s: average of the fold models (none trained on them)
                p_lgb[ext] = np.mean([b.predict(x[ext], num_threads=48) for b in lgb_folds], axis=0)
                p_xgb[ext] = np.mean([b.inplace_predict(x[ext]) for b in xgb_folds], axis=0) if use_xgb else np.nan
            else:
                p_lgb[ext] = lgb_full.predict(x[ext], num_threads=48)
                p_xgb[ext] = xgb_full.inplace_predict(x[ext]) if use_xgb else np.nan
        for f in range(FOLDS):
            m = fold == f
            if m.any():
                p_lgb[m] = lgb_folds[f].predict(x[m], num_threads=48)
                p_xgb[m] = xgb_folds[f].inplace_predict(x[m]) if use_xgb else np.nan
        pq.write_table(pa.table({"p_lgb": p_lgb, "p_xgb": p_xgb, "oof": in_sample}), out / part.name, compression="zstd")
        print(f"[stage1] {part.name}: {len(frame):,} rows ({in_sample.sum():,} OOF) {time.perf_counter() - started:.0f}s", flush=True)
        del frame, x
        gc.collect()
    info = {"seconds": round(time.perf_counter() - started, 1)}
    (STACK / "stage1_predict.json").write_text(json.dumps(info, indent=2))
    return info


def _group_best_second(codes: np.ndarray, values: np.ndarray):
    v = values.astype(np.float32)
    order = np.lexsort((-v, codes))
    c_sorted, v_sorted = codes[order], v[order]
    start = np.r_[0, np.flatnonzero(np.diff(c_sorted)) + 1]
    size = np.diff(np.r_[start, len(order)])
    pos = np.arange(len(order)) - np.repeat(start, size)
    best = np.repeat(v_sorted[start], size)
    second = np.repeat(np.where(size > 1, v_sorted[np.minimum(start + 1, len(order) - 1)], 0.0), size)
    b, s, r = (np.empty(len(order), np.float32) for _ in range(3))
    b[order], s[order], r[order] = best, second, pos + 1
    return b, s, r


def stage2_features() -> dict:
    config = _config()
    parts = _files(config)
    keys = pa.concat_tables([pq.read_table(p, columns=["source1_entity_id", "target_id", "source"]) for p in parts]).to_pandas()
    s1 = pa.concat_tables([pq.read_table(side_dir(config, _stage1_side()) / p.name) for p in parts]).to_pandas()
    sizes = [pq.read_metadata(p).num_rows for p in parts]
    pl, px = s1["p_lgb"].to_numpy(np.float32), s1["p_xgb"].to_numpy(np.float32)
    pm = 0.5 * (pl + px) if VARIANT.get("use_xgb", True) else pl  # LightGBM-only variant: "mean" = LightGBM
    t_codes = pd.factorize(keys["target_id"])[0]
    s_codes = pd.factorize(keys["source1_entity_id"])[0]
    feat = {"p_lgb": pl, "p_xgb": px, "p_diff": pl - px, "p_mean": pm, "p_min": np.minimum(pl, px), "p_max": np.maximum(pl, px)}
    b, s, r = _group_best_second(t_codes, pl); feat.update(t_best_lgb=b, t_second_lgb=s, t_margin_lgb=b - s, t_rank_lgb=r)
    b, s, _ = _group_best_second(t_codes, px); feat.update(t_best_xgb=b, t_second_xgb=s, t_margin_xgb=b - s)
    b, s, _ = _group_best_second(t_codes, pm); feat.update(t_best_mean=b, t_second_mean=s, t_margin_mean=b - s, t_gap_mean=pm - b)
    feat["t_n_above_0_5"] = np.bincount(t_codes, weights=(pm >= 0.5))[t_codes].astype(np.float32)
    b, s, r = _group_best_second(s_codes, pm); feat.update(s_best_mean=b, s_second_mean=s, s_margin_mean=b - s, s_gap_mean=pm - b, s_rank_mean=r)
    for thr, name in ((0.5, "s_n_above_0_5"), (0.8, "s_n_above_0_8"), (0.95, "s_n_above_0_95")):
        feat[name] = np.bincount(s_codes, weights=(pm >= thr))[s_codes].astype(np.float32)
    # siblings = the S1's other candidates
    feat["s_sibling_max"] = np.where(pm >= b, s, b).astype(np.float32)
    conf = pm >= 0.5
    n_conf = np.bincount(s_codes, weights=conf)[s_codes]
    sum_conf = np.bincount(s_codes, weights=np.where(conf, pm, 0.0))[s_codes]
    feat["s_sibling_mean_conf"] = np.where(n_conf - conf > 0, (sum_conf - np.where(conf, pm, 0.0)) / np.maximum(n_conf - conf, 1), 0.0).astype(np.float32)
    src = keys["source"].to_numpy()
    has2 = np.bincount(s_codes, weights=conf & (src == 2))[s_codes] > 0
    has3 = np.bincount(s_codes, weights=conf & (src == 3))[s_codes] > 0
    feat["s_sources_confident"] = (has2.astype(np.int8) + has3.astype(np.int8)).astype(np.float32)
    table = pd.DataFrame({k: feat[k].astype(np.float32) for k in stage2_columns()})
    out = side_dir(config, _side("stage2feat"))
    out.mkdir(parents=True, exist_ok=True)
    offset = 0
    for part, n in zip(parts, sizes):
        pq.write_table(pa.Table.from_pandas(table.iloc[offset:offset + n], preserve_index=False), out / part.name, compression="zstd")
        offset += n
    info = {"rows": int(len(table))}
    (STACK / "stage2_features.json").write_text(json.dumps(info))
    return info


def stage2_train() -> dict:
    """Stage-2 LightGBM on OOF-derived features: 3 fold models (OOF scores for the sample)
    and one full-sample model (scores for all other S1s)."""

    config = _config()
    manifest, sample = _sample(config)
    extra = VARIANT.get("extra_features", [])
    features = [*feature_set(config, VARIANT["groups"]), *stage2_columns(), *extra]
    stored = [f for f in features if f not in SIDE_FEATURES and f not in STAGE2_EXTRA and f not in extra]
    s2feat = "stage2feat" + VARIANT.get("stage2feat_suffix", VARIANT["suffix"])
    s2_sides = [*sides_for(VARIANT["groups"]), s2feat, *VARIANT.get("extra_sides", [])]
    rows = load(config, sample, ["source1_entity_id", "label", *stored], s2_sides)
    x = rows[features].to_numpy(np.float32)
    y = rows["label"].to_numpy(np.int8)
    fold = fold_of(rows["source1_entity_id"])
    es_all = _entity_hash_fraction(rows["source1_entity_id"], config.split.seed) < config.model.early_stopping_fraction
    del rows
    gc.collect()
    info = {"features": features, "folds": {}}
    t0 = time.perf_counter()
    record: dict = {}
    full = train_model(x[~es_all], y[~es_all], x[es_all], y[es_all], config.model, feature_names=features, record=record)
    full.save_model(str(STACK / "stage2_full.txt"), num_iteration=full.best_iteration)
    info["full"] = {"best_iteration": int(full.best_iteration), "rounds_run": int(record.get("last_iteration", 0)),
                    "rows": int(len(y)), "seconds": round(time.perf_counter() - t0, 1)}
    single = VARIANT.get("external") == "fold_avg" or VARIANT.get("stage2_single", False)  # no Stage-2 folds (DEC-032)
    for f in ([] if single else range(FOLDS)):
        train = fold != f
        es = es_all[train]
        t0 = time.perf_counter()
        model = train_model(x[train][~es], y[train][~es], x[train][es], y[train][es], config.model, feature_names=features, record={})
        model.save_model(str(STACK / f"stage2_fold{f}.txt"), num_iteration=model.best_iteration)
        info["folds"][f] = {"best_iteration": int(model.best_iteration), "seconds": round(time.perf_counter() - t0, 1)}
        print(json.dumps({f: info["folds"][f]}), flush=True)
    del x, y
    gc.collect()
    # score every pair (OOF for the sample, full model otherwise)
    models = [] if single else [lgb.Booster(model_file=str(STACK / f"stage2_fold{f}.txt")) for f in range(FOLDS)]
    full = lgb.Booster(model_file=str(STACK / "stage2_full.txt"))
    out = side_dir(config, _side("stage2"))
    out.mkdir(parents=True, exist_ok=True)
    for part in _files(config):
        frame = _read_all(part, config, features, s2_sides)
        xx = frame[features].to_numpy(np.float32)
        in_sample = frame["source1_entity_id"].isin(sample).to_numpy()
        p = np.full(len(frame), np.nan, np.float32)  # sample rows stay NaN when Stage-2 has no folds
        if (~in_sample).any():
            p[~in_sample] = full.predict(xx[~in_sample], num_threads=48)
        fold_rows = np.full(len(frame), -1)
        fold_rows[in_sample] = fold_of(frame.loc[in_sample, "source1_entity_id"])
        for f, model in enumerate(models):
            m = fold_rows == f
            if m.any():
                p[m] = model.predict(xx[m], num_threads=48)
        pq.write_table(pa.table({"p_stage2": p, "oof": in_sample}), out / part.name, compression="zstd")
        del frame, xx
        gc.collect()
    info["peak_ram_gb"] = _vm_gb("VmHWM")
    (STACK / "stage2_train.json").write_text(json.dumps(info, indent=2))
    return info


def _legacy_frame(config, sides: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest, _ = _manifest_v2(config)
    legacy = role_ids(manifest, ROLE_LEGACY_DEV)
    frame = load(config, legacy, META, sides)
    return frame, _universe(config, legacy)


def evaluate() -> dict:
    """LEGACY_DEV_V1: Stage-1 LightGBM (C1B), Stage-1 XGBoost (full-sample), their mean, Stage-2."""

    from .conflict_study import paired_bootstrap

    config = _config()
    frame, universe = _legacy_frame(config, [_stage1_side(), _side("stage2")])
    frame["p_mean"] = 0.5 * (frame["p_lgb"] + frame["p_xgb"])
    country = universe["country"].to_numpy()
    results, per_s1 = {}, {}
    for name, column in (("stage1_lgb", "p_lgb"), ("stage1_xgb", "p_xgb"), ("stage1_mean", "p_mean"), ("stage2", "p_stage2")):
        v = frame.rename(columns={column: "score"})[["source1_entity_id", "target_id", "label", "score"]]
        validation, sweep = evaluate_validation(v, universe, config)
        results[name] = validation
        per_s1[name] = _per_s1_f(universe, v, v["score"].to_numpy() >= validation["threshold"])
        sweep.to_csv(STACK / f"sweep_{name}.csv", index=False)
    comparisons = {}
    for a, b in (("stage1_lgb", "stage2"), ("stage1_lgb", "stage1_xgb"), ("stage1_lgb", "stage1_mean"), ("stage1_mean", "stage2")):
        d = per_s1[b] - per_s1[a]
        comparisons[f"{b} - {a}"] = {"delta": float(d.mean()), "ci95": paired_bootstrap(d, 10_000, 2026 + 83)["ci95"],
                                     "india": float(d[country == "India"].mean()), "us": float(d[country == "US"].mean()),
                                     "singleton": float(d[(universe["n_true"] == 0).to_numpy()].mean())}
    # pair-level disagreement stage1 LGB vs stage2 at their thresholds
    label = frame["label"].to_numpy().astype(bool)
    ok1 = (frame["p_lgb"].to_numpy() >= results["stage1_lgb"]["threshold"]) == label
    ok2 = (frame["p_stage2"].to_numpy() >= results["stage2"]["threshold"]) == label
    okx = (frame["p_xgb"].to_numpy() >= results["stage1_xgb"]["threshold"]) == label
    disagreement = {"STAGE1_CORRECT_STAGE2_WRONG": int((ok1 & ~ok2).sum()), "STAGE2_CORRECT_STAGE1_WRONG": int((ok2 & ~ok1).sum()),
                    "BOTH_WRONG": int((~ok1 & ~ok2).sum()),
                    "LGB_CORRECT_XGB_WRONG": int((ok1 & ~okx).sum()), "XGB_CORRECT_LGB_WRONG": int((okx & ~ok1).sum())}
    fixed = frame[ok2 & ~ok1]
    disagreement["stage2_fixes_false_positives"] = int((fixed["label"] == 0).sum())
    disagreement["stage2_fixes_false_negatives"] = int((fixed["label"] == 1).sum())
    report = {"metrics": {k: {"threshold": v["threshold"], **{m: v["at_tuned_threshold"][m] for m in
                              ("macro_f0_5", "macro_precision", "macro_recall", "pair_precision", "pair_recall", "singleton_accuracy")},
                              "cross_fitted": v["cross_fitted"]["macro_f0_5"], "by_country": v["macro_f0_5_by_country"]}
                          for k, v in results.items()},
              "comparisons": comparisons, "disagreement": disagreement}
    (STACK / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["stage1-train", "stage1-predict", "stage2-features", "stage2-train", "evaluate"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--variant", default="v1", choices=sorted(VARIANTS))
    parser.add_argument("--folds", type=int, nargs="*", default=None)
    parser.add_argument("--lgb-threads", type=int, default=None)
    parser.add_argument("--no-xgb", action="store_true")
    parser.add_argument("--no-lgb", action="store_true", help="stage1-train: XGBoost folds only")
    args = parser.parse_args()
    set_variant(args.variant)
    if args.no_xgb:
        VARIANT["use_xgb"] = False
    if args.no_lgb:
        VARIANT["use_lgb"] = False
    {"stage1-train": lambda: stage1_train(args.device, args.folds, args.lgb_threads), "stage1-predict": lambda: stage1_predict(args.device),
     "stage2-features": stage2_features, "stage2-train": stage2_train, "evaluate": evaluate}[args.command]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
