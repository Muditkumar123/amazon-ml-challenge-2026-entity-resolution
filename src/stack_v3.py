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
    parser.add_argument("command", choices=["stage1-train", "stage1-predict", "stage2-features", "ce-hardset", "ce-train",
                                            "ce-side", "stage2-train", "calibrate", "evaluate",
                                            "ce-loco-hardset", "ce-loco-train", "ce-loco-side"])
    parser.add_argument("--source", default=None)
    parser.add_argument("--groups", nargs="+", default=["base", "retrieval", "competition", "neural"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-train", type=int, default=1_000_000)
    parser.add_argument("--no-ce", action="store_true")
    parser.add_argument("--name", default="stage2")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--threads", type=int, default=21)
    parser.add_argument("--tag", default="stage1")
    args = parser.parse_args()
    if args.command == "stage1-train":
        stage1_train(args.groups, args.folds, args.threads, args.tag)
    elif args.command == "stage1-predict":
        stage1_predict(args.groups, args.tag)
    elif args.command == "stage2-features":
        stage2_features(args.tag)
    elif args.command == "ce-hardset":
        ce_hardset(args.tag)
    elif args.command == "ce-train":
        ce_train(args.fold, args.device, args.n_train)
    elif args.command == "ce-side":
        ce_side(args.tag)
    elif args.command == "stage2-train":
        stage2_train(args.groups, args.threads, args.tag, not args.no_ce, args.name)
    elif args.command == "ce-loco-hardset":
        print(json.dumps(ce_loco_hardset(args.tag)))
    elif args.command == "ce-loco-train":
        print(json.dumps(ce_loco_train(args.source, args.fold, args.device)))
    elif args.command == "ce-loco-side":
        print(json.dumps(ce_loco_side(args.source)))
    elif args.command == "calibrate":
        print(json.dumps(calibrate(args.name)))
    else:
        evaluate(args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ---- Stage-2 collective features (LightGBM-only; XGBoost dropped, DEC-038) ----------------------

S2_COLUMNS = ["p_lgb", "t_best_lgb", "t_second_lgb", "t_margin_lgb", "t_rank_lgb", "t_gap_mean", "t_n_above_0_5",
              "s_best_mean", "s_second_mean", "s_margin_mean", "s_gap_mean", "s_rank_mean", "s_n_above_0_5",
              "s_n_above_0_8", "s_n_above_0_95", "s_sibling_max", "s_sibling_mean_conf", "s_sources_confident"]


def stage2_features(tag: str = "stage1") -> dict:
    from .stacking import _group_best_second

    config = _config()
    parts = _files(config)
    sizes = [pq.read_metadata(p).num_rows for p in parts]
    keys = pa.concat_tables([pq.read_table(p, columns=["source1_entity_id", "target_id", "source"]) for p in parts]).to_pandas()
    pl = pa.concat_tables([pq.read_table(side_dir(config, f"{tag}_v3") / p.name, columns=["p_lgb"]) for p in parts])["p_lgb"].to_numpy()
    t_codes = pd.factorize(keys["target_id"])[0]
    s_codes = pd.factorize(keys["source1_entity_id"])[0]
    src = keys["source"].to_numpy()
    del keys
    f = {"p_lgb": pl}
    b, s, r = _group_best_second(t_codes, pl)
    f.update(t_best_lgb=b, t_second_lgb=s, t_margin_lgb=b - s, t_rank_lgb=r, t_gap_mean=pl - b)
    f["t_n_above_0_5"] = np.bincount(t_codes, weights=(pl >= 0.5))[t_codes].astype(np.float32)
    b, s, r = _group_best_second(s_codes, pl)
    f.update(s_best_mean=b, s_second_mean=s, s_margin_mean=b - s, s_gap_mean=pl - b, s_rank_mean=r)
    for thr, name in ((0.5, "s_n_above_0_5"), (0.8, "s_n_above_0_8"), (0.95, "s_n_above_0_95")):
        f[name] = np.bincount(s_codes, weights=(pl >= thr))[s_codes].astype(np.float32)
    f["s_sibling_max"] = np.where(pl >= b, s, b).astype(np.float32)
    conf = pl >= 0.5
    n_conf = np.bincount(s_codes, weights=conf)[s_codes]
    sum_conf = np.bincount(s_codes, weights=np.where(conf, pl, 0.0))[s_codes]
    f["s_sibling_mean_conf"] = np.where(n_conf - conf > 0, (sum_conf - np.where(conf, pl, 0.0)) / np.maximum(n_conf - conf, 1), 0.0)
    has2 = np.bincount(s_codes, weights=conf & (src == 2))[s_codes] > 0
    has3 = np.bincount(s_codes, weights=conf & (src == 3))[s_codes] > 0
    f["s_sources_confident"] = has2.astype(np.float32) + has3.astype(np.float32)
    table = pd.DataFrame({k: np.asarray(f[k], np.float32) for k in S2_COLUMNS})
    out = side_dir(config, f"{tag}_s2feat_v3")
    out.mkdir(parents=True, exist_ok=True)
    offset = 0
    for part, n in zip(parts, sizes):
        pq.write_table(pa.Table.from_pandas(table.iloc[offset:offset + n], preserve_index=False), out / part.name, compression="zstd")
        offset += n
    return {"rows": int(len(table))}


# ---- full-scale hard-pair cross-encoder --------------------------------------------------------

CE_DIR = OUT / "CE"


def ce_hardset(tag: str = "stage1") -> dict:
    from .cross_encoder import _text
    from .preprocessing import load_normalized
    from .split import ROLE_LEGACY_DEV, role_ids

    config = _config()
    manifest, _ = _manifest_v2(config)
    CE_DIR.mkdir(parents=True, exist_ok=True)
    groups = {"fit": fit_sample_ids(manifest, None), "legacy": role_ids(manifest, ROLE_LEGACY_DEV)}
    raw_q = load_normalized("train", 1, config.paths, columns=["entity_id", "name_raw", "addr_raw"]).set_index("entity_id")
    raw_t = pd.concat([load_normalized("train", s, config.paths, columns=["entity_id", "name_raw", "addr_raw"]) for s in (2, 3)]).set_index("entity_id")
    info = {}
    for name, ids in groups.items():
        value_set = pa.array(sorted(ids), type=pa.string())
        frames = []
        for part in _files(config):
            t = pq.read_table(part, columns=["source1_entity_id", "target_id", "label", "name_nonlatin_q", "name_nonlatin_d", "ntok_d_addr_word"])
            s1 = pq.read_table(side_dir(config, f"{tag}_v3") / part.name, columns=["p_lgb"])
            s2 = pq.read_table(side_dir(config, f"{tag}_s2feat_v3") / part.name, columns=["t_margin_lgb"])
            mask = pc.is_in(t["source1_entity_id"], value_set=value_set)
            t, s1, s2 = t.filter(mask).to_pandas(), s1.filter(mask).to_pandas(), s2.filter(mask).to_pandas()
            p = s1["p_lgb"].to_numpy()
            hard = (((p >= 0.01) & (p <= 0.99)) | ((s2["t_margin_lgb"].to_numpy() < 0.1) & (p >= 0.005))
                    | (((t["name_nonlatin_q"] != t["name_nonlatin_d"]).to_numpy() | (t["ntok_d_addr_word"].to_numpy() <= 2)) & (p >= 0.005)))
            h = t.loc[hard, ["source1_entity_id", "target_id", "label"]].reset_index(drop=True)
            h["p_lgb"] = p[hard]
            frames.append(h)
        h = pd.concat(frames, ignore_index=True)
        q, d = raw_q.loc[h["source1_entity_id"]], raw_t.loc[h["target_id"]]
        h["text_q"] = _text(q["name_raw"].reset_index(drop=True), q["addr_raw"].reset_index(drop=True), "S1")
        h["text_d"] = _text(d["name_raw"].reset_index(drop=True), d["addr_raw"].reset_index(drop=True), "TARGET")
        h["fold"] = np.clip((_entity_hash_fraction(h["source1_entity_id"], FOLD_SEED) * FOLDS).astype(np.int64), 0, FOLDS - 1) if name == "fit" else -1
        h.to_parquet(CE_DIR / f"hardset_{name}.parquet", index=False)
        info[name] = {"pairs": int(len(h)), "positives": int(h["label"].sum())}
    (CE_DIR / "hardset.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)
    return info


def ce_train(fold: int, device: str, n_train: int = 1_000_000, batch: int = 32, lr: float = 2e-5) -> dict:
    import math

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from .cross_encoder import MAX_LEN, MODEL_ID, REVISION, _batches

    torch.manual_seed(2026 + fold)
    data = pd.read_parquet(CE_DIR / "hardset_fit.parquet")
    train = data[data["fold"] != fold]
    if len(train) > n_train:
        train = train.sample(n=n_train, random_state=2026 + fold)
    train = train.reset_index(drop=True)
    held = data[data["fold"] == fold].reset_index(drop=True)
    legacy = pd.read_parquet(CE_DIR / "hardset_legacy.parquet")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, revision=REVISION, num_labels=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = math.ceil(len(train) / batch)
    warm = int(0.05 * steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / max(warm, 1)) * max(0.0, (steps - s) / max(steps - warm, 1)))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    started = time.perf_counter()
    model.train()
    for step, (enc, rows) in enumerate(_batches(train, tok, batch, shuffle=True, seed=2026 + fold), 1):
        enc = {k: v.to(device) for k, v in enc.items()}
        y = torch.tensor(rows["label"].to_numpy(np.float32), device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc).logits.squeeze(-1)
        loss = loss_fn(logits.float(), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        if step % 2000 == 0:
            print(f"[ce-v3 fold {fold}] step {step}/{steps} loss {loss.item():.4f} {time.perf_counter() - started:.0f}s", flush=True)
    train_seconds = time.perf_counter() - started
    model.eval()
    model_dir = CE_DIR / f"model_fold{fold}"
    model.save_pretrained(model_dir)
    tok.save_pretrained(model_dir)

    def predict(frame):
        out = []
        with torch.no_grad():
            for enc, _ in _batches(frame, tok, 512, shuffle=False):
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out.append(torch.sigmoid(model(**enc).logits.squeeze(-1).float()).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    t0 = time.perf_counter()
    held["ce"] = predict(held)
    legacy["ce"] = predict(legacy)
    held[["source1_entity_id", "target_id", "ce"]].to_parquet(CE_DIR / f"oof_fold{fold}.parquet", index=False)
    legacy[["source1_entity_id", "target_id", "ce"]].to_parquet(CE_DIR / f"legacy_fold{fold}.parquet", index=False)
    info = {"fold": fold, "train_pairs": int(len(train)), "train_positives": int(train["label"].sum()), "steps": steps,
            "train_seconds": round(train_seconds, 1), "predict_seconds": round(time.perf_counter() - t0, 1),
            "held_pairs": int(len(held)), "legacy_pairs": int(len(legacy)), "model_dir": str(model_dir.relative_to(ROOT)),
            "gpu_peak_gb": round(torch.cuda.max_memory_allocated(device) / 1024**3, 2), "model": MODEL_ID, "revision": REVISION}
    (CE_DIR / f"train_fold{fold}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)
    return info


def ce_side(tag: str = "stage1") -> dict:
    config = _config()
    oof = pd.concat([pd.read_parquet(CE_DIR / f"oof_fold{f}.parquet") for f in range(FOLDS)])
    leg = [pd.read_parquet(CE_DIR / f"legacy_fold{f}.parquet") for f in range(FOLDS)]
    legacy = leg[0][["source1_entity_id", "target_id"]].copy()
    legacy["ce"] = np.mean([x["ce"].to_numpy() for x in leg], axis=0)
    scores = pd.concat([oof, legacy]).set_index(["source1_entity_id", "target_id"])["ce"]
    out = side_dir(config, "ce_v3")
    out.mkdir(parents=True, exist_ok=True)
    for part in _files(config):
        keys = pq.read_table(part, columns=["source1_entity_id", "target_id"]).to_pandas()
        pl = pq.read_table(side_dir(config, f"{tag}_v3") / part.name, columns=["p_lgb"])["p_lgb"].to_numpy()
        ce = scores.reindex(pd.MultiIndex.from_frame(keys)).to_numpy(np.float32)
        pq.write_table(pa.table({"ce_score": ce, "ce_vs_lgb": (ce - pl).astype(np.float32)}), out / part.name, compression="zstd")
    return {"rows_with_ce": int(scores.shape[0])}


# ---- Stage-2 (3-fold cross-fit on FIT) -----------------------------------------------------------

def stage2_spec(config, groups: list[str], tag: str = "stage1", use_ce: bool = True):
    spec = group_columns(config, groups) + [(f"{tag}_s2feat_v3", list(S2_COLUMNS))]
    if use_ce:
        spec.append(("ce_v3", ["ce_score", "ce_vs_lgb"]))
    return spec


def stage2_train(groups: list[str], threads: int, tag: str = "stage1", use_ce: bool = True, name: str = "stage2") -> dict:
    from .train import _recorder

    config = _config()
    config.model.params["num_threads"] = threads
    manifest, _ = _manifest_v2(config)
    fit_ids = fit_sample_ids(manifest, None)
    spec = stage2_spec(config, groups, tag, use_ce)
    features = feature_names(spec)
    X, y, es_frac, fold_frac = load_matrix(config, fit_ids, spec)
    fold = np.clip((fold_frac * FOLDS).astype(np.int64), 0, FOLDS - 1)
    es = es_frac < config.model.early_stopping_fraction
    params = dict(config.model.params)
    params.setdefault("metric", ["binary_logloss", "auc"])
    full = lgb.Dataset(X, label=y, feature_name=features, params=params, free_raw_data=True)
    full.construct()
    del X
    gc.collect()
    info = {"features": features, "rows": int(len(y)), "folds": {}}
    for f in range(FOLDS):
        record: dict = {}
        t1 = time.perf_counter()
        booster = lgb.train(params, full.subset(np.flatnonzero((fold != f) & ~es)), num_boost_round=config.model.num_boost_round,
                            valid_sets=[full.subset(np.flatnonzero((fold != f) & es))], valid_names=["early_stopping"],
                            callbacks=[lgb.early_stopping(config.model.early_stopping_rounds, verbose=False), lgb.log_evaluation(200), _recorder(record)])
        booster.save_model(str(OUT / f"{name}_fold{f}.txt"), num_iteration=booster.best_iteration)
        info["folds"][f] = {"best_iteration": int(booster.best_iteration), "rounds_run": int(record.get("last_iteration", 0)),
                            "seconds": round(time.perf_counter() - t1, 1)}
        print(json.dumps({f: info["folds"][f]}), flush=True)
    del full
    gc.collect()
    models = [lgb.Booster(model_file=str(OUT / f"{name}_fold{f}.txt")) for f in range(FOLDS)]
    out = side_dir(config, f"{name}_v3")
    out.mkdir(parents=True, exist_ok=True)
    value_set = pa.array(sorted(fit_ids), type=pa.string())
    for part in _files(config):
        ids = pq.read_table(part, columns=["source1_entity_id"])["source1_entity_id"]
        in_fit = pc.is_in(ids, value_set=value_set).to_numpy(zero_copy_only=False)
        cols = []
        for side, names in spec:
            table = pq.read_table(part if side is None else side_dir(config, side) / part.name, columns=names)
            cols += [table[c].to_numpy(zero_copy_only=False) for c in names]
        Xp = np.column_stack(cols).astype(np.float32)
        fp = np.clip((_entity_hash_fraction(ids.to_pandas(), FOLD_SEED) * FOLDS).astype(np.int64), 0, FOLDS - 1)
        p = np.empty(len(Xp), np.float32)
        if (~in_fit).any():
            p[~in_fit] = np.mean([m.predict(Xp[~in_fit], num_threads=48) for m in models], axis=0)
        for f in range(FOLDS):
            sel = in_fit & (fp == f)
            if sel.any():
                p[sel] = models[f].predict(Xp[sel], num_threads=48)
        pq.write_table(pa.table({"p_stage2": p, "oof": in_fit}), out / part.name, compression="zstd")
    info["peak_ram_gb"] = _vm_gb("VmHWM")
    (OUT / f"{name}_train.json").write_text(json.dumps(info, indent=2))
    return info


# ---- calibration + decoding + evaluation on LEGACY_DEV_V1 ------------------------------------

def _rows(config, ids: set[str], sides: list[tuple[str, list[str]]], extra_main: list[str]):
    value_set = pa.array(sorted(ids), type=pa.string())
    frames = []
    for part in _files(config):
        t = pq.read_table(part, columns=["source1_entity_id", "target_id", "label", *extra_main])
        mask = pc.is_in(t["source1_entity_id"], value_set=value_set)
        f = t.filter(mask).to_pandas()
        for side, cols in sides:
            s = pq.read_table(side_dir(config, side) / part.name, columns=cols).filter(mask).to_pandas()
            for c in cols:
                f[c] = s[c].to_numpy()
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def calibrate(name: str = "stage2", sample: int = 6_000_000) -> dict:
    """Fit isotonic and Platt on FIT OOF Stage-2 scores (entity-disjoint from LEGACY)."""

    import pickle

    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    config = _config()
    parts = _files(config)
    p, y = [], []
    for part in parts:
        s = pq.read_table(side_dir(config, f"{name}_v3") / part.name).to_pandas()
        lab = pq.read_table(part, columns=["label"])["label"].to_numpy()
        m = s["oof"].to_numpy()
        p.append(s["p_stage2"].to_numpy()[m]); y.append(lab[m])
    p, y = np.concatenate(p), np.concatenate(y)
    rng = np.random.default_rng(2026)
    idx = rng.choice(len(p), size=min(sample, len(p)), replace=False)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p[idx], y[idx])
    logit = np.log(np.clip(p[idx], 1e-6, 1 - 1e-6) / (1 - np.clip(p[idx], 1e-6, 1 - 1e-6))).reshape(-1, 1)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y[idx])
    with open(OUT / f"{name}_calibrators.pkl", "wb") as handle:
        pickle.dump({"isotonic": iso, "platt": platt}, handle)
    info = {"fit_rows": int(len(idx)), "fit_positive_rate": float(y[idx].mean()),
            "platt_coef": float(platt.coef_[0, 0]), "platt_intercept": float(platt.intercept_[0])}
    (OUT / f"{name}_calibration.json").write_text(json.dumps(info, indent=2))
    return info


def apply_calibration(p: np.ndarray, name: str = "stage2") -> dict[str, np.ndarray]:
    import pickle

    with open(OUT / f"{name}_calibrators.pkl", "rb") as handle:
        cal = pickle.load(handle)
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    return {"raw": p.astype(np.float64), "isotonic": cal["isotonic"].predict(p),
            "platt": cal["platt"].predict_proba(logit)[:, 1]}


def evaluate(name: str = "stage2", reps: int = 10_000) -> dict:
    from .conflict_study import paired_bootstrap
    from .decoder import expected_f_decode
    from .experiment import evaluate_validation
    from .ladder import _per_s1_f, _universe
    from .metrics import evaluate_entity_level
    from .split import ROLE_LEGACY_DEV, role_ids

    config = _config()
    manifest, _ = _manifest_v2(config)
    legacy = role_ids(manifest, ROLE_LEGACY_DEV)
    universe = _universe(config, legacy)
    frame = _rows(config, legacy, [(f"{name}_v3", ["p_stage2"])], ["name_nonlatin_q", "name_nonlatin_d", "addr_missing_d"])
    s1_index = pd.Index(universe["source1_entity_id"]).get_indexer(frame["source1_entity_id"])
    label = frame["label"].to_numpy().astype(bool)
    n_true = universe["n_true"].to_numpy()
    probs = apply_calibration(frame["p_stage2"].to_numpy(), name)
    brier = {k: float(np.mean((v - label) ** 2)) for k, v in probs.items()}
    reliability = {}
    for k, v in probs.items():
        bins = np.clip((v * 10).astype(int), 0, 9)
        reliability[k] = [{"bin": b, "n": int((bins == b).sum()), "mean_p": float(v[bins == b].mean()),
                           "positive_rate": float(label[bins == b].mean())} for b in range(10) if (bins == b).any()]
    results, per_s1 = {}, {}
    for cal, p in probs.items():
        v = frame[["source1_entity_id", "target_id", "label"]].assign(score=p)
        val, _ = evaluate_validation(v, universe, config)
        keep_t = p >= val["threshold"]
        keep_e, k_star = expected_f_decode(s1_index, p, len(universe))
        for dec, keep in (("threshold", keep_t), ("expected_f", keep_e)):
            m = evaluate_entity_level(n_true, s1_index[keep], label[keep])
            results[f"{cal}/{dec}"] = {**{k: m[k] for k in ("macro_f0_5", "macro_precision", "macro_recall", "pair_precision",
                                                             "pair_recall", "singleton_accuracy", "predicted_pairs")},
                                       "mean_pred_per_s1": float(keep.sum() / len(universe)),
                                       "threshold": val["threshold"] if dec == "threshold" else None,
                                       "cross_fitted": val["cross_fitted"]["macro_f0_5"] if dec == "threshold" else None}
            per_s1[f"{cal}/{dec}"] = _per_s1_f(universe, frame, keep)
    country = universe["country"].to_numpy()
    s1_ids = frame["source1_entity_id"]
    seg = {"truth_0": n_true == 0, "truth_1": n_true == 1, "truth_2": n_true == 2, "truth_3plus": n_true >= 3,
           "India": country == "India", "US": country == "US",
           "missing_address_true": universe["source1_entity_id"].isin(set(s1_ids[label & (frame["addr_missing_d"].to_numpy() == 1)])).to_numpy(),
           "indic_latin_true": universe["source1_entity_id"].isin(set(s1_ids[label & (frame["name_nonlatin_q"].to_numpy() != frame["name_nonlatin_d"].to_numpy())])).to_numpy()}
    comparisons = {}
    base = "raw/threshold"
    for key in per_s1:
        if key == base:
            continue
        d = per_s1[key] - per_s1[base]
        comparisons[f"{key} - {base}"] = {"delta": float(d.mean()), "ci95": paired_bootstrap(d, reps, 2026 + 157)["ci95"],
                                          "segments": {s: float(d[m].mean()) for s, m in seg.items()},
                                          "s1_better": int((d > 0).sum()), "s1_worse": int((d < 0).sum())}
    segment_f = {key: {s: float(v[m].mean()) for s, m in seg.items()} for key, v in per_s1.items()}
    report = {"brier": brier, "reliability": reliability, "decoders": results, "segments": segment_f, "comparisons": comparisons}
    (OUT / f"{name}_evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"brier": brier, "decoders": {k: round(v["macro_f0_5"], 5) for k, v in results.items()}}, indent=1), flush=True)
    return report


# ---- Phase 10 LOCO support: source-country-only cross-encoders on the 250k sample -------------

LOCO_DIR = OUT / "CE" / "LOCO"


def ce_loco_hardset(tag: str = "stage1", sample: int = 250_000) -> dict:
    """Hard pairs of the 250k nested sample + LEGACY (same label-free rule, V3 Stage-1 scores)."""

    data = pd.read_parquet(CE_DIR / "hardset_fit.parquet")
    config = _config()
    manifest, _ = _manifest_v2(config)
    ids = fit_sample_ids(manifest, sample)
    country = dict(zip(manifest["source1_entity_id"], manifest["country"]))
    h = data[data["source1_entity_id"].isin(ids)].reset_index(drop=True)
    h["country"] = h["source1_entity_id"].map(country)
    LOCO_DIR.mkdir(parents=True, exist_ok=True)
    h.to_parquet(LOCO_DIR / "hardset_sample.parquet", index=False)
    return {"pairs": int(len(h)), "by_country": h["country"].value_counts().to_dict()}


def ce_loco_train(source: str, fold: int, device: str, batch: int = 32, lr: float = 2e-5) -> dict:
    import math

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from .cross_encoder import MODEL_ID, REVISION, _batches

    torch.manual_seed(3026 + fold)
    data = pd.read_parquet(LOCO_DIR / "hardset_sample.parquet")
    data = data[data["country"] == source].reset_index(drop=True)
    train, held = data[data["fold"] != fold].reset_index(drop=True), data[data["fold"] == fold].reset_index(drop=True)
    legacy = pd.read_parquet(CE_DIR / "hardset_legacy.parquet")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, revision=REVISION, num_labels=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = math.ceil(len(train) / batch)
    warm = int(0.05 * steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / max(warm, 1)) * max(0.0, (steps - s) / max(steps - warm, 1)))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    model.train()
    for enc, rows in _batches(train, tok, batch, shuffle=True, seed=3026 + fold):
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc).logits.squeeze(-1)
        loss = loss_fn(logits.float(), torch.tensor(rows["label"].to_numpy(np.float32), device=device))
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
    model.eval()
    out = LOCO_DIR / source
    out.mkdir(parents=True, exist_ok=True)

    def predict(frame):
        res = []
        with torch.no_grad():
            for enc, _ in _batches(frame, tok, 512, shuffle=False):
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    res.append(torch.sigmoid(model(**enc).logits.squeeze(-1).float()).cpu().numpy())
        return np.concatenate(res) if res else np.zeros(0, np.float32)

    held["ce"] = predict(held)
    legacy["ce"] = predict(legacy)
    held[["source1_entity_id", "target_id", "ce"]].to_parquet(out / f"oof_fold{fold}.parquet", index=False)
    legacy[["source1_entity_id", "target_id", "ce"]].to_parquet(out / f"legacy_fold{fold}.parquet", index=False)
    return {"source": source, "fold": fold, "train_pairs": int(len(train))}


def ce_loco_side(source: str) -> dict:
    config = _config()
    d = LOCO_DIR / source
    oof = pd.concat([pd.read_parquet(d / f"oof_fold{f}.parquet") for f in range(FOLDS)])
    leg = [pd.read_parquet(d / f"legacy_fold{f}.parquet") for f in range(FOLDS)]
    legacy = leg[0][["source1_entity_id", "target_id"]].copy()
    legacy["ce"] = np.mean([x["ce"].to_numpy() for x in leg], axis=0)
    scores = pd.concat([oof, legacy]).set_index(["source1_entity_id", "target_id"])["ce"]
    out = side_dir(config, f"ce_loco_{source}")
    out.mkdir(parents=True, exist_ok=True)
    for part in _files(config):
        keys = pq.read_table(part, columns=["source1_entity_id", "target_id"]).to_pandas()
        pq.write_table(pa.table({"ce_score": scores.reindex(pd.MultiIndex.from_frame(keys)).to_numpy(np.float32)}),
                       out / part.name, compression="zstd")
    return {"source": source}
