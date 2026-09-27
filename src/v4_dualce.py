"""HYB-FULL-V4 (DEC-043): dual cross-encoder + direct-evidence specialist + learned OOF blend on top of
the frozen V3 (ret-v3, 90 features, Stage-1, BGE CE, Stage-2 are NOT rebuilt).

Band: the V3 cross-encoder hard set (label-free rule of stack_v3.ce_hardset; FIT / LEGACY / test).
Rows outside the band keep the frozen V3 Stage-2 score.

A  second cross-encoder cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (Apache-2.0, pinned revision),
   same text representation, same 3 S1 folds, <= 1M hard pairs per fold; OOF on FIT, fold mean on
   LEGACY / test.
B  direct-evidence features (numbers, unit-like tokens, unmatched tokens, raw text agreement,
   conflicts) + a regularized LightGBM specialist, 3-fold S1 OOF on the FIT band.
C  logistic-regression meta blend fitted on FIT OOF band rows only (no LEGACY labels).

    python -m src.v4_dualce minilm-train --fold 0 --device cuda:0      (shootout env)
    python -m src.v4_dualce minilm-test --fold 0 --device cuda:0       (shootout env)
    python -m src.v4_dualce direct-features --part fit|legacy|test
    python -m src.v4_dualce direct-train
    python -m src.v4_dualce blend
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd

from .config import ROOT

V3 = ROOT / "models" / "HYB-FULL-V3"
OUT = ROOT / "models" / "HYB-FULL-V4"
MINILM_ID = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MINILM_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"  # Apache-2.0 at this revision
HARD = {"fit": V3 / "CE" / "hardset_fit.parquet", "legacy": V3 / "CE" / "hardset_legacy.parquet",
        "test": V3 / "CE" / "TEST" / "hardset_test.parquet"}


def _predict(model, tok, frame: pd.DataFrame, device: str, batch: int = 1024) -> np.ndarray:
    """Sigmoid scores, length-sorted batches (order restored)."""

    import torch

    from .cross_encoder import MAX_LEN

    order = np.argsort((frame["text_q"].str.len() + frame["text_d"].str.len()).to_numpy(), kind="stable")
    tq, td = frame["text_q"].to_numpy(object)[order], frame["text_d"].to_numpy(object)[order]
    out = np.empty(len(frame), np.float32)
    with torch.no_grad():
        for s in range(0, len(frame), batch):
            enc = tok(list(tq[s:s + batch]), list(td[s:s + batch]), truncation=True, max_length=MAX_LEN, padding=True,
                      return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out[order[s:s + batch]] = torch.sigmoid(model(**enc).logits.squeeze(-1).float()).cpu().numpy()
    return out


def minilm_train(fold: int, device: str, n_train: int = 1_000_000, batch: int = 32, lr: float = 2e-5) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from .cross_encoder import _batches

    torch.manual_seed(4026 + fold)
    data = pd.read_parquet(HARD["fit"])
    train = data[data["fold"] != fold]
    if len(train) > n_train:
        train = train.sample(n=n_train, random_state=2026 + fold)  # same sample as the V3 BGE fold
    train = train.reset_index(drop=True)
    held = data[data["fold"] == fold].reset_index(drop=True)
    legacy = pd.read_parquet(HARD["legacy"])
    tok = AutoTokenizer.from_pretrained(MINILM_ID, revision=MINILM_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MINILM_ID, revision=MINILM_REVISION, num_labels=1).to(device)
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
        if step % 2000 == 0 or step == 200:
            el = time.perf_counter() - started
            print(f"[minilm fold {fold}] step {step}/{steps} loss {loss.item():.4f} {el:.0f}s ETA {el / step * (steps - step):.0f}s", flush=True)
    train_seconds = time.perf_counter() - started
    model.eval()
    d = OUT / "MINILM" / f"model_fold{fold}"
    model.save_pretrained(d)
    tok.save_pretrained(d)
    t0 = time.perf_counter()
    held["minilm"] = _predict(model, tok, held, device)
    legacy["minilm"] = _predict(model, tok, legacy, device)
    held[["source1_entity_id", "target_id", "minilm"]].to_parquet(OUT / "MINILM" / f"oof_fold{fold}.parquet", index=False)
    legacy[["source1_entity_id", "target_id", "minilm"]].to_parquet(OUT / "MINILM" / f"legacy_fold{fold}.parquet", index=False)
    info = {"fold": fold, "model": MINILM_ID, "revision": MINILM_REVISION, "train_pairs": int(len(train)), "steps": steps,
            "batch": batch, "lr": lr, "train_seconds": round(train_seconds, 1), "predict_seconds": round(time.perf_counter() - t0, 1),
            "held_pairs": int(len(held)), "legacy_pairs": int(len(legacy))}
    (OUT / "MINILM" / f"train_fold{fold}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)
    return info


def minilm_test(fold: int, device: str) -> dict:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    d = OUT / "MINILM" / f"model_fold{fold}"
    tok = AutoTokenizer.from_pretrained(d)
    model = AutoModelForSequenceClassification.from_pretrained(d).to(device).eval()
    h = pd.read_parquet(HARD["test"], columns=["text_q", "text_d"])
    t0 = time.perf_counter()
    pd.DataFrame({"minilm": _predict(model, tok, h, device)}).to_parquet(OUT / "MINILM" / f"test_fold{fold}.parquet", index=False)
    return {"fold": fold, "pairs": int(len(h)), "seconds": round(time.perf_counter() - t0, 1)}


def minilm_loco(source: str, fold: int, device: str, batch: int = 32, lr: float = 2e-5) -> dict:
    """Source-country-only MiniLM on the V3 LOCO hard set (250k nested sample, same rule and folds as
    the V3 source-only BGE LOCO models); OOF on the source sample, fold models on the LEGACY band."""

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from .cross_encoder import _batches

    torch.manual_seed(5026 + fold)
    data = pd.read_parquet(V3 / "CE" / "LOCO" / "hardset_sample.parquet")
    data = data[data["country"] == source].reset_index(drop=True)
    train, held = data[data["fold"] != fold].reset_index(drop=True), data[data["fold"] == fold].reset_index(drop=True)
    legacy = pd.read_parquet(HARD["legacy"])
    tok = AutoTokenizer.from_pretrained(MINILM_ID, revision=MINILM_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MINILM_ID, revision=MINILM_REVISION, num_labels=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = math.ceil(len(train) / batch)
    warm = int(0.05 * steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / max(warm, 1)) * max(0.0, (steps - s) / max(steps - warm, 1)))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    started = time.perf_counter()
    model.train()
    for enc, rows in _batches(train, tok, batch, shuffle=True, seed=5026 + fold):
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc).logits.squeeze(-1)
        loss = loss_fn(logits.float(), torch.tensor(rows["label"].to_numpy(np.float32), device=device))
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
    model.eval()
    out = OUT / "MINILM" / "LOCO" / source
    out.mkdir(parents=True, exist_ok=True)
    held["minilm"] = _predict(model, tok, held, device)
    legacy["minilm"] = _predict(model, tok, legacy, device)
    held[["source1_entity_id", "target_id", "minilm"]].to_parquet(out / f"oof_fold{fold}.parquet", index=False)
    legacy[["source1_entity_id", "target_id", "minilm"]].to_parquet(out / f"legacy_fold{fold}.parquet", index=False)
    return {"source": source, "fold": fold, "train_pairs": int(len(train)), "seconds": round(time.perf_counter() - started, 1)}


# ---- B: direct-evidence features ---------------------------------------------------------------

_NUM = __import__("re").compile(r"\d+[a-z]?")
_TOK = __import__("re").compile(r"[\s,;]+")
_G: dict = {}  # per-process globals for the feature pool (set before fork)


def _parse(name_raw: str, addr_raw: str, name_norm: str, addr_norm: str):
    a = (addr_raw or "").lower()
    nums = _NUM.findall(a)
    raw_toks = [t for t in _TOK.split(a) if t]
    alnum = {t for t in raw_toks if any(c.isdigit() for c in t) and any(c.isalpha() for c in t)}
    alpha_addr = " ".join(t for t in (addr_norm or "").split() if t.isalpha())
    nodigit_addr = " ".join("".join(c for c in t if not c.isdigit()) for t in (addr_norm or "").split()).strip()
    return (nums, alnum, set((name_norm or "").split()), set((addr_norm or "").split()), (name_raw or "").lower().strip(),
            alpha_addr, nodigit_addr, (addr_norm or ""))


def _idf(tokens, idf, default):
    return float(sum(idf.get(t, default) for t in tokens))


def _pair_block(bounds):
    from rapidfuzz import fuzz
    from rapidfuzz.distance import LCSseq

    a, b = bounds
    Q, D, qi, di = _G["Q"], _G["D"], _G["qi"], _G["di"]
    idf_n, idf_a, dn, da = _G["idf_name"], _G["idf_addr"], _G["idf_name_default"], _G["idf_addr_default"]
    out = np.full((b - a, len(DIRECT_FEATURES)), np.nan, np.float32)
    for r, (i, j) in enumerate(zip(qi[a:b], di[a:b])):
        qn, qal, qnt, qat, qraw, qalpha, qnod, qaddr = Q[i]
        dnm, dal, dnt, dat, draw, dalpha, dnod, daddr = D[j]
        o = out[r]
        o[0], o[1] = len(qn) > 0, len(dnm) > 0
        if qn and dnm:
            fq, fd = qn[0], dnm[0]
            iq, jd = int("".join(c for c in fq if c.isdigit())), int("".join(c for c in fd if c.isdigit()))
            o[2] = fq == fd
            o[3] = math.log1p(abs(jd - iq))
            o[4] = math.copysign(math.log1p(abs(jd - iq)), jd - iq)
            o[5] = (iq == jd) and (fq != fd)  # 12 vs 12A, 12A vs 12B
            sq, sd = set(qn), set(dnm)
            o[6] = sq == sd
            o[7] = len(sq ^ sd)
            o[8] = len(sq & sd) / len(sq | sd)
            o[9] = (fq != fd) and not (sq & sd)  # explicit number conflict
            o[10] = (qn[1] == dnm[1]) if len(qn) > 1 and len(dnm) > 1 else np.nan
        o[11], o[12] = len(qn), len(dnm)
        o[13] = (len(qal & dal) / len(qal | dal)) if (qal and dal) else np.nan
        o[14] = bool(qal) != bool(dal)
        uq, ud = qnt - dnt, dnt - qnt
        o[15], o[16] = len(uq), len(ud)
        o[17], o[18] = _idf(uq, idf_n, dn), _idf(ud, idf_n, dn)
        o[19] = 100.0 if not uq and not ud else (fuzz.ratio(" ".join(sorted(uq)), " ".join(sorted(ud))) if uq and ud else 0.0)
        ua, va = qat - dat, dat - qat
        o[20], o[21] = len(ua), len(va)
        o[22], o[23] = _idf(ua, idf_a, da), _idf(va, idf_a, da)
        o[24] = 100.0 if not ua and not va else (fuzz.ratio(" ".join(sorted(ua)), " ".join(sorted(va))) if ua and va else 0.0)
        o[25] = fuzz.ratio(qraw, draw)
        o[26] = fuzz.token_sort_ratio(qalpha, dalpha) if (qalpha and dalpha) else np.nan
        o[27] = fuzz.token_sort_ratio(qnod, dnod) if (qnod and dnod) else np.nan
        o[28] = LCSseq.normalized_similarity(qraw, draw)
        o[29] = LCSseq.normalized_similarity(qaddr, daddr) if (qaddr and daddr) else np.nan
    return out


DIRECT_FEATURES = ["num_q_present", "num_d_present", "num_first_exact", "num_first_absdiff", "num_first_signed",
                   "num_suffix_conflict", "num_set_equal", "num_symdiff", "num_jaccard", "num_conflict", "num_second_exact",
                   "num_count_q", "num_count_d", "unit_token_jaccard", "unit_token_one_side", "name_only_q", "name_only_d",
                   "name_only_q_idf", "name_only_d_idf", "name_unmatched_fuzz", "addr_only_q", "addr_only_d", "addr_only_q_idf",
                   "addr_only_d_idf", "addr_unmatched_fuzz", "name_raw_ratio", "addr_alpha_ratio", "addr_nodigit_ratio",
                   "name_lcs", "addr_lcs"]
CONFLICT_FEATURES = ["cf_name_strong_num_conflict", "cf_addr_strong_name_conflict", "cf_bge_strong_num_conflict",
                     "cf_ce_strong_num_conflict", "cf_stage2_strong_direct_conflict"]
CONTEXT = ["p_lgb", "p_stage2", "ce_score", "name_token_set", "cos_addr_word", "emb_comb_cos"]


def _idf_tables(config):
    from collections import Counter

    from .preprocessing import load_normalized

    t = pd.concat([load_normalized("train", s, config.paths, columns=["name_norm", "addr_norm"]) for s in (2, 3)])
    out = []
    for col in ("name_norm", "addr_norm"):
        df = Counter()
        for text in t[col].fillna(""):
            df.update(set(text.split()))
        n = len(t)
        out.append(({k: math.log(n / v) for k, v in df.items() if v >= 2}, math.log(n)))
    return out


def _context(part: str, keys: pd.DataFrame) -> pd.DataFrame:
    """Frozen V3 scores / features for the band rows (key join on the ret-v3 cache of the split)."""

    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from .config import PipelineConfig
    from .pair_cache_v3 import cache_dir

    config = PipelineConfig()
    if part == "test":
        directory = config.paths.cache / "pairs_test_v3" / cache_dir(config).name
        sides = {"stage1_test": ["p_lgb"], "stage2_test": ["p_stage2"], "ce_test": ["ce_score"], "bge_comb": ["emb_comb_cos"]}
    else:
        directory = cache_dir(config)
        sides = {"stage1_v3": ["p_lgb"], "stage2_v3": ["p_stage2"], "ce_v3": ["ce_score"], "bge_comb": ["emb_comb_cos"]}
    value_set = pa.array(sorted(keys["source1_entity_id"].unique()), type=pa.string())
    frames = []
    for f in sorted(directory.glob("*.parquet")):
        t = pq.read_table(f, columns=["source1_entity_id", "target_id", "name_token_set", "cos_addr_word"])
        mask = pc.is_in(t["source1_entity_id"], value_set=value_set)
        fr = t.filter(mask).to_pandas()
        for side, cols in sides.items():
            st = pq.read_table(directory / "side" / side / f.name, columns=cols).filter(mask)
            for c in cols:
                fr[c] = st[c].to_numpy()
        frames.append(fr)
    ctx = pd.concat(frames, ignore_index=True)
    return keys[["source1_entity_id", "target_id"]].merge(ctx, on=["source1_entity_id", "target_id"], how="left")


def direct_features(part: str, workers: int = 48) -> dict:
    import multiprocessing as mp

    from .config import PipelineConfig
    from .preprocessing import load_normalized

    config = PipelineConfig()
    split = "test" if part == "test" else "train"
    cols = ["source1_entity_id", "target_id"] + (["label", "fold"] if part == "fit" else ["label"] if part == "legacy" else [])
    h = pd.read_parquet(HARD[part], columns=cols)
    started = time.perf_counter()
    rec_cols = ["entity_id", "name_raw", "addr_raw", "name_norm", "addr_norm"]
    q = load_normalized(split, 1, config.paths, columns=rec_cols).set_index("entity_id")
    d = pd.concat([load_normalized(split, s, config.paths, columns=rec_cols) for s in (2, 3)]).set_index("entity_id")
    q_ids, qi = np.unique(h["source1_entity_id"].to_numpy(object), return_inverse=True)
    d_ids, di = np.unique(h["target_id"].to_numpy(object), return_inverse=True)
    qr, dr = q.loc[q_ids], d.loc[d_ids]
    _G["Q"] = [_parse(*r) for r in zip(qr["name_raw"], qr["addr_raw"], qr["name_norm"], qr["addr_norm"])]
    _G["D"] = [_parse(*r) for r in zip(dr["name_raw"], dr["addr_raw"], dr["name_norm"], dr["addr_norm"])]
    (_G["idf_name"], _G["idf_name_default"]), (_G["idf_addr"], _G["idf_addr_default"]) = _idf_tables(config)
    _G["qi"], _G["di"] = qi, di
    n = len(h)
    step = max(1, n // (workers * 8))
    blocks = [(s, min(s + step, n)) for s in range(0, n, step)]
    with mp.get_context("fork").Pool(workers) as pool:
        feats = np.concatenate(pool.map(_pair_block, blocks))
    out = pd.concat([h.reset_index(drop=True), pd.DataFrame(feats, columns=DIRECT_FEATURES)], axis=1)
    ctx = _context(part, h)
    for c in CONTEXT:
        out[c] = ctx[c].to_numpy(np.float32)
    conflict = (out["num_conflict"].fillna(0) > 0).to_numpy()
    name_conflict = (np.maximum(out["name_only_q_idf"], out["name_only_d_idf"]) >= 8).to_numpy()
    out["cf_name_strong_num_conflict"] = ((out["name_token_set"] >= 90) & conflict).astype(np.float32)
    out["cf_addr_strong_name_conflict"] = ((out["cos_addr_word"].fillna(0) >= 0.8) & name_conflict).astype(np.float32)
    out["cf_bge_strong_num_conflict"] = ((out["emb_comb_cos"].fillna(0) >= 0.9) & conflict).astype(np.float32)
    out["cf_ce_strong_num_conflict"] = ((out["ce_score"].fillna(0) >= 0.9) & conflict).astype(np.float32)
    out["cf_stage2_strong_direct_conflict"] = ((out["p_stage2"] >= 0.9) & (conflict | name_conflict)).astype(np.float32)
    (OUT / "DIRECT").mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / "DIRECT" / f"{part}.parquet", index=False)
    info = {"part": part, "rows": int(n), "missing_context": int(out["p_stage2"].isna().sum()),
            "seconds": round(time.perf_counter() - started, 1)}
    print(json.dumps(info), flush=True)
    return info


SPECIALIST_FEATURES = [*DIRECT_FEATURES, *CONFLICT_FEATURES, "p_lgb", "p_stage2", "ce_score"]
SPEC_PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 500,
               "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0,
               "metric": ["binary_logloss", "auc"], "verbose": -1, "num_threads": 32, "seed": 2026}


def direct_train() -> dict:
    """3-fold S1 OOF LightGBM specialist on the FIT band (V3 folds); LEGACY / test = fold mean."""

    import lightgbm as lgb

    from .experiment import _entity_hash_fraction

    fit = pd.read_parquet(OUT / "DIRECT" / "fit.parquet")
    es = _entity_hash_fraction(fit["source1_entity_id"], 2026) < 0.1
    x, y, fold = fit[SPECIALIST_FEATURES].to_numpy(np.float32), fit["label"].to_numpy(), fit["fold"].to_numpy()
    oof = np.full(len(fit), np.nan, np.float32)
    models, info = [], {"features": SPECIALIST_FEATURES, "rows": int(len(fit)), "folds": {}}
    for f in range(3):
        tr, va = (fold != f) & ~es, (fold != f) & es
        m = lgb.train(SPEC_PARAMS, lgb.Dataset(x[tr], y[tr], feature_name=SPECIALIST_FEATURES), 3000,
                      valid_sets=[lgb.Dataset(x[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[fold == f] = m.predict(x[fold == f], num_iteration=m.best_iteration)
        m.save_model(str(OUT / "DIRECT" / f"specialist_fold{f}.txt"), num_iteration=m.best_iteration)
        models.append(m)
        info["folds"][f] = {"best_iteration": int(m.best_iteration)}
        print(json.dumps({f: info["folds"][f]}), flush=True)
    pd.DataFrame({"p_direct": oof}).to_parquet(OUT / "DIRECT" / "p_direct_fit.parquet", index=False)
    for part in ("legacy", "test"):
        path = OUT / "DIRECT" / f"{part}.parquet"
        if path.exists():
            xx = pd.read_parquet(path, columns=SPECIALIST_FEATURES).to_numpy(np.float32)
            p = np.mean([m.predict(xx, num_iteration=m.best_iteration) for m in models], axis=0).astype(np.float32)
            pd.DataFrame({"p_direct": p}).to_parquet(OUT / "DIRECT" / f"p_direct_{part}.parquet", index=False)
    imp = pd.Series(models[0].feature_importance("gain"), index=SPECIALIST_FEATURES).sort_values(ascending=False)
    info["top_gain"] = {k: float(v) for k, v in imp.head(15).items()}
    (OUT / "DIRECT" / "specialist.json").write_text(json.dumps(info, indent=2))
    return info


def _logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def _band_table(part: str) -> pd.DataFrame:
    """Band rows with p_stage2 / BGE / MiniLM / p_direct (OOF for fit, fold means otherwise)."""

    d = pd.read_parquet(OUT / "DIRECT" / f"{part}.parquet")
    d["p_direct"] = pd.read_parquet(OUT / "DIRECT" / f"p_direct_{part}.parquet")["p_direct"].to_numpy()
    m = OUT / "MINILM"
    if part == "fit":
        mm = pd.concat([pd.read_parquet(m / f"oof_fold{f}.parquet") for f in range(3)])
    elif part == "legacy":
        folds = [pd.read_parquet(m / f"legacy_fold{f}.parquet") for f in range(3) if (m / f"legacy_fold{f}.parquet").exists()]
        mm = folds[0][["source1_entity_id", "target_id"]].copy()
        mm["minilm"] = np.mean([x["minilm"].to_numpy() for x in folds], axis=0)
    else:
        mm = pd.read_parquet(HARD["test"], columns=["source1_entity_id", "target_id"])
        mm["minilm"] = np.mean([pd.read_parquet(m / f"test_fold{f}.parquet")["minilm"].to_numpy() for f in range(3)], axis=0)
    d = d.merge(mm, on=["source1_entity_id", "target_id"], how="left")
    return d


BLENDS = {"stage2_bge": ["l_stage2", "z_bge"], "stage2_minilm": ["l_stage2", "z_minilm"],
          "stage2_bge_minilm": ["l_stage2", "z_bge", "z_minilm"], "stage2_bge_direct": ["l_stage2", "z_bge", "l_direct"],
          "full_blend": ["l_stage2", "z_bge", "z_minilm", "l_direct"]}


def _design(d: pd.DataFrame, stats: dict) -> pd.DataFrame:
    return pd.DataFrame({"l_stage2": _logit(d["p_stage2"]), "z_bge": (d["ce_score"] - stats["bge"][0]) / stats["bge"][1],
                         "z_minilm": (d["minilm"] - stats["minilm"][0]) / stats["minilm"][1], "l_direct": _logit(d["p_direct"])})


def blend(reps: int = 10_000) -> dict:
    """Mandatory ablation: LR blends fitted on FIT OOF band rows only; LEGACY evaluation with rows outside
    the band keeping the frozen V3 Stage-2 score; one threshold sweep per blend (LEGACY, cross-fitted)."""

    import pickle

    from sklearn.linear_model import LogisticRegression

    from .conflict_study import paired_bootstrap
    from .experiment import evaluate_validation
    from .ladder import _per_s1_f
    from .metrics import evaluate_entity_level
    from .robust_v31 import load_frame
    from .ladder import _manifest_v2, _universe
    from .config import PipelineConfig
    from .split import ROLE_LEGACY_DEV, role_ids

    config = PipelineConfig()
    fit, leg = _band_table("fit"), _band_table("legacy")
    stats = {"bge": (float(fit["ce_score"].mean()), float(fit["ce_score"].std())),
             "minilm": (float(fit["minilm"].mean()), float(fit["minilm"].std()))}
    Xf, Xl = _design(fit, stats), _design(leg, stats)
    manifest, _ = _manifest_v2(config)
    legacy = role_ids(manifest, ROLE_LEGACY_DEV)
    universe = _universe(config, legacy)
    frame = load_frame(legacy)[["source1_entity_id", "target_id", "label", "p_stage2", "p_lgb", "addr_missing_d", "ntok_d_addr_word",
                                "name_nonlatin_q", "name_nonlatin_d", "name_token_set"]]
    pos = frame.reset_index().merge(leg.reset_index().rename(columns={"index": "bi"})[["source1_entity_id", "target_id", "bi"]],
                                    on=["source1_entity_id", "target_id"], how="left")
    in_band = pos["bi"].notna().to_numpy()
    bi = pos["bi"].fillna(-1).astype(int).to_numpy()
    label = frame["label"].to_numpy().astype(bool)
    n_true = universe["n_true"].to_numpy()
    s1_index = pd.Index(universe["source1_entity_id"]).get_indexer(frame["source1_entity_id"])
    base_keep = frame["p_stage2"].to_numpy() >= 0.67
    f_base = _per_s1_f(universe, frame, base_keep)
    # generic segments (S1-level for F deltas)
    num_conf = np.zeros(len(frame), bool)
    num_conf[in_band] = leg["num_conflict"].fillna(0).to_numpy()[bi[in_band]] > 0
    disagree = np.zeros(len(frame), bool)
    disagree[in_band] = np.abs(leg["ce_score"].to_numpy() - leg["minilm"].to_numpy())[bi[in_band]] >= 0.5
    pair_seg = {"addr_short_or_missing": (frame["addr_missing_d"].to_numpy() == 1) | (frame["ntok_d_addr_word"].to_numpy() <= 2),
                "cross_script": frame["name_nonlatin_q"].to_numpy() != frame["name_nonlatin_d"].to_numpy(),
                "low_name_similarity": frame["name_token_set"].to_numpy() < 70, "numeric_address_conflict": num_conf,
                "high_ce_disagreement": disagree}
    s1_seg = {"truth_0": n_true == 0, "truth_1": n_true == 1, "truth_2": n_true == 2, "truth_3plus": n_true >= 3}
    for name, m in pair_seg.items():
        s1_seg[name] = universe["source1_entity_id"].isin(set(frame.loc[m & label, "source1_entity_id"])).to_numpy() if name != "high_ce_disagreement" \
            else universe["source1_entity_id"].isin(set(frame.loc[m, "source1_entity_id"])).to_numpy()
    s1_seg["same_script"] = ~universe["source1_entity_id"].isin(set(frame.loc[pair_seg["cross_script"] & label, "source1_entity_id"])).to_numpy()
    report = {"band_rows_fit": int(len(fit)), "band_rows_legacy": int(len(leg)), "stats": stats,
              "V3_BASE": {"f0_5": float(f_base.mean()), "threshold": 0.67}, "blends": {}}
    models = {}
    for name, cols in BLENDS.items():
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(Xf[cols].to_numpy(), fit["label"].to_numpy())
        models[name] = (cols, lr)
        score = frame["p_stage2"].to_numpy().astype(np.float64).copy()
        score[in_band] = lr.predict_proba(Xl[cols].to_numpy())[:, 1][bi[in_band]]
        val, _ = evaluate_validation(frame.assign(score=score), universe, config)
        keep = score >= val["threshold"]
        fv = _per_s1_f(universe, frame, keep)
        d = fv - f_base
        m = evaluate_entity_level(n_true, s1_index[keep], label[keep])
        fp_old, fn_old, fp_new, fn_new = base_keep & ~label, ~base_keep & label, keep & ~label, ~keep & label
        report["blends"][name] = {
            "coef": dict(zip(cols, map(float, lr.coef_[0]))), "intercept": float(lr.intercept_[0]),
            "threshold": val["threshold"], "cross_fitted": val["cross_fitted"]["macro_f0_5"], "f0_5": float(fv.mean()),
            "delta_vs_v3": float(d.mean()), "ci95": paired_bootstrap(d, reps, 2026 + 401)["ci95"],
            "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"], "pair_precision": m["pair_precision"],
            "segments": {k: float(d[v].mean()) for k, v in s1_seg.items()},
            "FP_V3_WRONG_V4_RIGHT": int((fp_old & ~fp_new).sum()), "FP_V4_WRONG_V3_RIGHT": int((fp_new & ~fp_old).sum()),
            "FN_V3_WRONG_V4_RIGHT": int((fn_old & ~fn_new).sum()), "FN_V4_WRONG_V3_RIGHT": int((fn_new & ~fn_old).sum()),
            "s1_better": int((d > 0).sum()), "s1_worse": int((d < 0).sum())}
        r = report["blends"][name]
        print(f"{name:20s} F {r['f0_5']:.5f} (t={r['threshold']}, xfit {r['cross_fitted']:.5f}) delta {r['delta_vs_v3']:+.5f} "
              f"{[round(v, 5) for v in r['ci95']]} P {r['macro_precision']:.5f} R {r['macro_recall']:.5f} "
              f"FP fix/new {r['FP_V3_WRONG_V4_RIGHT']}/{r['FP_V4_WRONG_V3_RIGHT']} FN fix/new {r['FN_V3_WRONG_V4_RIGHT']}/{r['FN_V4_WRONG_V3_RIGHT']}", flush=True)
    with open(OUT / "blend_models.pkl", "wb") as handle:
        pickle.dump({"stats": stats, "models": models}, handle)
    (OUT / "blend_ablation.json").write_text(json.dumps(report, indent=2))
    return report


def loco_eval(sample_s1: int = 100_000) -> dict:
    """V4 LOCO (approximate, documented): for source -> target,
    - blend weights / standardization and a source-only direct specialist are fitted on SOURCE-country
      FIT OOF band rows (full-scale OOF components);
    - the decision threshold of every system (V3 base included) is tuned on a SOURCE-country FIT OOF
      S1 sample (entity-level F0.5), then applied unchanged to the target country;
    - target-country LEGACY rows use source-only components: v3_ce LOCO score (as Stage-2), v3_classical
      (as Stage-1), source-only BGE (ce_loco side), source-only MiniLM, source-only specialist."""

    import lightgbm as lgb
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from sklearn.linear_model import LogisticRegression

    from .conflict_study import paired_bootstrap
    from .config import PipelineConfig
    from .experiment import _entity_hash_fraction, evaluate_validation
    from .ladder import _manifest_v2, _per_s1_f, _universe
    from .pair_cache_v3 import cache_dir
    from .split import ROLE_LEGACY_DEV, fit_sample_ids, role_ids

    config = PipelineConfig()
    manifest, _ = _manifest_v2(config)
    country = dict(zip(manifest["source1_entity_id"], manifest["country"]))
    legacy = role_ids(manifest, ROLE_LEGACY_DEV)
    universe = _universe(config, legacy)
    fit_ids = fit_sample_ids(manifest, None)
    fit = _band_table("fit")
    fit["country"] = fit["source1_entity_id"].map(country)
    leg = _band_table("legacy")
    directory = cache_dir(config)
    keys = ["source1_entity_id", "target_id"]
    systems = ["V3_BASE", *BLENDS]
    gated = ["V3_BASE+gate", "stage2_bge_direct+gate", "full_blend+gate"]
    report = {}
    for source, target in (("US", "India"), ("India", "US")):
        src = fit[fit["country"] == source].reset_index(drop=True)
        stats = {"bge": (float(src["ce_score"].mean()), float(src["ce_score"].std())),
                 "minilm": (float(src["minilm"].mean()), float(src["minilm"].std()))}
        # source-only specialist (full-scale OOF inputs)
        x = src[SPECIALIST_FEATURES].to_numpy(np.float32)
        es = _entity_hash_fraction(src["source1_entity_id"], 2026) < 0.1
        spec = lgb.train(SPEC_PARAMS, lgb.Dataset(x[~es], src["label"].to_numpy()[~es]), 3000,
                         valid_sets=[lgb.Dataset(x[es], src["label"].to_numpy()[es])], callbacks=[lgb.early_stopping(100, verbose=False)])
        Xs = _design(src, stats)
        lrs = {name: LogisticRegression(max_iter=1000).fit(Xs[cols].to_numpy(), src["label"].to_numpy()) for name, cols in BLENDS.items()}
        # thresholds on a source-country FIT S1 sample (entity-level), p_stage2 OOF outside the band
        cand = sorted(s for s in fit_ids if country.get(s) == source)
        sample = set(s for s, h in zip(cand, _entity_hash_fraction(pd.Series(cand), 2026 + 7)) if h < sample_s1 / len(cand))
        vs = pa.array(sorted(sample), type=pa.string())
        rows = []
        for part in sorted(directory.glob("*.parquet")):
            t = pq.read_table(part, columns=[*keys, "label"])
            mask = pc.is_in(t["source1_entity_id"], value_set=vs)
            fr = t.filter(mask).to_pandas()
            fr["p_stage2"] = pq.read_table(directory / "side" / "stage2_v3" / part.name, columns=["p_stage2"]).filter(mask)["p_stage2"].to_numpy()
            fr["p_lgb"] = pq.read_table(directory / "side" / "stage1_v3" / part.name, columns=["p_lgb"]).filter(mask)["p_lgb"].to_numpy()
            rows.append(fr)
        sf = pd.concat(rows, ignore_index=True)
        su = _universe(config, sample)
        sb = sf.merge(src[[*keys]].assign(b=np.arange(len(src))), on=keys, how="left")
        sin = sb["b"].notna().to_numpy()
        sbi = sb["b"].fillna(-1).astype(int).to_numpy()
        thresholds = {}
        for name in systems + gated:
            base_name = name.replace("+gate", "")
            sc = sf["p_stage2"].to_numpy().astype(np.float64).copy()
            if base_name != "V3_BASE":
                cols = BLENDS[base_name]
                sc[sin] = lrs[base_name].predict_proba(Xs[cols].to_numpy()[sbi[sin]])[:, 1]
            if name.endswith("+gate"):
                sc = sc - 0.2 * (sf["p_lgb"].to_numpy() < 0.5)
            thresholds[name] = evaluate_validation(sf.assign(score=sc), su, config)[0]["threshold"]
        # target country LEGACY with source-only components
        u = universe[universe["country"] == target].reset_index(drop=True)
        runs = {exp: pd.read_parquet(ROOT / "models" / "HYB3" / "LOCO" / f"{exp}__{source}" / "target_predictions.parquet")
                for exp in ("v3_classical", "v3_ce")}
        g = runs["v3_ce"].merge(runs["v3_classical"][[*keys, "score"]].rename(columns={"score": "cl"}), on=keys, how="left")
        tl = leg[leg["source1_entity_id"].isin(set(u["source1_entity_id"]))][[*keys, *DIRECT_FEATURES, *CONFLICT_FEATURES]].reset_index(drop=True)
        vsl = pa.array(sorted(u["source1_entity_id"]), type=pa.string())
        ce_rows = []
        for part in sorted(directory.glob("*.parquet")):
            t = pq.read_table(part, columns=keys)
            mask = pc.is_in(t["source1_entity_id"], value_set=vsl)
            fr = t.filter(mask).to_pandas()
            fr["ce_loco"] = pq.read_table(directory / "side" / f"ce_loco_{source}" / part.name, columns=["ce_score"]).filter(mask)["ce_score"].to_numpy()
            ce_rows.append(fr)
        tl = tl.merge(pd.concat(ce_rows, ignore_index=True), on=keys, how="left")
        mdir = OUT / "MINILM" / "LOCO" / source
        mm = [pd.read_parquet(mdir / f"legacy_fold{f}.parquet") for f in range(3)]
        mdf = mm[0][keys].copy(); mdf["minilm"] = np.mean([m["minilm"].to_numpy() for m in mm], axis=0)
        tl = tl.merge(mdf, on=keys, how="left").merge(g[[*keys, "score", "cl"]], on=keys, how="left")
        tl["p_stage2"], tl["p_lgb"], tl["ce_score"] = tl["score"], tl["cl"], tl["ce_loco"]
        tl["p_direct"] = spec.predict(tl[SPECIALIST_FEATURES].to_numpy(np.float32), num_iteration=spec.best_iteration)
        Xt = _design(tl, stats)
        gb = g.merge(tl[keys].assign(b=np.arange(len(tl))), on=keys, how="left")
        tin = gb["b"].notna().to_numpy()
        tbi = gb["b"].fillna(-1).astype(int).to_numpy()
        from .robust_v31 import decode

        f, res = {}, {}
        for name in systems + gated:
            base_name = name.replace("+gate", "")
            sc = gb["score"].to_numpy().astype(np.float64).copy()
            if base_name != "V3_BASE":
                cols = BLENDS[base_name]
                sc[tin] = lrs[base_name].predict_proba(Xt[cols].to_numpy()[tbi[tin]])[:, 1]
            if name.endswith("+gate"):
                sc = sc - 0.2 * (np.nan_to_num(gb["cl"].to_numpy(), nan=0.0) < 0.5)
            f[name] = _per_s1_f(u, gb, sc >= thresholds[name])
            f[name + "+drop"] = _per_s1_f(u, gb, decode(sc, np.ones(len(sc)), gb["target_id"].to_numpy(), thresholds[name], False, "drop"))
            res[name + "+drop"] = {"f0_5": float(f[name + "+drop"].mean()), "threshold_from_source": thresholds[name],
                                   "target_oracle_f0_5": float("nan")}
            oracle = evaluate_validation(gb.assign(score=sc), u, config)[0]["at_tuned_threshold"]["macro_f0_5"]
            res[name] = {"threshold_from_source": thresholds[name], "f0_5": float(f[name].mean()), "target_oracle_f0_5": float(oracle)}
        for name in [*BLENDS, *gated]:
            d = f[name] - f["V3_BASE"]
            res[name]["delta_vs_v3"] = float(d.mean())
            res[name]["ci95"] = paired_bootstrap(d, 5000, 2026 + 409)["ci95"]
        report[f"{source}->{target}"] = res
        print(f"{source}->{target}", json.dumps({k: (round(v['f0_5'], 5), round(v['target_oracle_f0_5'], 5), v['threshold_from_source'])
                                                  for k, v in res.items()}), flush=True)
    (OUT / "loco_v4.json").write_text(json.dumps(report, indent=2))
    return report


def test_side(name: str) -> dict:
    """Side stage2_v4_<name> on the ret-v3 TEST cache: frozen V3 Stage-2 outside the band, the fitted
    LR blend inside (MiniLM = mean of the 3 fold models, p_direct = mean of the 3 specialists)."""

    import pickle

    import pyarrow as pa
    import pyarrow.parquet as pq

    from .config import PipelineConfig
    from .pair_cache_v3 import cache_dir

    config = PipelineConfig()
    directory = config.paths.cache / "pairs_test_v3" / cache_dir(config).name
    with open(OUT / "blend_models.pkl", "rb") as handle:
        bm = pickle.load(handle)
    cols, lr = bm["models"][name]
    t = _band_table("test")
    band = pd.Series(lr.predict_proba(_design(t, bm["stats"])[cols].to_numpy())[:, 1],
                     index=pd.MultiIndex.from_frame(t[["source1_entity_id", "target_id"]]))
    out = directory / "side" / f"stage2_v4_{name}"
    out.mkdir(parents=True, exist_ok=True)
    replaced = 0
    for part in sorted(directory.glob("*.parquet")):
        keys = pq.read_table(part, columns=["source1_entity_id", "target_id"]).to_pandas()
        p = pq.read_table(directory / "side" / "stage2_test" / part.name, columns=["p_stage2"])["p_stage2"].to_numpy().astype(np.float32)
        b = band.reindex(pd.MultiIndex.from_frame(keys)).to_numpy()
        hit = ~np.isnan(b)
        p[hit] = b[hit]
        replaced += int(hit.sum())
        pq.write_table(pa.table({"p_stage2": p}), out / part.name, compression="zstd")
    info = {"blend": name, "band_rows": int(len(t)), "replaced": replaced, "minilm_missing": int(t["minilm"].isna().sum())}
    print(json.dumps(info), flush=True)
    return info


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["minilm-train", "minilm-test", "direct-features", "direct-train", "blend", "minilm-loco", "loco", "test-side"])
    parser.add_argument("--blend", default="full_blend")
    parser.add_argument("--source", default="US")
    parser.add_argument("--part", default="legacy", choices=["fit", "legacy", "test"])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    (OUT / "MINILM").mkdir(parents=True, exist_ok=True)
    if args.command == "minilm-train":
        minilm_train(args.fold, args.device)
    elif args.command == "minilm-loco":
        print(json.dumps(minilm_loco(args.source, args.fold, args.device)))
    elif args.command == "direct-features":
        direct_features(args.part)
    elif args.command == "direct-train":
        print(json.dumps(direct_train()["folds"]))
    elif args.command == "blend":
        blend()
    elif args.command == "loco":
        loco_eval()
    elif args.command == "test-side":
        test_side(args.blend)
    else:
        print(json.dumps(minilm_test(args.fold, args.device)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
