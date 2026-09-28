"""V4 direct-evidence specialist + final blend of the MoonWalkers submission (HYB-FULL-V4-DIRECT-ROBUST).

Built on top of the frozen V3 stack (ret-v3 candidates, 90 pair features, Stage-1 LightGBM, bge-reranker
cross-encoder, Stage-2 LightGBM; src/stack_v3.py). Band = the V3 cross-encoder hard set (label-free rule of
stack_v3.ce_hardset) on FIT / LEGACY / test; rows outside the band keep the frozen V3 Stage-2 score.

B  direct-evidence features (address numbers and suffixes, unit-like tokens, unmatched name / address
   tokens with IDF, raw / alphabetic / digit-free / LCS agreement) + 5 conflict flags, and a regularized
   LightGBM specialist trained 3-fold S1-level out-of-fold on the FIT band (V3 folds).
C  final blend: logistic regression on FIT OOF band rows only (no LEGACY labels) over
   [logit(Stage-2), standardized BGE cross-encoder score, logit(p_direct)]  ("stage2_bge_direct").

The final decode (threshold 0.65, disagreement gate, drop-contested ownership) is in
test_hybrid.cmd_write / robust_v31.decode.

    python -m src.v4_dualce direct-features --part fit|legacy|test
    python -m src.v4_dualce direct-train
    python -m src.v4_dualce final-blend
    python -m src.v4_dualce test-side --blend stage2_bge_direct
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
HARD = {"fit": V3 / "CE" / "hardset_fit.parquet", "legacy": V3 / "CE" / "hardset_legacy.parquet",
        "test": V3 / "CE" / "TEST" / "hardset_test.parquet"}
_G: dict = {}  # per-process globals for the feature pool (set before fork)


# ---- B: direct-evidence features ---------------------------------------------------------------

_NUM = __import__("re").compile(r"\d+[a-z]?")
_TOK = __import__("re").compile(r"[\s,;]+")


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
    """Band rows with the frozen V3 context (p_lgb, p_stage2, BGE ce_score) and p_direct
    (OOF for fit, mean of the 3 specialists otherwise)."""

    d = pd.read_parquet(OUT / "DIRECT" / f"{part}.parquet")
    d["p_direct"] = pd.read_parquet(OUT / "DIRECT" / f"p_direct_{part}.parquet")["p_direct"].to_numpy()
    return d


FINAL_BLEND = "stage2_bge_direct"
BLEND_COLUMNS = {FINAL_BLEND: ["l_stage2", "z_bge", "l_direct"]}


def _design(d: pd.DataFrame, stats: dict) -> pd.DataFrame:
    return pd.DataFrame({"l_stage2": _logit(d["p_stage2"]), "z_bge": (d["ce_score"] - stats["bge"][0]) / stats["bge"][1],
                         "l_direct": _logit(d["p_direct"])})


def final_blend() -> dict:
    """Fit the final logistic-regression blend on FIT OOF band rows only; saves blend_models.pkl."""

    import pickle

    from sklearn.linear_model import LogisticRegression

    fit = _band_table("fit")
    stats = {"bge": (float(fit["ce_score"].mean()), float(fit["ce_score"].std()))}
    cols = BLEND_COLUMNS[FINAL_BLEND]
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(_design(fit, stats)[cols].to_numpy(), fit["label"].to_numpy())
    with open(OUT / "blend_models.pkl", "wb") as handle:
        pickle.dump({"stats": stats, "models": {FINAL_BLEND: (cols, lr)}}, handle)
    info = {"blend": FINAL_BLEND, "rows": int(len(fit)), "coef": dict(zip(cols, map(float, lr.coef_[0]))),
            "intercept": float(lr.intercept_[0]), "stats": stats}
    (OUT / "final_blend.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)
    return info


def test_side(name: str = FINAL_BLEND) -> dict:
    """Side stage2_v4_<name> on the ret-v3 TEST cache: frozen V3 Stage-2 outside the band, the fitted
    LR blend inside (p_direct = mean of the 3 specialists)."""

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
    info = {"blend": name, "band_rows": int(len(t)), "replaced": replaced}
    print(json.dumps(info), flush=True)
    return info


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["direct-features", "direct-train", "final-blend", "test-side"])
    parser.add_argument("--blend", default=FINAL_BLEND, choices=[FINAL_BLEND])
    parser.add_argument("--part", default="legacy", choices=["fit", "legacy", "test"])
    args = parser.parse_args()
    if args.command == "direct-features":
        direct_features(args.part)
    elif args.command == "direct-train":
        print(json.dumps(direct_train()["folds"]))
    elif args.command == "final-blend":
        final_blend()
    else:
        test_side(args.blend)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
