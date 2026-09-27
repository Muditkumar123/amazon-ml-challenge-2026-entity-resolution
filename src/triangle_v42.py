"""V4.2 cross-source triangle consistency (DEC-046). For a band candidate (S1, T) look at the top-3
candidates of the same S1 from the OTHER auxiliary source (by frozen V3 Stage-2) and measure T <-> sibling
agreement (normalized name / address / numbers, bge-m3 name and combined cosines), sibling confidence,
triangle support and sibling ownership. Step 2 (separation on hard buckets) runs first; the specialist
is trained only if the features separate.

    python -m src.triangle_v42 features --part legacy|fit
    python -m src.triangle_v42 separation
"""

from __future__ import annotations

import argparse
import json
import re
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .config import ROOT, PipelineConfig

OUT = ROOT / "models" / "HYB-FULL-V4" / "TRIANGLE"
KEYS = ["source1_entity_id", "target_id"]
TOPK = 3
TRI_FEATURES = ["tri_name_max", "tri_name_mean2", "tri_name_exact", "tri_addr_max", "tri_num_agree", "tri_alpha_addr_max",
                "tri_bge_name_max", "tri_bge_name_mean2", "tri_bge_comb_max", "tri_sib_best_score", "tri_sib_n_high",
                "tri_min", "tri_product", "tri_geomean", "tri_sib_t_rank", "tri_sib_t_margin", "tri_t_addrless",
                "tri_sib_has_addr", "tri_s1_sib_addr_cos", "tri_rescue_flag"]
_NUM = re.compile(r"\d+")


def _cache_rows(ids: set[str], split_dir, cols, sides) -> pd.DataFrame:
    vs = pa.array(sorted(ids), type=pa.string())
    out = []
    for part in sorted(split_dir.glob("*.parquet")):
        t = pq.read_table(part, columns=[*KEYS, *cols])
        mask = pc.is_in(t["source1_entity_id"], value_set=vs)
        f = t.filter(mask).to_pandas()
        for side, sc in sides.items():
            st = pq.read_table(split_dir / "side" / side / part.name, columns=sc).filter(mask)
            for c in sc:
                f[c] = st[c].to_numpy()
        out.append(f)
    return pd.concat(out, ignore_index=True)


def features(part: str) -> dict:
    from rapidfuzz import fuzz

    from .embeddings import MODELS, EmbeddingCache
    from .pair_cache_v3 import cache_dir
    from .preprocessing import load_normalized
    from .retrieval_v3 import _gather
    from .v4_dualce import OUT as V4

    started = time.perf_counter()
    config = PipelineConfig()
    split = "test" if part == "test" else "train"
    directory = (config.paths.cache / "pairs_test_v3" / cache_dir(config).name) if part == "test" else cache_dir(config)
    s2 = "stage2_test" if part == "test" else "stage2_v3"
    s2f = "s2feat_test" if part == "test" else "stage1_s2feat_v3"
    band = pd.read_parquet(V4 / "DIRECT" / f"{part}.parquet", columns=[*KEYS, *(["label"] if part != "test" else [])])
    rows = _cache_rows(set(band["source1_entity_id"]), directory, ["source", "cos_addr_word", "addr_missing_d"],
                       {s2: ["p_stage2"], s2f: ["t_rank_lgb", "t_margin_lgb"]})
    # top-3 per (S1, source) by Stage-2
    rows = rows.sort_values(["source1_entity_id", "source", "p_stage2"], ascending=[True, True, False], kind="stable")
    rows["rk"] = rows.groupby(["source1_entity_id", "source"]).cumcount()
    top = rows[rows["rk"] < TOPK]
    sib = {(s, src): g for (s, src), g in top.groupby(["source1_entity_id", "source"])}
    rec = pd.concat([load_normalized(split, s, config.paths, columns=["entity_id", "name_norm", "addr_norm"]) for s in (2, 3)]).set_index("entity_id")
    b = band.merge(rows[[*KEYS, "source", "p_stage2", "addr_missing_d"]], on=KEYS, how="left")
    need = pd.Index(pd.unique(np.concatenate([b["target_id"].to_numpy(object), top["target_id"].to_numpy(object)])))
    cache = EmbeddingCache(config, MODELS["bge-m3"])
    en = _gather(cache, "name", need.to_numpy(object)).astype(np.float32)
    ec = _gather(cache, "combined", need.to_numpy(object)).astype(np.float32)
    names, addrs = rec["name_norm"].reindex(need).fillna("").to_numpy(object), rec["addr_norm"].reindex(need).fillna("").to_numpy(object)
    nums = [set(_NUM.findall(a)) for a in addrs]
    alpha = [" ".join(t for t in a.split() if t.isalpha()) for a in addrs]
    idx_t = need.get_indexer(b["target_id"])
    out = np.full((len(b), len(TRI_FEATURES)), np.nan, np.float32)
    src_arr, s1_arr, p_arr = b["source"].to_numpy(), b["source1_entity_id"].to_numpy(object), b["p_stage2"].to_numpy()
    for r in range(len(b)):
        g = sib.get((s1_arr[r], 5 - src_arr[r]))
        it = idx_t[r]
        out[r, 16] = addrs[it] == ""
        if g is None or len(g) == 0:
            continue
        js = need.get_indexer(g["target_id"])
        nsim = np.array([fuzz.token_set_ratio(names[it], names[j]) for j in js]) / 100.0
        asim = np.array([fuzz.token_set_ratio(addrs[it], addrs[j]) / 100.0 if addrs[it] and addrs[j] else np.nan for j in js])
        bn, bc = en[js] @ en[it], ec[js] @ ec[it]
        sc = g["p_stage2"].to_numpy()
        o = out[r]
        o[0], o[1] = nsim.max(), np.sort(nsim)[::-1][:2].mean()
        o[2] = float(any(names[it] == names[j] for j in js))
        o[3] = np.nanmax(asim) if np.isfinite(asim).any() else np.nan
        o[4] = float(any(nums[it] and (nums[it] & nums[j]) for j in js)) if nums[it] else np.nan
        o[5] = max((fuzz.token_sort_ratio(alpha[it], alpha[j]) / 100.0 for j in js if alpha[it] and alpha[j]), default=np.nan)
        o[6], o[7], o[8] = bn.max(), np.sort(bn)[::-1][:2].mean(), bc.max()
        o[9], o[10] = sc.max(), float((sc >= 0.9).sum())
        tri = np.minimum(np.minimum(p_arr[r], sc), np.maximum(nsim, bn))
        o[11] = tri.max()
        o[12] = (p_arr[r] * sc * np.maximum(nsim, bn)).max()
        o[13] = np.cbrt(p_arr[r] * sc * np.clip(np.maximum(nsim, bn), 0, 1)).max()
        k = int(np.argmax(sc * np.maximum(nsim, bn)))
        o[14], o[15] = g["t_rank_lgb"].to_numpy()[k], g["t_margin_lgb"].to_numpy()[k]
        o[17] = float(addrs[js[k]] != "")
        o[18] = g["cos_addr_word"].to_numpy()[k]
        o[19] = float((addrs[it] == "") and addrs[js[k]] != "" and nsim[k] >= 0.9 and sc[k] >= 0.9 and (o[18] or 0) >= 0.8)
    res = pd.concat([b[[*KEYS, *(["label"] if part != "test" else []), "p_stage2", "addr_missing_d"]].reset_index(drop=True),
                     pd.DataFrame(out, columns=TRI_FEATURES)], axis=1)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_parquet(OUT / f"{part}.parquet", index=False)
    info = {"part": part, "rows": int(len(res)), "no_opposite_sibling": int(np.isnan(out[:, 0]).sum()),
            "seconds": round(time.perf_counter() - started, 1)}
    print(json.dumps(info), flush=True)
    return info


def separation() -> dict:
    """Step 2: AUC of each triangle feature and of p_stage2 vs p_stage2 + triangle (S1-split CV logistic) on
    hard buckets of the LEGACY band."""

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    from .experiment import _entity_hash_fraction
    from .v4_dualce import OUT as V4

    t = pd.read_parquet(OUT / "legacy.parquet")
    d = pd.read_parquet(V4 / "DIRECT" / "legacy.parquet", columns=[*KEYS, "p_lgb", "ce_score", "cos_addr_word"])
    d["p_direct"] = pd.read_parquet(V4 / "DIRECT" / "p_direct_legacy.parquet")["p_direct"].to_numpy()
    t = t.merge(d, on=KEYS, how="left")
    y = t["label"].to_numpy()
    rejected = t["p_stage2"].to_numpy() < 0.67
    buckets = {"A_addressless": t["tri_t_addrless"].to_numpy() == 1,
               "A_addressless_rejected": (t["tri_t_addrless"].to_numpy() == 1) & rejected,
               "B_v3_false_negatives_vs_rejected_negatives": rejected,
               "C_low_address_similarity": np.nan_to_num(t["cos_addr_word"].to_numpy()) < 0.3,
               "D_high_ce_low_classical": (t["ce_score"].fillna(0).to_numpy() >= 0.7) & (t["p_lgb"].to_numpy() < 0.5)}
    half = _entity_hash_fraction(t["source1_entity_id"], 2026 + 23) < 0.5
    base_cols = ["p_stage2", "p_direct"]
    report = {}
    for name, m in buckets.items():
        yy = y[m]
        if yy.sum() < 20 or (1 - yy).sum() < 20:
            continue
        r = {"n": int(m.sum()), "true_rate": float(yy.mean()), "feature_auc": {}}
        for f in ["p_stage2", "p_direct", *TRI_FEATURES]:
            v = t.loc[m, f].to_numpy(np.float64)
            ok = np.isfinite(v)
            if ok.sum() > 50 and len(set(yy[ok])) == 2:
                r["feature_auc"][f] = round(float(roc_auc_score(yy[ok], v[ok])), 4)

        def cv_auc(cols):
            X = t.loc[m, cols].to_numpy(np.float64)
            X = np.where(np.isfinite(X), X, -1.0)
            hm = half[m]
            p = np.empty(len(yy))
            for a in (True, False):
                lr = LogisticRegression(max_iter=2000, C=1.0).fit(X[hm == a], yy[hm == a])
                p[hm != a] = lr.predict_proba(X[hm != a])[:, 1]
            return float(roc_auc_score(yy, p)), p

        auc_b, _ = cv_auc(base_cols)
        auc_t, p = cv_auc(base_cols + TRI_FEATURES)
        r["cv_auc_base(stage2+direct)"] = round(auc_b, 4)
        r["cv_auc_base+triangle"] = round(auc_t, 4)
        for q in (0.9, 0.95, 0.98):
            sel = p >= q
            r[f"precision@p>={q}"] = (round(float(yy[sel].mean()), 4), int(sel.sum())) if sel.any() else (None, 0)
        report[name] = r
        print(name, json.dumps({k: v for k, v in r.items() if k != "feature_auc"}), flush=True)
        print("    top feature AUCs", dict(sorted(r["feature_auc"].items(), key=lambda kv: -abs(kv[1] - 0.5))[:8]), flush=True)
    (OUT / "separation.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["features", "separation"])
    parser.add_argument("--part", default="legacy")
    args = parser.parse_args()
    features(args.part) if args.command == "features" else separation()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
