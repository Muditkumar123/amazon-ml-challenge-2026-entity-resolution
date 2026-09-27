"""Source-conditional decoding check (DEC-045): separate S2 / S3 thresholds (structural source from the
target-id prefix; no country logic), selected on FIT OOF only, evaluated once on LEGACY and in LOCO.

Systems:  V3   = frozen V3 Stage-2 (OOF on FIT, fold mean on LEGACY), plain threshold
          V4R  = V4-DIRECT-ROBUST score (Stage-2 + BGE + p_direct LR blend in the CE band) with the V3.1
                 gate (score - 0.2 where Stage-1 < 0.5); LEGACY also with drop-contested ownership.

    python -m src.source_thresholds run
"""

from __future__ import annotations

import json
import pickle
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .config import ROOT, PipelineConfig

OUT = ROOT / "models" / "HYB-FULL-V4" / "SOURCE"
KEYS = ["source1_entity_id", "target_id"]
CURRENT = {"V3": 0.67, "V4R": 0.65}
GRID_GLOBAL = np.round(np.arange(0.50, 0.851, 0.01), 2)
GRID_COARSE = np.round(np.arange(0.55, 0.801, 0.05), 2)


def _rows(ids: set[str], stage2_side: str = "stage2_v3") -> pd.DataFrame:
    from .pair_cache_v3 import cache_dir

    directory = cache_dir(PipelineConfig())
    vs = pa.array(sorted(ids), type=pa.string())
    out = []
    for part in sorted(directory.glob("*.parquet")):
        t = pq.read_table(part, columns=[*KEYS, "label", "source"])
        mask = pc.is_in(t["source1_entity_id"], value_set=vs)
        f = t.filter(mask).to_pandas()
        f["p_stage2"] = pq.read_table(directory / "side" / stage2_side / part.name, columns=["p_stage2"]).filter(mask)["p_stage2"].to_numpy()
        f["p_lgb"] = pq.read_table(directory / "side" / "stage1_v3" / part.name, columns=["p_lgb"]).filter(mask)["p_lgb"].to_numpy()
        out.append(f)
    return pd.concat(out, ignore_index=True)


def _v4_score(frame: pd.DataFrame, band: pd.DataFrame, cols, lr, stats) -> np.ndarray:
    from .v4_dualce import _design

    g = frame[KEYS].merge(band[KEYS].assign(b=np.arange(len(band))), on=KEYS, how="left")
    inb = g["b"].notna().to_numpy()
    bi = g["b"].fillna(-1).astype(int).to_numpy()
    sc = frame["p_stage2"].to_numpy().astype(np.float64).copy()
    sc[inb] = lr.predict_proba(_design(band, stats)[cols].to_numpy())[:, 1][bi[inb]]
    return sc


def _scores(frame: pd.DataFrame, band: pd.DataFrame, cols, lr, stats) -> dict[str, np.ndarray]:
    gate = 0.2 * (frame["p_lgb"].to_numpy() < 0.5)
    return {"V3": frame["p_stage2"].to_numpy().astype(np.float64), "V4R": _v4_score(frame, band, cols, lr, stats) - gate}


def _f(universe, frame, keep):
    from .ladder import _per_s1_f

    return _per_s1_f(universe, frame, keep)


def _search(universe, frame, score, is_s2) -> dict:
    glob = {float(t): float(_f(universe, frame, score >= t).mean()) for t in GRID_GLOBAL}
    tg = max(glob, key=glob.get)
    pair = {}
    for a in GRID_COARSE:
        for b in GRID_COARSE:
            pair[(float(a), float(b))] = float(_f(universe, frame, score >= np.where(is_s2, a, b)).mean())
    ca, cb = max(pair, key=pair.get)
    for a in np.round(np.arange(ca - 0.02, ca + 0.021, 0.01), 2):
        for b in np.round(np.arange(cb - 0.02, cb + 0.021, 0.01), 2):
            if (float(a), float(b)) not in pair:
                pair[(float(a), float(b))] = float(_f(universe, frame, score >= np.where(is_s2, a, b)).mean())
    best = max(pair, key=pair.get)
    return {"global_t": tg, "global_f0_5": glob[tg], "t_S2": best[0], "t_S3": best[1], "source_f0_5": pair[best],
            "delta": pair[best] - glob[tg], "evaluations": len(glob) + len(pair)}


def _diag(frame, score, t) -> dict:
    out = {}
    y = frame["label"].to_numpy().astype(bool)
    for src in (2, 3):
        m = frame["source"].to_numpy() == src
        s, yy = score[m], y[m]
        keep = s >= t
        tp, fp, fn = int((keep & yy).sum()), int((keep & ~yy).sum()), int((~keep & yy).sum())
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        out[f"S{src}"] = {"true_pairs": int(yy.sum()), "negative_pairs": int((~yy).sum()),
                          "pos_p05_median_p95": [round(float(x), 4) for x in np.quantile(s[yy], [0.05, 0.5, 0.95])],
                          "neg_median_p95_p99": [round(float(x), 4) for x in np.quantile(s[~yy], [0.5, 0.95, 0.99])],
                          "pair_precision": p, "pair_recall": r, "pair_f0_5": 1.25 * p * r / max(0.25 * p + r, 1e-12),
                          "FP": fp, "FN": fn}
    return out


def run(fit_s1: int = 500_000, reps: int = 10_000) -> dict:
    from .conflict_study import paired_bootstrap
    from .experiment import _entity_hash_fraction
    from .ladder import _manifest_v2, _universe
    from .metrics import evaluate_entity_level
    from .robust_v31 import decode
    from .split import ROLE_LEGACY_DEV, fit_sample_ids, role_ids
    from .v4_dualce import OUT as V4, _band_table

    started = time.perf_counter()
    config = PipelineConfig()
    manifest, _ = _manifest_v2(config)
    with open(V4 / "blend_models.pkl", "rb") as handle:
        bm = pickle.load(handle)
    cols, lr = bm["models"]["stage2_bge_direct"]
    fit_ids = sorted(fit_sample_ids(manifest, None))
    frac = _entity_hash_fraction(pd.Series(fit_ids), 2026 + 17)
    sample = {s for s, h in zip(fit_ids, frac) if h < fit_s1 / len(fit_ids)}
    fit = _rows(sample)
    fu = _universe(config, sample)
    fit_band = _band_table("fit")
    fit_band = fit_band[fit_band["source1_entity_id"].isin(sample)].reset_index(drop=True)
    fit_scores = _scores(fit, fit_band, cols, lr, bm["stats"])
    is_s2_fit = fit["source"].to_numpy() == 2
    report = {"fit_s1": len(sample), "fit_pairs": int(len(fit)), "diagnostics_fit": {}, "search_fit": {}, "legacy": {}}
    for name, sc in fit_scores.items():
        report["diagnostics_fit"][name] = _diag(fit, sc, CURRENT[name])
        report["search_fit"][name] = _search(fu, fit, sc, is_s2_fit)
        print(name, "FIT search", json.dumps(report["search_fit"][name]), flush=True)
    # LEGACY: frozen thresholds, evaluated once
    legacy = role_ids(manifest, ROLE_LEGACY_DEV)
    lu = _universe(config, legacy)
    leg = _rows(legacy)
    leg_scores = _scores(leg, _band_table("legacy"), cols, lr, bm["stats"])
    is_s2 = leg["source"].to_numpy() == 2
    y = leg["label"].to_numpy().astype(bool)
    n_true = lu["n_true"].to_numpy()
    s1_index = pd.Index(lu["source1_entity_id"]).get_indexer(leg["source1_entity_id"])
    targets = leg["target_id"].to_numpy()
    ones = np.ones(len(leg))
    for name, sc in leg_scores.items():
        sr = report["search_fit"][name]
        report.setdefault("diagnostics_legacy", {})[name] = _diag(leg, sc, CURRENT[name])
        variants = {"current_global": np.full(len(leg), CURRENT[name]), "fit_global": np.full(len(leg), sr["global_t"]),
                    "fit_source": np.where(is_s2, sr["t_S2"], sr["t_S3"])}
        f, res = {}, {}
        for vname, thr in variants.items():
            for owner in ("independent", "drop"):
                keep = decode(sc - thr + 0.5, ones, targets, 0.5, False, owner)  # per-row thresholds via shift
                key = f"{vname}/{owner}"
                f[key] = _f(lu, leg, keep)
                m = evaluate_entity_level(n_true, s1_index[keep], y[keep])
                res[key] = {"f0_5": float(f[key].mean()), "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
                            "truth": {k: float(f[key][mm].mean()) for k, mm in
                                      (("0", n_true == 0), ("1", n_true == 1), ("2", n_true == 2), ("3plus", n_true >= 3))},
                            "by_source": {f"S{s}": {"FP": int((keep & ~y & (leg['source'].to_numpy() == s)).sum()),
                                                    "TP": int((keep & y & (leg['source'].to_numpy() == s)).sum())} for s in (2, 3)}}
        for owner in ("independent", "drop"):
            for a, b in (("current_global", "fit_source"), ("fit_global", "fit_source")):
                d = f[f"{b}/{owner}"] - f[f"{a}/{owner}"]
                res[f"{b} - {a} [{owner}]"] = {"delta": float(d.mean()), "ci95": paired_bootstrap(d, reps, 2026 + 601)["ci95"],
                                               "truth": {k: float(d[mm].mean()) for k, mm in
                                                         (("0", n_true == 0), ("1", n_true == 1), ("2", n_true == 2), ("3plus", n_true >= 3))}}
        report["legacy"][name] = res
        print(name, "LEGACY", json.dumps({k: (round(v["f0_5"], 5) if "f0_5" in v else (round(v["delta"], 5), [round(x, 5) for x in v["ci95"]]))
                                          for k, v in res.items()}), flush=True)
    report["seconds"] = round(time.perf_counter() - started, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "source_thresholds.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def loco(sample_s1: int = 100_000) -> dict:
    """LOCO for V4R: global vs source thresholds, both tuned on a source-country FIT OOF sample (as in
    v4_dualce.loco_eval), applied to the target country with source-only components."""

    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression

    from .experiment import _entity_hash_fraction
    from .ladder import _manifest_v2, _universe
    from .robust_v31 import decode
    from .split import ROLE_LEGACY_DEV, fit_sample_ids, role_ids
    from .v4_dualce import BLENDS, SPEC_PARAMS, SPECIALIST_FEATURES, DIRECT_FEATURES, CONFLICT_FEATURES, OUT as V4, _band_table, _design
    from .pair_cache_v3 import cache_dir

    config = PipelineConfig()
    manifest, _ = _manifest_v2(config)
    country = dict(zip(manifest["source1_entity_id"], manifest["country"]))
    universe = _universe(config, role_ids(manifest, ROLE_LEGACY_DEV))
    fit_ids = fit_sample_ids(manifest, None)
    fit = _band_table("fit")
    fit["country"] = fit["source1_entity_id"].map(country)
    leg = _band_table("legacy")
    directory = cache_dir(config)
    cols = BLENDS["stage2_bge_direct"]
    report = {}
    for source, target in (("US", "India"), ("India", "US")):
        src = fit[fit["country"] == source].reset_index(drop=True)
        stats = {"bge": (float(src["ce_score"].mean()), float(src["ce_score"].std())),
                 "minilm": (float(src["minilm"].mean()), float(src["minilm"].std()))}
        x = src[SPECIALIST_FEATURES].to_numpy(np.float32)
        es = _entity_hash_fraction(src["source1_entity_id"], 2026) < 0.1
        spec = lgb.train(SPEC_PARAMS, lgb.Dataset(x[~es], src["label"].to_numpy()[~es]), 3000,
                         valid_sets=[lgb.Dataset(x[es], src["label"].to_numpy()[es])], callbacks=[lgb.early_stopping(100, verbose=False)])
        lr = LogisticRegression(max_iter=1000).fit(_design(src, stats)[cols].to_numpy(), src["label"].to_numpy())
        cand = sorted(s for s in fit_ids if country.get(s) == source)
        sample = {s for s, h in zip(cand, _entity_hash_fraction(pd.Series(cand), 2026 + 7)) if h < sample_s1 / len(cand)}
        sf = _rows(sample)
        su = _universe(config, sample)
        sb = src[src["source1_entity_id"].isin(sample)].reset_index(drop=True)
        ssc = _v4_score(sf, sb, cols, lr, stats) - 0.2 * (sf["p_lgb"].to_numpy() < 0.5)
        sr = _search(su, sf, ssc, sf["source"].to_numpy() == 2)
        # target
        u = universe[universe["country"] == target].reset_index(drop=True)
        runs = {e: pd.read_parquet(ROOT / "models" / "HYB3" / "LOCO" / f"{e}__{source}" / "target_predictions.parquet")
                for e in ("v3_classical", "v3_ce")}
        g = runs["v3_ce"].merge(runs["v3_classical"][[*KEYS, "score"]].rename(columns={"score": "cl"}), on=KEYS, how="left")
        tl = leg[leg["source1_entity_id"].isin(set(u["source1_entity_id"]))][[*KEYS, *DIRECT_FEATURES, *CONFLICT_FEATURES]].reset_index(drop=True)
        vsl = pa.array(sorted(u["source1_entity_id"]), type=pa.string())
        ce_rows = []
        for part in sorted(directory.glob("*.parquet")):
            t = pq.read_table(part, columns=KEYS)
            mask = pc.is_in(t["source1_entity_id"], value_set=vsl)
            fr = t.filter(mask).to_pandas()
            fr["ce_loco"] = pq.read_table(directory / "side" / f"ce_loco_{source}" / part.name, columns=["ce_score"]).filter(mask)["ce_score"].to_numpy()
            ce_rows.append(fr)
        tl = tl.merge(pd.concat(ce_rows, ignore_index=True), on=KEYS, how="left").merge(g[[*KEYS, "score", "cl"]], on=KEYS, how="left")
        tl["p_stage2"], tl["p_lgb"], tl["ce_score"] = tl["score"], tl["cl"], tl["ce_loco"]
        tl["p_direct"] = spec.predict(tl[SPECIALIST_FEATURES].to_numpy(np.float32), num_iteration=spec.best_iteration)
        tl["minilm"] = 0.0
        gg = g.rename(columns={"score": "p_stage2"})
        tsc = _v4_score(gg, tl, cols, lr, stats) - 0.2 * (np.nan_to_num(gg["cl"].to_numpy(), nan=0.0) < 0.5)
        is_s2 = gg["target_id"].str.startswith("S2").to_numpy()
        ones = np.ones(len(gg))
        res = {"source_fit_search": sr}
        for vname, thr in (("global", np.full(len(gg), sr["global_t"])), ("source", np.where(is_s2, sr["t_S2"], sr["t_S3"]))):
            keep = decode(tsc - thr + 0.5, ones, gg["target_id"].to_numpy(), 0.5, False, "drop")
            res[vname] = float(_f(u, gg, keep).mean())
        res["delta"] = res["source"] - res["global"]
        report[f"{source}->{target}"] = res
        print(f"LOCO {source}->{target}", json.dumps({k: v for k, v in res.items() if k != 'source_fit_search'}),
              json.dumps(sr), flush=True)
    (OUT / "source_thresholds_loco.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    import sys

    OUT.mkdir(parents=True, exist_ok=True)
    loco() if (len(sys.argv) > 1 and sys.argv[1] == "loco") else run()
