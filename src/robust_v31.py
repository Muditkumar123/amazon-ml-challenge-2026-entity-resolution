"""HYB-FULL-V3.1 domain-robust rescue (DEC-042): post-hoc, localized, generic rules on the frozen V3.

retrieval-diag  V3.1-A: which LEGACY true pairs missed by ret-v3 would a bge-m3 NAME-ONLY channel
                recover (S1 -> address-poor targets, address-poor S1 -> all targets, address-poor
                target -> S1 from the stored neural-reverse name lists), at k = 5 / 10 / 20, and how
                many new (false) candidates each gated channel adds per S1. Labels used only to measure.

analyze         V3.1-B / C on existing scores: where the cross-encoder helps or hurts (generic pair
                segments), CE trust gates (margin blend with the classical score inside a gate) and
                quality-conditioned threshold shifts, on LEGACY_DEV_V1 and both LOCO directions.
                LEGACY: CE system = V3 Stage-2 (t = 0.67), classical = V3 Stage-1 fold mean.
                LOCO: CE system = v3_ce, classical = v3_classical (source-tuned thresholds).

    python -m src.robust_v31 retrieval-diag --device cuda:0     (shootout env)
ownership       V3.1-D on ALL labeled train S1s (FIT = out-of-fold Stage-2, LEGACY = fold mean): for targets
                claimed by >1 S1 at t, compare owner selection (A Stage-2, B Stage-1 classical,
                C Stage-2 + reverse-rank / target-similarity-rank / address bonuses) and
                drop-all / margin-gated variants.

    python -m src.robust_v31 analyze
    python -m src.robust_v31 ownership
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .config import ROOT, PipelineConfig
from .preprocessing import load_normalized

OUT = ROOT / "models" / "HYB-FULL-V3.1"
POOR_TOKENS = 2  # "address-poor" = at most 2 normalized address tokens (generic, as the R2 fallback)


def _ntok(addr: pd.Series) -> np.ndarray:
    return addr.fillna("").str.split().str.len().fillna(0).to_numpy()


def retrieval_diag(device: str, kmax: int = 20, batch: int = 2048) -> dict:
    import torch

    from .embeddings import MODELS, EmbeddingCache
    from .experiment import _safe
    from .io_utils import read_ground_truth
    from .ladder import _manifest_v2
    from .pair_cache_v3 import cache_dir
    from .retrieval_v2 import out_dir
    from .retrieval_v3 import _gather
    from .split import ROLE_LEGACY_DEV, role_ids

    config = PipelineConfig()
    manifest, _ = _manifest_v2(config)
    legacy = role_ids(manifest, ROLE_LEGACY_DEV)
    truth = read_ground_truth(config.paths.ground_truth_tsv())
    true = pd.DataFrame([(s, t) for s in sorted(legacy) for t in truth[s]], columns=["source1_entity_id", "target_id"])
    value_set = pa.array(sorted(legacy), type=pa.string())
    have = []
    for part in sorted(cache_dir(config).glob("*.parquet")):
        t = pq.read_table(part, columns=["source1_entity_id", "target_id"])
        have.append(t.filter(pc.is_in(t["source1_entity_id"], value_set=value_set)).to_pandas())
    have = pd.concat(have, ignore_index=True)
    have_keys = set(zip(have["source1_entity_id"], have["target_id"]))
    true["found"] = [k in have_keys for k in zip(true["source1_entity_id"], true["target_id"])]
    cache = EmbeddingCache(config, MODELS["bge-m3"])
    dev = torch.device(device)
    rows = []  # (s1, target, channel, rank)
    started = time.perf_counter()
    for country in sorted(manifest["country"].unique()):
        s1 = load_normalized("train", 1, config.paths, columns=["entity_id", "addr_norm"], country=country)
        s1 = s1[s1["entity_id"].isin(legacy)].reset_index(drop=True)
        q_ids = s1["entity_id"].to_numpy(object)
        s1_poor = _ntok(s1["addr_norm"]) <= POOR_TOKENS
        Q = torch.from_numpy(_gather(cache, "name", q_ids)).to(dev)
        for source in (2, 3):
            unit = f"{_safe(country)}_s{source}"
            tg = load_normalized("train", source, config.paths, columns=["entity_id", "addr_norm"], country=country)
            t_ids = tg["entity_id"].to_numpy(object)
            t_poor = _ntok(tg["addr_norm"]) <= POOR_TOKENS
            T = torch.from_numpy(_gather(cache, "name", t_ids)).to(dev)
            for channel, corpus_mask, query_mask in (("fwd_poor_targets", t_poor, np.ones(len(q_ids), bool)),
                                                     ("fwd_poor_s1_all_targets", np.ones(len(t_ids), bool), s1_poor)):
                c_idx = np.flatnonzero(corpus_mask)
                q_idx = np.flatnonzero(query_mask)
                if len(c_idx) == 0 or len(q_idx) == 0:
                    continue
                C = T[torch.from_numpy(c_idx).to(dev)]
                k = min(kmax, len(c_idx))
                with torch.no_grad():
                    for s in range(0, len(q_idx), batch):
                        qi = q_idx[s:s + batch]
                        val, pos = torch.topk(Q[torch.from_numpy(qi).to(dev)] @ C.T, k, dim=1)
                        pos = pos.cpu().numpy()
                        for r in range(k):
                            rows.append(pd.DataFrame({"source1_entity_id": q_ids[qi], "target_id": t_ids[c_idx[pos[:, r]]],
                                                      "channel": channel, "rank": r + 1}))
                del C
            # target -> S1 name lists already stored by the ret-v3 neural reverse search (top-8)
            d = out_dir(config, "nreverse")
            arrays = np.load(d / f"{unit}.npz")
            rq = pd.read_parquet(d / f"{unit}.queries.parquet")["id"].to_numpy(object)
            rd = pd.read_parquet(d / f"{unit}.docs.parquet")["id"].to_numpy(object)
            poor_q = pd.Index(t_ids[t_poor])
            docs = arrays["docs__emb_name"]
            keep_t = np.flatnonzero(pd.Index(rq).isin(poor_q))
            for r in range(docs.shape[1]):
                col = docs[keep_t, r]
                ok = col >= 0
                cand = pd.DataFrame({"source1_entity_id": rd[col[ok]], "target_id": rq[keep_t[ok]],
                                     "channel": "rev_poor_targets", "rank": r + 1})
                rows.append(cand[cand["source1_entity_id"].isin(legacy)])
            del T
            torch.cuda.empty_cache()
            print(f"[retrieval-diag] {unit} {time.perf_counter() - started:.0f}s", flush=True)
        del Q
    cand = pd.concat(rows, ignore_index=True)
    names = pd.concat([load_normalized("train", s, config.paths, columns=["entity_id", "addr_norm"]) for s in (2, 3)]).set_index("entity_id")
    s1_addr = load_normalized("train", 1, config.paths, columns=["entity_id", "addr_norm", "country"]).set_index("entity_id")
    ntok_t = _ntok(names.loc[true["target_id"], "addr_norm"].reset_index(drop=True))
    n_true = true.groupby("source1_entity_id")["target_id"].transform("size").to_numpy()
    seg = {"all": np.ones(len(true), bool), "target_addr_missing": ntok_t == 0,
           "target_addr_short_1_2": (ntok_t >= 1) & (ntok_t <= POOR_TOKENS),
           "s1_addr_poor": _ntok(s1_addr.loc[true["source1_entity_id"], "addr_norm"].reset_index(drop=True)) <= POOR_TOKENS,
           "truth_1": n_true == 1,
           "India": (s1_addr.loc[true["source1_entity_id"], "country"].to_numpy() == "India"),
           "US": (s1_addr.loc[true["source1_entity_id"], "country"].to_numpy() == "US")}
    true_keys = set(zip(true["source1_entity_id"], true["target_id"]))
    base = {name: {"true_pairs": int(m.sum()), "recall": float(true["found"][m].mean()), "misses": int((~true["found"][m]).sum())}
            for name, m in seg.items()}
    variants = {}
    specs = {f"fwd_poor_targets@{k}": [("fwd_poor_targets", k)] for k in (5, 10, 20)}
    specs.update({f"fwd_poor_s1_all_targets@{k}": [("fwd_poor_s1_all_targets", k)] for k in (5, 10, 20)})
    specs.update({f"rev_poor_targets@{k}": [("rev_poor_targets", k)] for k in (1, 3, 5, 8)})
    specs.update({f"union@{k}": [("fwd_poor_targets", k), ("fwd_poor_s1_all_targets", k), ("rev_poor_targets", min(k, 8))]
                  for k in (5, 10, 20)})
    for name, spec in specs.items():
        mask = np.zeros(len(cand), bool)
        for channel, k in spec:
            mask |= (cand["channel"].to_numpy() == channel) & (cand["rank"].to_numpy() <= k)
        keys = set(zip(cand.loc[mask, "source1_entity_id"], cand.loc[mask, "target_id"]))
        new = keys - have_keys
        recovered = np.array([(k in keys) and not f for k, f in zip(zip(true["source1_entity_id"], true["target_id"]), true["found"])])
        variants[name] = {"new_candidates": len(new), "new_candidates_per_s1": len(new) / len(legacy),
                          "new_true": int(len(new & true_keys)), "new_false_per_s1": len(new - true_keys) / len(legacy),
                          "s1_touched": int(len({s for s, _ in new})),
                          "segments": {s: {"recovered": int(recovered[m].sum()),
                                           "new_recall": float((true["found"] | recovered)[m].mean())} for s, m in seg.items()}}
        print(name, json.dumps({k: v for k, v in variants[name].items() if k != "segments"}),
              {s: round(v["new_recall"], 5) for s, v in variants[name]["segments"].items()}, flush=True)
    report = {"legacy_s1": len(legacy), "base": base, "variants": variants, "seconds": round(time.perf_counter() - started, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "retrieval_diag.json").write_text(json.dumps(report, indent=2))
    cand.to_parquet(OUT / "retrieval_diag_candidates.parquet", index=False)
    return report


MAIN_COLS = ["addr_missing_d", "ntok_d_addr_word", "ntok_q_addr_word", "cos_addr_word", "name_token_set", "name_nonlatin_q",
             "name_nonlatin_d", "group_size", "src_forward", "src_reverse", "src_fallback", "src_mapped", "src_neural",
             "rev_rank_char3_addr", "rev_rank_name_addr_word", "nrev_rank_name", "label"]
SIDE_COLS = {"competition": ["tgt_sim_margin", "tgt_cand_count", "tgt_n_high_competitors"], "stage1_v3": ["p_lgb"],
             "stage2_v3": ["p_stage2"], "ce_v3": ["ce_score"], "stage1_s2feat_v3": ["t_margin_lgb"]}
T_CE = 0.67


def load_frame(ids: set[str] | None) -> pd.DataFrame:
    """ret-v3 cache rows (all S1s when ids is None) with the analysis columns and frozen V3 scores."""

    from .pair_cache_v3 import cache_dir

    config = PipelineConfig()
    directory = cache_dir(config)
    value_set = pa.array(sorted(ids), type=pa.string()) if ids is not None else None
    frames = []
    for part in sorted(directory.glob("*.parquet")):
        t = pq.read_table(part, columns=["source1_entity_id", "target_id", *MAIN_COLS])
        mask = pc.is_in(t["source1_entity_id"], value_set=value_set) if value_set is not None else None
        f = (t.filter(mask) if mask is not None else t).to_pandas()
        for side, cols in SIDE_COLS.items():
            st = pq.read_table(directory / "side" / side / part.name, columns=cols)
            st = st.filter(mask) if mask is not None else st
            for c in cols:
                f[c] = st[c].to_numpy()
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def segments(f: pd.DataFrame, cl: np.ndarray, ce: np.ndarray, t_cl: float, t_ce: float) -> dict[str, np.ndarray]:
    miss = (f["addr_missing_d"].to_numpy() == 1) | (f["ntok_q_addr_word"].to_numpy() == 0)
    short = ~miss & ((f["ntok_d_addr_word"].to_numpy() <= POOR_TOKENS) | (f["ntok_q_addr_word"].to_numpy() <= POOR_TOKENS))
    n_src = f[["src_forward", "src_reverse", "src_fallback", "src_mapped", "src_neural"]].to_numpy().sum(axis=1)
    margin = np.nan_to_num(f["tgt_sim_margin"].to_numpy(), nan=0.0)
    name = f["name_token_set"].to_numpy()
    cross = f["name_nonlatin_q"].to_numpy() != f["name_nonlatin_d"].to_numpy()
    gs = f["group_size"].to_numpy()
    return {"addr_missing": miss, "addr_short": short, "addr_poor": miss | short,
            "addr_high_quality": np.nan_to_num(f["cos_addr_word"].to_numpy()) >= 0.8,
            "tgt_margin_low": margin < 0.05, "tgt_margin_high": margin >= 0.2,
            "retrieval_agreement_low": n_src <= 1, "retrieval_agreement_high": n_src >= 3,
            "same_script": ~cross, "cross_script": cross, "candidates_lt_30": gs < 30, "candidates_ge_60": gs >= 60,
            "name_sim_lt_70": name < 70, "name_sim_70_90": (name >= 70) & (name < 90), "name_sim_ge_90": name >= 90,
            "classical_p_lt_0_3": cl < 0.3, "classical_p_0_3_0_7": (cl >= 0.3) & (cl < 0.7), "classical_p_ge_0_7": cl >= 0.7,
            "ce_accepts_classical_rejects": (ce >= t_ce) & (cl < t_cl), "classical_accepts_ce_rejects": (cl >= t_cl) & (ce < t_ce),
            "ambiguous_addr_poor": (miss | short) & (margin < 0.05)}


def _systems():
    """[(name, frame, universe, cl, ce, t_cl, t_ce)] for LEGACY and both LOCO directions."""

    from .experiment import evaluate_validation
    from .ladder import _manifest_v2, _universe
    from .split import ROLE_LEGACY_DEV, role_ids

    config = PipelineConfig()
    manifest, _ = _manifest_v2(config)
    legacy = role_ids(manifest, ROLE_LEGACY_DEV)
    universe = _universe(config, legacy)
    frame = load_frame(legacy)
    val, _ = evaluate_validation(frame.assign(score=frame["p_lgb"]), universe, config)
    out = [("LEGACY", frame, universe, frame["p_lgb"].to_numpy(), frame["p_stage2"].to_numpy(), val["threshold"], T_CE)]
    keys = ["source1_entity_id", "target_id"]
    for source, target in (("US", "India"), ("India", "US")):
        u = universe[universe["country"] == target].reset_index(drop=True)
        runs = {}
        for exp in ("v3_classical", "v3_ce"):
            d = ROOT / "models" / "HYB3" / "LOCO" / f"{exp}__{source}"
            pred = pd.read_parquet(d / "target_predictions.parquet", columns=[*keys, "score"])
            runs[exp] = (pred.rename(columns={"score": exp}), json.loads((d / "report.json").read_text())["source_tuned"]["threshold"])
        f = frame[frame["source1_entity_id"].isin(set(u["source1_entity_id"]))]
        f = f.merge(runs["v3_classical"][0], on=keys, how="inner").merge(runs["v3_ce"][0], on=keys, how="inner").reset_index(drop=True)
        out.append((f"{source}->{target}", f, u, f["v3_classical"].to_numpy(), f["v3_ce"].to_numpy(),
                    runs["v3_classical"][1], runs["v3_ce"][1]))
    return out


def analyze(reps: int = 2000) -> dict:
    from .conflict_study import paired_bootstrap
    from .ladder import _per_s1_f

    systems = _systems()
    report = {"systems": {}, "segments": {}, "gates": {}, "thresholds": {}, "address_poor": {}}
    gate_specs = [(g, a) for g in ("addr_poor", "tgt_margin_low", "ambiguous_addr_poor", "ce_accepts_classical_rejects",
                                   "retrieval_agreement_low", "cross_script") for a in (0.0, 0.5)]
    shift_specs = [(g, d) for g in ("addr_poor", "tgt_margin_low", "ambiguous_addr_poor", "ce_accepts_classical_rejects_0_3")
                   for d in (0.05, 0.1, 0.2)]
    for name, f, u, cl, ce, t_cl, t_ce in systems:
        label = f["label"].to_numpy().astype(bool)
        seg = segments(f, cl, ce, t_cl, t_ce)
        seg["ce_accepts_classical_rejects_0_3"] = (ce >= t_ce) & (cl < 0.3)
        base_keep = ce >= t_ce
        f_base = _per_s1_f(u, f, base_keep)
        f_cl = _per_s1_f(u, f, cl >= t_cl)
        s1_poor = set(f.loc[seg["addr_poor"], "source1_entity_id"])
        s1_true_missing = set(f.loc[label & (f["addr_missing_d"].to_numpy() == 1), "source1_entity_id"])
        poor_mask = u["source1_entity_id"].isin(s1_poor).to_numpy()
        miss_mask = u["source1_entity_id"].isin(s1_true_missing).to_numpy()
        report["systems"][name] = {"pairs": int(len(f)), "s1": int(len(u)), "t_classical": float(t_cl), "t_ce": float(t_ce),
                                   "f0_5_ce": float(f_base.mean()), "f0_5_classical": float(f_cl.mean()),
                                   "s1_addr_poor": int(poor_mask.sum()), "s1_true_target_addr_missing": int(miss_mask.sum())}
        report["segments"][name] = {}
        for sname, m in seg.items():
            keep = np.where(m, cl >= t_cl, base_keep)  # classical decisions inside the segment only
            d = _per_s1_f(u, f, keep) - f_base
            ce_ok, cl_ok = base_keep == label, (cl >= t_cl) == label
            report["segments"][name][sname] = {"pairs": int(m.sum()), "CLASSICAL_CORRECT_CE_WRONG": int((m & cl_ok & ~ce_ok).sum()),
                                               "CE_CORRECT_CLASSICAL_WRONG": int((m & ce_ok & ~cl_ok).sum()),
                                               "delta_f0_5_classical_inside": float(d.mean())}
        report["gates"][name] = {}
        for g, a in gate_specs:
            m = seg[g]
            alpha = np.where(m, a, 1.0)
            keep = alpha * (ce - t_ce) + (1 - alpha) * (cl - t_cl) >= 0
            fv = _per_s1_f(u, f, keep)
            d = fv - f_base
            report["gates"][name][f"{g}@alpha={a}"] = {"f0_5": float(fv.mean()), "delta": float(d.mean()),
                                                       "ci95": paired_bootstrap(d, reps, 2026)["ci95"],
                                                       "addr_poor_delta": float(d[poor_mask].mean()) if poor_mask.any() else None,
                                                       "true_missing_delta": float(d[miss_mask].mean()) if miss_mask.any() else None,
                                                       "predicted_pairs": int(keep.sum())}
        report["thresholds"][name] = {}
        for g, dt in shift_specs:
            keep = ce >= t_ce + np.where(seg[g], dt, 0.0)
            fv = _per_s1_f(u, f, keep)
            d = fv - f_base
            report["thresholds"][name][f"{g}+{dt}"] = {"f0_5": float(fv.mean()), "delta": float(d.mean()),
                                                       "ci95": paired_bootstrap(d, reps, 2026)["ci95"],
                                                       "addr_poor_delta": float(d[poor_mask].mean()) if poor_mask.any() else None,
                                                       "true_missing_delta": float(d[miss_mask].mean()) if miss_mask.any() else None}
        report["address_poor"][name] = {"ce_f0_5_addr_poor_s1": float(f_base[poor_mask].mean()),
                                        "ce_f0_5_true_target_addr_missing": float(f_base[miss_mask].mean()),
                                        "classical_f0_5_addr_poor_s1": float(f_cl[poor_mask].mean()),
                                        "classical_f0_5_true_target_addr_missing": float(f_cl[miss_mask].mean())}
        print(name, json.dumps(report["systems"][name]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis_bc.json").write_text(json.dumps(report, indent=2))
    return report


def disagreement_grid(reps: int = 5000) -> dict:
    """V3.1-B/C selected family: when the classical score is low (< cut) but the CE system accepts,
    require the CE score to clear t_ce + delta. Small grid; chosen on LOCO average / worst case with
    LEGACY loss <= 0.0003."""

    from .conflict_study import paired_bootstrap
    from .ladder import _per_s1_f
    from .metrics import evaluate_entity_level

    systems = _systems()
    grid = [(cut, dt) for cut in (0.2, 0.3, 0.5) for dt in (0.1, 0.2, 0.25, 0.3)]
    report = {}
    for name, f, u, cl, ce, t_cl, t_ce in systems:
        label = f["label"].to_numpy().astype(bool)
        s1_index = pd.Index(u["source1_entity_id"]).get_indexer(f["source1_entity_id"])
        n_true = u["n_true"].to_numpy()
        miss = u["source1_entity_id"].isin(set(f.loc[label & (f["addr_missing_d"].to_numpy() == 1), "source1_entity_id"])).to_numpy()
        base = _per_s1_f(u, f, ce >= t_ce)
        rows = {}
        for cut, dt in grid:
            keep = ce >= t_ce + np.where(cl < cut, dt, 0.0)
            fv = _per_s1_f(u, f, keep)
            d = fv - base
            m = evaluate_entity_level(n_true, s1_index[keep], label[keep])
            rows[f"cut{cut}+{dt}"] = {"f0_5": float(fv.mean()), "delta": float(d.mean()),
                                      "ci95": paired_bootstrap(d, reps, 2026)["ci95"], "true_missing_delta": float(d[miss].mean()),
                                      "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
                                      "pairs_removed": int(((ce >= t_ce) & ~keep).sum()),
                                      "removed_true": int(((ce >= t_ce) & ~keep & label).sum())}
        report[name] = {"base_f0_5": float(base.mean()), "rows": rows}
    summary = {}
    for key in report["LEGACY"]["rows"]:
        lo = [report[n]["rows"][key]["delta"] for n in ("US->India", "India->US")]
        summary[key] = {"legacy": report["LEGACY"]["rows"][key]["delta"], "loco_mean": float(np.mean(lo)), "loco_worst": float(min(lo)),
                        "us_india": lo[0], "india_us": lo[1]}
        print(f"{key:14s} LEGACY {summary[key]['legacy']:+.5f} US->India {lo[0]:+.5f} India->US {lo[1]:+.5f} "
              f"mean {np.mean(lo):+.5f} | removed {report['LEGACY']['rows'][key]['pairs_removed']} (true {report['LEGACY']['rows'][key]['removed_true']})", flush=True)
    report["summary"] = summary
    (OUT / "disagreement_grid.json").write_text(json.dumps(report, indent=2))
    return report


GATE_CUT, GATE_DELTA = 0.5, 0.2  # selected in disagreement_grid (LEGACY loss <= 0.0003, best LOCO mean)


def decode(p2: np.ndarray, p1: np.ndarray, targets: np.ndarray, t: float, gate: bool, owner: str) -> np.ndarray:
    """keep mask: Stage-2 >= t (+GATE_DELTA where Stage-1 < GATE_CUT); then target ownership over the
    whole decoded population: 'independent' | 'wta' (top Stage-2 claimant) | 'drop' (contested -> none)."""

    thr = t + (np.where(p1 < GATE_CUT, GATE_DELTA, 0.0) if gate else 0.0)
    keep = p2 >= thr
    if owner == "independent":
        return keep
    kept = np.flatnonzero(keep)
    codes = pd.factorize(targets[kept])[0]
    claims = np.bincount(codes)[codes]
    if owner == "drop":
        keep = keep.copy()
        keep[kept[claims > 1]] = False
        return keep
    order = np.lexsort((-p2[kept], codes))
    first = np.r_[True, codes[order][1:] != codes[order][:-1]]
    out = np.zeros(len(p2), bool)
    out[kept[order[first]]] = True
    return out


def robust_eval(reps: int = 10_000) -> dict:
    from .conflict_study import paired_bootstrap
    from .ladder import _manifest_v2, _per_s1_f, _universe
    from .metrics import evaluate_entity_level
    from .pair_cache_v3 import cache_dir
    from .split import ROLE_LEGACY_DEV, role_ids

    config = PipelineConfig()
    directory = cache_dir(config)
    parts = sorted(directory.glob("*.parquet"))
    keys = pa.concat_tables([pq.read_table(p, columns=["source1_entity_id", "target_id", "label"]) for p in parts]).to_pandas()
    p2 = pa.concat_tables([pq.read_table(directory / "side" / "stage2_v3" / p.name, columns=["p_stage2"]) for p in parts])["p_stage2"].to_numpy()
    p1 = pa.concat_tables([pq.read_table(directory / "side" / "stage1_v3" / p.name, columns=["p_lgb"]) for p in parts])["p_lgb"].to_numpy()
    manifest, _ = _manifest_v2(config)
    legacy = role_ids(manifest, ROLE_LEGACY_DEV)
    universe = _universe(config, legacy)
    in_leg = keys["source1_entity_id"].isin(legacy).to_numpy()
    lv = keys[in_leg].reset_index(drop=True)
    s1_index = pd.Index(universe["source1_entity_id"]).get_indexer(lv["source1_entity_id"])
    label = lv["label"].to_numpy().astype(bool)
    targets = keys["target_id"].to_numpy()
    addr = pa.concat_tables([pq.read_table(p, columns=["addr_missing_d"]) for p in parts])["addr_missing_d"].to_numpy()[in_leg]
    miss = universe["source1_entity_id"].isin(set(lv.loc[label & (addr == 1), "source1_entity_id"])).to_numpy()
    variants = {"V3_independent": (False, "independent"), "V3_OWN (wta, submitted)": (False, "wta"),
                "drop_contested": (False, "drop"), "gate": (True, "independent"), "gate+wta": (True, "wta"),
                "gate+drop (V3.1-ROBUST)": (True, "drop")}
    f, report = {}, {"legacy": {}, "loco": {}}
    for name, (gate, owner) in variants.items():
        keep = decode(p2, p1, targets, T_CE, gate, owner)[in_leg]
        f[name] = _per_s1_f(universe, lv, keep)
        m = evaluate_entity_level(universe["n_true"].to_numpy(), s1_index[keep], label[keep])
        report["legacy"][name] = {"f0_5": float(f[name].mean()), "macro_precision": m["macro_precision"],
                                  "macro_recall": m["macro_recall"], "pair_precision": m["pair_precision"],
                                  "true_target_addr_missing_f0_5": float(f[name][miss].mean())}
    base = "V3_OWN (wta, submitted)"
    for name in variants:
        if name != base:
            d = f[name] - f[base]
            report["legacy"][name]["vs_V3_OWN"] = {"delta": float(d.mean()), "ci95": paired_bootstrap(d, reps, 2026 + 311)["ci95"],
                                                   "true_target_addr_missing_delta": float(d[miss].mean()),
                                                   "s1_better": int((d > 0).sum()), "s1_worse": int((d < 0).sum())}
        print("LEGACY", name, json.dumps(report["legacy"][name]), flush=True)
    del keys, p2, p1
    # LOCO: same rule with the LOCO systems (ownership over the target-country LEGACY population only)
    for source, target in (("US", "India"), ("India", "US")):
        u = universe[universe["country"] == target].reset_index(drop=True)
        runs = {}
        for exp in ("v3_classical", "v3_ce"):
            d = ROOT / "models" / "HYB3" / "LOCO" / f"{exp}__{source}"
            runs[exp] = (pd.read_parquet(d / "target_predictions.parquet"), json.loads((d / "report.json").read_text())["source_tuned"]["threshold"])
        ce = runs["v3_ce"][0]
        cl = runs["v3_classical"][0].rename(columns={"score": "cl"})[["source1_entity_id", "target_id", "cl"]]
        g = ce.merge(cl, on=["source1_entity_id", "target_id"], how="left").reset_index(drop=True)
        t_ce = runs["v3_ce"][1]
        res, fl = {}, {}
        for name, (gate, owner) in variants.items():
            keep = decode(g["score"].to_numpy(), np.nan_to_num(g["cl"].to_numpy(), nan=0.0), g["target_id"].to_numpy(), t_ce, gate, owner)
            fl[name] = _per_s1_f(u, g, keep)
            res[name] = {"f0_5": float(fl[name].mean())}
        for name in variants:
            if name != base:
                d = fl[name] - fl[base]
                res[name]["vs_V3_OWN"] = {"delta": float(d.mean()), "ci95": paired_bootstrap(d, reps, 2026 + 313)["ci95"]}
        report["loco"][f"{source}->{target}"] = res
        print(f"LOCO {source}->{target}", json.dumps({k: round(v["f0_5"], 5) for k, v in res.items()}), flush=True)
    (OUT / "robust_eval.json").write_text(json.dumps(report, indent=2))
    return report


def ownership(taus=(0.67, 0.5, 0.3)) -> dict:
    from .ladder import _manifest_v2
    from .metrics import entity_f_beta
    from .pair_cache_v3 import cache_dir
    from .split import ROLE_LEGACY_DEV, role_ids

    config = PipelineConfig()
    directory = cache_dir(config)
    parts = sorted(directory.glob("*.parquet"))
    cols = ["source1_entity_id", "target_id", "label", "rev_rank_char3_addr", "rev_rank_name_addr_word", "cos_addr_word",
            "name_token_set", "ntok_d_addr_word", "addr_missing_d"]
    frames, n_true_all = [], {}
    for part in parts:
        p2 = pq.read_table(directory / "side" / "stage2_v3" / part.name, columns=["p_stage2"])["p_stage2"].to_numpy()
        m = p2 >= min(taus)
        t = pq.read_table(part, columns=cols).to_pandas()
        lab = t[["source1_entity_id", "label"]]
        for s1, n in lab[lab["label"] == 1].groupby("source1_entity_id").size().items():
            n_true_all[s1] = n_true_all.get(s1, 0) + int(n)
        f = t[m].reset_index(drop=True)
        f["p_stage2"] = p2[m]
        f["p_lgb"] = pq.read_table(directory / "side" / "stage1_v3" / part.name, columns=["p_lgb"])["p_lgb"].to_numpy()[m]
        f["tgt_sim_rank"] = pq.read_table(directory / "side" / "competition" / part.name, columns=["tgt_sim_rank"])["tgt_sim_rank"].to_numpy()[m]
        frames.append(f)
    f = pd.concat(frames, ignore_index=True)
    manifest, _ = _manifest_v2(config)
    legacy = role_ids(manifest, ROLE_LEGACY_DEV)
    rev_best = np.fmin(f["rev_rank_char3_addr"].to_numpy(), f["rev_rank_name_addr_word"].to_numpy())
    f["score_A"] = f["p_stage2"]
    f["score_B"] = f["p_lgb"]
    f["score_C"] = (f["p_stage2"] + 0.1 * (rev_best == 1) + 0.1 * (f["tgt_sim_rank"].to_numpy() == 1)
                    + 0.05 * np.nan_to_num(f["cos_addr_word"].to_numpy()))
    report = {}
    for tau in taus:
        k = f[f["p_stage2"] >= tau].reset_index(drop=True)
        claims = k.groupby("target_id")["source1_entity_id"].transform("size").to_numpy()
        c = k[claims > 1].reset_index(drop=True)
        n_contested = int(c["target_id"].nunique())
        has_true = c.groupby("target_id")["label"].transform("sum").to_numpy() > 0
        out = {"contested_targets": n_contested, "contested_claims": int(len(c)),
               "contested_with_true_owner": int(c.loc[has_true, "target_id"].nunique()),
               "addr_poor_target_share": float((c["ntok_d_addr_word"].to_numpy() <= POOR_TOKENS).mean()) if len(c) else None,
               "rules": {}}
        # S1-level F over the S1s involved in contests (other S1s are identical under every rule)
        s1_inv = pd.Index(c["source1_entity_id"].unique())
        k_inv = k[k["source1_entity_id"].isin(s1_inv)].reset_index(drop=True)
        in_contest = k_inv["target_id"].isin(set(c["target_id"])).to_numpy()
        s_idx = s1_inv.get_indexer(k_inv["source1_entity_id"])
        n_true = np.array([n_true_all.get(s, 0) for s in s1_inv])
        lab = k_inv["label"].to_numpy().astype(float)
        poor_t = (k_inv["ntok_d_addr_word"].to_numpy() <= POOR_TOKENS) & in_contest
        s1_poor = np.zeros(len(s1_inv), bool); s1_poor[np.unique(s_idx[poor_t])] = True
        is_legacy = s1_inv.isin(legacy)

        def f_of(keep):
            n_pred = np.bincount(s_idx[keep], minlength=len(s1_inv))
            tp = np.bincount(s_idx[keep], weights=lab[keep], minlength=len(s1_inv))
            return entity_f_beta(tp, n_pred, n_true)

        base = f_of(np.ones(len(k_inv), bool))
        variants = {"independent": np.ones(len(k_inv), bool), "drop_all_contested": ~in_contest}
        for rule in ("A", "B", "C"):
            sc = k_inv[f"score_{rule}"].to_numpy()
            order = np.lexsort((-sc, k_inv["target_id"].to_numpy()))
            tg = k_inv["target_id"].to_numpy()[order]
            first = np.r_[True, tg[1:] != tg[:-1]]
            win = np.zeros(len(k_inv), bool); win[order[first]] = True
            variants[f"wta_{rule}"] = ~in_contest | win
            srt = sc[order]
            second = np.where(np.r_[tg[1:] == tg[:-1], False], np.r_[srt[1:], 0.0], 0.0)
            margin = np.zeros(len(k_inv)); margin[order] = np.where(first, srt - second, 0.0)
            for mm in (0.05, 0.1, 0.2):
                variants[f"wta_{rule}_margin{mm}_else_drop"] = ~in_contest | (win & (margin >= mm))
            if rule in ("A", "B", "C"):
                tw = k_inv.loc[in_contest & win, "label"].to_numpy()
                out[f"owner_accuracy_{rule}"] = float(tw.sum() / max(out["contested_with_true_owner"], 1))
        for vname, keep in variants.items():
            fv = f_of(keep)
            d = fv - base
            out["rules"][vname] = {"delta_sum_vs_independent": float(d.sum()), "delta_mean_involved_s1": float(d.mean()),
                                   "delta_mean_addr_poor_s1": float(d[s1_poor].mean()) if s1_poor.any() else None,
                                   "delta_sum_legacy": float(d[is_legacy].sum()), "s1_better": int((d > 0).sum()),
                                   "s1_worse": int((d < 0).sum())}
        out["involved_s1"] = int(len(s1_inv))
        report[f"tau={tau}"] = out
        print(tau, json.dumps({k2: v for k2, v in out.items() if k2 != "rules"}), flush=True)
        for vname, r in out["rules"].items():
            print("   ", vname, json.dumps(r), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ownership.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["retrieval-diag", "analyze", "ownership", "grid", "robust-eval"])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.command == "retrieval-diag":
        report = retrieval_diag(args.device)
        print(json.dumps(report["base"], indent=1))
    elif args.command == "analyze":
        analyze()
    elif args.command == "grid":
        disagreement_grid()
    elif args.command == "robust-eval":
        robust_eval()
    else:
        ownership()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
