"""Phase 8 (DEC-032): global target assignment on out-of-sample Stage-2 scores.

Scores exist for every pair of the ret-v2 cache (OOF / out-of-sample for every S1,
DEC-031), so each target's competition is the full train S1 population, as at test time.
Rules (t = score threshold, m = margin), evaluated on LEGACY_DEV_V1 S1s:

  A  independent: keep p >= t
  B  winner-takes-all: keep p >= t only for the target's top-scoring S1
  C  margin-gated winner: as B, but if another S1 is also >= t, keep the winner only
     when top - second >= m (else the target stays unmatched)
  D  confidence + margin: keep the target's top S1 only if top >= t and
     top - second >= m, second taken over ALL candidate S1s of the target

t and m are tuned on LEGACY_DEV_V1 (model-selection bias applies); a cross-fitted
estimate (tune on one S1 half, score the other) is reported for every rule.

    python -m src.assignment --score p_stage2 --side stage2
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .conflict_study import paired_bootstrap
from .experiment import _entity_hash_fraction
from .hybrid import OUT, _config, _files, side_dir
from .ladder import _manifest_v2, _universe
from .metrics import entity_f_beta
from .split import ROLE_LEGACY_DEV, role_ids
from .config import ROOT

T_GRID = np.round(np.arange(0.30, 0.961, 0.01), 2)
M_GRID = np.array([0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5])


def _per_s1(s1_index: np.ndarray, label: np.ndarray, keep: np.ndarray, n_true: np.ndarray) -> np.ndarray:
    n = len(n_true)
    n_pred = np.bincount(s1_index[keep], minlength=n)
    tp = np.bincount(s1_index[keep], weights=label[keep].astype(np.float64), minlength=n)
    return entity_f_beta(tp, n_pred, n_true)


def run(score: str, side: str) -> dict:
    config = _config()
    parts = _files(config)
    keys = pa.concat_tables([pq.read_table(p, columns=["source1_entity_id", "target_id", "label"]) for p in parts]).to_pandas()
    p = pa.concat_tables([pq.read_table(side_dir(config, side) / q.name, columns=[score]) for q in parts])[score].to_numpy()
    t_codes = pd.factorize(keys["target_id"])[0]
    s1 = keys["source1_entity_id"].to_numpy()
    order = np.lexsort((s1, -p, t_codes))
    first = np.r_[True, t_codes[order][1:] != t_codes[order][:-1]]
    is_top1 = np.zeros(len(p), bool)
    is_top1[order[first]] = True
    top1 = np.zeros(t_codes.max() + 1, np.float32); top1[t_codes[order[first]]] = p[order[first]]
    second_rows = order[np.r_[False, first[:-1]] & ~first]  # row right after each group's first
    top2 = np.zeros_like(top1); top2[t_codes[second_rows]] = p[second_rows]
    row_top1, row_top2 = top1[t_codes], top2[t_codes]
    manifest, _ = _manifest_v2(config)
    legacy = role_ids(manifest, ROLE_LEGACY_DEV)
    universe = _universe(config, legacy)
    m = keys["source1_entity_id"].isin(legacy).to_numpy()
    s1_index = pd.Index(universe["source1_entity_id"]).get_indexer(keys.loc[m, "source1_entity_id"])
    label = keys.loc[m, "label"].to_numpy().astype(bool)
    pl, top, t1, t2 = p[m], is_top1[m], row_top1[m], row_top2[m]
    n_true = universe["n_true"].to_numpy()
    half = _entity_hash_fraction(universe["source1_entity_id"], config.split.seed + 1) < 0.5

    def keep_mask(rule, t, mm):
        if rule == "A":
            return pl >= t
        if rule == "B":
            return (pl >= t) & top
        if rule == "C":
            return (pl >= t) & top & ((t2 < t) | (t1 - t2 >= mm))
        return top & (pl >= t) & (t1 - t2 >= mm)

    results, best_f = {}, {}
    for rule in ("A", "B", "C", "D"):
        grid = []
        for t in T_GRID:
            for mm in (M_GRID if rule in ("C", "D") else [0.0]):
                f = _per_s1(s1_index, label, keep_mask(rule, t, mm), n_true)
                grid.append((t, mm, f.mean(), f[half].mean(), f[~half].mean()))
        g = pd.DataFrame(grid, columns=["t", "m", "f", "f_half", "f_other"])
        best = g.loc[g["f"].idxmax()]
        # cross-fitted: tune on one half, score the other
        tune_a, tune_b = g.loc[g["f_half"].idxmax()], g.loc[g["f_other"].idxmax()]
        cross = (float(tune_a["f_other"]) * (~half).sum() + float(tune_b["f_half"]) * half.sum()) / len(half)
        keep = keep_mask(rule, best["t"], best["m"])
        f = _per_s1(s1_index, label, keep, n_true)
        best_f[rule] = f
        results[rule] = {"t": float(best["t"]), "m": float(best["m"]), "macro_f0_5": float(f.mean()), "cross_fitted": float(cross),
                         "predicted_pairs": int(keep.sum()), "tp": int((keep & label).sum()),
                         "pair_precision": float((keep & label).sum() / max(keep.sum(), 1)),
                         "pair_recall": float((keep & label).sum() / n_true.sum()),
                         "singleton_accuracy": float((np.bincount(s1_index[keep], minlength=len(n_true))[n_true == 0] == 0).mean())}
    a_keep = keep_mask("A", results["A"]["t"], 0.0)
    for rule in ("B", "C", "D"):
        k = keep_mask(rule, results[rule]["t"], results[rule]["m"])
        removed = a_keep & ~k
        added = k & ~a_keep
        d = best_f[rule] - best_f["A"]
        results[rule].update({"vs_A_delta": float(d.mean()), "vs_A_ci95": paired_bootstrap(d, 10_000, 2026 + 89)["ci95"],
                              "removed_vs_A": int(removed.sum()), "removed_true": int((removed & label).sum()),
                              "removed_false": int((removed & ~label).sum()), "added_vs_A": int(added.sum())})
    # collisions among LEGACY-involved targets under each rule (full population competition)
    for rule in ("A", "B", "C", "D"):
        t, mm = results[rule]["t"], results[rule]["m"]
        full_keep = {"A": p >= t, "B": (p >= t) & is_top1, "C": (p >= t) & is_top1 & ((row_top2 < t) | (row_top1 - row_top2 >= mm)),
                     "D": is_top1 & (p >= t) & (row_top1 - row_top2 >= mm)}[rule]
        per_target = np.bincount(t_codes[full_keep], minlength=len(top1))
        results[rule]["collision_targets_all_train"] = int((per_target > 1).sum())
    out = ROOT / OUT / "STACK" / f"assignment_{score}.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=1), flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", default="p_stage2")
    parser.add_argument("--side", default="stage2")
    args = parser.parse_args()
    run(args.score, args.side)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
