"""HYB-FULL-V3 Phases 8-9 extras (DEC-041).

baselines  Paired S1 bootstrap on LEGACY_DEV_V1 of one frozen V3 decode (calibration x decoder)
           against earlier architectures. Candidate caches differ (ret-v1 / ret-v2 / ret-v3) but the
           LEGACY universe and its n_true are identical, so per-S1 F0.5 vectors are paired; a true
           match missing from a cache simply counts as a false negative for that system.
ownership  Post-decoding target-ownership check over the FULL train S1 population (every S1 of the
           ret-v3 cache decoded with the frozen rule): targets claimed by >1 S1, how many of those
           claims are true, and the LEGACY effect of letting only the top-scoring claimant keep them.

    HYB_CACHE=v3 python -m src.compare_v3 baselines --cal raw --decoder expected_f
    HYB_CACHE=v3 python -m src.compare_v3 ownership --cal raw --decoder expected_f
    python -m src.compare_v3 loco      (V3 LOCO vs the HYB-FULL-1 architecture's 250k LOCO, paired)
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .config import ROOT
from .conflict_study import paired_bootstrap
from .decoder import expected_f_decode
from .experiment import evaluate_validation
from .hybrid import _config
from .ladder import _manifest_v2, _per_s1_f, _universe
from .split import ROLE_LEGACY_DEV, role_ids
from .stack_v3 import OUT, apply_calibration

SEED = 2026 + 211
# name -> (cache module, side, stored evaluation of that system)
BASELINES_V2 = {"HYB-STACK-N (250k, ret-v2)": ("stage2_n", "HYB/STACK_N"),
                "HYB-STACK-NCE (250k, ret-v2, CE)": ("stage2_nce", "HYB/STACK_NCE"),
                "HYB-FULL-1 (full FIT, ret-v2)": ("stage2_full", "HYB/STACK_FULL")}


def _legacy_rows(directory, legacy: set[str], side: str, column: str) -> pd.DataFrame:
    value_set = pa.array(sorted(legacy), type=pa.string())
    frames = []
    for part in sorted(directory.glob("*.parquet")):
        t = pq.read_table(part, columns=["source1_entity_id", "target_id", "label"])
        mask = pc.is_in(t["source1_entity_id"], value_set=value_set)
        f = t.filter(mask).to_pandas()
        f["score"] = pq.read_table(directory / "side" / side / part.name, columns=[column]).filter(mask)[column].to_numpy()
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def _decode(frame: pd.DataFrame, universe: pd.DataFrame, config, decoder: str) -> tuple[np.ndarray, float | None]:
    if decoder == "threshold":
        val, _ = evaluate_validation(frame, universe, config)
        return frame["score"].to_numpy() >= val["threshold"], val["threshold"]
    s1_index = pd.Index(universe["source1_entity_id"]).get_indexer(frame["source1_entity_id"])
    keep, _ = expected_f_decode(s1_index, frame["score"].to_numpy(), len(universe))
    return keep, None


def _v3_frame(config, legacy: set[str], cal: str) -> pd.DataFrame:
    from .pair_cache_v3 import cache_dir

    frame = _legacy_rows(cache_dir(config), legacy, "stage2_v3", "p_stage2")
    frame["score"] = apply_calibration(frame["score"].to_numpy())[cal]
    return frame


def baselines(cal: str, decoder: str, reps: int = 10_000) -> dict:
    from .pair_cache_v2 import cache_dir as v2_dir

    config = _config()
    manifest, _ = _manifest_v2(config)
    legacy = role_ids(manifest, ROLE_LEGACY_DEV)
    universe = _universe(config, legacy)
    n_true = universe["n_true"].to_numpy()
    country = universe["country"].to_numpy()
    seg = {"India": country == "India", "US": country == "US", "truth_0": n_true == 0, "truth_1": n_true == 1,
           "truth_2plus": n_true >= 2}
    v3 = _v3_frame(config, legacy, cal)
    keep, thr = _decode(v3, universe, config, decoder)
    f_v3 = _per_s1_f(universe, v3, keep)
    report = {"treatment": f"HYB-FULL-V3 {cal}/{decoder}", "treatment_f0_5": float(f_v3.mean()),
              "treatment_threshold": thr, "comparisons": {}}
    systems = {"EXP-005F (ret-v1, single LGB)": None, **BASELINES_V2}
    for name, spec in systems.items():
        if spec is None:
            pred = pd.read_parquet(ROOT / "models" / "EXP-005F" / "legacy_dev_predictions.parquet")
            threshold = json.loads((ROOT / "models" / "EXP-005F" / "report.json").read_text())["validation"]["threshold"]
            stored = json.loads((ROOT / "models" / "EXP-005F" / "report.json").read_text())["validation"]["at_tuned_threshold"]["macro_f0_5"]
        else:
            pred = _legacy_rows(v2_dir(config), legacy, spec[0], "p_stage2")
            ev = json.loads((ROOT / "models" / spec[1] / "evaluation.json").read_text())["metrics"]["stage2"]
            threshold, stored = ev["threshold"], ev["macro_f0_5"]
        f_base = _per_s1_f(universe, pred, pred["score"].to_numpy() >= threshold)
        d = f_v3 - f_base
        report["comparisons"][name] = {
            "control_f0_5": float(f_base.mean()), "control_reported": float(stored), "control_threshold": float(threshold),
            "delta": float(d.mean()), "ci95": paired_bootstrap(d, reps, SEED)["ci95"],
            "segments": {s: float(d[m].mean()) for s, m in seg.items()},
            "s1_better": int((d > 0).sum()), "s1_worse": int((d < 0).sum())}
        print(name, json.dumps(report["comparisons"][name]), flush=True)
    (OUT / f"compare_baselines_{cal}_{decoder}.json").write_text(json.dumps(report, indent=2))
    return report


def ownership(cal: str, decoder: str, reps: int = 10_000) -> dict:
    from .pair_cache_v3 import cache_dir

    config = _config()
    directory = cache_dir(config)
    parts = sorted(directory.glob("*.parquet"))
    keys = pa.concat_tables([pq.read_table(p, columns=["source1_entity_id", "target_id", "label"]) for p in parts]).to_pandas()
    raw = pa.concat_tables([pq.read_table(directory / "side" / "stage2_v3" / p.name, columns=["p_stage2"]) for p in parts])
    p = apply_calibration(raw["p_stage2"].to_numpy())[cal]
    del raw
    t_codes = pd.factorize(keys["target_id"])[0]
    s_codes, s_uniques = pd.factorize(keys["source1_entity_id"])
    label = keys["label"].to_numpy().astype(bool)
    manifest, _ = _manifest_v2(config)
    legacy = role_ids(manifest, ROLE_LEGACY_DEV)
    universe = _universe(config, legacy)
    in_legacy = keys["source1_entity_id"].isin(legacy).to_numpy()
    lv = keys.loc[in_legacy, ["source1_entity_id", "target_id", "label"]].reset_index(drop=True)
    del keys
    threshold = None
    if decoder == "threshold":
        val, _ = evaluate_validation(lv.assign(score=p[in_legacy]), universe, config)
        threshold = val["threshold"]
        keep = p >= threshold
    else:
        keep, _ = expected_f_decode(s_codes, p, len(s_uniques))
    claims = np.bincount(t_codes[keep], minlength=t_codes.max() + 1)
    true_owners = np.bincount(t_codes[label], minlength=t_codes.max() + 1)
    contested = keep & (claims[t_codes] > 1)
    # winner-takes-all among the claimants of each contested target (ties -> lowest row)
    order = np.lexsort((-p, t_codes))
    claim_sorted = keep[order]
    first_claim = np.zeros(len(p), bool)
    ts = t_codes[order][claim_sorted]
    first = np.r_[True, ts[1:] != ts[:-1]]
    first_claim[order[claim_sorted][first]] = True
    keep_wta = keep & first_claim
    f_a = _per_s1_f(universe, lv, keep[in_legacy])
    f_b = _per_s1_f(universe, lv, keep_wta[in_legacy])
    d = f_b - f_a
    report = {"cal": cal, "decoder": decoder, "threshold": threshold, "pairs": int(len(p)), "s1": int(len(s_uniques)),
              "kept_pairs_all_train": int(keep.sum()),
              "targets_claimed": int((claims > 0).sum()), "targets_claimed_by_2plus_s1": int((claims > 1).sum()),
              "excess_claims": int(np.maximum(claims - 1, 0).sum()),
              "contested_claims": int(contested.sum()), "contested_claims_true": int((contested & label).sum()),
              "targets_with_2plus_true_owners": int((true_owners > 1).sum()),
              "legacy": {"kept_pairs": int(keep[in_legacy].sum()), "contested_claims": int(contested[in_legacy].sum()),
                         "contested_true": int((contested & label)[in_legacy].sum()),
                         "f0_5_independent": float(f_a.mean()), "f0_5_winner_takes_all": float(f_b.mean()),
                         "wta_minus_independent": float(d.mean()), "ci95": paired_bootstrap(d, reps, SEED + 1)["ci95"],
                         "s1_changed": int((d != 0).sum())}}
    (OUT / f"ownership_{cal}_{decoder}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1), flush=True)
    return report


LOCO_RUNS = {"hyb_neural_v2 (HYB-FULL-1 arch)": ("HYB", "neural_v2"), "v3_classical": ("HYB3", "v3_classical"),
             "v3_ce": ("HYB3", "v3_ce")}


def loco(reps: int = 10_000) -> dict:
    """Unseen-country transfer on the target country's LEGACY S1s: threshold carried over from the
    source country, and the threshold-free expected-F0.5 decoder; paired S1 bootstraps."""

    config = _config()
    manifest, _ = _manifest_v2(config)
    universe_all = _universe(config, role_ids(manifest, ROLE_LEGACY_DEV))
    report = {}
    for source, target in (("US", "India"), ("India", "US")):
        universe = universe_all[universe_all["country"] == target].reset_index(drop=True)
        index = pd.Index(universe["source1_entity_id"])
        f, row = {}, {}
        for name, (root, exp) in LOCO_RUNS.items():
            d = ROOT / "models" / root / "LOCO" / f"{exp}__{source}"
            pred = pd.read_parquet(d / "target_predictions.parquet")
            pred = pred[pred["source1_entity_id"].isin(index)].reset_index(drop=True)
            t = json.loads((d / "report.json").read_text())["source_tuned"]["threshold"]
            keep_e, _ = expected_f_decode(index.get_indexer(pred["source1_entity_id"]), pred["score"].to_numpy(), len(universe))
            for dec, keep in (("source_threshold", pred["score"].to_numpy() >= t), ("expected_f", keep_e)):
                f[(name, dec)] = _per_s1_f(universe, pred, keep)
                row[f"{name}/{dec}"] = float(f[(name, dec)].mean())
        comps = {}
        for dec in ("source_threshold", "expected_f"):
            for base in ("hyb_neural_v2 (HYB-FULL-1 arch)", "v3_classical"):
                d = f[("v3_ce", dec)] - f[(base, dec)]
                comps[f"v3_ce - {base} [{dec}]"] = {"delta": float(d.mean()), "ci95": paired_bootstrap(d, reps, SEED + 2)["ci95"]}
        report[f"{source}->{target}"] = {"s1": int(len(universe)), "f0_5": row, "comparisons": comps}
        print(json.dumps({f"{source}->{target}": report[f"{source}->{target}"]}, indent=1), flush=True)
    (OUT / "loco_comparison.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["baselines", "ownership", "loco"])
    parser.add_argument("--cal", default="raw", choices=["raw", "isotonic", "platt"])
    parser.add_argument("--decoder", default="expected_f", choices=["threshold", "expected_f"])
    args = parser.parse_args()
    if args.command == "loco":
        loco()
    else:
        (baselines if args.command == "baselines" else ownership)(args.cal, args.decoder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
