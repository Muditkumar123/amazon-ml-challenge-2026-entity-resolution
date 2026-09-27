"""V4.3 generic legal-form (terminal-token) invariance (DEC-047). Core-name views drop the last 1 / 2
normalized name tokens (no dictionary, no country). A rescue rule may only ADD pairs rejected by
V4-DIRECT-ROBUST in the CE band, and only with an independent address anchor. Rule chosen on FIT OOF.

    python -m src.corename_v43 analyze
"""

from __future__ import annotations

import json
import pickle
import re
import time

import numpy as np
import pandas as pd

from .config import ROOT, PipelineConfig

OUT = ROOT / "models" / "HYB-FULL-V4" / "CORENAME"
KEYS = ["source1_entity_id", "target_id"]
_POSTAL = re.compile(r"(?<!\d)\d{4,8}(?!\d)")


def _views(names: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    toks = names.fillna("").str.split()
    full = toks.str.join(" ").to_numpy(object)
    d1 = np.where(toks.str.len() >= 2, toks.str[:-1].str.join(" "), None)
    d2 = np.where(toks.str.len() >= 3, toks.str[:-2].str.join(" "), None)
    return full, d1, d2


def core_features(part: str, frame: pd.DataFrame) -> pd.DataFrame:
    from .preprocessing import load_normalized

    config = PipelineConfig()
    split = "test" if part == "test" else "train"
    cols = ["entity_id", "name_norm", "addr_raw"]
    q = load_normalized(split, 1, config.paths, columns=cols).set_index("entity_id")
    d = pd.concat([load_normalized(split, s, config.paths, columns=cols) for s in (2, 3)]).set_index("entity_id")
    qv, dv = _views(q["name_norm"].reindex(frame["source1_entity_id"])), _views(d["name_norm"].reindex(frame["target_id"]))
    out = pd.DataFrame(index=frame.index)
    full_exact = qv[0] == dv[0]

    def eq(a, b):
        return np.array([x is not None and y is not None and x == y for x, y in zip(a, b)])

    c1 = eq(qv[0], dv[1]) | eq(qv[1], dv[0]) | eq(qv[1], dv[1])
    c2 = c1 | eq(qv[0], dv[2]) | eq(qv[2], dv[0]) | eq(qv[2], dv[2]) | eq(qv[1], dv[2]) | eq(qv[2], dv[1])
    out["full_exact"] = full_exact
    out["core_exact_1"] = c1
    out["core_exact_2"] = c2
    out["terminal_mismatch"] = ~full_exact & c2
    qa = q["addr_raw"].reindex(frame["source1_entity_id"]).fillna("").to_numpy(object)
    da = d["addr_raw"].reindex(frame["target_id"]).fillna("").to_numpy(object)
    out["postal_shared"] = np.array([bool(set(_POSTAL.findall(a)) & set(_POSTAL.findall(b))) for a, b in zip(qa, da)])
    return out


def _v4r(band: pd.DataFrame) -> np.ndarray:
    """V4-DIRECT-ROBUST decision score (blend - 0.2 gate); keep = score >= 0.65 (ownership applied later)."""

    from .v4_dualce import OUT as V4, _design

    with open(V4 / "blend_models.pkl", "rb") as handle:
        bm = pickle.load(handle)
    cols, lr = bm["models"]["stage2_bge_direct"]
    return lr.predict_proba(_design(band, bm["stats"])[cols].to_numpy())[:, 1] - 0.2 * (band["p_lgb"].to_numpy() < 0.5)


RULES = {
    "A_core_numfirst_p0.2": lambda f: f["core"] & (f["num_first_exact"] == 1) & (f["p_stage2"] >= 0.2),
    "A_core_numfirst_p0.1": lambda f: f["core"] & (f["num_first_exact"] == 1) & (f["p_stage2"] >= 0.1),
    "A_core_numfirst_p0.3": lambda f: f["core"] & (f["num_first_exact"] == 1) & (f["p_stage2"] >= 0.3),
    "B_core_addrcos0.8_p0.2": lambda f: f["core"] & (f["cos_addr_word"].fillna(0) >= 0.8) & (f["p_stage2"] >= 0.2),
    "B_core_addrcos0.9_p0.1": lambda f: f["core"] & (f["cos_addr_word"].fillna(0) >= 0.9) & (f["p_stage2"] >= 0.1),
    "C_nameset95_postal_p0.2": lambda f: (f["name_token_set"] >= 95) & f["postal_shared"] & (f["p_stage2"] >= 0.2),
    "C_core_postal_p0.1": lambda f: f["core"] & f["postal_shared"] & (f["p_stage2"] >= 0.1),
    "D_core_numset_equal_p0.2": lambda f: f["core"] & (f["num_set_equal"] == 1) & (f["p_stage2"] >= 0.2),
    "E_terminal_numfirst_p0.2": lambda f: f["terminal_mismatch"] & (f["num_first_exact"] == 1) & (f["p_stage2"] >= 0.2),
    "E_terminal_addrcos0.8_p0.2": lambda f: f["terminal_mismatch"] & (f["cos_addr_word"].fillna(0) >= 0.8) & (f["p_stage2"] >= 0.2),
}


def analyze() -> dict:
    from .v4_dualce import _band_table

    started = time.perf_counter()
    report = {}
    frames = {}
    for part in ("fit", "legacy"):
        b = _band_table(part)
        b["v4r"] = _v4r(b)
        b["keep"] = b["v4r"] >= 0.65
        cf = core_features(part, b)
        for c in cf.columns:
            b[c] = cf[c].to_numpy()
        b["core"] = b["core_exact_1"] | b["core_exact_2"] | b["full_exact"]
        y = b["label"].to_numpy().astype(bool)
        seg = b["terminal_mismatch"].to_numpy()
        report[part] = {"band_rows": int(len(b)),
                        "terminal_mismatch": {"n": int(seg.sum()), "true_rate": float(y[seg].mean()),
                                              "accepted_rate": float(b["keep"].to_numpy()[seg].mean()),
                                              "current_FN": int((seg & y & ~b["keep"].to_numpy()).sum()),
                                              "current_FP": int((seg & ~y & b["keep"].to_numpy()).sum())},
                        "rejected_true": int((y & ~b["keep"].to_numpy()).sum()), "rules": {}}
        rej = ~b["keep"].to_numpy()
        for name, rule in RULES.items():
            add = rej & rule(b).to_numpy()
            tp, fp = int((add & y).sum()), int((add & ~y).sum())
            report[part]["rules"][name] = {"added": tp + fp, "TP": tp, "FP": fp, "precision": tp / max(tp + fp, 1)}
        frames[part] = b
        print(part, json.dumps({k: v for k, v in report[part].items() if k != "rules"}), flush=True)
        for name, r in report[part]["rules"].items():
            print("   ", name, json.dumps(r), flush=True)
    report["seconds"] = round(time.perf_counter() - started, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(report, indent=2))
    frames["legacy"][[*KEYS, "label", "keep", "core", "terminal_mismatch", "postal_shared", "full_exact", "core_exact_1", "core_exact_2"]].to_parquet(OUT / "legacy_core.parquet", index=False)
    return report


if __name__ == "__main__":
    analyze()
