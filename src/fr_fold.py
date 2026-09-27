"""V3.2-FR (DEC-044): generic test-time Latin-diacritic folding of the cross-encoder input.

Evidence (models/FRANCE-STYLE/): unlabeled test France differs from train mainly by Latin accents
(38% of records vs 0-7%), hyphens and casing; norm-v1 already strips accents / hyphens / case for
every lexical feature, but the BGE cross-encoder reads raw text and loses 0.0071 AUC when accents are
injected into LEGACY targets. Folding maps Latin letters with diacritics (U+00C0-U+024F) to their
base letter on BOTH sides for every pair; all other scripts are untouched, so pairs whose text does
not change keep bit-identical CE scores and only changed pairs are re-scored. No country rule.

    python -m src.fr_fold test-rescore --fold 0 --device cuda:1     (shootout env)
    python -m src.fr_fold legacy-eval --device cuda:0                (shootout env)
    python -m src.fr_fold test-side                                   (ber310)
"""

from __future__ import annotations

import argparse
import json
import time
import unicodedata

import numpy as np
import pandas as pd

from .config import ROOT

V3 = ROOT / "models" / "HYB-FULL-V3"
OUT = ROOT / "models" / "FRANCE-STYLE"
_FOLD = {}
for code in range(0x00C0, 0x0250):
    ch = chr(code)
    base = unicodedata.normalize("NFKD", ch)[0]
    if base != ch and base.isascii() and base.isalpha():
        _FOLD[code] = base
_FOLD.update({ord("ß"): "ss", ord("æ"): "ae", ord("Æ"): "AE", ord("œ"): "oe", ord("Œ"): "OE", ord("ø"): "o", ord("Ø"): "O"})


def fold(texts: pd.Series) -> pd.Series:
    return texts.str.translate(_FOLD)


def _model(fold_id: int, device: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    d = V3 / "CE" / f"model_fold{fold_id}"
    return AutoTokenizer.from_pretrained(d), AutoModelForSequenceClassification.from_pretrained(d).to(device).eval()


def test_rescore(fold_id: int, device: str) -> dict:
    from .v4_dualce import _predict

    h = pd.read_parquet(V3 / "CE" / "TEST" / "hardset_test.parquet", columns=["text_q", "text_d"])
    fq, fd = fold(h["text_q"]), fold(h["text_d"])
    changed = np.flatnonzero(((fq != h["text_q"]) | (fd != h["text_d"])).to_numpy())
    tok, model = _model(fold_id, device)
    t0 = time.perf_counter()
    p = _predict(model, tok, pd.DataFrame({"text_q": fq.to_numpy()[changed], "text_d": fd.to_numpy()[changed]}), device, batch=512)
    pd.DataFrame({"row": changed, "ce": p}).to_parquet(OUT / f"test_fold{fold_id}.parquet", index=False)
    info = {"fold": fold_id, "band_pairs": int(len(h)), "changed_pairs": int(len(changed)), "seconds": round(time.perf_counter() - t0, 1)}
    print(json.dumps(info), flush=True)
    return info


def legacy_eval(device: str) -> dict:
    """LEGACY band CE variants (mean of the 3 V3 fold models): clean raw (= V3), clean folded,
    accent-injected raw (stress), accent-injected folded. Saved for the Stage-2 recomputation."""

    from .v4_dualce import _predict

    rng = np.random.default_rng(2026)
    acc = {"e": "é", "a": "à", "c": "ç", "o": "ô", "i": "î", "u": "ù", "E": "É", "A": "À"}
    h = pd.read_parquet(V3 / "CE" / "hardset_legacy.parquet")

    def inject(s: pd.Series) -> pd.Series:  # generic accent noise on the text after the NAME tag
        return s.map(lambda t: t[:t.index("]") + 1] + "".join(acc[c] if c in acc and rng.random() < 0.3 else c for c in t[t.index("]") + 1:]))

    variants = {"clean_folded": (fold(h["text_q"]), fold(h["text_d"])),
                "stress_raw": (inject(h["text_q"]), inject(h["text_d"]))}
    variants["stress_folded"] = (fold(variants["stress_raw"][0]), fold(variants["stress_raw"][1]))
    out = h[["source1_entity_id", "target_id", "label"]].copy()
    models = [_model(f, device) for f in range(3)]
    for name, (tq, td) in variants.items():
        changed = np.flatnonzero(((tq != h["text_q"]) | (td != h["text_d"])).to_numpy())
        frame = pd.DataFrame({"text_q": tq.to_numpy()[changed], "text_d": td.to_numpy()[changed]})
        new = np.mean([_predict(m, t, frame, device, batch=512) for t, m in models], axis=0)
        out[name] = np.nan
        out.loc[changed, name] = new
        out[f"{name}_changed"] = False
        out.loc[changed, f"{name}_changed"] = True
        print(name, "changed", len(changed), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / "legacy_ce_variants.parquet", index=False)
    return {k: int(out[f"{k}_changed"].sum()) for k in variants}


def legacy_stage2() -> dict:
    """Recompute the frozen V3 Stage-2 (mean of the 3 fold models) on LEGACY with each CE variant
    (ce_score / ce_vs_lgb replaced on changed band rows only) and score V3 (t=0.67) and V3.1 gate decodes.
    Run with HYB_CACHE=v3."""

    import lightgbm as lgb

    from .conflict_study import paired_bootstrap
    from .hybrid import _config
    from .ladder import _manifest_v2, _per_s1_f, _universe
    from .metrics import evaluate_entity_level
    from .split import ROLE_LEGACY_DEV, role_ids
    from .stack_v3 import OUT as V3OUT, feature_names, load_matrix, stage2_spec

    config = _config()
    manifest, _ = _manifest_v2(config)
    legacy = role_ids(manifest, ROLE_LEGACY_DEV)
    universe = _universe(config, legacy)
    spec = stage2_spec(config, ["base", "retrieval", "competition", "neural"], "stage1", True)
    features = feature_names(spec)
    X, y, _, _, keys = load_matrix(config, legacy, spec, want_keys=True)
    models = [lgb.Booster(model_file=str(V3OUT / f"stage2_fold{f}.txt")) for f in range(3)]
    assert models[0].feature_name() == features
    i_ce, i_vs, i_pl = features.index("ce_score"), features.index("ce_vs_lgb"), features.index("p_lgb")
    var = pd.read_parquet(OUT / "legacy_ce_variants.parquet")
    pos = keys.reset_index().merge(var, on=["source1_entity_id", "target_id"], how="left")
    frame = keys.assign(label=y)
    label = y.astype(bool)
    n_true = universe["n_true"].to_numpy()
    s1_index = pd.Index(universe["source1_entity_id"]).get_indexer(keys["source1_entity_id"])
    p1 = X[:, i_pl].copy()

    def predict(Xv):
        return np.mean([m.predict(Xv, num_threads=48) for m in models], axis=0)

    scores = {"V3": predict(X)}
    for name in ("clean_folded", "stress_raw", "stress_folded"):
        Xv = X.copy()
        ch = pos[f"{name}_changed"].fillna(False).to_numpy(bool)
        Xv[ch, i_ce] = pos[name].to_numpy()[ch]
        Xv[ch, i_vs] = Xv[ch, i_ce] - p1[ch]
        scores[name] = predict(Xv)
    report, f = {}, {}
    for name, sc in scores.items():
        for dec in ("t0.67", "gate"):
            keep = sc >= 0.67 + (np.where(p1 < 0.5, 0.2, 0.0) if dec == "gate" else 0.0)
            f[(name, dec)] = _per_s1_f(universe, frame, keep)
            m = evaluate_entity_level(n_true, s1_index[keep], label[keep])
            report[f"{name}/{dec}"] = {"f0_5": float(f[(name, dec)].mean()), "macro_precision": m["macro_precision"],
                                       "macro_recall": m["macro_recall"]}
    for dec in ("t0.67", "gate"):
        for a, b in (("V3", "clean_folded"), ("stress_raw", "stress_folded"), ("V3", "stress_raw")):
            d = f[(b, dec)] - f[(a, dec)]
            report[f"{b} - {a} [{dec}]"] = {"delta": float(d.mean()), "ci95": paired_bootstrap(d, 5000, 2026 + 503)["ci95"]}
    (OUT / "legacy_stage2_fold.json").write_text(json.dumps(report, indent=2))
    for k, v in report.items():
        print(k, json.dumps(v), flush=True)
    return report


def test_side() -> dict:
    """ce_test_fold (folded CE mean on changed band rows, V3 CE elsewhere) and stage2_test_fold (frozen V3
    Stage-2 fold mean) on the ret-v3 test cache. Decode afterwards with test_hybrid write
    --score-side stage2_test_fold (same V3.1-ROBUST rule)."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    from . import test_hybrid as th

    config, _ = th._test_mode("v3")
    from .hybrid import _files, side_dir

    h = pd.read_parquet(V3 / "CE" / "TEST" / "hardset_test.parquet", columns=["source1_entity_id", "target_id"])
    parts_ = [pd.read_parquet(OUT / f"test_fold{f}.parquet") for f in range(3)]
    assert all((p["row"].to_numpy() == parts_[0]["row"].to_numpy()).all() for p in parts_)
    rows = parts_[0]["row"].to_numpy()
    new = pd.Series(np.mean([p["ce"].to_numpy() for p in parts_], axis=0),
                    index=pd.MultiIndex.from_frame(h.iloc[rows].reset_index(drop=True)))
    models, features = th._boosters(th.ARCH["v3"]["stage2"])
    sides = {**th._base_sides(), "s2feat_test": [c for c in features if c in th.S2_NAMES], "ce_test_fold": ["ce_score", "ce_vs_lgb"]}
    out_ce, out_s2 = side_dir(config, "ce_test_fold"), side_dir(config, "stage2_test_fold")
    out_ce.mkdir(parents=True, exist_ok=True)
    out_s2.mkdir(parents=True, exist_ok=True)
    changed = 0
    for part in _files(config):
        keys = pq.read_table(part, columns=["source1_entity_id", "target_id"]).to_pandas()
        ce = pq.read_table(side_dir(config, "ce_test") / part.name).to_pandas()
        pl = pq.read_table(side_dir(config, "stage1_test") / part.name, columns=["p_lgb"])["p_lgb"].to_numpy()
        b = new.reindex(pd.MultiIndex.from_frame(keys)).to_numpy()
        hit = ~np.isnan(b)
        ce_score = ce["ce_score"].to_numpy().copy()
        ce_score[hit] = b[hit]
        changed += int(hit.sum())
        pq.write_table(pa.table({"ce_score": ce_score.astype(np.float32), "ce_vs_lgb": (ce_score - pl).astype(np.float32)}),
                       out_ce / part.name, compression="zstd")
        frame = th._frame(config, part, features, sides)
        p = np.mean([m.predict(frame[features].to_numpy(np.float32), num_threads=48) for m in models], axis=0).astype(np.float32)
        pq.write_table(pa.table({"p_stage2": p}), out_s2 / part.name, compression="zstd")
        print(f"[fold side] {part.name} changed {int(hit.sum())}", flush=True)
    return {"changed_rows": changed}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["test-rescore", "legacy-eval", "legacy-stage2", "test-side"])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "test-rescore":
        test_rescore(args.fold, args.device)
    elif args.command == "legacy-eval":
        print(json.dumps(legacy_eval(args.device)))
    elif args.command == "legacy-stage2":
        legacy_stage2()
    else:
        print(json.dumps(test_side()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
