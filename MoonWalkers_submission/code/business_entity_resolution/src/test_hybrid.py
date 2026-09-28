"""Test-set inference for the frozen hybrid stacks (DEC-040; user-approved test run).

--arch v2  HYB-FULL-1: ret-v2 retrieval (Config A forward + reverse + name-only fallback + tmap-v1
           FIT-learned token map), feat-v1 + 15 retrieval + 14 target-competition + 3 bge-m3 cosines,
           Stage-1 = mean of models/HYB/STACK_FULL/lgb_fold{0,1,2}, Stage-2 = stage2_full, t = 0.71.
--arch v3  HYB-FULL-V3: ret-v3 (ret-v2 + bge-m3 neural reverse), 21 retrieval features, Stage-1 =
           mean of models/HYB-FULL-V3/stage1_lgb_fold{0,1,2}, cross-encoder = mean of the 3 CE fold
           models on the same label-free hard-pair rule, Stage-2 = mean of the 3 Stage-2 fold models,
           then the calibration / decoder frozen on LEGACY_DEV_V1.

Every non-FIT train S1 (LEGACY_DEV_V1 included) was scored exactly this way (fold means), so test
rows are scored like the rows the reported LEGACY numbers come from. Test labels do not exist and
nothing is fitted on test data (reverse retrieval and competition features are unsupervised
statistics over the test S1 population, as they are over the train S1 population).

The train-side builders read the "train" split; ``_test_mode`` re-points their loaders and cache
directories at the test split so the exact same code produces the test caches (train modules stay
byte-identical). Test caches: artifacts/cache/{retrieval_v2_test, pairs_test_v2, pairs_test_v3}.

    python -m src.test_hybrid embed --fields combined --device cuda:0          (shootout env)
    python -m src.test_hybrid retrieve | cache | competition | neural --field name | stage1 | stage2 | write
    python -m src.test_hybrid nsearch --device cuda:0                           (shootout env; v3)
    python -m src.test_hybrid cache --arch v3 ... ce-hardset --arch v3 | ce-score --fold 0 --device cuda:1
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import ROOT, PipelineConfig
from .preprocessing import load_normalized

NEURAL_SIDES = {"bge_name": "emb_name_cos", "bge_addr": "emb_addr_cos", "bge_comb": "emb_comb_cos"}
V3 = ROOT / "models" / "HYB-FULL-V3"
ARCH = {
    "v2": {"stage1": [ROOT / "models" / "HYB" / "STACK_FULL" / f"lgb_fold{f}.txt" for f in range(3)],
           "stage2": [ROOT / "models" / "HYB" / "STACK_FULL" / "stage2_full.txt"],
           "out": ROOT / "output" / "HYB-FULL-1", "threshold": 0.71},  # t tuned on LEGACY_DEV_V1 (DEC-039)
    "v3": {"stage1": [V3 / f"stage1_lgb_fold{f}.txt" for f in range(3)],
           "stage2": [V3 / f"stage2_fold{f}.txt" for f in range(3)],
           "out": ROOT / "output" / "HYB-FULL-V3", "threshold": None},
}
TEST_CE = V3 / "CE" / "TEST"


def test_records(config: PipelineConfig) -> pd.DataFrame:
    frames = [load_normalized("test", s, config.paths, columns=["entity_id", "name_raw", "addr_raw"]) for s in (1, 2, 3)]
    return pd.concat(frames, ignore_index=True)


def cmd_embed(fields: list[str], device: str) -> dict:
    from .embeddings import MODELS, EmbeddingCache, Encoder

    config = PipelineConfig()
    model = MODELS["bge-m3"]
    records = test_records(config)
    cache, encoder, out = EmbeddingCache(config, model), Encoder(model, device), {}
    for field in fields:
        out[field] = cache.ensure(records, field, encoder)
        print(json.dumps({field: out[field]}), flush=True)
    return out


def _test_load(split, *args, **kwargs):
    if split != "train":
        raise ValueError(split)
    return load_normalized("test", *args, **kwargs)


def _test_mode(arch: str = "v2", n_jobs: int = 32) -> tuple[PipelineConfig, Path]:
    """Point the train-side builders at the test split; returns (config, test cache dir)."""

    from . import hybrid, neural_v2, pair_cache_v2, pair_cache_v3, retrieval_v2, retrieval_v3

    config = PipelineConfig()
    config.n_jobs = n_jobs
    train_map = retrieval_v2.map_path(config)  # tmap-v1, learned from FIT_POOL only; never re-learned
    names = {"v2": pair_cache_v2.cache_dir(config).name, "v3": pair_cache_v3.cache_dir(config).name}
    test_dir = config.paths.cache / f"pairs_test_{arch}" / names[arch]
    retrieval_root = config.paths.cache / "retrieval_v2_test" / retrieval_v2.RETRIEVAL_VERSION
    for module in (retrieval_v2, retrieval_v3, pair_cache_v2, neural_v2):
        module.load_normalized = _test_load
    retrieval_v2.out_dir = pair_cache_v2.out_dir = retrieval_v3.out_dir = lambda c, family: retrieval_root / family
    retrieval_v2.map_path = pair_cache_v2.map_path = lambda c: train_map
    pair_cache_v2.read_ground_truth = lambda path: {}  # no test labels: every label column is 0
    hybrid.cache_dir = lambda c: test_dir
    return config, test_dir


def cmd_retrieve() -> None:
    from . import retrieval_v2

    config, _ = _test_mode()
    for run in (retrieval_v2.run_reverse, retrieval_v2.run_fallback, retrieval_v2.run_mapped):
        run(config)


def cmd_nsearch(device: str) -> None:
    """ret-v3 neural reverse search over the test S1 population (test embeddings only)."""

    from . import retrieval_v3

    _test_mode("v3")
    retrieval_v3.search(device)


def cmd_cache(arch: str) -> None:
    from . import pair_cache_v2, pair_cache_v3

    config, test_dir = _test_mode(arch)
    if arch == "v2":
        pair_cache_v2.build(config, directory=test_dir)
    else:
        pair_cache_v2.build(config, unit_fn=pair_cache_v3.unit_candidates, directory=test_dir,
                            retrieval_features=pair_cache_v3.RETRIEVAL_FEATURES, signature_value=test_dir.name,
                            layout=pair_cache_v3.LAYOUT, retrieval_name=pair_cache_v3.RETRIEVAL)


def cmd_competition(arch: str) -> None:
    from . import hybrid

    config, _ = _test_mode(arch)
    hybrid.build_competition(config)


def cmd_neural(field: str, arch: str) -> dict:
    """neural_v2.build_field on the test cache with only the test embedding chunks in memory."""

    from . import neural_v2
    from .embeddings import EmbeddingCache

    config, _ = _test_mode(arch)
    test_ids = set(test_records(config)["entity_id"])

    def lookup(self, name):
        parts = [p for p in sorted(self._dir(name).glob("chunk_*.ids.parquet"))
                 if pd.read_parquet(p)["entity_id"].iloc[:1000].isin(test_ids).any()]
        ids = pd.concat([pd.read_parquet(p)["entity_id"] for p in parts], ignore_index=True)
        if not ids.isin(test_ids).all():
            raise ValueError("mixed train/test embedding chunk")
        mats = [np.load(str(p).replace(".ids.parquet", ".npy"), mmap_mode="r") for p in parts]
        return pd.Index(ids), np.concatenate(mats)

    EmbeddingCache.lookup = lookup
    return neural_v2.build_field(field)


def _frame(config, part: Path, features: list[str], sides: dict[str, list[str]]) -> pd.DataFrame:
    from .hybrid import side_dir

    stored = [f for f in features if f in pq.read_schema(part).names]
    frame = pq.read_table(part, columns=["source1_entity_id", "target_id", "source", *stored]).to_pandas()
    for side, cols in sides.items():
        s = pq.read_table(side_dir(config, side) / part.name, columns=cols)
        if s.num_rows != len(frame):
            raise ValueError(f"{side}/{part.name} misaligned")
        for c in cols:
            frame[c] = s[c].to_numpy()
    return frame


def _base_sides() -> dict[str, list[str]]:
    from .hybrid import COMPETITION_FEATURES

    return {"competition": list(COMPETITION_FEATURES), **{s: [c] for s, c in NEURAL_SIDES.items()}}


def _boosters(paths: list[Path]):
    import lightgbm as lgb

    models = [lgb.Booster(model_file=str(p)) for p in paths]
    features = models[0].feature_name()
    if any(m.feature_name() != features for m in models):
        raise ValueError("fold models disagree on features")
    return models, features


def cmd_stage1(arch: str) -> dict:
    """p_lgb = mean of the 3 Stage-1 fold models (as for every non-FIT train S1)."""

    from .hybrid import _files, side_dir

    config, _ = _test_mode(arch)
    models, features = _boosters(ARCH[arch]["stage1"])
    out = side_dir(config, "stage1_test")
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for part in _files(config):
        frame = _frame(config, part, features, _base_sides())
        x = frame[features].to_numpy(np.float32)
        p = np.mean([m.predict(x, num_threads=48) for m in models], axis=0).astype(np.float32)
        pq.write_table(pa.table({"p_lgb": p}), out / part.name, compression="zstd")
        print(f"[stage1 {arch}] {part.name} {len(frame):,} rows {time.perf_counter() - started:.0f}s", flush=True)
        del frame, x
        gc.collect()
    return {"seconds": round(time.perf_counter() - started, 1)}


def cmd_s2feat(arch: str) -> dict:
    """LightGBM-only collective features (DEC-038 definitions; 'mean' = LightGBM), side s2feat_test."""

    from .hybrid import _files, side_dir
    from .stacking import _group_best_second

    config, _ = _test_mode(arch)
    parts = _files(config)
    sizes = [pq.read_metadata(p).num_rows for p in parts]
    keys = pa.concat_tables([pq.read_table(p, columns=["source1_entity_id", "target_id", "source"]) for p in parts]).to_pandas()
    pl = pa.concat_tables([pq.read_table(side_dir(config, "stage1_test") / p.name) for p in parts])["p_lgb"].to_numpy().astype(np.float32)
    t_codes = pd.factorize(keys["target_id"])[0]
    s_codes = pd.factorize(keys["source1_entity_id"])[0]
    src = keys["source"].to_numpy()
    del keys
    f = {"p_lgb": pl}
    b, s, r = _group_best_second(t_codes, pl)
    f.update(t_best_lgb=b, t_second_lgb=s, t_margin_lgb=b - s, t_rank_lgb=r, t_gap_mean=pl - b)
    f["t_n_above_0_5"] = np.bincount(t_codes, weights=(pl >= 0.5))[t_codes]
    b, s, r = _group_best_second(s_codes, pl)
    f.update(s_best_mean=b, s_second_mean=s, s_margin_mean=b - s, s_gap_mean=pl - b, s_rank_mean=r)
    for thr, name in ((0.5, "s_n_above_0_5"), (0.8, "s_n_above_0_8"), (0.95, "s_n_above_0_95")):
        f[name] = np.bincount(s_codes, weights=(pl >= thr))[s_codes]
    f["s_sibling_max"] = np.where(pl >= b, s, b)
    conf = pl >= 0.5
    n_conf = np.bincount(s_codes, weights=conf)[s_codes]
    sum_conf = np.bincount(s_codes, weights=np.where(conf, pl, 0.0))[s_codes]
    f["s_sibling_mean_conf"] = np.where(n_conf - conf > 0, (sum_conf - np.where(conf, pl, 0.0)) / np.maximum(n_conf - conf, 1), 0.0)
    has2 = np.bincount(s_codes, weights=conf & (src == 2))[s_codes] > 0
    has3 = np.bincount(s_codes, weights=conf & (src == 3))[s_codes] > 0
    f["s_sources_confident"] = has2.astype(np.float32) + has3.astype(np.float32)
    cols = list(S2_COLUMNS)
    if all(p.exists() for p in ARCH[arch]["stage2"]):
        _, features = _boosters(ARCH[arch]["stage2"])
        if {c for c in features if c in S2_NAMES} != set(cols):
            raise ValueError("Stage-2 model collective columns differ from S2_COLUMNS")
    table = pd.DataFrame({k: np.asarray(f[k], np.float32) for k in cols})
    out = side_dir(config, "s2feat_test")
    out.mkdir(parents=True, exist_ok=True)
    offset = 0
    for part, n in zip(parts, sizes):
        pq.write_table(pa.Table.from_pandas(table.iloc[offset:offset + n], preserve_index=False), out / part.name, compression="zstd")
        offset += n
    return {"rows": int(offset), "columns": cols}


def cmd_ce_hardset() -> dict:
    """Test hard pairs under the label-free rule of stack_v3.ce_hardset, with texts."""

    from .cross_encoder import _text
    from .hybrid import _files, side_dir

    config, _ = _test_mode("v3")
    frames = []
    for part in _files(config):
        t = pq.read_table(part, columns=["source1_entity_id", "target_id", "name_nonlatin_q", "name_nonlatin_d",
                                         "ntok_d_addr_word"]).to_pandas()
        p = pq.read_table(side_dir(config, "stage1_test") / part.name, columns=["p_lgb"])["p_lgb"].to_numpy()
        margin = pq.read_table(side_dir(config, "s2feat_test") / part.name, columns=["t_margin_lgb"])["t_margin_lgb"].to_numpy()
        hard = (((p >= 0.01) & (p <= 0.99)) | ((margin < 0.1) & (p >= 0.005))
                | (((t["name_nonlatin_q"] != t["name_nonlatin_d"]).to_numpy() | (t["ntok_d_addr_word"].to_numpy() <= 2)) & (p >= 0.005)))
        h = t.loc[hard, ["source1_entity_id", "target_id"]].reset_index(drop=True)
        h["p_lgb"] = p[hard]
        frames.append(h)
    h = pd.concat(frames, ignore_index=True)
    raw_q = load_normalized("test", 1, config.paths, columns=["entity_id", "name_raw", "addr_raw"]).set_index("entity_id")
    raw_t = pd.concat([load_normalized("test", s, config.paths, columns=["entity_id", "name_raw", "addr_raw"]) for s in (2, 3)]).set_index("entity_id")
    q, d = raw_q.loc[h["source1_entity_id"]], raw_t.loc[h["target_id"]]
    h["text_q"] = _text(q["name_raw"].reset_index(drop=True), q["addr_raw"].reset_index(drop=True), "S1")
    h["text_d"] = _text(d["name_raw"].reset_index(drop=True), d["addr_raw"].reset_index(drop=True), "TARGET")
    TEST_CE.mkdir(parents=True, exist_ok=True)
    h.to_parquet(TEST_CE / "hardset_test.parquet", index=False)
    info = {"pairs": int(len(h)), "s1": int(h["source1_entity_id"].nunique())}
    (TEST_CE / "hardset_test.json").write_text(json.dumps(info))
    return info


def cmd_ce_score(fold: int, device: str, batch: int = 512) -> dict:
    """Score the test hard set with CE fold model ``fold`` (length-sorted batches; order restored)."""

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from .cross_encoder import MAX_LEN

    h = pd.read_parquet(TEST_CE / "hardset_test.parquet", columns=["text_q", "text_d"])
    model_dir = V3 / "CE" / f"model_fold{fold}"
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    order = np.argsort((h["text_q"].str.len() + h["text_d"].str.len()).to_numpy(), kind="stable")
    tq, td = h["text_q"].to_numpy(object)[order], h["text_d"].to_numpy(object)[order]
    out = np.empty(len(h), np.float32)
    started = time.perf_counter()
    with torch.no_grad():
        for s in range(0, len(h), batch):
            enc = tok(list(tq[s:s + batch]), list(td[s:s + batch]), truncation=True, max_length=MAX_LEN, padding=True,
                      return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out[order[s:s + batch]] = torch.sigmoid(model(**enc).logits.squeeze(-1).float()).cpu().numpy()
            if (s // batch) % 2000 == 0:
                print(f"[ce test fold {fold}] {s:,}/{len(h):,} {time.perf_counter() - started:.0f}s", flush=True)
    pd.DataFrame({"ce": out}).to_parquet(TEST_CE / f"ce_fold{fold}.parquet", index=False)
    return {"fold": fold, "pairs": int(len(h)), "seconds": round(time.perf_counter() - started, 1)}


def cmd_ce_side() -> dict:
    """Side ce_test (ce_score, ce_vs_lgb): mean of the 3 CE fold models on hard pairs, NaN elsewhere."""

    from .hybrid import _files, side_dir

    config, _ = _test_mode("v3")
    h = pd.read_parquet(TEST_CE / "hardset_test.parquet", columns=["source1_entity_id", "target_id"])
    h["ce"] = np.mean([pd.read_parquet(TEST_CE / f"ce_fold{f}.parquet")["ce"].to_numpy() for f in range(3)], axis=0)
    scores = h.set_index(["source1_entity_id", "target_id"])["ce"]
    out = side_dir(config, "ce_test")
    out.mkdir(parents=True, exist_ok=True)
    for part in _files(config):
        keys = pq.read_table(part, columns=["source1_entity_id", "target_id"]).to_pandas()
        pl = pq.read_table(side_dir(config, "stage1_test") / part.name, columns=["p_lgb"])["p_lgb"].to_numpy()
        ce = scores.reindex(pd.MultiIndex.from_frame(keys)).to_numpy(np.float32)
        pq.write_table(pa.table({"ce_score": ce, "ce_vs_lgb": (ce - pl).astype(np.float32)}), out / part.name, compression="zstd")
    return {"hard_pairs": int(len(h))}


def cmd_stage2(arch: str) -> dict:
    from .hybrid import _files, side_dir

    config, _ = _test_mode(arch)
    models, features = _boosters(ARCH[arch]["stage2"])
    sides = {**_base_sides(), "s2feat_test": [c for c in features if c in S2_NAMES]}
    if arch == "v3":
        sides["ce_test"] = ["ce_score", "ce_vs_lgb"]
    out = side_dir(config, "stage2_test")
    out.mkdir(parents=True, exist_ok=True)
    started, rows = time.perf_counter(), 0
    for part in _files(config):
        frame = _frame(config, part, features, sides)
        x = frame[features].to_numpy(np.float32)
        p = np.mean([m.predict(x, num_threads=48) for m in models], axis=0).astype(np.float32)
        pq.write_table(pa.table({"p_stage2": p}), out / part.name, compression="zstd")
        rows += len(p)
        print(f"[stage2 {arch}] {part.name} {time.perf_counter() - started:.0f}s", flush=True)
        del frame, x
        gc.collect()
    return {"rows": rows}


S2_COLUMNS = ["p_lgb", "t_best_lgb", "t_second_lgb", "t_margin_lgb", "t_rank_lgb", "t_gap_mean", "t_n_above_0_5",
              "s_best_mean", "s_second_mean", "s_margin_mean", "s_gap_mean", "s_rank_mean", "s_n_above_0_5",
              "s_n_above_0_8", "s_n_above_0_95", "s_sibling_max", "s_sibling_mean_conf", "s_sources_confident"]
S2_NAMES = set(S2_COLUMNS)


def cmd_write(arch: str, cal: str = "raw", decoder: str = "threshold", threshold: float | None = None,
              ownership: str = "independent", gate: bool = False, out_dir: str | None = None,
              score_side: str = "stage2_test") -> dict:
    """ownership="wta": a target kept by several S1s stays only with its top-scoring S1 (DEC-041);
    ownership="drop": contested targets are kept by no S1 (DEC-042). gate: V3.1 CE-disagreement gate
    (Stage-2 must clear t + 0.2 where Stage-1 < 0.5; DEC-042). Threshold decoding uses
    robust_v31.decode, the same function the LEGACY / LOCO evaluation uses."""

    from .hybrid import _files, side_dir
    from .submission import run_validator

    config, test_dir = _test_mode(arch)
    spec = ARCH[arch]
    parts = _files(config)
    keys = pa.concat_tables([pq.read_table(p, columns=["source1_entity_id", "target_id"]) for p in parts]).to_pandas()
    p = pa.concat_tables([pq.read_table(side_dir(config, score_side) / q.name) for q in parts])["p_stage2"].to_numpy()
    if arch == "v3":
        from .stack_v3 import apply_calibration

        p = apply_calibration(p)[cal]
    keys["p"] = p
    s1_all = load_normalized("test", 1, config.paths, columns=["entity_id", "country"])
    unknown = set(keys["source1_entity_id"].unique()) - set(s1_all["entity_id"])
    if unknown:
        raise ValueError(f"{len(unknown)} cache S1 ids not in test Source 1")
    gate_removed = removed = 0
    if decoder == "threshold":
        from .robust_v31 import decode

        threshold = spec["threshold"] if threshold is None else threshold
        p1 = (pa.concat_tables([pq.read_table(side_dir(config, "stage1_test") / q.name, columns=["p_lgb"]) for q in parts])["p_lgb"].to_numpy()
              if gate else np.ones(len(keys)))
        pv, tv = keys["p"].to_numpy(), keys["target_id"].to_numpy()
        gated = decode(pv, p1, tv, threshold, gate, "independent")
        gate_removed = int((pv >= threshold).sum() - gated.sum())
        keep = decode(pv, p1, tv, threshold, gate, ownership)
        removed = int(gated.sum() - keep.sum())
    else:
        if ownership != "independent" or gate:
            raise ValueError("ownership / gate are defined for threshold decoding only")
        from .decoder import expected_f_decode

        codes, uniques = pd.factorize(keys["source1_entity_id"])
        keep, _ = expected_f_decode(codes, keys["p"].to_numpy(), len(uniques))
    keys = keys.assign(keep=keep).sort_values(["source1_entity_id", "p"], ascending=[True, False], kind="stable")
    cands = keys.groupby("source1_entity_id", sort=False)["target_id"].agg(",".join)
    matches = keys[keys["keep"]].groupby("source1_entity_id", sort=False)["target_id"].agg(",".join)
    out_dir = (Path(out_dir) if out_dir else
               spec["out"] if ownership == "independent" else spec["out"].with_name(spec["out"].name + "-OWN"))
    out_dir.mkdir(parents=True, exist_ok=True)
    order = s1_all["entity_id"]
    match_col = matches.reindex(order).fillna("")
    cand_col = cands.reindex(order).fillna("")
    pd.DataFrame({"source1_entity_id": order.to_numpy(), "matched_entity_ids": match_col.to_numpy()}).to_csv(
        out_dir / "matching_results.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame({"source1_entity_id": order.to_numpy(), "candidate_entity_ids": cand_col.to_numpy()}).to_csv(
        out_dir / "candidate_pairs.tsv", sep="\t", index=False, lineterminator="\n")
    counts = np.where(match_col.to_numpy() == "", 0, pd.Series(match_col.to_numpy()).str.count(",").to_numpy() + 1)
    country = s1_all["country"].to_numpy()
    top = keys.groupby("source1_entity_id", sort=False)["p"].max().reindex(order).to_numpy()
    stats = {"arch": arch, "stage1": [str(x.relative_to(ROOT)) for x in spec["stage1"]],
             "stage2": [str(x.relative_to(ROOT)) for x in spec["stage2"]], "calibration": cal, "decoder": decoder,
             "threshold": threshold, "ownership": ownership, "ownership_removed_claims": removed,
             "gate": [0.5, 0.2] if gate else None, "gate_removed_pairs": gate_removed, "score_side": score_side, "test_cache": str(test_dir.relative_to(ROOT)), "rows": int(len(order)),
             "candidate_pairs": int(len(keys)), "candidates_per_s1": float(len(keys) / len(order)),
             "s1_without_candidates": int(np.isnan(top).sum()), "predicted_pairs": int(counts.sum()),
             "empty_prediction_rate": float((counts == 0).mean()),
             "matches_per_s1": {"mean": float(counts.mean()), "p95": float(np.percentile(counts, 95)), "max": int(counts.max())},
             "by_country": {c: {"s1": int((country == c).sum()), "empty_rate": float((counts[country == c] == 0).mean()),
                                "mean_matches": float(counts[country == c].mean())} for c in sorted(set(country))}}
    stats["validator_exit_code"] = run_validator(config.paths, out_dir / "matching_results.tsv", out_dir / "candidate_pairs.tsv",
                                                 check_ids=True)
    (out_dir / "inference_report.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=1), flush=True)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["embed", "retrieve", "nsearch", "cache", "competition", "neural", "stage1",
                                            "s2feat", "ce-hardset", "ce-score", "ce-side", "stage2", "write"])
    parser.add_argument("--arch", default="v2", choices=["v2", "v3"])
    parser.add_argument("--fields", nargs="+", default=["name", "addr", "combined"])
    parser.add_argument("--field", default="name")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--cal", default="raw", choices=["raw", "isotonic", "platt"])
    parser.add_argument("--decoder", default="threshold", choices=["threshold", "expected_f"])
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--ownership", default="independent", choices=["independent", "wta", "drop"])
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--score-side", default="stage2_test")
    args = parser.parse_args()
    a = args.arch
    commands = {
        "embed": lambda: cmd_embed(args.fields, args.device), "retrieve": cmd_retrieve,
        "nsearch": lambda: cmd_nsearch(args.device), "cache": lambda: cmd_cache(a),
        "competition": lambda: cmd_competition(a), "neural": lambda: cmd_neural(args.field, a),
        "stage1": lambda: cmd_stage1(a), "s2feat": lambda: cmd_s2feat(a), "ce-hardset": cmd_ce_hardset,
        "ce-score": lambda: cmd_ce_score(args.fold, args.device), "ce-side": cmd_ce_side,
        "stage2": lambda: cmd_stage2(a), "write": lambda: cmd_write(a, args.cal, args.decoder, args.threshold, args.ownership,
                                                   args.gate, args.out_dir, args.score_side),
    }
    result = commands[args.command]()
    if result:
        print(json.dumps(result, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
