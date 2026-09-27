"""HYB-FULL-V3 feature additions on the ret-v3 cache (DEC-039); row-aligned side files.

  competition_sem  target-level semantic competition over ALL S1 candidates of a target
                   (label-free, transductive): best / second / margin / rank of the bge-m3
                   combined cosine, best / margin of the name cosine, strong semantic competitors.
  retderived       retrieval agreement: number of channels that retrieved the pair, best and
                   mean rank across all rank columns, reverse top-5 flag.
  crossfield       S1 name <-> target address and target name <-> S1 address: token-set and
                   partial ratio (rapidfuzz), bge-m3 name.addr cosines, and their maximum.
Generic only; no country rule. Run with HYB_CACHE=v3.

    python -m src.features_v3 competition_sem | retderived | crossfield
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .preprocessing import load_normalized

SEMCOMP_FEATURES = ["tgt_best_sem", "tgt_second_sem", "tgt_sem_margin", "tgt_sem_rank", "tgt_best_semname",
                    "tgt_semname_margin", "tgt_n_strong_sem"]
RETDERIVED_FEATURES = ["ret_n_channels", "ret_best_rank", "ret_mean_rank", "rev_top5"]
CROSSFIELD_FEATURES = ["xf_nq_ad_tokset", "xf_nq_ad_partial", "xf_nd_aq_tokset", "xf_nd_aq_partial",
                       "xf_emb_nq_ad", "xf_emb_nd_aq", "xf_max"]
RANK_COLUMNS = ["rank_addr_word", "rank_name_addr_word", "rank_char3_addr", "rev_rank_char3_addr",
                "rev_rank_name_addr_word", "fb_rank", "mp_rank", "nrev_rank_comb", "nrev_rank_name"]


def _write(name: str, parts, table: pd.DataFrame, sizes) -> None:
    from .hybrid import _config, _files, side_dir  # lazy: hybrid imports this module

    config = _config()
    out = side_dir(config, name)
    out.mkdir(parents=True, exist_ok=True)
    offset = 0
    for part, n in zip(parts, sizes):
        pq.write_table(pa.Table.from_pandas(table.iloc[offset:offset + n], preserve_index=False), out / part.name,
                       compression="zstd")
        offset += n


def build_competition_sem() -> dict:
    from .hybrid import _config, _files, side_dir  # lazy: hybrid imports this module

    from .stacking import _group_best_second

    config = _config()
    parts = _files(config)
    sizes = [pq.read_metadata(p).num_rows for p in parts]
    targets = pa.concat_tables([pq.read_table(p, columns=["target_id"]) for p in parts])["target_id"].to_pandas()
    comb = pa.concat_tables([pq.read_table(side_dir(config, "bge_comb") / p.name) for p in parts])["emb_comb_cos"].to_numpy()
    name = pa.concat_tables([pq.read_table(side_dir(config, "bge_name") / p.name) for p in parts])["emb_name_cos"].to_numpy()
    codes = pd.factorize(targets)[0]
    del targets
    b, s, r = _group_best_second(codes, comb)
    nb, ns, _ = _group_best_second(codes, name)
    strong = (comb >= 0.9).astype(np.int32)
    n_strong = np.bincount(codes, weights=strong)[codes] - strong
    table = pd.DataFrame({"tgt_best_sem": b, "tgt_second_sem": s, "tgt_sem_margin": b - s, "tgt_sem_rank": r,
                          "tgt_best_semname": nb, "tgt_semname_margin": nb - ns,
                          "tgt_n_strong_sem": n_strong.astype(np.float32)}).astype(np.float32)
    _write("competition_sem", parts, table, sizes)
    return {"rows": int(len(table))}


def build_retderived() -> dict:
    from .hybrid import _config, _files, side_dir  # lazy: hybrid imports this module

    config = _config()
    out = side_dir(config, "retderived")
    out.mkdir(parents=True, exist_ok=True)
    for part in _files(config):
        r = pq.read_table(part, columns=RANK_COLUMNS).to_pandas().to_numpy(np.float32)
        n = (~np.isnan(r)).sum(axis=1).astype(np.float32)
        with np.errstate(all="ignore"):
            best = np.nanmin(np.where(np.isnan(r), np.inf, r), axis=1)
            best = np.where(np.isinf(best), np.nan, best).astype(np.float32)
            mean = np.where(n > 0, np.nansum(r, axis=1) / np.maximum(n, 1), np.nan).astype(np.float32)
        rev = np.fmin(r[:, 3], r[:, 4])
        pq.write_table(pa.table({"ret_n_channels": n, "ret_best_rank": best, "ret_mean_rank": mean,
                                 "rev_top5": (rev <= 5).astype(np.float32)}), out / part.name, compression="zstd")
    return {"columns": RETDERIVED_FEATURES}


def build_crossfield(workers: int = 12) -> dict:
    from .hybrid import _config, _files, side_dir  # lazy: hybrid imports this module

    from rapidfuzz import fuzz
    from rapidfuzz.process import cpdist

    from .embeddings import MODELS, EmbeddingCache
    from .retrieval_v3 import _gather

    config = _config()
    out = side_dir(config, "crossfield")
    out.mkdir(parents=True, exist_ok=True)
    s1 = load_normalized("train", 1, config.paths, columns=["entity_id", "name_norm", "addr_norm"]).set_index("entity_id")
    tg = pd.concat([load_normalized("train", s, config.paths, columns=["entity_id", "name_norm", "addr_norm"]) for s in (2, 3)]).set_index("entity_id")
    cache = EmbeddingCache(config, MODELS["bge-m3"])
    started = time.perf_counter()
    for part in _files(config):
        keys = pq.read_table(part, columns=["source1_entity_id", "target_id"]).to_pandas()
        q, d = s1.loc[keys["source1_entity_id"]], tg.loc[keys["target_id"]]
        qn, qa = q["name_norm"].to_numpy(object), q["addr_norm"].to_numpy(object)
        dn, da = d["name_norm"].to_numpy(object), d["addr_norm"].to_numpy(object)
        cols = {}
        for tag, left, right in (("nq_ad", qn, da), ("nd_aq", dn, qa)):
            valid = np.array([bool(x) for x in right])
            ts = np.full(len(left), np.nan, np.float32)
            pr = np.full(len(left), np.nan, np.float32)
            if valid.any():
                ts[valid] = cpdist(left[valid], right[valid], scorer=fuzz.token_set_ratio, workers=workers)
                pr[valid] = cpdist(left[valid], right[valid], scorer=fuzz.partial_ratio, workers=workers)
            cols[f"xf_{tag}_tokset"], cols[f"xf_{tag}_partial"] = ts, pr
        uq, uqi = np.unique(keys["source1_entity_id"].to_numpy(object), return_inverse=True)
        ud, udi = np.unique(keys["target_id"].to_numpy(object), return_inverse=True)
        for tag, (qf, df) in (("nq_ad", ("name", "addr")), ("nd_aq", ("addr", "name"))):
            eq = _gather(cache, qf, uq).astype(np.float32)[uqi]
            ed = _gather(cache, df, ud).astype(np.float32)[udi]
            cos = np.einsum("ij,ij->i", eq, ed).astype(np.float32)
            empty = (da if tag == "nq_ad" else qa)
            cos[np.array([not bool(x) for x in empty])] = np.nan
            cols[f"xf_emb_{tag}"] = cos
            del eq, ed
        cols["xf_max"] = np.fmax(np.fmax(cols["xf_nq_ad_tokset"], cols["xf_nd_aq_tokset"]) / 100.0,
                                 np.fmax(cols["xf_emb_nq_ad"], cols["xf_emb_nd_aq"])).astype(np.float32)
        pq.write_table(pa.table({k: cols[k] for k in CROSSFIELD_FEATURES}), out / part.name, compression="zstd")
        print(f"[crossfield] {part.name} {time.perf_counter() - started:.0f}s", flush=True)
    return {"columns": CROSSFIELD_FEATURES, "seconds": round(time.perf_counter() - started, 1)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["competition_sem", "retderived", "crossfield"])
    args = parser.parse_args()
    fn = {"competition_sem": build_competition_sem, "retderived": build_retderived, "crossfield": build_crossfield}[args.command]
    print(json.dumps(fn()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
