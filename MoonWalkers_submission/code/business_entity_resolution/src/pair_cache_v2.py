"""All-S1 candidate + feature cache for retrieval ret-v2 (DEC-029).

Candidates per (country, source) unit = forward Config A  ∪  reverse (char3⊕addr,
name⊕addr word) rank 1, at most REV_CAP reverse candidates per S1 (by best reverse
score)  ∪  fallback name char-3 top-5 over short-address targets  ∪  tmap-v1 mapped
char3⊕addr top-5. The 52 feat-v1 features are computed on the union (context
features over the enlarged S1 group); retrieval features describe every pair's
position in the reverse / fallback / mapped lists (top-10 lists, so ranks 1..10).

    python -m src.pair_cache_v2 build [--n-jobs 32]
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .blocking import generate_candidates
from .config import NORMALIZATION_VERSION, PipelineConfig
from .experiment import BLOCKING_CODE_VERSION, FEATURE_VERSION, TEXT_COLUMNS, _SIGNATURE_EXCLUDED, _safe
from .features import build_pair_features, joint_codes, prepare_side
from .io_utils import read_ground_truth
from .pair_cache import _peak_rss_gb
from .preprocessing import load_normalized
from .retrieval_v2 import RETRIEVAL_VERSION, map_path, out_dir

LAYOUT = "pairs-all-v2"
RETRIEVAL = "ret-v2"
REV_CHANNELS = ("char3_addr", "name_addr_word")
REV_K = 1
REV_CAP = 10
FB_CHANNEL, FB_K = "name_char3", 5
MP_CHANNEL, MP_K = "char3_addr", 5
RETRIEVAL_FEATURES = [
    "rev_rank_char3_addr", "rev_score_char3_addr", "rev_rank_name_addr_word", "rev_score_name_addr_word",
    "rev_margin_char3_addr", "rev_top1", "rev_top3", "fb_rank", "fb_score", "mp_rank", "mp_score",
    "src_forward", "src_reverse", "src_fallback", "src_mapped",
]


def signature(config: PipelineConfig) -> str:
    blocking = {k: v for k, v in asdict(config.blocking).items() if k not in _SIGNATURE_EXCLUDED}
    token_map = hashlib.sha256(map_path(config).read_bytes()).hexdigest()
    payload = json.dumps({
        "layout": LAYOUT, "retrieval": RETRIEVAL, "retrieval_cache": RETRIEVAL_VERSION,
        "spec": {"rev": REV_CHANNELS, "rev_k": REV_K, "rev_cap": REV_CAP, "fb": [FB_CHANNEL, FB_K], "mp": [MP_CHANNEL, MP_K]},
        "normalization": NORMALIZATION_VERSION, "blocking": blocking, "blocking_code": BLOCKING_CODE_VERSION,
        "features": FEATURE_VERSION, "token_map_sha256": token_map,
    }, sort_keys=True)
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def cache_dir(config: PipelineConfig) -> Path:
    return config.paths.cache / "pairs_all_v2" / signature(config)


def _load_family(config: PipelineConfig, family: str, unit: str):
    directory = out_dir(config, family)
    if not (directory / f"{unit}.json").exists():
        return None
    arrays = np.load(directory / f"{unit}.npz")
    q_ids = pd.read_parquet(directory / f"{unit}.queries.parquet")["id"].to_numpy(object)
    d_ids = pd.read_parquet(directory / f"{unit}.docs.parquet")["id"].to_numpy(object)
    return arrays, q_ids, d_ids


def _long(docs: np.ndarray, scores: np.ndarray, q_map: np.ndarray, d_map: np.ndarray, k: int):
    """(query_row, doc_row, rank, score) in unit coordinates for ranks <= k."""

    q, col = np.nonzero(docs[:, :k] >= 0)
    return q_map[q], d_map[docs[q, col]], (col + 1).astype(np.float32), scores[q, col].astype(np.float32)


def unit_candidates(config, unit, queries, corpus, forward):
    """Union keys + retrieval features for one unit (query rows = S1, doc rows = targets)."""

    n_docs = np.int64(len(corpus))
    s1_pos = pd.Index(queries["entity_id"])
    t_pos = pd.Index(corpus["entity_id"])
    fwd_keys = forward.query_rows.astype(np.int64) * n_docs + forward.doc_rows.astype(np.int64)
    feats = {}  # name -> (keys, values) sparse per-pair features

    def put(name, keys, values, reduce="min"):
        frame = pd.DataFrame({"k": keys, "v": values})
        agg = frame.groupby("k")["v"].min() if reduce == "min" else frame.groupby("k")["v"].max()
        feats[name] = (agg.index.to_numpy(np.int64), agg.to_numpy(np.float32))

    # reverse: queries of the stored run are targets, docs are S1
    rev = _load_family(config, "reverse", unit)
    rev_keys = np.zeros(0, np.int64)
    if rev is not None:
        arrays, q_ids, d_ids = rev
        t_map = t_pos.get_indexer(q_ids)
        s_map = s1_pos.get_indexer(d_ids)
        if (t_map < 0).any() or (s_map < 0).any():
            raise ValueError(f"{unit}: reverse ids do not match the unit")
        cand_keys, cand_scores = [], []
        for ch in REV_CHANNELS:
            docs, scores = arrays[f"docs__{ch}"], arrays[f"scores__{ch}"]
            t_row, s_row, rank, score = _long(docs, scores, t_map, s_map, docs.shape[1])
            keys = s_row.astype(np.int64) * n_docs + t_row.astype(np.int64)
            put(f"rev_rank_{ch}", keys, rank, "min")
            put(f"rev_score_{ch}", keys, score, "max")
            sel = rank <= REV_K
            cand_keys.append(keys[sel]); cand_scores.append(score[sel])
            if ch == "char3_addr":
                valid2 = docs[:, 1] >= 0
                margin = np.where(valid2, scores[:, 0] - scores[:, 1], scores[:, 0]).astype(np.float32)
                margin_by_target = np.full(len(corpus), np.nan, np.float32)
                margin_by_target[t_map] = margin
        keys = np.concatenate(cand_keys); scores = np.concatenate(cand_scores)
        order = np.lexsort((-scores, keys)); keys, scores = keys[order], scores[order]
        first = np.r_[True, keys[1:] != keys[:-1]]; keys, scores = keys[first], scores[first]
        s1 = keys // n_docs
        order = np.lexsort((-scores, s1)); s1_sorted = s1[order]
        start = np.r_[0, np.flatnonzero(np.diff(s1_sorted)) + 1] if len(order) else np.zeros(0, np.int64)
        position = np.arange(len(order)) - np.repeat(start, np.diff(np.r_[start, len(order)]))
        rev_keys = keys[order][position < REV_CAP]
    else:
        margin_by_target = np.full(len(corpus), np.nan, np.float32)

    extra_keys = []
    for family, channel, k, prefix in (("fallback", FB_CHANNEL, FB_K, "fb"), ("mapped", MP_CHANNEL, MP_K, "mp")):
        loaded = _load_family(config, family, unit)
        if loaded is None:
            extra_keys.append(np.zeros(0, np.int64))
            continue
        arrays, q_ids, d_ids = loaded
        s_map = s1_pos.get_indexer(q_ids)
        t_map = t_pos.get_indexer(d_ids)
        if (s_map < 0).any() or (t_map < 0).any():
            raise ValueError(f"{unit}: {family} ids do not match the unit")
        docs, scores = arrays[f"docs__{channel}"], arrays[f"scores__{channel}"]
        s_row, t_row, rank, score = _long(docs, scores, s_map, t_map, docs.shape[1])
        keys = s_row.astype(np.int64) * n_docs + t_row.astype(np.int64)
        put(f"{prefix}_rank", keys, rank, "min")
        put(f"{prefix}_score", keys, score, "max")
        extra_keys.append(keys[rank <= k])

    union = np.unique(np.concatenate([fwd_keys, rev_keys, *extra_keys]))
    columns = {}
    for name, (keys, values) in feats.items():
        pos = np.searchsorted(keys, union)
        pos = np.clip(pos, 0, max(len(keys) - 1, 0))
        hit = (len(keys) > 0) & (keys[pos] == union) if len(keys) else np.zeros(len(union), bool)
        columns[name] = np.where(hit, values[pos] if len(keys) else np.nan, np.nan).astype(np.float32)
    for name in ("rev_rank_char3_addr", "rev_score_char3_addr", "rev_rank_name_addr_word", "rev_score_name_addr_word",
                 "fb_rank", "fb_score", "mp_rank", "mp_score"):
        columns.setdefault(name, np.full(len(union), np.nan, np.float32))
    columns["rev_margin_char3_addr"] = np.where(~np.isnan(columns["rev_rank_char3_addr"]),
                                                margin_by_target[(union % n_docs)], np.nan).astype(np.float32)
    best_rev = np.fmin(columns["rev_rank_char3_addr"], columns["rev_rank_name_addr_word"])
    columns["rev_top1"] = (best_rev == 1).astype(np.float32)
    columns["rev_top3"] = (best_rev <= 3).astype(np.float32)
    columns["src_forward"] = np.isin(union, fwd_keys).astype(np.float32)
    columns["src_reverse"] = np.isin(union, rev_keys).astype(np.float32)
    columns["src_fallback"] = np.isin(union, extra_keys[0]).astype(np.float32)
    columns["src_mapped"] = np.isin(union, extra_keys[1]).astype(np.float32)
    # forward channel ranks projected onto the union (NaN when that channel did not retrieve it)
    fwd_ranks = {}
    order = np.argsort(fwd_keys)
    for name, rank in forward.ranks.items():
        pos = np.searchsorted(fwd_keys[order], union)
        pos = np.clip(pos, 0, len(order) - 1)
        hit = fwd_keys[order][pos] == union
        fwd_ranks[name] = np.where(hit, rank[order][pos], np.nan).astype(np.float32)
    return union, fwd_ranks, columns


def build(config: PipelineConfig, unit_fn=None, directory: Path | None = None, retrieval_features=None,
          signature_value: str | None = None, layout: str = LAYOUT, retrieval_name: str = RETRIEVAL) -> Path:
    unit_fn = unit_fn or unit_candidates
    retrieval_features = retrieval_features or RETRIEVAL_FEATURES
    directory = directory or cache_dir(config)
    done = directory / "DONE.json"
    if done.is_file():
        print(f"[pair_cache_v2] reusing {directory}", flush=True)
        return directory
    directory.mkdir(parents=True, exist_ok=True)
    for stale in directory.glob("*.parquet"):
        stale.unlink()
    owner = {}
    for s1_id, targets in read_ground_truth(config.paths.ground_truth_tsv()).items():
        for target in targets:
            owner[target] = s1_id
    started = time.perf_counter()
    units, rows_total, files = {}, 0, []
    countries = sorted(load_normalized("train", 1, config.paths, columns=["country"])["country"].unique())
    for country in countries:
        queries = load_normalized("train", 1, config.paths, columns=TEXT_COLUMNS, country=country)
        queries = queries.sort_values("entity_id", kind="stable").reset_index(drop=True)
        q_side = prepare_side(queries, config.n_jobs)
        for source in (2, 3):
            unit = f"{_safe(country)}_s{source}"
            unit_started = time.perf_counter()
            corpus = load_normalized("train", source, config.paths, columns=TEXT_COLUMNS, country=country)
            forward = generate_candidates(queries, corpus, config.blocking, config.n_jobs)
            union, fwd_ranks, retrieval = unit_fn(config, unit, queries, corpus, forward)
            n_docs = np.int64(len(corpus))
            query_rows = (union // n_docs).astype(np.int64)
            doc_rows = (union % n_docs).astype(np.int64)
            d_side = prepare_side(corpus, config.n_jobs)
            codes = joint_codes(q_side, d_side)
            q_ids = queries["entity_id"].to_numpy(object)
            d_ids = corpus["entity_id"].to_numpy(object)
            bounds = np.searchsorted(query_rows, np.arange(0, len(queries) + config.blocking.query_block, config.blocking.query_block))
            unit_rows = 0
            for block, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
                if a == b:
                    continue
                qi, di = query_rows[a:b], doc_rows[a:b]
                frame = build_pair_features(q_side, d_side, codes, qi, di, forward.vectors,
                                            {n: r[a:b] for n, r in fwd_ranks.items()}, source, config.n_jobs)
                for name in retrieval_features:
                    frame[name] = retrieval[name][a:b]
                frame.insert(0, "source1_entity_id", q_ids[qi])
                frame.insert(1, "target_id", d_ids[di])
                frame["source"] = np.int8(source)
                frame["label"] = (frame["target_id"].map(owner).to_numpy(object) == frame["source1_entity_id"].to_numpy(object)).astype(np.int8)
                name = f"{unit}_{block:03d}.parquet"
                pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), directory / name,
                               compression="zstd", compression_level=3, row_group_size=500_000)
                files.append(name)
                unit_rows += len(frame)
                del frame
            units[unit] = {"queries": int(len(queries)), "corpus": int(len(corpus)), "rows": int(unit_rows),
                           "forward_pairs": int(len(forward.query_rows)), "seconds": round(time.perf_counter() - unit_started, 1),
                           "source_counts": {k: int(retrieval[k].astype(np.float64).sum()) for k in retrieval_features if k.startswith("src_")}}
            rows_total += unit_rows
            print(f"[pair_cache_v2] {unit}: {json.dumps(units[unit])}", flush=True)
            del forward, corpus, d_side, codes, retrieval, fwd_ranks
            gc.collect()
        del queries, q_side
        gc.collect()
    summary = {"signature": signature_value or signature(config), "layout": layout, "retrieval": retrieval_name, "rows": int(rows_total),
               "files": files, "disk_bytes": int(sum((directory / f).stat().st_size for f in files)),
               "seconds": round(time.perf_counter() - started, 1), "n_jobs": config.n_jobs, "peak_rss": _peak_rss_gb(),
               "retrieval_features": retrieval_features, "units": units}
    done.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("files", "units")}), flush=True)
    return directory


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--n-jobs", type=int, default=32)
    args = parser.parse_args()
    config = PipelineConfig()
    config.n_jobs = args.n_jobs
    build(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
