"""All-S1 candidate + feature cache for retrieval ret-v3 (DEC-035).

ret-v3 = ret-v2 (pair_cache_v2.unit_candidates) ∪ neural bge-m3 reverse retrieval:
combined-embedding top-3 (at most NREV_COMB_CAP per S1 by score) ∪ name-embedding top-1
(at most NREV_NAME_CAP per S1). The 52 feat-v1 features are recomputed on the enlarged
union (context features), plus the 15 ret-v2 retrieval features and 6 neural-retrieval
features from the stored top-8 neural lists.

    python -m src.pair_cache_v3 build [--n-jobs 32]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .pair_cache_v2 import RETRIEVAL_FEATURES as V2_FEATURES
from .pair_cache_v2 import _load_family, build, signature as v2_signature, unit_candidates as v2_unit_candidates

LAYOUT = "pairs-all-v3"
RETRIEVAL = "ret-v3"
NREV_COMB_K, NREV_COMB_CAP = 3, 50
NREV_NAME_K, NREV_NAME_CAP = 1, 3
NEURAL_RETRIEVAL_FEATURES = ["nrev_rank_comb", "nrev_score_comb", "nrev_rank_name", "nrev_score_name",
                             "nrev_margin_comb", "src_neural"]
RETRIEVAL_FEATURES = [*V2_FEATURES, *NEURAL_RETRIEVAL_FEATURES]


def signature(config: PipelineConfig) -> str:
    payload = json.dumps({"layout": LAYOUT, "retrieval": RETRIEVAL, "base": v2_signature(config),
                          "neural": {"comb": [NREV_COMB_K, NREV_COMB_CAP], "name": [NREV_NAME_K, NREV_NAME_CAP],
                                     "model": "bge-m3-d5541bb2f7", "search": "exact cosine top-8"}}, sort_keys=True)
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def cache_dir(config: PipelineConfig) -> Path:
    return config.paths.cache / "pairs_all_v3" / signature(config)


def _capped(keys: np.ndarray, scores: np.ndarray, n_docs: np.int64, cap: int) -> np.ndarray:
    order = np.lexsort((-scores, keys)); keys, scores = keys[order], scores[order]
    first = np.r_[True, keys[1:] != keys[:-1]] if len(keys) else np.zeros(0, bool)
    keys, scores = keys[first], scores[first]
    s1 = keys // n_docs
    order = np.lexsort((-scores, s1)); s_sorted = s1[order]
    if len(order) == 0:
        return keys
    start = np.r_[0, np.flatnonzero(np.diff(s_sorted)) + 1]
    pos = np.arange(len(order)) - np.repeat(start, np.diff(np.r_[start, len(order)]))
    return keys[order][pos < cap]


def unit_candidates(config, unit, queries, corpus, forward):
    union, fwd_ranks, columns = v2_unit_candidates(config, unit, queries, corpus, forward)
    n_docs = np.int64(len(corpus))
    s1_pos, t_pos = pd.Index(queries["entity_id"]), pd.Index(corpus["entity_id"])
    loaded = _load_family(config, "nreverse", unit)
    if loaded is None:
        raise FileNotFoundError(f"{unit}: neural reverse results missing")
    arrays, q_ids, d_ids = loaded
    t_map, s_map = t_pos.get_indexer(q_ids), s1_pos.get_indexer(d_ids)
    if (t_map < 0).any() or (s_map < 0).any():
        raise ValueError(f"{unit}: neural reverse ids do not match the unit")
    feats, cand = {}, []
    for ch, name, k, cap in (("emb_comb", "comb", NREV_COMB_K, NREV_COMB_CAP), ("emb_name", "name", NREV_NAME_K, NREV_NAME_CAP)):
        docs, scores = arrays[f"docs__{ch}"], arrays[f"scores__{ch}"]
        t_row, col = np.nonzero(docs >= 0)
        s_row = s_map[docs[t_row, col]]
        keys = s_row.astype(np.int64) * n_docs + t_map[t_row].astype(np.int64)
        rank, score = (col + 1).astype(np.float32), scores[t_row, col].astype(np.float32)
        frame = pd.DataFrame({"k": keys, "r": rank, "s": score}).groupby("k").agg(r=("r", "min"), s=("s", "max"))
        feats[f"nrev_rank_{name}"] = (frame.index.to_numpy(np.int64), frame["r"].to_numpy(np.float32))
        feats[f"nrev_score_{name}"] = (frame.index.to_numpy(np.int64), frame["s"].to_numpy(np.float32))
        sel = rank <= k
        cand.append(_capped(keys[sel], score[sel], n_docs, cap))
        if ch == "emb_comb":
            margin = np.full(len(corpus), np.nan, np.float32)
            margin[t_map] = (scores[:, 0] - scores[:, 1]).astype(np.float32)
    neural_keys = np.unique(np.concatenate(cand))
    new_union = np.union1d(union, neural_keys)
    # carry the ret-v2 columns onto the enlarged union (NaN / 0 for neural-only pairs)
    pos_old = np.searchsorted(union, new_union)
    in_old = (pos_old < len(union)) & (union[np.minimum(pos_old, len(union) - 1)] == new_union)
    out = {}
    for name, values in columns.items():
        fill = 0.0 if name.startswith("src_") or name in ("rev_top1", "rev_top3") else np.nan
        out[name] = np.where(in_old, values[np.minimum(pos_old, len(union) - 1)], fill).astype(np.float32)
    ranks = {}
    for name, values in fwd_ranks.items():
        ranks[name] = np.where(in_old, values[np.minimum(pos_old, len(union) - 1)], np.nan).astype(np.float32)
    for name, (keys, values) in feats.items():
        pos = np.clip(np.searchsorted(keys, new_union), 0, len(keys) - 1)
        out[name] = np.where(keys[pos] == new_union, values[pos], np.nan).astype(np.float32)
    out["nrev_margin_comb"] = np.where(~np.isnan(out["nrev_rank_comb"]), margin[new_union % n_docs], np.nan).astype(np.float32)
    out["src_neural"] = np.isin(new_union, neural_keys).astype(np.float32)
    return new_union, ranks, out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--n-jobs", type=int, default=32)
    args = parser.parse_args()
    config = PipelineConfig()
    config.n_jobs = args.n_jobs
    build(config, unit_fn=unit_candidates, directory=cache_dir(config), retrieval_features=RETRIEVAL_FEATURES,
          signature_value=signature(config), layout=LAYOUT, retrieval_name=RETRIEVAL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
