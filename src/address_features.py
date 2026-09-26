"""Phase-2 Step 4 (DEC-037): generic address-quality / name-reliance features (side 'addrq').

Audit of feat-v2/v3 (already present, NOT duplicated): addr_missing_d, addr_len_q/d,
ntok_q/d_addr_word, cos_name_*_gap / name_token_set_gap (within-S1 name margins),
tgt_name_margin / tgt_best_name (target-level name competition), fb_rank/fb_score
(name-only forward fallback for short-address targets), emb_name_cos.
Genuinely new here:
  rev_rank_name_char3, rev_score_name_char3, rev_rank_name_word, rev_score_name_word
      name-only REVERSE evidence (is this S1 the target's best name match?) from the stored
      ret-v2a reverse lists (top-10);
  addr_poor           target address empty or <= 2 tokens, or S1 address <= 2 tokens;
  name_strength_addr_poor, emb_name_addr_poor, rev_name_rank_addr_poor
      explicit name-reliance interactions active only when address evidence is poor.
No country-specific rule.

    python -m src.address_features build
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .hybrid import _config, _files, side_dir
from .pair_cache_v2 import _load_family

ADDRQ_FEATURES = ["rev_rank_name_char3", "rev_score_name_char3", "rev_rank_name_word", "rev_score_name_word",
                  "addr_poor", "name_strength_addr_poor", "emb_name_addr_poor", "rev_name_rank_addr_poor"]


def _reverse_maps(config, unit: str):
    arrays, q_ids, d_ids = _load_family(config, "reverse", unit)
    t_index, s_index = pd.Index(q_ids), pd.Index(d_ids)
    maps = {}
    n_t = np.int64(len(t_index))
    for ch in ("name_char3", "name_word"):
        docs, scores = arrays[f"docs__{ch}"], arrays[f"scores__{ch}"]
        t_row, col = np.nonzero(docs >= 0)
        keys = docs[t_row, col].astype(np.int64) * n_t + t_row.astype(np.int64)
        order = np.argsort(keys)
        maps[ch] = (keys[order], (col + 1)[order].astype(np.float32), scores[t_row, col][order].astype(np.float32))
    return t_index, s_index, n_t, maps


def build() -> dict:
    config = _config()
    out = side_dir(config, "addrq")
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    current_unit, cache = None, None
    for part in _files(config):
        unit = part.name.rsplit("_", 1)[0]
        if unit != current_unit:
            cache = _reverse_maps(config, unit)
            current_unit = unit
        t_index, s_index, n_t, maps = cache
        frame = pq.read_table(part, columns=["source1_entity_id", "target_id", "ntok_q_addr_word", "ntok_d_addr_word",
                                             "addr_missing_d", "name_token_set"]).to_pandas()
        emb = pq.read_table(side_dir(config, "bge_name") / part.name).to_pandas()["emb_name_cos"].to_numpy(np.float32)
        s = s_index.get_indexer(frame["source1_entity_id"]).astype(np.int64)
        t = t_index.get_indexer(frame["target_id"]).astype(np.int64)
        key = s * n_t + t
        cols = {}
        for ch, (keys, rank, score) in maps.items():
            pos = np.clip(np.searchsorted(keys, key), 0, len(keys) - 1)
            hit = keys[pos] == key
            cols[f"rev_rank_{ch}"] = np.where(hit, rank[pos], np.nan).astype(np.float32)
            cols[f"rev_score_{ch}"] = np.where(hit, score[pos], np.nan).astype(np.float32)
        poor = ((frame["addr_missing_d"].to_numpy() == 1) | (frame["ntok_d_addr_word"].to_numpy() <= 2)
                | (frame["ntok_q_addr_word"].to_numpy() <= 2))
        cols["addr_poor"] = poor.astype(np.float32)
        cols["name_strength_addr_poor"] = np.where(poor, frame["name_token_set"].to_numpy(np.float32), np.nan).astype(np.float32)
        cols["emb_name_addr_poor"] = np.where(poor, emb, np.nan).astype(np.float32)
        best_name_rank = np.fmin(cols["rev_rank_name_char3"], cols["rev_rank_name_word"])
        cols["rev_name_rank_addr_poor"] = np.where(poor, best_name_rank, np.nan).astype(np.float32)
        pq.write_table(pa.table({k: cols[k] for k in ADDRQ_FEATURES}), out / part.name, compression="zstd")
        print(f"[addrq] {part.name} {time.perf_counter() - started:.0f}s", flush=True)
    info = {"features": ADDRQ_FEATURES, "seconds": round(time.perf_counter() - started, 1)}
    (out / "INFO.json").write_text(json.dumps(info))
    return info


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build"])
    parser.parse_args()
    print(json.dumps(build()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
