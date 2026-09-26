"""Phase 9/12 (DEC-033): bge-m3 cosine side features for the ret-v2 cache, one field per
process (row-aligned side files ``bge_name`` / ``bge_addr`` / ``bge_comb``), plus the
neural ablation + LOCO at the hybrid ablation scale.

    python -m src.neural_v2 features --field name     # (addr, combined) in parallel
    python -m src.neural_v2 loco --groups base retrieval competition --source US --tag classical
"""

from __future__ import annotations

import argparse
import gc
import json
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .embeddings import MODELS, EmbeddingCache, pair_cosines
from .hybrid import OUT, _config, _files, side_dir
from .preprocessing import load_normalized

SIDES = {"name": ("bge_name", "emb_name_cos"), "addr": ("bge_addr", "emb_addr_cos"), "combined": ("bge_comb", "emb_comb_cos")}
NEURAL_FEATURES = [c for _, c in SIDES.values()]


def build_field(field: str) -> dict:
    config = _config()
    side, column = SIDES[field]
    out = side_dir(config, side)
    out.mkdir(parents=True, exist_ok=True)
    cache = EmbeddingCache(config, MODELS["bge-m3"])
    started = time.perf_counter()
    index, matrix = cache.lookup(field)
    matrix = np.ascontiguousarray(matrix)
    empty = None
    if field == "addr":
        frames = [load_normalized("train", s, config.paths, columns=["entity_id", "addr_raw"]) for s in (1, 2, 3)]
        rec = pd.concat(frames).set_index("entity_id")["addr_raw"]
        empty = rec.fillna("").str.strip().eq("")
    rows = 0
    for part in _files(config):
        keys = pq.read_table(part, columns=["source1_entity_id", "target_id"]).to_pandas()
        q, d = keys["source1_entity_id"].to_numpy(), keys["target_id"].to_numpy()
        cos = pair_cosines(q, d, index, matrix)
        if empty is not None:
            cos[empty.reindex(q).to_numpy() | empty.reindex(d).to_numpy()] = np.nan
        pq.write_table(pa.table({column: cos}), out / part.name, compression="zstd")
        rows += len(cos)
        print(f"[{side}] {part.name} {time.perf_counter() - started:.0f}s", flush=True)
    info = {"field": field, "rows": rows, "seconds": round(time.perf_counter() - started, 1)}
    (out / "INFO.json").write_text(json.dumps(info))
    return info


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("features")
    f.add_argument("--field", required=True, choices=list(SIDES))
    args = parser.parse_args()
    if args.command == "features":
        print(json.dumps(build_field(args.field)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
