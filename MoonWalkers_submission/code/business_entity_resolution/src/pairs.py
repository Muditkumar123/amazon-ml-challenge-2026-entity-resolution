"""Candidate pairs + features for one (country, source) unit, in query blocks.

Shared by the training/validation experiment and test inference so both run the
identical candidate-generation and feature code path.
"""

from __future__ import annotations

import time
from collections.abc import Iterator

import numpy as np
import pandas as pd

from .blocking import CandidateSet, generate_candidates
from .config import BlockingConfig
from .features import build_pair_features, joint_codes, prepare_side


def iter_unit_pairs(
    queries: pd.DataFrame,
    corpus: pd.DataFrame,
    source: int,
    config: BlockingConfig,
    n_jobs: int = 8,
    log_prefix: str = "",
) -> Iterator[tuple[pd.DataFrame, dict]]:
    """Yield (pair frame, diagnostics) per block of queries.

    Pair frame columns: source1_entity_id, target_id, then all features.
    Diagnostics are yielded with the first block only (empty dict afterwards).
    """

    started = time.perf_counter()
    candidates: CandidateSet = generate_candidates(queries, corpus, config, n_jobs)
    q_side = prepare_side(queries, n_jobs)
    d_side = prepare_side(corpus, n_jobs)
    codes = joint_codes(q_side, d_side)
    diagnostics = {
        "queries": len(queries),
        "corpus": len(corpus),
        "pairs": int(candidates.query_rows.shape[0]),
        "channels": candidates.diagnostics,
        "candidate_seconds": round(time.perf_counter() - started, 2),
    }
    print(
        f"{log_prefix} source{source}: {len(queries):,} queries x {len(corpus):,} docs -> "
        f"{diagnostics['pairs']:,} pairs in {diagnostics['candidate_seconds']}s",
        flush=True,
    )

    q_ids = queries["entity_id"].to_numpy(object)
    d_ids = corpus["entity_id"].to_numpy(object)
    bounds = np.searchsorted(
        candidates.query_rows, np.arange(0, len(queries) + config.query_block, config.query_block)
    )
    first = True
    for start, stop in zip(bounds[:-1], bounds[1:]):
        if start == stop:
            continue
        qi = candidates.query_rows[start:stop]
        di = candidates.doc_rows[start:stop]
        ranks = {name: rank[start:stop] for name, rank in candidates.ranks.items()}
        block_started = time.perf_counter()
        feats = build_pair_features(
            q_side, d_side, codes, qi, di, candidates.vectors, ranks, source, n_jobs
        )
        feats.insert(0, "source1_entity_id", q_ids[qi])
        feats.insert(1, "target_id", d_ids[di])
        if first:
            diagnostics["first_block_feature_seconds"] = round(time.perf_counter() - block_started, 2)
        yield feats, (diagnostics if first else {})
        first = False
    if first:  # no candidates at all
        yield pd.DataFrame(columns=["source1_entity_id", "target_id"]), diagnostics
