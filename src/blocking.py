"""Candidate generation: per-channel TF-IDF top-k retrieval over an inverted index.

Unit of work: one (country, source) pair. Country is used only as an open-set string
key (true pairs share the country string in 100% of a 10,305-pair training sample);
no country value is hard-coded. For each channel the Source-2/3 corpus of that
country is vectorized, terms above a document-frequency cap are dropped from the
inverted index, and every query S1 retrieves its top-k documents by cosine. The union
over channels is the candidate set.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numba
import numpy as np
import pandas as pd
import scipy.sparse as sp
from numba import njit, prange

from .config import BlockingConfig, ChannelConfig
from .text_vectors import document_frequency, hash_counts, idf_from_df, tfidf

FIELD_COLUMNS = {"name": "name_norm", "addr": "addr_norm"}


@njit(cache=True)
def _better(score_a, doc_a, score_b, doc_b):
    """Total order used everywhere: higher score first, then lower doc index."""

    return score_a > score_b or (score_a == score_b and doc_a < doc_b)


@njit(cache=True)
def _select_topk(touched, n_touched, acc, k, doc_offset, out_docs, out_scores):
    """Top-k of the touched docs under ``_better``; writes global doc ids (local + offset)."""

    filled = 0
    worst = 0
    for t in range(n_touched):
        doc = touched[t] + doc_offset
        score = acc[touched[t]]
        if filled < k:
            out_docs[filled] = doc
            out_scores[filled] = score
            filled += 1
            if filled == k:
                worst = 0
                for m in range(1, k):
                    if _better(out_scores[worst], out_docs[worst], out_scores[m], out_docs[m]):
                        worst = m
        elif _better(score, doc, out_scores[worst], out_docs[worst]):
            out_docs[worst] = doc
            out_scores[worst] = score
            worst = 0
            for m in range(1, k):
                if _better(out_scores[worst], out_docs[worst], out_scores[m], out_docs[m]):
                    worst = m
    for a in range(1, filled):
        doc = out_docs[a]
        score = out_scores[a]
        b = a - 1
        while b >= 0 and _better(score, doc, out_scores[b], out_docs[b]):
            out_docs[b + 1] = out_docs[b]
            out_scores[b + 1] = out_scores[b]
            b -= 1
        out_docs[b + 1] = doc
        out_scores[b + 1] = score
    for a in range(filled, k):
        out_docs[a] = -1
        out_scores[a] = 0.0
    return filled


@njit(parallel=True, cache=True)
def _topk_search(q_indptr, q_indices, q_data, t_indptr, t_docs, t_weights, n_docs, k, n_blocks, doc_offset):
    n_queries = q_indptr.shape[0] - 1
    out_docs = np.full((n_queries, k), -1, dtype=np.int32)
    out_scores = np.zeros((n_queries, k), dtype=np.float32)
    block = (n_queries + n_blocks - 1) // n_blocks
    for b in prange(n_blocks):
        start = b * block
        stop = min(n_queries, start + block)
        if start >= stop:
            continue
        acc = np.zeros(n_docs, dtype=np.float32)
        touched = np.empty(n_docs, dtype=np.int32)
        for q in range(start, stop):
            n_touched = 0
            for p in range(q_indptr[q], q_indptr[q + 1]):
                term = q_indices[p]
                weight = q_data[p]
                for pp in range(t_indptr[term], t_indptr[term + 1]):
                    doc = t_docs[pp]
                    if acc[doc] == 0.0:
                        touched[n_touched] = doc
                        n_touched += 1
                    acc[doc] += weight * t_weights[pp]
            _select_topk(touched, n_touched, acc, k, doc_offset, out_docs[q], out_scores[q])
            for t in range(n_touched):
                acc[touched[t]] = 0.0
    return out_docs, out_scores


@njit(parallel=True, cache=True)
def _merge_topk(best_docs, best_scores, new_docs, new_scores):
    """Merge two per-query top-k lists (each ordered by ``_better``), in place into best."""

    n_queries, k = best_docs.shape
    for q in prange(n_queries):
        merged_docs = np.full(k, -1, dtype=np.int32)
        merged_scores = np.zeros(k, dtype=np.float32)
        i = 0
        j = 0
        for m in range(k):
            take_best = best_docs[q, i] >= 0 if i < k else False
            take_new = new_docs[q, j] >= 0 if j < k else False
            if take_best and take_new:
                if _better(new_scores[q, j], new_docs[q, j], best_scores[q, i], best_docs[q, i]):
                    take_best = False
                else:
                    take_new = False
            if take_best:
                merged_docs[m] = best_docs[q, i]
                merged_scores[m] = best_scores[q, i]
                i += 1
            elif take_new:
                merged_docs[m] = new_docs[q, j]
                merged_scores[m] = new_scores[q, j]
                j += 1
            else:
                break
        best_docs[q] = merged_docs
        best_scores[q] = merged_scores


@dataclass
class InvertedIndex:
    indptr: np.ndarray  # per term
    docs: np.ndarray
    weights: np.ndarray
    n_docs: int
    doc_offset: int = 0


def prune_terms(docs_tfidf: sp.csr_matrix, df: np.ndarray, max_df: int) -> sp.csr_matrix:
    """Drop postings of terms whose document frequency exceeds ``max_df``."""

    keep = df[docs_tfidf.indices] <= max_df
    cumulative = np.concatenate([[0], np.cumsum(keep, dtype=np.int64)])
    return sp.csr_matrix(
        (docs_tfidf.data[keep], docs_tfidf.indices[keep], cumulative[docs_tfidf.indptr]),
        shape=docs_tfidf.shape,
    )


def _inverted(rows: sp.csr_matrix, doc_offset: int = 0) -> InvertedIndex:
    csc = rows.tocsc()
    csc.sort_indices()
    return InvertedIndex(
        indptr=csc.indptr.astype(np.int64),
        docs=csc.indices.astype(np.int32),
        weights=csc.data.astype(np.float32),
        n_docs=rows.shape[0],
        doc_offset=doc_offset,
    )


def build_inverted_index(docs_tfidf: sp.csr_matrix, df: np.ndarray, max_df: int) -> InvertedIndex:
    """Unsharded term -> postings index, dropping terms with df > ``max_df``."""

    return _inverted(prune_terms(docs_tfidf, df, max_df))


def channel_max_df(channel: ChannelConfig, n_docs: int) -> int:
    return max(channel.min_max_df, int(channel.max_df_frac * n_docs))


def _empty(n_queries: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    return np.full((n_queries, k), -1, dtype=np.int32), np.zeros((n_queries, k), dtype=np.float32)


def topk_search(queries_tfidf: sp.csr_matrix, index: InvertedIndex, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k documents per query row (ordered by score desc, doc asc). Missing = -1."""

    if queries_tfidf.shape[0] == 0 or index.n_docs == 0:
        return _empty(queries_tfidf.shape[0], k)
    n_blocks = max(1, min(numba.get_num_threads(), queries_tfidf.shape[0]))
    return _topk_search(
        queries_tfidf.indptr.astype(np.int64),
        queries_tfidf.indices.astype(np.int64),
        queries_tfidf.data.astype(np.float32),
        index.indptr,
        index.docs,
        index.weights,
        index.n_docs,
        k,
        n_blocks,
        index.doc_offset,
    )


def topk_search_sharded(
    queries_tfidf: sp.csr_matrix, pruned_docs: sp.csr_matrix, k: int, shard_docs: int
) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k over a pruned doc matrix, searched in contiguous doc shards.

    Small shards keep each thread's score accumulator cache-resident. Results equal
    the unsharded search because every shard uses the same total order and the
    per-shard lists are merged under that order.
    """

    best_docs, best_scores = _empty(queries_tfidf.shape[0], k)
    if queries_tfidf.shape[0] == 0:
        return best_docs, best_scores
    for start in range(0, pruned_docs.shape[0], shard_docs):
        stop = min(pruned_docs.shape[0], start + shard_docs)
        shard = _inverted(pruned_docs[start:stop], doc_offset=start)
        docs, scores = topk_search(queries_tfidf, shard, k)
        _merge_topk(best_docs, best_scores, docs, scores)
        del shard
    return best_docs, best_scores


def union_candidates(
    channel_results: dict[str, tuple[np.ndarray, np.ndarray]], n_docs: int
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Union of per-channel top-k lists.

    Returns (query_rows, doc_rows, ranks) where ranks[channel] is the 1-based rank of
    the pair in that channel (NaN when that channel did not retrieve it). Pairs are
    unique and sorted by (query_row, doc_row).
    """

    keys = []
    for docs, _ in channel_results.values():
        q = np.repeat(np.arange(docs.shape[0], dtype=np.int64), docs.shape[1])
        d = docs.ravel().astype(np.int64)
        valid = d >= 0
        keys.append(q[valid] * n_docs + d[valid])
    all_keys = np.unique(np.concatenate(keys)) if keys else np.zeros(0, dtype=np.int64)
    query_rows = (all_keys // n_docs).astype(np.int32)
    doc_rows = (all_keys % n_docs).astype(np.int32)

    ranks = {}
    for name, (docs, _) in channel_results.items():
        k = docs.shape[1]
        q = np.repeat(np.arange(docs.shape[0], dtype=np.int64), k)
        r = np.tile(np.arange(1, k + 1, dtype=np.float32), docs.shape[0])
        d = docs.ravel().astype(np.int64)
        valid = d >= 0
        channel_keys = q[valid] * n_docs + d[valid]
        rank = np.full(all_keys.shape[0], np.nan, dtype=np.float32)
        rank[np.searchsorted(all_keys, channel_keys)] = r[valid]
        ranks[name] = rank
    return query_rows, doc_rows, ranks


@dataclass
class CandidateSet:
    """Candidates of one (country, source) unit.

    query_rows / doc_rows are positional rows of the query and corpus frames, unique
    and sorted by (query_row, doc_row). ``vectors`` keeps each channel's
    (query tfidf, corpus tfidf) so pair features can reuse them.
    """

    query_rows: np.ndarray
    doc_rows: np.ndarray
    ranks: dict[str, np.ndarray]
    vectors: dict[str, tuple[sp.csr_matrix, sp.csr_matrix]]
    diagnostics: dict = field(default_factory=dict)


def generate_candidates(
    queries: pd.DataFrame, corpus: pd.DataFrame, config: BlockingConfig, n_jobs: int = 8
) -> CandidateSet:
    """Union of per-channel top-k retrieval of ``corpus`` rows for each ``queries`` row.

    Both frames need ``name_norm`` and ``addr_norm``. IDF is fitted on ``corpus``.
    """

    n_docs = len(corpus)
    vectors, dfs, results, diagnostics = {}, {}, {}, {}
    for channel in config.channels:
        started = time.perf_counter()
        if channel.components:
            # Combined channel: equal-weight concatenation of already-built component
            # vectors, so its cosine is the mean of the component cosines.
            scale = np.float32(1.0 / np.sqrt(len(channel.components)))
            q_tfidf = sp.hstack([vectors[c][0] for c in channel.components], format="csr") * scale
            d_tfidf = sp.hstack([vectors[c][1] for c in channel.components], format="csr") * scale
            df = np.concatenate([dfs[c] for c in channel.components])
        else:
            column = FIELD_COLUMNS[channel.field]
            d_counts = hash_counts(corpus[column], channel.analyzer, config.hash_features, n_jobs)
            df = document_frequency(d_counts)
            idf = idf_from_df(df, n_docs)
            d_tfidf = tfidf(d_counts, idf)
            del d_counts
            q_tfidf = tfidf(hash_counts(queries[column], channel.analyzer, config.hash_features, n_jobs), idf)
            vectors[channel.name] = (q_tfidf, d_tfidf)
            dfs[channel.name] = df
        vectorized = time.perf_counter()
        diagnostics[channel.name] = {"vectorize_seconds": round(vectorized - started, 2)}
        if channel.top_k > 0:
            max_df = channel_max_df(channel, n_docs)
            pruned = prune_terms(d_tfidf, df, max_df)
            results[channel.name] = topk_search_sharded(q_tfidf, pruned, channel.top_k, config.shard_docs)
            diagnostics[channel.name].update(
                {
                    "max_df": max_df,
                    "pruned_terms": int((df > max_df).sum()),
                    "kept_postings": int(pruned.nnz),
                    "total_postings": int(d_tfidf.nnz),
                    "search_seconds": round(time.perf_counter() - vectorized, 2),
                }
            )
            del pruned
        if channel.components:
            del q_tfidf, d_tfidf
    query_rows, doc_rows, ranks = union_candidates(results, n_docs)
    return CandidateSet(query_rows, doc_rows, ranks, vectors, diagnostics)
