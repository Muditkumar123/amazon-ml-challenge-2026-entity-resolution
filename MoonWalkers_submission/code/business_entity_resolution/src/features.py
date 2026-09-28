"""Pairwise features for (Source-1 entity, candidate record) pairs.

Identical code runs for training, validation and test. No raw IDs, no country value
and no label-derived statistic is used as a feature. All features are computed from
the two normalized strings, the corpus-fitted TF-IDF vectors, retrieval ranks, and
the candidate list of the same S1 entity within the same source (context features).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler

from .text_vectors import hash_counts, pair_cosine, pair_overlap, row_nnz

NUMERIC_HASH_FEATURES = 2**20
RAPIDFUZZ_CHUNK = 1_000_000

# (feature name, field, scorer) evaluated with rapidfuzz on normalized strings (0-100).
STRING_SCORERS = [
    ("name_ratio", "name_norm", fuzz.ratio),
    ("name_token_sort", "name_norm", fuzz.token_sort_ratio),
    ("name_token_set", "name_norm", fuzz.token_set_ratio),
    ("name_partial", "name_norm", fuzz.partial_ratio),
    ("name_jaro_winkler", "name_norm", JaroWinkler.normalized_similarity),
    ("name_compact_ratio", "name_compact", fuzz.ratio),
    ("addr_ratio", "addr_norm", fuzz.ratio),
    ("addr_token_set", "addr_norm", fuzz.token_set_ratio),
    ("addr_partial", "addr_norm", fuzz.partial_ratio),
]

# Context features: value minus the best value among the same S1's candidates from
# the same source, plus the descending rank of the value within that group.
CONTEXT_COLUMNS = [
    "cos_name_char3",
    "cos_name_word",
    "cos_addr_word",
    "name_token_set",
    "addr_token_set",
]

_NON_LATIN = r"[Ͱ-￿]"
_FIRST_NUMBER = r"(?:^| )(\d\S*)"


def _string_scores(left: np.ndarray, right: np.ndarray, scorer, n_jobs: int) -> np.ndarray:
    out = np.empty(left.shape[0], dtype=np.float32)
    for start in range(0, left.shape[0], RAPIDFUZZ_CHUNK):
        stop = start + RAPIDFUZZ_CHUNK
        out[start:stop] = process.cpdist(
            left[start:stop].tolist(),
            right[start:stop].tolist(),
            scorer=scorer,
            workers=n_jobs,
            dtype=np.float32,
        )
    return out


def _joint_codes(left: pd.Series, right: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    codes, _ = pd.factorize(pd.concat([left, right], ignore_index=True), use_na_sentinel=True)
    return codes[: len(left)], codes[len(left) :]


@dataclass
class SideData:
    """Per-record helpers computed once per query or corpus frame."""

    table: pd.DataFrame
    numeric: sp.csr_matrix


def prepare_side(frame: pd.DataFrame, n_jobs: int = 8) -> SideData:
    table = pd.DataFrame(
        {
            "name_norm": frame["name_norm"].to_numpy(object),
            "addr_norm": frame["addr_norm"].to_numpy(object),
            "name_compact": frame["name_norm"].str.replace(" ", "", regex=False).to_numpy(object),
            "name_len": frame["name_norm"].str.len().to_numpy(np.float32),
            "addr_len": frame["addr_norm"].str.len().to_numpy(np.float32),
            "name_nonlatin": frame["name_norm"].str.contains(_NON_LATIN, regex=True).to_numpy(np.float32),
            "first_number": frame["addr_norm"].str.extract(_FIRST_NUMBER, expand=False).to_numpy(object),
        }
    )
    numeric = hash_counts(frame["addr_norm"], "numeric", NUMERIC_HASH_FEATURES, n_jobs)
    return SideData(table=table, numeric=numeric)


def joint_codes(q: SideData, d: SideData) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Integer codes for exact-equality features, shared between the two sides."""

    return {
        field: _joint_codes(pd.Series(q.table[field]), pd.Series(d.table[field]))
        for field in ("name_norm", "addr_norm", "first_number")
    }


def _group_starts(query_rows: np.ndarray) -> np.ndarray:
    """Start offsets of runs of equal query_rows (input must be sorted)."""

    if query_rows.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    change = np.flatnonzero(np.diff(query_rows)) + 1
    return np.concatenate([[0], change]).astype(np.int64)


def _group_max(values: np.ndarray, starts: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    if values.shape[0] == 0:
        return values
    return np.repeat(np.maximum.reduceat(values, starts), sizes)


def _group_desc_rank(values: np.ndarray, query_rows: np.ndarray) -> np.ndarray:
    # Sort by (query asc, value desc); rank = position within the query's run.
    order = np.lexsort((-values, query_rows))
    sorted_q = query_rows[order]
    starts = _group_starts(sorted_q)
    sizes = np.diff(np.append(starts, sorted_q.shape[0]))
    position = np.arange(sorted_q.shape[0]) - np.repeat(starts, sizes)
    rank = np.empty(values.shape[0], dtype=np.float32)
    rank[order] = position + 1
    return rank


def build_pair_features(
    q: SideData,
    d: SideData,
    codes: dict[str, tuple[np.ndarray, np.ndarray]],
    query_rows: np.ndarray,
    doc_rows: np.ndarray,
    vectors: dict,
    ranks: dict[str, np.ndarray],
    source: int,
    n_jobs: int = 8,
) -> pd.DataFrame:
    """Feature frame for pairs (q[query_rows[p]], d[doc_rows[p]]).

    ``query_rows`` must be sorted and every query's candidates must be present
    (context features are computed within each query's candidate group).
    ``vectors`` maps channel name -> (query tfidf CSR, doc tfidf CSR).
    ``ranks`` maps channel name -> per-pair retrieval rank (NaN = not retrieved).
    """

    qi = query_rows.astype(np.int64)
    di = doc_rows.astype(np.int64)
    q_side, d_side = q.table, d.table
    feats: dict[str, np.ndarray] = {"is_source3": np.full(qi.shape[0], float(source == 3), np.float32)}

    for channel, (q_matrix, d_matrix) in vectors.items():
        feats[f"cos_{channel}"] = pair_cosine(q_matrix, d_matrix, qi, di)
        if channel.endswith("_word"):
            feats[f"ntok_q_{channel}"] = row_nnz(q_matrix)[qi].astype(np.float32)
            feats[f"ntok_d_{channel}"] = row_nnz(d_matrix)[di].astype(np.float32)
            overlap = pair_overlap(q_matrix, d_matrix, qi, di).astype(np.float32)
            feats[f"overlap_{channel}"] = overlap
            feats[f"containment_{channel}"] = overlap / np.maximum(feats[f"ntok_q_{channel}"], 1)
    for channel, rank in ranks.items():
        feats[f"rank_{channel}"] = rank

    for name, column, scorer in STRING_SCORERS:
        feats[name] = _string_scores(
            q_side[column].to_numpy()[qi], d_side[column].to_numpy()[di], scorer, n_jobs
        )

    for field in ("name_len", "addr_len"):
        q_len = q_side[field].to_numpy()[qi]
        d_len = d_side[field].to_numpy()[di]
        feats[f"{field}_q"] = q_len
        feats[f"{field}_d"] = d_len
        feats[f"{field}_ratio"] = np.minimum(q_len, d_len) / np.maximum(np.maximum(q_len, d_len), 1)
    feats["addr_missing_d"] = (d_side["addr_len"].to_numpy()[di] == 0).astype(np.float32)
    feats["name_nonlatin_q"] = q_side["name_nonlatin"].to_numpy()[qi]
    feats["name_nonlatin_d"] = d_side["name_nonlatin"].to_numpy()[di]

    for field in ("name_norm", "addr_norm"):
        q_codes, d_codes = codes[field]
        equal = q_codes[qi] == d_codes[di]
        non_empty = d_side[field].to_numpy()[di] != ""
        feats[f"{field.split('_')[0]}_exact"] = (equal & non_empty).astype(np.float32)

    q_first, d_first = codes["first_number"]
    q_first, d_first = q_first[qi], d_first[di]
    feats["first_number_equal"] = np.where(
        (q_first < 0) | (d_first < 0), np.nan, (q_first == d_first).astype(np.float32)
    ).astype(np.float32)

    num_q = row_nnz(q.numeric)[qi].astype(np.float32)
    num_d = row_nnz(d.numeric)[di].astype(np.float32)
    num_overlap = pair_overlap(q.numeric, d.numeric, qi, di).astype(np.float32)
    feats["num_q"] = num_q
    feats["num_d"] = num_d
    feats["num_overlap"] = num_overlap
    feats["num_jaccard"] = num_overlap / np.maximum(num_q + num_d - num_overlap, 1)
    feats["num_q_coverage"] = np.where(num_q > 0, num_overlap / np.maximum(num_q, 1), np.nan).astype(np.float32)

    starts = _group_starts(query_rows)
    sizes = np.diff(np.append(starts, query_rows.shape[0]))
    feats["group_size"] = np.repeat(sizes, sizes).astype(np.float32)
    for column in CONTEXT_COLUMNS:
        if column not in feats:
            continue
        values = feats[column].astype(np.float32)
        feats[f"{column}_gap"] = values - _group_max(values, starts, sizes)
        feats[f"{column}_grank"] = _group_desc_rank(values, query_rows)

    return pd.DataFrame({name: np.asarray(values, dtype=np.float32) for name, values in feats.items()})
