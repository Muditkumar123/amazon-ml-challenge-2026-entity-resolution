"""Hashed TF-IDF representations shared by blocking and pair features.

Hashing keeps vectorization stateless (parallel, no vocabulary to persist); IDF is
fitted on the corpus being searched (the Source-2 or Source-3 records of one
country), which is label-free and identical at validation and test time.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from numba import njit, prange
from sklearn.feature_extraction.text import HashingVectorizer


def analyze_word(text: str) -> list[str]:
    return text.split()


def analyze_char3(text: str) -> list[str]:
    """Character 3-grams of the space-stripped string (robust to token splits/joins)."""

    compact = text.replace(" ", "")
    if len(compact) < 3:
        return [compact] if compact else []
    return [compact[i : i + 3] for i in range(len(compact) - 2)]


def analyze_numeric(text: str) -> list[str]:
    """Tokens containing at least one digit (house numbers, unit numbers, postcodes)."""

    return [token for token in text.split() if any(ch.isdigit() for ch in token)]


ANALYZERS = {"word": analyze_word, "char3": analyze_char3, "numeric": analyze_numeric}


def _hash_chunk(texts: list[str], analyzer: str, n_features: int) -> sp.csr_matrix:
    vectorizer = HashingVectorizer(
        analyzer=ANALYZERS[analyzer],
        n_features=n_features,
        alternate_sign=False,
        norm=None,
        dtype=np.float32,
    )
    return vectorizer.transform(texts)


def hash_counts(
    texts, analyzer: str, n_features: int, n_jobs: int = 8, chunk: int = 250_000
) -> sp.csr_matrix:
    """Term-count CSR matrix (float32) with sorted indices."""

    texts = list(texts)
    if len(texts) <= chunk or n_jobs == 1:
        parts = [_hash_chunk(texts, analyzer, n_features)] if texts else []
    else:
        parts = Parallel(n_jobs=n_jobs)(
            delayed(_hash_chunk)(texts[i : i + chunk], analyzer, n_features)
            for i in range(0, len(texts), chunk)
        )
    if not parts:
        return sp.csr_matrix((0, n_features), dtype=np.float32)
    matrix = sp.vstack(parts, format="csr")
    matrix.sort_indices()
    return matrix


def document_frequency(counts: sp.csr_matrix) -> np.ndarray:
    return np.bincount(counts.indices, minlength=counts.shape[1]).astype(np.int64)


def idf_from_df(df: np.ndarray, n_docs: int) -> np.ndarray:
    return (np.log((n_docs + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)


def tfidf(counts: sp.csr_matrix, idf: np.ndarray) -> sp.csr_matrix:
    """Sublinear-tf x idf, L2-normalized rows. Returns a new matrix."""

    weighted = counts.copy()
    weighted.data = (1.0 + np.log(weighted.data)) * idf[weighted.indices]
    norms = np.sqrt(np.asarray(weighted.multiply(weighted).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    weighted.data /= np.repeat(norms, np.diff(weighted.indptr)).astype(np.float32)
    return weighted


@njit(parallel=True, cache=True)
def _pair_dot(a_indptr, a_indices, a_data, b_indptr, b_indices, b_data, rows_a, rows_b):
    out = np.zeros(rows_a.shape[0], dtype=np.float32)
    for p in prange(rows_a.shape[0]):
        i = rows_a[p]
        j = rows_b[p]
        x, x_end = a_indptr[i], a_indptr[i + 1]
        y, y_end = b_indptr[j], b_indptr[j + 1]
        total = 0.0
        while x < x_end and y < y_end:
            ix = a_indices[x]
            iy = b_indices[y]
            if ix == iy:
                total += a_data[x] * b_data[y]
                x += 1
                y += 1
            elif ix < iy:
                x += 1
            else:
                y += 1
        out[p] = total
    return out


@njit(parallel=True, cache=True)
def _pair_overlap(a_indptr, a_indices, b_indptr, b_indices, rows_a, rows_b):
    """Number of shared distinct terms for each (row_a, row_b) pair."""

    out = np.zeros(rows_a.shape[0], dtype=np.int32)
    for p in prange(rows_a.shape[0]):
        i = rows_a[p]
        j = rows_b[p]
        x, x_end = a_indptr[i], a_indptr[i + 1]
        y, y_end = b_indptr[j], b_indptr[j + 1]
        shared = 0
        while x < x_end and y < y_end:
            ix = a_indices[x]
            iy = b_indices[y]
            if ix == iy:
                shared += 1
                x += 1
                y += 1
            elif ix < iy:
                x += 1
            else:
                y += 1
        out[p] = shared
    return out


def pair_cosine(a: sp.csr_matrix, b: sp.csr_matrix, rows_a: np.ndarray, rows_b: np.ndarray) -> np.ndarray:
    """Row-wise dot products a[rows_a[p]] . b[rows_b[p]] (cosine for L2-normalized rows)."""

    return _pair_dot(
        a.indptr, a.indices, a.data, b.indptr, b.indices, b.data,
        rows_a.astype(np.int64), rows_b.astype(np.int64),
    )


def pair_overlap(a: sp.csr_matrix, b: sp.csr_matrix, rows_a: np.ndarray, rows_b: np.ndarray) -> np.ndarray:
    return _pair_overlap(
        a.indptr, a.indices, b.indptr, b.indices,
        rows_a.astype(np.int64), rows_b.astype(np.int64),
    )


def row_nnz(matrix: sp.csr_matrix) -> np.ndarray:
    return np.diff(matrix.indptr).astype(np.int32)
