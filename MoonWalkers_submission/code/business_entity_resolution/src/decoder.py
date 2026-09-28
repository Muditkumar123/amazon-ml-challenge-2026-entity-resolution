"""Expected-F0.5 top-k decoder (HYB-FULL-V3 Phase 8, DEC-039).

For one S1 with calibrated candidate probabilities p1 >= p2 >= ... (treated as independent
Bernoulli match events), predicting the top-k set gives
    k = 0:  F = 1 if no candidate is a true match else 0      ->  E = prod(1 - p_i)
    k >= 1: F = (1 + b2) * TP / (b2 * (TP + R) + k), TP ~ PoissonBinomial(p_1..p_k),
            R ~ PoissonBinomial(p_{k+1}..p_n) independent of TP; F = 0 when TP = 0.
k* = argmax_k E[F]. Exact dynamic programming over the two Poisson-binomial distributions;
candidates with p < eps are dropped (negligible mass), k is capped at kmax. Unretrieved true
matches are not modelled (they only shrink F for every k by similar factors).
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True)
def _pb(p):
    """Poisson-binomial pmf of sum of Bernoulli(p)."""
    n = p.shape[0]
    dist = np.zeros(n + 1)
    dist[0] = 1.0
    for i in range(n):
        for j in range(i + 1, 0, -1):
            dist[j] = dist[j] * (1.0 - p[i]) + dist[j - 1] * p[i]
        dist[0] *= 1.0 - p[i]
    return dist


@njit(cache=True)
def _best_k(p, kmax, b2):
    n = p.shape[0]
    e0 = 1.0
    for i in range(n):
        e0 *= 1.0 - p[i]
    best_k, best_e = 0, e0
    top = np.zeros(1)
    top[0] = 1.0  # pmf of TP for k = 0
    for k in range(1, min(kmax, n) + 1):
        # update TP distribution with item k-1
        new = np.zeros(k + 1)
        q = p[k - 1]
        for a in range(k):
            new[a] += top[a] * (1.0 - q)
            new[a + 1] += top[a] * q
        top = new
        rest = _pb(p[k:])
        e = 0.0
        for a in range(1, k + 1):
            if top[a] == 0.0:
                continue
            s = 0.0
            for b in range(rest.shape[0]):
                s += rest[b] * (1.0 + b2) * a / (b2 * (a + b) + k)
            e += top[a] * s
        if e > best_e:
            best_e, best_k = e, k
    return best_k, best_e, e0


@njit(parallel=True, cache=True)
def _decode(probs, offsets, kmax, b2, eps):
    n_s1 = offsets.shape[0] - 1
    k_star = np.zeros(n_s1, np.int32)
    e_star = np.zeros(n_s1)
    e_zero = np.zeros(n_s1)
    for s in prange(n_s1):
        a, b = offsets[s], offsets[s + 1]
        p = probs[a:b]  # sorted descending by caller
        m = 0
        while m < p.shape[0] and p[m] >= eps:
            m += 1
        k, e, e0 = _best_k(np.minimum(p[:m], 1.0 - 1e-9), kmax, b2)
        k_star[s], e_star[s], e_zero[s] = k, e, e0
    return k_star, e_star, e_zero


def expected_f_decode(s1_index: np.ndarray, probs: np.ndarray, n_s1: int, beta: float = 0.5,
                      kmax: int = 20, eps: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Return (keep mask over the input rows, k* per S1). Rows are pairs of S1 s1_index[i]."""

    order = np.lexsort((-probs, s1_index))
    s_sorted, p_sorted = s1_index[order], probs[order].astype(np.float64)
    offsets = np.searchsorted(s_sorted, np.arange(n_s1 + 1))
    k_star, _, _ = _decode(p_sorted, offsets.astype(np.int64), kmax, beta * beta, eps)
    rank = np.arange(len(order)) - offsets[s_sorted]
    keep_sorted = rank < k_star[s_sorted]
    keep = np.zeros(len(probs), bool)
    keep[order] = keep_sorted
    return keep, k_star
