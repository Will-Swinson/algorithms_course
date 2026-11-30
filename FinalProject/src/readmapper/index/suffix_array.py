"""
Suffix array construction by prefix doubling (Manber & Myers 1993),
vectorized with numpy — the Week 11 algorithm.

Round r sorts suffixes by their first 2^r symbols using the pair
(rank[i], rank[i + k]) packed into one int64 key, so each round is one
O(n log n) argsort; at most ⌈log₂ n⌉ rounds, usually far fewer
(the longest repeat decides). Positions past the end compare as
smaller than every symbol, so a text ending in the sentinel 0 ('$')
gives the standard suffix array.

At 2 M bases this takes ~1.2 s; the roadmap replaces it with SA-IS
(linear time) only if genome-scale indexing needs it.
"""
from typing import List, Sequence

import numpy as np


def suffix_array(codes: Sequence[int]) -> np.ndarray:
    """SA of an integer sequence (int64 array)."""
    s = np.asarray(codes, dtype=np.int64)
    n = len(s)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    _, rank = np.unique(s, return_inverse=True)
    rank = rank.astype(np.int64).ravel()
    order = np.argsort(rank, kind="stable")
    if n == 1:
        return order
    k = 1
    while True:
        second = np.zeros(n, dtype=np.int64)
        if k < n:
            second[:n - k] = rank[k:] + 1
        key = (rank << 32) | second
        order = np.argsort(key, kind="stable")
        sorted_key = key[order]
        new_rank = np.empty(n, dtype=np.int64)
        new_rank[order] = np.concatenate(([0], np.cumsum(sorted_key[1:] != sorted_key[:-1])))
        rank = new_rank
        if rank[order[-1]] == n - 1 or k >= n:
            return order
        k *= 2


def suffix_array_naive(codes: Sequence[int]) -> List[int]:
    """Direct suffix sort — the test oracle for small inputs."""
    seq = list(codes)
    return sorted(range(len(seq)), key=lambda i: seq[i:])
