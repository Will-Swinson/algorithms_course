"""Candidate generation and pre-filtering for long, noisy reads (X6).

At 5–15 % error a 10 kb read has few error-free 20-mers, and every
candidate locus costs an O(L·band) alignment. Two ideas from the
sketching literature cut that cost:

* **Minimizer candidates** (:func:`minimizer_candidates`). Look up the
  read's (w, k)-minimizers (k = 15 survives 15 % error far better than
  k = 20) and cluster the hits by diagonal, as for short reads.
* **MinHash screening** (:func:`minhash_filter`; Broder 1997, Mash). A
  bottom-``s`` sketch of a sequence's canonical k-mer hashes estimates
  the Jaccard similarity of two sequences from ``s`` hashes. Candidates
  whose window is much less similar to the read than the best candidate
  are dropped before any alignment.

:func:`fm_candidates` produces the FM-index k-mer baseline for
comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from readmapper.algorithms.seeding import Candidate, cluster_diagonals, kmer_seeds
from readmapper.data_structures.fm_index import FMIndex
from readmapper.data_structures.minimizer_index import (
    INVALID,
    MinimizerIndex,
    canonical_kmer_hashes,
)
from readmapper.utils.io import reverse_complement


def minimizer_candidates(
    index: MinimizerIndex, read: str, band: int = 200, max_occ: int = 50, min_seeds: int = 2
) -> list[Candidate]:
    """Candidate loci from minimizer hits, best supported first.

    Args:
        index: Minimizer index of the reference.
        read: Read sequence.
        band: Diagonal gap allowed inside a cluster (absorbs indel drift).
        max_occ: Repetitive minimizer threshold.
        min_seeds: Minimum hits per reported cluster.

    Returns:
        Candidates whose ``diagonal`` is where read base 0 (on the given
        strand) aligns in text coordinates.
    """
    qpos, rpos, same, _ = index.query(read, max_occ)
    L, k = len(read), index.k
    out: list[Candidate] = []
    for strand, mask in (("+", same), ("-", ~same)):
        q = qpos[mask]
        p = rpos[mask]
        if strand == "-":
            q = L - k - q  # offset of the same k-mer in the reverse complement
        hits = list(zip(q.tolist(), p.tolist(), [k] * int(q.size)))
        out.extend(c for c in cluster_diagonals(hits, strand, band) if c.seeds >= min_seeds)
    out.sort(key=lambda c: (-c.support, c.strand, c.diagonal))
    return out


def fm_candidates(
    index: FMIndex,
    read: str,
    k: int = 15,
    step: int = 5,
    band: int = 200,
    max_occ: int = 50,
    min_seeds: int = 2,
) -> list[Candidate]:
    """Baseline: FM-index k-mer seeds on both strands, clustered by diagonal."""
    out: list[Candidate] = []
    for strand, s in (("+", read), ("-", reverse_complement(read))):
        res = kmer_seeds(index, s, k, step, max_occ)
        out.extend(c for c in cluster_diagonals(res.hits, strand, band) if c.seeds >= min_seeds)
    out.sort(key=lambda c: (-c.support, c.strand, c.diagonal))
    return out


def minhash_sketch(seq: str, k: int = 12, size: int = 128) -> np.ndarray:
    """Bottom-``size`` sketch of the canonical k-mer hashes of ``seq``.

    Args:
        seq: Sequence.
        k: k-mer length.
        size: Sketch size ``s``.

    Returns:
        Sorted unique uint64 hashes (at most ``size``).
    """
    h, _ = canonical_kmer_hashes(seq, k)
    h = np.unique(h[h != INVALID])
    return h[:size]


def jaccard(a: np.ndarray, b: np.ndarray, size: int = 128) -> float:
    """MinHash Jaccard estimate from two bottom-s sketches.

    The bottom ``size`` hashes of the union form a uniform sample of it.
    The fraction of that sample present in both sketches estimates
    ``|A ∩ B| / |A ∪ B|``.
    """
    if a.size == 0 or b.size == 0:
        return 0.0
    union = np.union1d(a, b)[:size]
    shared = np.intersect1d(a, b, assume_unique=True)
    return float(np.isin(union, shared, assume_unique=True).sum()) / union.size


@dataclass
class FilterResult:
    """Candidates kept by the MinHash screen and their similarities."""

    kept: list[Candidate]
    scores: list[float]
    screened: int


def minhash_filter(
    reference: FMIndex,
    read: str,
    candidates: list[Candidate],
    k: int = 12,
    size: int = 128,
    ratio: float = 0.5,
    min_jaccard: float = 0.02,
    max_screen: int = 50,
) -> FilterResult:
    """Drop candidates whose window is much less similar to the read.

    Canonical k-mers make the sketch strand-independent, so the read is
    sketched once. A candidate is kept when its Jaccard estimate is at
    least ``min_jaccard`` and at least ``ratio`` times the best one.

    Args:
        reference: Index providing reference windows.
        read: Read sequence.
        candidates: Candidates to screen (only the first ``max_screen``).
        k: Sketch k-mer length.
        size: Sketch size.
        ratio: Keep threshold relative to the best candidate.
        min_jaccard: Absolute keep threshold.
        max_screen: Maximum candidates sketched.

    Returns:
        A :class:`FilterResult`.
    """
    read_sketch = minhash_sketch(read, k, size)
    L = len(read)
    screened = candidates[:max_screen]
    scores = [
        jaccard(
            read_sketch,
            minhash_sketch(reference.reference(c.diagonal, c.diagonal + L), k, size),
            size,
        )
        for c in screened
    ]
    if not scores:
        return FilterResult([], [], 0)
    best = max(scores)
    keep = [(c, s) for c, s in zip(screened, scores) if s >= min_jaccard and s >= ratio * best]
    return FilterResult([c for c, _ in keep], [s for _, s in keep], len(screened))
