"""(w, k)-minimizer index (Roberts et al. 2004; minimap2 style).

Each window of ``w`` consecutive k-mers contributes its smallest hashed
k-mer. Two sequences sharing a stretch of at least ``w + k − 1`` bases
are guaranteed to share a minimizer, while only about ``2/(w + 1)`` of
positions are stored. The index is sampled and therefore small, and
it tolerates high error rates because k can be short (15).

k-mers are *canonical*: the smaller of the k-mer and its reverse
complement, 2-bit encoded. They are hashed with minimap2's invertible
64-bit mix, so a read matches either strand with one lookup and the
orientation bit tells which. Everything is vectorized with numpy.
Lookups are a ``searchsorted`` over the sorted hash array.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from readmapper.utils.io import FastaRecord

_TO2 = np.full(256, 4, dtype=np.uint8)
for _i, _c in enumerate(b"ACGT"):
    _TO2[_c] = _i
INVALID = np.uint64(0xFFFFFFFFFFFFFFFF)


def _hash64(key: np.ndarray, mask: np.uint64) -> np.ndarray:
    """minimap2's invertible integer hash (Thomas Wang), vectorized."""
    with np.errstate(over="ignore"):
        key = (~key + (key << np.uint64(21))) & mask
        key = key ^ (key >> np.uint64(24))
        key = (key + (key << np.uint64(3)) + (key << np.uint64(8))) & mask
        key = key ^ (key >> np.uint64(14))
        key = (key + (key << np.uint64(2)) + (key << np.uint64(4))) & mask
        key = key ^ (key >> np.uint64(28))
        key = (key + (key << np.uint64(31))) & mask
    return key


def canonical_kmer_hashes(seq: str | bytes, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Hash every canonical k-mer of ``seq``.

    Args:
        seq: DNA sequence.
        k: k-mer length, ``1 <= k <= 31``.

    Returns:
        ``(hashes, strands)`` of length ``len(seq) − k + 1``. A k-mer
        containing a non-ACGT base gets hash :data:`INVALID`. ``strands``
        is 0 when the forward k-mer is canonical, else 1.
    """
    if not 1 <= k <= 31:
        raise ValueError("k must be in 1..31")
    raw = seq.encode("ascii") if isinstance(seq, str) else seq
    codes = _TO2[np.frombuffer(raw, dtype=np.uint8)]
    m = codes.size - k + 1
    if m <= 0:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint8)
    c = codes.astype(np.uint64) & np.uint64(3)
    fwd = np.zeros(m, dtype=np.uint64)
    rev = np.zeros(m, dtype=np.uint64)
    for j in range(k):
        fwd = (fwd << np.uint64(2)) | c[j : j + m]
        rev |= (np.uint64(3) - c[j : j + m]) << np.uint64(2 * j)
    bad = np.concatenate(([0], np.cumsum(codes == 4)))
    invalid = (bad[k:] - bad[:-k]) > 0
    strands = (rev < fwd).astype(np.uint8)
    mask = np.uint64((1 << (2 * k)) - 1)
    h = _hash64(np.minimum(fwd, rev), mask)
    h[invalid] = INVALID
    return h, strands


def minimizers(seq: str | bytes, k: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(w, k)-minimizers of a sequence.

    Args:
        seq: DNA sequence.
        k: k-mer length.
        w: Window size in k-mers.

    Returns:
        ``(positions, hashes, strands)`` sorted by position, invalid
        k-mers excluded.
    """
    h, strands = canonical_kmer_hashes(seq, k)
    if h.size == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, h, strands
    if h.size < w:
        picks = np.array([int(np.argmin(h))])
    else:
        picks_list = []
        chunk = 1 << 20
        for s in range(0, h.size - w + 1, chunk):
            view = sliding_window_view(h[s : s + chunk + w - 1], w)
            picks_list.append(s + np.arange(view.shape[0]) + view.argmin(axis=1))
        picks = np.unique(np.concatenate(picks_list))
    picks = picks[h[picks] != INVALID]
    return picks.astype(np.int64), h[picks], strands[picks]


class MinimizerIndex:
    """Sorted (hash → position, strand) table of reference minimizers.

    Positions are in FM-index text coordinates (contigs separated by one
    ``$``), so candidates from either index are directly comparable.

    Args:
        references: Reference records.
        k: k-mer length.
        w: Window size.
    """

    def __init__(self, references: Sequence[FastaRecord], k: int = 15, w: int = 10) -> None:
        self.k, self.w = k, w
        pos_parts, hash_parts, strand_parts = [], [], []
        offset = 0
        for r in references:
            p, h, s = minimizers(r.sequence, k, w)
            pos_parts.append(p + offset)
            hash_parts.append(h)
            strand_parts.append(s)
            offset += len(r.sequence) + 1
        hashes = np.concatenate(hash_parts) if hash_parts else np.zeros(0, np.uint64)
        order = np.argsort(hashes, kind="stable")
        self.hashes = hashes[order]
        self.positions = np.concatenate(pos_parts)[order]
        self.strands = np.concatenate(strand_parts)[order]

    def __len__(self) -> int:
        return int(self.hashes.size)

    def query(self, read: str, max_occ: int = 50) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Reference hits of a read's minimizers.

        Args:
            read: Read sequence.
            max_occ: Minimizers with more reference copies are skipped.

        Returns:
            ``(read_pos, ref_pos, same_strand, skipped)``. ``same_strand`` is
            True when the read matches the forward reference strand, and
            ``skipped`` counts repetitive minimizers.
        """
        qp, qh, qs = minimizers(read, self.k, self.w)
        lo = np.searchsorted(self.hashes, qh, side="left")
        hi = np.searchsorted(self.hashes, qh, side="right")
        cnt = hi - lo
        rep = cnt > max_occ
        keep = (cnt > 0) & ~rep
        qp, qs, lo, cnt = qp[keep], qs[keep], lo[keep], cnt[keep]
        total = int(cnt.sum())
        if total == 0:
            z = np.zeros(0, dtype=np.int64)
            return z, z, z.astype(bool), int(rep.sum())
        q_idx = np.repeat(np.arange(qp.size), cnt)
        starts = np.repeat(lo - np.concatenate(([0], np.cumsum(cnt)[:-1])), cnt)
        ref_idx = starts + np.arange(total)
        same = self.strands[ref_idx] == qs[q_idx]
        return qp[q_idx], self.positions[ref_idx], same, int(rep.sum())

    def nbytes(self) -> int:
        """Bytes of the hash (8), position (8) and strand (1) arrays."""
        return int(self.hashes.nbytes + self.positions.nbytes + self.strands.nbytes)
