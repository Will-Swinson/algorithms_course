"""Wavelet matrix over a small integer alphabet (Claude & Navarro 2012).

A wavelet tree stored level by level. Level ``l`` holds one bit per
symbol, bit ``(bits - 1 - l)`` of its code, for the sequence after
stably sorting by the bits above. Zeros go left, ones go right, and
``Z[l]`` counts the zeros. With ``⌈log₂ σ⌉`` levels:

* ``rank(c, i)`` (= occ) follows ``c``'s bits down the levels with one
  ``rank`` call per level;
* ``access(i)`` and ``rank(access(i), i)`` come out of the same walk.
  This is exactly what the FM-index LF-mapping needs, so ``lf_parts``
  returns both after ``⌈log₂ σ⌉`` rank calls.

For the 6-symbol DNA alphabet this is 3 levels: 3 bits per symbol plus
the 0.25-bit-per-bit rank directory, 3.75 bits (≈ 0.47 bytes) per base.
"""

from __future__ import annotations

import numpy as np

from readmapper.data_structures.rank_bitvector import RankBitVector


class WaveletMatrix:
    """Rank/access over a sequence of small non-negative integers.

    Args:
        seq: Integer symbols in ``0..sigma-1``.
        sigma: Alphabet size (at least 2).
    """

    def __init__(self, seq: np.ndarray, sigma: int) -> None:
        if sigma < 2:
            raise ValueError("sigma must be >= 2")
        cur = np.asarray(seq, dtype=np.int64)
        if cur.size and (cur.min() < 0 or cur.max() >= sigma):
            raise ValueError("symbol out of range")
        self.n: int = int(cur.size)
        self.sigma = sigma
        self.bits: int = max(1, int(sigma - 1).bit_length())
        self.levels: list[RankBitVector] = []
        self.zeros: list[int] = []
        for level in range(self.bits):
            shift = self.bits - 1 - level
            b = (cur >> shift) & 1
            self.levels.append(RankBitVector(b))
            self.zeros.append(int(self.n - b.sum()))
            cur = np.concatenate((cur[b == 0], cur[b == 1]))  # stable partition
        # p_c: where symbol c's run starts in the last level's order
        self._start = [self._descend(c, 0) for c in range(sigma)]

    def _descend(self, c: int, i: int) -> int:
        for level, (bv, z) in enumerate(zip(self.levels, self.zeros)):
            if (c >> (self.bits - 1 - level)) & 1:
                i = z + bv.rank1(i)
            else:
                i = bv.rank0(i)
        return i

    def rank(self, c: int, i: int) -> int:
        """Occurrences of symbol ``c`` in ``seq[0:i]``.

        Args:
            c: Symbol.
            i: Prefix length, ``0 <= i <= n``.

        Returns:
            The count.
        """
        return self._descend(c, i) - self._start[c]

    def access(self, i: int) -> int:
        """Return ``seq[i]``."""
        return self.lf_parts(i)[0]

    def lf_parts(self, i: int) -> tuple[int, int]:
        """Return ``(seq[i], rank(seq[i], i))`` with one walk down the levels."""
        c = 0
        for bv, z in zip(self.levels, self.zeros):
            bit = bv[i]
            c = (c << 1) | bit
            if bit:
                i = z + bv.rank1(i)
            else:
                i = bv.rank0(i)
        return c, i - self._start[c]

    def nbytes(self) -> int:
        """Bytes used by all level bit vectors."""
        return sum(bv.nbytes() for bv in self.levels)
