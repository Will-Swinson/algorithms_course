"""Bit vector with constant-time rank and logarithmic select (Week 13).

Layout (Jacobson-style two-level directory):

* ``words``: the bits packed into 64-bit words (bit ``i`` is bit
  ``i & 63`` of word ``i >> 6``);
* ``super``: a uint32 count of ones before every 4th word (256 bits);
* ``rel``: a uint8 count of ones from the start of the word's superblock
  to the word (at most 192, so it fits a byte).

``rank1(i)`` is three array reads plus one popcount, and the directory
costs 0.25 bits per bit, so the structure takes 1.25 bits per stored bit.
``select1`` binary-searches the superblocks and scans at most four words.
"""

from __future__ import annotations

import bisect
from array import array

import numpy as np

_WORDS_PER_SUPER = 4


class RankBitVector:
    """Static bit vector supporting ``access``, ``rank`` and ``select``.

    Args:
        bits: Array-like of booleans / 0-1 values.

    Example:
        >>> bv = RankBitVector([1, 0, 1, 1, 0])
        >>> bv.rank1(4), bv.select1(2)
        (3, 3)
    """

    def __init__(self, bits: np.ndarray | list[int]) -> None:
        b = np.asarray(bits, dtype=bool)
        self.n: int = int(b.size)
        n_words = self.n // 64 + 1  # one spare word so rank1(n) is valid
        padded = np.zeros(n_words * 64, dtype=bool)
        padded[: self.n] = b
        words = np.packbits(padded, bitorder="little").view("<u8")
        counts = np.bitwise_count(words).astype(np.int64)
        before = np.concatenate(([0], np.cumsum(counts)))  # ones before word w
        supers = before[:-1:_WORDS_PER_SUPER]
        rel = before[:-1] - np.repeat(supers, _WORDS_PER_SUPER)[:n_words]
        self.ones: int = int(before[-1])
        self._words = array("Q", words.astype(np.uint64).tobytes())
        self._super = array("I", supers.astype(np.uint32).tobytes())
        self._super_list: list[int] = supers.tolist()
        self._rel = rel.astype(np.uint8).tobytes()

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> int:
        """Return bit ``i`` (0 or 1)."""
        if not 0 <= i < self.n:
            raise IndexError(i)
        return (self._words[i >> 6] >> (i & 63)) & 1

    def rank1(self, i: int) -> int:
        """Count ones in ``bits[0:i]``.

        Args:
            i: Prefix length, ``0 <= i <= n``.

        Returns:
            Number of set bits before position ``i``.
        """
        w = i >> 6
        return (
            self._super[w >> 2]
            + self._rel[w]
            + (self._words[w] & ((1 << (i & 63)) - 1)).bit_count()
        )

    def rank0(self, i: int) -> int:
        """Count zeros in ``bits[0:i]``."""
        return i - self.rank1(i)

    def select1(self, k: int) -> int:
        """Position of the ``k``-th one (1-based ``k``).

        Args:
            k: Which one to find, ``1 <= k <= ones``.

        Returns:
            Index ``i`` with ``bits[i] == 1`` and ``rank1(i) == k - 1``.

        Raises:
            ValueError: If ``k`` is out of range.
        """
        if not 1 <= k <= self.ones:
            raise ValueError(f"select1({k}) with {self.ones} ones")
        s = bisect.bisect_left(self._super_list, k) - 1
        w = s * _WORDS_PER_SUPER
        seen = self._super_list[s]
        while True:
            word = self._words[w]
            c = word.bit_count()
            if seen + c >= k:
                break
            seen += c
            w += 1
        need = k - seen  # the need-th one inside this word
        for bit in range(64):
            if (word >> bit) & 1:
                need -= 1
                if need == 0:
                    return w * 64 + bit
        raise AssertionError("unreachable")  # pragma: no cover

    def nbytes(self) -> int:
        """Bytes used by the bits and the rank directory."""
        return 8 * len(self._words) + 4 * len(self._super) + len(self._rel)
