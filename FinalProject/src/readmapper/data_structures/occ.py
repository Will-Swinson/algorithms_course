"""Occurrence tables for the FM-index.

``occ(c, i)`` is the number of symbol ``c`` in ``BWT[0:i]``. Backward
search calls it twice per pattern symbol and LF-mapping once per locate
step, so the backend sets both search speed and most of the index size.
Every backend implements the same interface:

==============  ==============================  ===========================
backend         occ(c, i)                       bytes per base
==============  ==============================  ===========================
``dense``       one array read                  ``1 + 4·σ`` = 25
``checkpoint``  array read + ``bytes.count``    ``1 + 4·σ/rate`` (1.375 at
                over ``< rate`` symbols          rate 64)
``wavelet``     ``⌈log₂ σ⌉ = 3`` rank calls      ≈ 0.47 (3.75 bits)
==============  ==============================  ===========================
"""

from __future__ import annotations

from array import array
from typing import Protocol

import numpy as np

from readmapper.data_structures.wavelet_matrix import WaveletMatrix


class OccBackend(Protocol):
    """Interface shared by all occurrence-table backends."""

    n: int

    def occ(self, c: int, i: int) -> int:
        """Occurrences of ``c`` in ``BWT[0:i]``."""

    def lf_parts(self, i: int) -> tuple[int, int]:
        """``(BWT[i], occ(BWT[i], i))``, the two terms of LF(i)."""

    def nbytes(self) -> int:
        """Bytes used by the BWT representation and the counts."""


def _to_array(values: np.ndarray) -> array:
    out = array("I")
    out.frombytes(np.ascontiguousarray(values, dtype=np.uint32).tobytes())
    return out


class CheckpointOcc:
    """Counts stored every ``rate`` rows, plus the BWT as bytes.

    Args:
        bwt: BWT symbol codes.
        sigma: Alphabet size.
        rate: Checkpoint spacing in rows.
    """

    def __init__(self, bwt: np.ndarray, sigma: int, rate: int = 64) -> None:
        if rate < 1:
            raise ValueError("rate must be >= 1")
        codes = np.asarray(bwt, dtype=np.uint8)
        self.n, self.sigma, self.rate = int(codes.size), sigma, rate
        self.bwt = codes.tobytes()
        blocks = self.n // rate + 1
        ck = np.zeros((blocks, sigma), dtype=np.uint32)
        for c in range(sigma):
            cum = np.concatenate(([0], np.cumsum(codes == c, dtype=np.uint32)))
            ck[:, c] = cum[::rate][:blocks]
        self._ck = _to_array(ck.ravel())

    def occ(self, c: int, i: int) -> int:
        """Occurrences of symbol ``c`` in ``bwt[:i]``."""
        b = i // self.rate
        return self._ck[b * self.sigma + c] + self.bwt.count(c, b * self.rate, i)

    def lf_parts(self, i: int) -> tuple[int, int]:
        """``(bwt[i], occ(bwt[i], i))``: the two values one LF step needs."""
        c = self.bwt[i]
        b = i // self.rate
        return c, self._ck[b * self.sigma + c] + self.bwt.count(c, b * self.rate, i)

    def nbytes(self) -> int:
        """Bytes used by the BWT and the count table."""
        return len(self.bwt) + self._ck.itemsize * len(self._ck)


class DenseOcc:
    """Every prefix count stored: one lookup per ``occ`` call.

    Args:
        bwt: BWT symbol codes.
        sigma: Alphabet size.
    """

    def __init__(self, bwt: np.ndarray, sigma: int) -> None:
        codes = np.asarray(bwt, dtype=np.uint8)
        self.n, self.sigma = int(codes.size), sigma
        self.bwt = codes.tobytes()
        table = np.zeros((self.n + 1, sigma), dtype=np.uint32)
        for c in range(sigma):
            table[1:, c] = np.cumsum(codes == c, dtype=np.uint32)
        self._table = _to_array(table.ravel())

    def occ(self, c: int, i: int) -> int:
        """Occurrences of symbol ``c`` in ``bwt[:i]``."""
        return self._table[i * self.sigma + c]

    def lf_parts(self, i: int) -> tuple[int, int]:
        """``(bwt[i], occ(bwt[i], i))``: the two values one LF step needs."""
        c = self.bwt[i]
        return c, self._table[i * self.sigma + c]

    def nbytes(self) -> int:
        """Bytes used by the BWT and the count table."""
        return len(self.bwt) + self._table.itemsize * len(self._table)


class WaveletOcc:
    """Occurrence counts answered by a wavelet matrix over the BWT.

    The BWT is not stored separately: ``lf_parts`` recovers the symbol
    while computing its rank.

    Args:
        bwt: BWT symbol codes.
        sigma: Alphabet size.
    """

    def __init__(self, bwt: np.ndarray, sigma: int) -> None:
        self._wm = WaveletMatrix(np.asarray(bwt), sigma)
        self.n, self.sigma = self._wm.n, sigma
        self.occ = self._wm.rank
        self.lf_parts = self._wm.lf_parts

    def nbytes(self) -> int:
        """Bytes used by the wavelet matrix (which also encodes the BWT)."""
        return self._wm.nbytes()


OCC_BACKENDS = ("checkpoint", "dense", "wavelet")


def make_occ(bwt: np.ndarray, sigma: int, backend: str, rate: int = 64) -> OccBackend:
    """Build an occurrence table by name.

    Args:
        bwt: BWT symbol codes.
        sigma: Alphabet size.
        backend: One of :data:`OCC_BACKENDS`.
        rate: Checkpoint spacing (``checkpoint`` only).

    Returns:
        The backend instance.

    Raises:
        ValueError: For an unknown backend name.
    """
    if backend == "checkpoint":
        return CheckpointOcc(bwt, sigma, rate)
    if backend == "dense":
        return DenseOcc(bwt, sigma)
    if backend == "wavelet":
        return WaveletOcc(bwt, sigma)
    raise ValueError(f"unknown occ backend {backend!r}; choose from {OCC_BACKENDS}")
