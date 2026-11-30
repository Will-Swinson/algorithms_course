"""
Occurrence tables for the FM-index: occ(c, i) = number of symbol c in
BWT[0:i]. Backward search and LF-mapping call it on every step, so it
decides both speed and most of the index memory.

    DenseOcc       every prefix count stored:   σ·4 bytes per base,
                   occ is one array lookup
    CheckpointOcc  counts every `rate` rows, plus the BWT itself:
                   σ·4/rate + 1 bytes per base, occ is a lookup plus a
                   C-speed bytes.count over < rate symbols

The roadmap adds a third backend over the Week 13 wavelet tree
(≈ 2.2 bits per base for DNA) to complete the time–space curve.
"""
from array import array

import numpy as np


def _to_array(values: np.ndarray) -> array:
    out = array("I")
    out.frombytes(np.ascontiguousarray(values, dtype=np.uint32).tobytes())
    return out


class CheckpointOcc:

    def __init__(self, bwt: np.ndarray, sigma: int, rate: int = 64):
        if rate < 1:
            raise ValueError("rate must be >= 1")
        bwt = np.asarray(bwt, dtype=np.uint8)
        self.n, self.sigma, self.rate = len(bwt), sigma, rate
        self.bwt = bwt.tobytes()
        blocks = self.n // rate + 1
        ck = np.zeros((blocks, sigma), dtype=np.uint32)
        for c in range(sigma):
            cum = np.concatenate(([0], np.cumsum(bwt == c, dtype=np.uint32)))
            ck[:, c] = cum[::rate][:blocks]
        self._ck = _to_array(ck.ravel())

    def occ(self, c: int, i: int) -> int:
        b = i // self.rate
        return self._ck[b * self.sigma + c] + self.bwt.count(c, b * self.rate, i)

    def nbytes(self) -> int:
        return len(self.bwt) + self._ck.itemsize * len(self._ck)


class DenseOcc:

    def __init__(self, bwt: np.ndarray, sigma: int):
        bwt = np.asarray(bwt, dtype=np.uint8)
        self.n, self.sigma = len(bwt), sigma
        self.bwt = bwt.tobytes()
        table = np.zeros((self.n + 1, sigma), dtype=np.uint32)
        for c in range(sigma):
            table[1:, c] = np.cumsum(bwt == c, dtype=np.uint32)
        self._table = _to_array(table.ravel())

    def occ(self, c: int, i: int) -> int:
        return self._table[i * self.sigma + c]

    def nbytes(self) -> int:
        return len(self.bwt) + self._table.itemsize * len(self._table)


OCC_BACKENDS = {"checkpoint": CheckpointOcc, "dense": DenseOcc}
