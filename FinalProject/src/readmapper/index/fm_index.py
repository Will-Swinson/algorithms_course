"""
FM-index over one or more reference contigs (Ferragina & Manzini 2000).

Text layout: contigs are concatenated, each followed by the sentinel
'$' (code 0), over the alphabet $ < A < C < G < T < N:

    T = contig₁ $ contig₂ $ … contig_m $

From the suffix array SA of T:

    BWT[i] = T[SA[i] − 1]          (the symbol before each sorted suffix)
    C[c]   = number of symbols in T smaller than c

Backward search finds the SA interval [lo, hi) of a pattern P by
processing P right to left:

    lo ← C[c] + occ(c, lo),   hi ← C[c] + occ(c, hi)

— O(|P|) occ calls, independent of the genome length.

Locate turns an SA row into a text position without storing all of SA:
positions that are multiples of `sa_sample` are kept (text-position
sampling), and LF(i) = C[BWT[i]] + occ(BWT[i], i) walks backwards
through the text, reaching a sampled position in < sa_sample steps.

The plain reference text is kept as bytes for alignment windows.
save()/load() store everything in one .npz file.
"""
import bisect
import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from readmapper.index.occ import OCC_BACKENDS
from readmapper.index.suffix_array import suffix_array
from readmapper.io import FastaRecord
from readmapper.logutil import get_logger

SYMBOLS = "$ACGTN"
SIGMA = len(SYMBOLS)
CODE = {c: i for i, c in enumerate(SYMBOLS)}
_LUT = np.full(256, CODE["N"], dtype=np.uint8)
for _c, _i in CODE.items():
    _LUT[ord(_c)] = _i
    _LUT[ord(_c.lower())] = _i

log = get_logger(__name__)


def encode(seq: str) -> np.ndarray:
    """Bases → codes 1..5 (A C G T N); '$' → 0."""
    return _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]


def decode(codes: Sequence[int]) -> str:
    return "".join(SYMBOLS[int(c)] for c in codes)


class FMIndex:

    def __init__(self, bwt: np.ndarray, sa_rows: np.ndarray, sa_pos: np.ndarray,
                 text: bytes, names: List[str], offsets: List[int], lengths: List[int],
                 sa_sample: int, occ: str = "checkpoint", occ_rate: int = 64):
        self.n = len(bwt)
        self.bwt_codes = np.asarray(bwt, dtype=np.uint8)
        backend = OCC_BACKENDS[occ]
        self.occ_backend = occ
        self.occ_rate = occ_rate
        self._occ = backend(self.bwt_codes, SIGMA, occ_rate) if occ == "checkpoint" \
            else backend(self.bwt_codes, SIGMA)
        self.occ = self._occ.occ
        self._bwt = self._occ.bwt
        counts = np.bincount(self.bwt_codes, minlength=SIGMA)
        self.C = [0] * SIGMA
        for c in range(1, SIGMA):
            self.C[c] = self.C[c - 1] + int(counts[c - 1])
        self.sa_sample = sa_sample
        self._sa_rows = sa_rows.astype(np.int64)
        self._sa_pos = sa_pos.astype(np.int64)
        marks = np.zeros(self.n, dtype=np.uint8)
        marks[self._sa_rows] = 1
        self._marks = marks.tobytes()
        self._rows_list = self._sa_rows.tolist()
        self._pos_list = self._sa_pos.tolist()
        self.text = text
        self.names, self.offsets, self.lengths = list(names), list(offsets), list(lengths)

    # ------------------------------------------------------------------
    # construction and persistence
    # ------------------------------------------------------------------
    @classmethod
    def build(cls, references: Union[str, FastaRecord, Sequence[FastaRecord]],
              sa_sample: int = 32, occ: str = "checkpoint", occ_rate: int = 64) -> "FMIndex":
        if isinstance(references, str):
            references = [FastaRecord("ref", references)]
        elif isinstance(references, FastaRecord):
            references = [references]
        if not references:
            raise ValueError("no reference sequences")
        names, offsets, lengths, parts = [], [], [], []
        pos = 0
        for r in references:
            names.append(r.name)
            offsets.append(pos)
            lengths.append(len(r.sequence))
            parts.append(r.sequence + "$")
            pos += len(r.sequence) + 1
        text = "".join(parts)
        codes = encode(text)
        log.info("building suffix array for %d symbols (%d contigs)", len(codes), len(names))
        sa = suffix_array(codes)
        bwt = codes[sa - 1]                         # sa − 1 = −1 → last symbol '$'
        sampled = np.flatnonzero(sa % sa_sample == 0)
        return cls(bwt, sampled, sa[sampled], text.encode("ascii"), names, offsets, lengths,
                   sa_sample, occ, occ_rate)

    def save(self, path: str) -> None:
        np.savez_compressed(path, bwt=self.bwt_codes, sa_rows=self._sa_rows,
                            sa_pos=self._sa_pos,
                            text=np.frombuffer(self.text, dtype=np.uint8),
                            names=np.array(self.names), offsets=np.array(self.offsets),
                            lengths=np.array(self.lengths),
                            params=np.array([self.sa_sample, self.occ_rate]),
                            occ=np.array([self.occ_backend]))

    @classmethod
    def load(cls, path: str) -> "FMIndex":
        if not os.path.exists(path) and os.path.exists(path + ".npz"):
            path += ".npz"
        z = np.load(path, allow_pickle=False)
        sa_sample, occ_rate = (int(x) for x in z["params"])
        return cls(z["bwt"], z["sa_rows"], z["sa_pos"], z["text"].tobytes(),
                   [str(x) for x in z["names"]], [int(x) for x in z["offsets"]],
                   [int(x) for x in z["lengths"]], sa_sample, str(z["occ"][0]), occ_rate)

    # ------------------------------------------------------------------
    # search
    # ------------------------------------------------------------------
    def sa_range(self, pattern: str) -> Tuple[int, int]:
        """SA interval [lo, hi) of rows whose suffix starts with pattern."""
        lo, hi = 0, self.n
        C, occ = self.C, self.occ
        for ch in reversed(pattern):
            c = CODE.get(ch)
            if c is None or c == 0 or c == 5:      # '$' / N never match
                return 0, 0
            lo = C[c] + occ(c, lo)
            hi = C[c] + occ(c, hi)
            if lo >= hi:
                return 0, 0
        return lo, hi

    def count(self, pattern: str) -> int:
        lo, hi = self.sa_range(pattern)
        return hi - lo

    def lf(self, row: int) -> int:
        c = self._bwt[row]
        return self.C[c] + self.occ(c, row)

    def locate_row(self, row: int) -> int:
        """Text position of SA[row] by LF-walking to a sampled row."""
        steps = 0
        marks, bwt, C, occ = self._marks, self._bwt, self.C, self.occ
        while not marks[row]:
            c = bwt[row]
            row = C[c] + occ(c, row)
            steps += 1
        k = bisect.bisect_left(self._rows_list, row)
        return (self._pos_list[k] + steps) % self.n

    def locate(self, lo: int, hi: int, limit: Optional[int] = None) -> List[int]:
        end = hi if limit is None else min(hi, lo + limit)
        return [self.locate_row(r) for r in range(lo, end)]

    def find(self, pattern: str, limit: Optional[int] = None) -> List[int]:
        """Sorted text positions of pattern (convenience for tests)."""
        lo, hi = self.sa_range(pattern)
        return sorted(self.locate(lo, hi, limit))

    def seed_positions(self, kmer: str, max_occ: int) -> Optional[List[int]]:
        """Seeder protocol: positions of kmer, or None if more than max_occ."""
        lo, hi = self.sa_range(kmer)
        if hi - lo > max_occ:
            return None
        return self.locate(lo, hi)

    # ------------------------------------------------------------------
    # coordinates and reference access
    # ------------------------------------------------------------------
    def contig_of(self, text_pos: int) -> int:
        """Index of the contig containing text position (clamped)."""
        k = bisect.bisect_right(self.offsets, text_pos) - 1
        return max(0, k)

    def to_contig(self, text_pos: int) -> Tuple[str, int]:
        k = self.contig_of(text_pos)
        return self.names[k], text_pos - self.offsets[k]

    def contig_bounds(self, k: int) -> Tuple[int, int]:
        return self.offsets[k], self.offsets[k] + self.lengths[k]

    def reference(self, start: int, end: int) -> str:
        return self.text[start:end].decode("ascii")

    # ------------------------------------------------------------------
    def nbytes(self) -> Dict[str, int]:
        """Memory by component (bytes), as stored by this prototype."""
        occ = self._occ.nbytes()
        parts = {"bwt+occ": occ, "sa_samples": 16 * len(self._sa_rows),
                 "sa_marks": len(self._marks), "reference_text": len(self.text)}
        parts["total"] = sum(parts.values())
        return parts

    def bytes_per_base(self) -> float:
        return self.nbytes()["total"] / max(1, sum(self.lengths))
