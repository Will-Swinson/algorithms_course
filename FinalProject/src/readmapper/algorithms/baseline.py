"""Brute-force baseline: compare the read with every reference window.

For each strand the read is compared, vectorized, against all
``n − L + 1`` windows (numpy ``sliding_window_view``, in chunks), and the
window with the fewest mismatches wins. That is O(n·L) work per read
with no index and no seeds, so it cannot miss a substitution-only
alignment. This makes it the correctness oracle for substitution-only
reads on small genomes, and the "why an index" line in the throughput
comparison.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from readmapper.algorithms.mapper import Mapping
from readmapper.utils.io import FastaRecord, FastqRecord, reverse_complement

_LUT = np.full(256, 4, dtype=np.uint8)
for _i, _c in enumerate("ACGT"):
    _LUT[ord(_c)] = _i


def _codes(seq: str) -> np.ndarray:
    return _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]


class BruteForceMapper:
    """Exhaustive Hamming-distance mapper.

    Args:
        references: Reference records.
        chunk: Windows compared per numpy call (bounds memory).
    """

    def __init__(self, references: Sequence[FastaRecord], chunk: int = 200_000) -> None:
        self.refs = [(r.name, _codes(r.sequence)) for r in references]
        self.chunk = chunk

    def _best(self, read: np.ndarray) -> tuple[int, str | None, int]:
        best: tuple[int, str | None, int] = (len(read) + 1, None, -1)
        L = len(read)
        for name, ref in self.refs:
            if len(ref) < L:
                continue
            windows = sliding_window_view(ref, L)
            for s in range(0, len(windows), self.chunk):
                block = windows[s : s + self.chunk]
                mm = np.count_nonzero((block != read) | (block == 4), axis=1)
                j = int(np.argmin(mm))
                if mm[j] < best[0]:
                    best = (int(mm[j]), name, s + j)
        return best

    def map_read(self, name: str, seq: str, quality: str = "") -> Mapping:
        """Place one read at its minimum-Hamming window on either strand."""
        out = Mapping(name, seq, quality or "I" * len(seq))
        fwd = self._best(_codes(seq))
        rev = self._best(_codes(reverse_complement(seq)))
        mm, contig, pos, strand = min(
            (fwd[0], fwd[1] or "", fwd[2], "+"), (rev[0], rev[1] or "", rev[2], "-")
        )
        if contig:
            out.mapped, out.contig, out.pos, out.strand = True, contig, pos, strand
            out.nm, out.cigar, out.method = mm, f"{len(seq)}M", "brute-force"
            out.mapq = 60
        return out

    def map_reads(self, reads: Sequence[FastqRecord]) -> list[Mapping]:
        """Map reads in order."""
        return [self.map_read(r.name, r.sequence, r.quality) for r in reads]
