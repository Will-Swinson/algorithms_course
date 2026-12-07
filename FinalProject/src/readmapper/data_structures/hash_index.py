"""k-mer hash index: the baseline seeder (BLAST / SSAHA style).

A dict maps every k-mer of the reference to its text positions. A
lookup is one hash probe, but every reference position costs a Python
list entry (≈ 200 bytes per base measured), and ``k`` is fixed at build
time. The FM-index answers any pattern length from one structure.
"""

from __future__ import annotations

import sys
from typing import Sequence

from readmapper.utils.io import FastaRecord


class HashKmerIndex:
    """Dictionary from k-mer to positions, in FM-index text coordinates.

    Args:
        references: One sequence or several records.
        k: Seed length (fixed).
    """

    def __init__(self, references: str | Sequence[FastaRecord], k: int = 20) -> None:
        if isinstance(references, str):
            references = [FastaRecord("ref", references)]
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self.table: dict[str, list[int]] = {}
        pos = 0
        for r in references:
            seq = r.sequence
            for i in range(len(seq) - k + 1):
                kmer = seq[i : i + k]
                if "N" in kmer:
                    continue
                self.table.setdefault(kmer, []).append(pos + i)
            pos += len(seq) + 1  # same layout as the FM-index text

    def seed_positions(self, kmer: str, max_occ: int) -> list[int] | None:
        """Seeder protocol: positions of ``kmer`` or None if repetitive.

        Raises:
            ValueError: If ``len(kmer) != k``.
        """
        if len(kmer) != self.k:
            raise ValueError(f"index built for k = {self.k}, got a {len(kmer)}-mer")
        hits = self.table.get(kmer, [])
        return None if len(hits) > max_occ else hits

    def nbytes(self) -> int:
        """Approximate bytes: dict, key strings, lists and int objects."""
        total = sys.getsizeof(self.table)
        for key, hits in self.table.items():
            total += sys.getsizeof(key) + sys.getsizeof(hits) + 28 * len(hits)
        return total
