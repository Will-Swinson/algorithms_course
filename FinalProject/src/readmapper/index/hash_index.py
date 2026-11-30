"""
k-mer hash index — the baseline seeder (BLAST / SSAHA / early SNAP
style): a dict from every k-mer of the reference to its positions.

Lookup is one hash probe, but memory is a Python list entry per
reference position (tens of bytes per base) and k is fixed at build
time, while the FM-index answers any pattern length from one
structure. The experiments compare the two on speed and memory.
"""
import sys
from typing import Dict, List, Optional, Sequence, Union

from readmapper.io import FastaRecord


class HashKmerIndex:

    def __init__(self, references: Union[str, Sequence[FastaRecord]], k: int = 20):
        if isinstance(references, str):
            references = [FastaRecord("ref", references)]
        self.k = k
        self.table: Dict[str, List[int]] = {}
        pos = 0
        for r in references:
            seq = r.sequence
            for i in range(len(seq) - k + 1):
                kmer = seq[i:i + k]
                if "N" in kmer:
                    continue
                self.table.setdefault(kmer, []).append(pos + i)
            pos += len(seq) + 1                      # same layout as FMIndex text

    def seed_positions(self, kmer: str, max_occ: int) -> Optional[List[int]]:
        if len(kmer) != self.k:
            raise ValueError(f"index built for k = {self.k}, got a {len(kmer)}-mer")
        hits = self.table.get(kmer, [])
        return None if len(hits) > max_occ else hits

    def nbytes(self) -> int:
        """Approximate: dict + key strings + position lists + ints."""
        total = sys.getsizeof(self.table)
        for key, hits in self.table.items():
            total += sys.getsizeof(key) + sys.getsizeof(hits) + 28 * len(hits)
        return total
