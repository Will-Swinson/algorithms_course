"""
Seeding: find where a read could come from with exact matches.

A read of length L with e errors still contains long error-free
stretches. Sampling k-mers every `step` bases and locating each through
the index gives (read_offset, text_position) hits; a true locus
produces many hits on one diagonal d = text_position − read_offset,
random hits scatter. Seeds occurring more than `max_occ` times
(repeats) are skipped and counted, as BWA and Bowtie 2 do — they
cost the most to locate and say the least about the position.

Hits within `band` of each other on the diagonal are clustered (an
indel shifts the diagonal by its length), and clusters are ranked by
the number of distinct read offsets supporting them.
"""
from dataclasses import dataclass
from typing import List, Protocol, Tuple


class Seeder(Protocol):
    def seed_positions(self, kmer: str, max_occ: int):  # pragma: no cover - protocol
        ...


@dataclass
class SeedResult:
    hits: List[Tuple[int, int]]      # (read_offset, text_position)
    looked_up: int = 0
    repetitive: int = 0
    skipped_n: int = 0


@dataclass
class Candidate:
    strand: str
    diagonal: int                    # text position where read base 0 would align
    votes: int


def collect_seeds(seeder: Seeder, seq: str, k: int, step: int, max_occ: int) -> SeedResult:
    res = SeedResult([])
    L = len(seq)
    if L < k:
        return res
    offsets = list(range(0, L - k + 1, step))
    if offsets[-1] != L - k:
        offsets.append(L - k)                    # always seed the read's end
    for off in offsets:
        kmer = seq[off:off + k]
        if "N" in kmer:
            res.skipped_n += 1
            continue
        res.looked_up += 1
        positions = seeder.seed_positions(kmer, max_occ)
        if positions is None:
            res.repetitive += 1
            continue
        res.hits.extend((off, p) for p in positions)
    return res


def cluster_diagonals(hits: List[Tuple[int, int]], strand: str, band: int) -> List[Candidate]:
    if not hits:
        return []
    diag_hits = sorted((p - off, off) for off, p in hits)
    out: List[Candidate] = []
    group = [diag_hits[0]]
    for d, off in diag_hits[1:]:
        if d - group[-1][0] <= band:
            group.append((d, off))
        else:
            out.append(_candidate(group, strand))
            group = [(d, off)]
    out.append(_candidate(group, strand))
    return out


def _candidate(group, strand: str) -> Candidate:
    diags = sorted(d for d, _ in group)
    return Candidate(strand, diags[len(diags) // 2], len({off for _, off in group}))
