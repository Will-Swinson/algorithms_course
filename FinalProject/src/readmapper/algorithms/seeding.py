"""Seeding: find where a read could come from using exact matches.

A read with a few errors still contains long error-free stretches. Each
exact match ("seed") between read offset ``q`` and text position ``p``
votes for diagonal ``d = p − q``, the text position where read base 0
would align. A true locus gathers many votes on one diagonal; random
hits scatter. Seeds with more than ``max_occ`` occurrences (repeats)
are skipped and counted, as BWA and Bowtie 2 do: they cost the most to
locate and say the least about position.

Three seeding strategies:

* **kmer**: fixed ``k``-mers every ``step`` bases (always including the
  read's end), looked up by backward search or the hash baseline. Each
  error destroys up to ``⌈k/step⌉`` seeds, so ``⌈S/⌈k/step⌉⌉`` well-placed
  errors defeat all ``S`` seeds.
* **mem**: greedy maximal exact matches. Starting at the read's end,
  extend left with backward search until the interval empties, emit the
  match, skip the mismatching base, and repeat. This is O(L) backward
  steps, and each error ends exactly one seed, so the read is found
  whenever some error-free stretch reaches ``min_len``.
* **smem**: super-maximal exact matches (Li 2012), which are not
  contained in any longer match. With only backward search, the longest
  match ending at ``e`` starts at ``s(e)``, and ``s`` is non-decreasing in
  ``e``. ``[s(e), e)`` is an SMEM exactly when ``s(e) < s(e + 1)``.
  Computing ``s(e)`` for each ``e`` from the right, stopping once
  ``s = 0``, costs O(Σ match lengths). That is O(L) for clean reads and
  up to O(L²/(errors+1)) otherwise. BWA-MEM's bidirectional index makes
  it O(L), and it is listed as future work.

:func:`cluster_diagonals` groups hits whose diagonals lie within ``band``
of each other (an indel shifts the diagonal by its length) and ranks
clusters by *support*, the number of read bases covered by their seeds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from readmapper.data_structures.alphabet import CODE, N_CODE, SENTINEL
from readmapper.data_structures.fm_index import FMIndex

Hit = tuple[int, int, int]  # (read_offset, text_position, seed_length)
SEED_METHODS = ("kmer", "mem", "smem")


class Seeder(Protocol):
    """Anything that can return the text positions of a k-mer."""

    def seed_positions(self, kmer: str, max_occ: int) -> list[int] | None:
        """Positions of ``kmer``, or None if it has more than ``max_occ``."""


@dataclass
class SeedResult:
    """Seed hits of one read strand and lookup statistics."""

    hits: list[Hit] = field(default_factory=list)
    looked_up: int = 0
    repetitive: int = 0
    skipped_n: int = 0
    extend_steps: int = 0


@dataclass
class Candidate:
    """A candidate locus: strand and the diagonal where read base 0 aligns."""

    strand: str
    diagonal: int
    support: int
    seeds: int = 0


def kmer_seeds(seeder: Seeder, seq: str, k: int, step: int, max_occ: int) -> SeedResult:
    """Fixed-length seeds every ``step`` bases (plus the last k-mer).

    Args:
        seeder: FM-index or hash index.
        seq: Read (one strand).
        k: Seed length.
        step: Spacing between seed starts.
        max_occ: Repeat threshold.

    Returns:
        Hits and statistics.
    """
    res = SeedResult()
    L = len(seq)
    if L < k or k < 1:
        return res
    offsets = list(range(0, L - k + 1, max(1, step)))
    if offsets[-1] != L - k:
        offsets.append(L - k)
    for off in offsets:
        kmer = seq[off : off + k]
        if "N" in kmer:
            res.skipped_n += 1
            continue
        res.looked_up += 1
        res.extend_steps += k
        positions = seeder.seed_positions(kmer, max_occ)
        if positions is None:
            res.repetitive += 1
            continue
        res.hits.extend((off, p, k) for p in positions)
    return res


def _codes(seq: str) -> list[int]:
    return [CODE.get(ch, N_CODE) for ch in seq]


def _longest_ending_at(index: FMIndex, codes: list[int], e: int) -> tuple[int, int, int, int]:
    """Longest match ``codes[s:e]`` in the text by backward extension.

    Returns:
        ``(s, lo, hi, steps)``: start, SA interval of ``codes[s:e]`` and the
        number of successful extension steps.
    """
    lo, hi, s = 0, index.n, e
    C, occ = index.C, index.occ
    while s > 0:
        c = codes[s - 1]
        if c == SENTINEL or c == N_CODE:
            break
        Cc = C[c]
        nlo, nhi = Cc + occ(c, lo), Cc + occ(c, hi)
        if nlo >= nhi:
            break
        lo, hi, s = nlo, nhi, s - 1
    return s, lo, hi, e - s


def _emit(
    index: FMIndex, res: SeedResult, s: int, lo: int, hi: int, length: int, max_occ: int
) -> None:
    res.looked_up += 1
    if hi - lo > max_occ:
        res.repetitive += 1
        return
    res.hits.extend((s, p, length) for p in index.locate(lo, hi))


def mem_seeds(index: FMIndex, seq: str, min_len: int, max_occ: int) -> SeedResult:
    """Greedy right-to-left maximal exact matches of at least ``min_len``.

    Args:
        index: FM-index (backward extension needs it).
        seq: Read (one strand).
        min_len: Minimum seed length.
        max_occ: Repeat threshold.

    Returns:
        Hits and statistics.
    """
    res = SeedResult()
    codes = _codes(seq)
    e = len(codes)
    while e >= min_len:
        s, lo, hi, steps = _longest_ending_at(index, codes, e)
        res.extend_steps += steps + 1
        if steps == 0:  # this base matches nowhere ('N' or absent): skip it
            res.skipped_n += codes[e - 1] == N_CODE
            e -= 1
            continue
        if steps >= min_len:
            _emit(index, res, s, lo, hi, steps, max_occ)
        e = s - 1  # skip the base that broke the match (likely an error)
    return res


def smem_seeds(index: FMIndex, seq: str, min_len: int, max_occ: int) -> SeedResult:
    """Super-maximal exact matches of at least ``min_len``.

    Args:
        index: FM-index.
        seq: Read (one strand).
        min_len: Minimum seed length.
        max_occ: Repeat threshold.

    Returns:
        Hits and statistics.
    """
    res = SeedResult()
    codes = _codes(seq)
    prev_start: int | None = None
    for e in range(len(codes), 0, -1):
        if e < min_len:
            break
        s, lo, hi, steps = _longest_ending_at(index, codes, e)
        res.extend_steps += steps + 1
        if steps and (prev_start is None or s < prev_start) and steps >= min_len:
            _emit(index, res, s, lo, hi, steps, max_occ)
        prev_start = s
        if s == 0:
            break  # every shorter-ending match also starts at 0: contained
    return res


def collect_seeds(
    seeder: Seeder,
    seq: str,
    method: str = "kmer",
    k: int = 20,
    step: int = 10,
    min_len: int = 19,
    max_occ: int = 50,
) -> SeedResult:
    """Dispatch to a seeding strategy.

    Args:
        seeder: Index to search (``mem``/``smem`` need an :class:`FMIndex`).
        seq: Read (one strand).
        method: ``kmer``, ``mem`` or ``smem``.
        k: k-mer length (``kmer``).
        step: k-mer spacing (``kmer``).
        min_len: Minimum match length (``mem``/``smem``).
        max_occ: Repeat threshold.

    Returns:
        Hits and statistics.

    Raises:
        ValueError: Unknown method, or MEM seeding without an FM-index.
    """
    if method == "kmer":
        return kmer_seeds(seeder, seq, k, step, max_occ)
    if method not in SEED_METHODS:
        raise ValueError(f"unknown seed method {method!r}; choose from {SEED_METHODS}")
    if not isinstance(seeder, FMIndex):
        raise ValueError(f"{method} seeding needs an FM-index")
    if method == "mem":
        return mem_seeds(seeder, seq, min_len, max_occ)
    return smem_seeds(seeder, seq, min_len, max_occ)


def cluster_diagonals(hits: list[Hit], strand: str, band: int) -> list[Candidate]:
    """Group hits into candidate loci by diagonal.

    Args:
        hits: ``(read_offset, text_position, length)`` seed hits.
        strand: Strand label for the candidates.
        band: Maximum diagonal gap inside one cluster.

    Returns:
        Candidates (unsorted). ``support`` counts read bases covered by
        the cluster's seeds, and ``diagonal`` is the median hit diagonal.
    """
    if not hits:
        return []
    diag_hits = sorted((p - off, off, ln) for off, p, ln in hits)
    out: list[Candidate] = []
    group = [diag_hits[0]]
    for h in diag_hits[1:]:
        if h[0] - group[-1][0] <= band:
            group.append(h)
        else:
            out.append(_candidate(group, strand))
            group = [h]
    out.append(_candidate(group, strand))
    return out


def _candidate(group: list[tuple[int, int, int]], strand: str) -> Candidate:
    intervals = sorted((off, off + ln) for _, off, ln in group)
    covered, cur_s, cur_e = 0, intervals[0][0], intervals[0][1]
    for s, e in intervals[1:]:
        if s > cur_e:
            covered += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    covered += cur_e - cur_s
    diags = sorted(d for d, _, _ in group)
    return Candidate(strand, diags[len(diags) // 2], covered, len(group))
