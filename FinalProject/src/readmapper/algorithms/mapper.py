"""ReadMapper: seed → cluster → extend → decide, on both strands.

For each read:

1. **Seed** the read and its reverse complement with the configured
   strategy (``kmer``, ``mem`` or ``smem``; see :mod:`seeding`).
2. **Cluster** hits by diagonal into candidate loci and keep the
   ``max_candidates`` with the most read bases supported.
3. **Extend** each candidate. Compare ungapped first. If that has more
   than ``ungapped_max_mismatches`` mismatches (an indel, or many
   errors), run affine-gap semi-global DP over the diagonal ± ``band``,
   either banded (default) or over the full window.
4. **Decide**: report the best alignment if it scores at least
   ``min_score_frac`` of the perfect score, with MAPQ from
   :class:`~readmapper.algorithms.mapq.MapqModel`.

If every seed of a read was repetitive, the read is reseeded once with
``repeat_fallback_occ`` as the repeat threshold, so reads inside repeats
are still placed (with MAPQ 0) instead of being left unmapped.

Per-stage wall time is accumulated in ``ReadMapper.timings``: seeding
(with locate measured separately), clustering, ungapped, dp and decide.
This feeds experiment X3.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Iterable, Sequence

from readmapper.algorithms.align import (
    Alignment,
    Scoring,
    banded_align,
    semiglobal_align,
    ungapped_mismatches,
)
from readmapper.algorithms.mapq import MapqModel
from readmapper.algorithms.seeding import (
    SEED_METHODS,
    Candidate,
    Seeder,
    cluster_diagonals,
    collect_seeds,
)
from readmapper.data_structures.fm_index import FMIndex
from readmapper.utils.io import FastqRecord, reverse_complement
from readmapper.utils.logutil import get_logger, stage_timer

log = get_logger(__name__)

ALIGNERS = ("banded", "full")


@dataclass
class MapperConfig:
    """Mapper parameters (all experiment knobs live here).

    Attributes:
        seed_method: ``kmer``, ``mem`` or ``smem``.
        k: k-mer length for ``kmer`` seeding.
        step: k-mer spacing for ``kmer`` seeding.
        min_seed_len: Minimum match length for ``mem``/``smem``.
        max_occ: Seeds with more occurrences are skipped as repetitive.
        repeat_fallback_occ: Threshold for the one reseeding attempt when
            every seed was repetitive (0 disables it).
        band: Diagonal half-width for clustering and banded DP.
        max_candidates: Candidate loci extended per read.
        ungapped_max_mismatches: Accept the ungapped alignment up to this.
        min_score_frac: Minimum score as a fraction of the perfect score.
        aligner: ``banded`` or ``full`` DP.
        scoring: Alignment scores.
        mapq: MAPQ model.
    """

    seed_method: str = "kmer"
    k: int = 20
    step: int = 10
    min_seed_len: int = 19
    max_occ: int = 50
    repeat_fallback_occ: int = 500
    band: int = 15
    max_candidates: int = 5
    ungapped_max_mismatches: int = 3
    min_score_frac: float = 0.5
    aligner: str = "banded"
    scoring: Scoring = field(default_factory=Scoring)
    mapq: MapqModel = field(default_factory=MapqModel)

    def __post_init__(self) -> None:
        if self.seed_method not in SEED_METHODS:
            raise ValueError(f"seed_method must be one of {SEED_METHODS}")
        if self.aligner not in ALIGNERS:
            raise ValueError(f"aligner must be one of {ALIGNERS}")
        if self.k < 1 or self.step < 1 or self.min_seed_len < 1:
            raise ValueError("k, step and min_seed_len must be >= 1")
        if self.max_occ < 1 or self.max_candidates < 1 or self.band < 0:
            raise ValueError("max_occ and max_candidates must be >= 1, band >= 0")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MapperConfig:
        """Build from a (YAML) dict; nested ``scoring``/``mapq`` dicts allowed.

        Raises:
            ValueError: On unknown keys.
        """
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown mapper options: {sorted(unknown)}")
        kw = dict(d)
        if isinstance(kw.get("scoring"), dict):
            kw["scoring"] = Scoring(**kw["scoring"])
        if isinstance(kw.get("mapq"), dict):
            kw["mapq"] = MapqModel(**kw["mapq"])
        return cls(**kw)

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict form (round-trips through :meth:`from_dict`)."""
        return asdict(self)


@dataclass
class Mapping:
    """Mapper output for one read (one SAM record)."""

    name: str
    sequence: str  # as given (forward read)
    quality: str
    mapped: bool = False
    contig: str = "*"
    pos: int = -1  # 0-based leftmost reference position
    strand: str = "+"
    cigar: str = "*"
    score: int = 0
    mapq: int = 0
    nm: int = 0
    alt_score: int | None = None  # best distinct rival locus (SAM XS)
    repetitive: int = 0  # repetitive seeds skipped (SAM XR)
    candidates: int = 0
    method: str = ""  # "ungapped" / "dp" / ""

    def as_dict(self) -> dict[str, Any]:
        """Fields as a dict."""
        return asdict(self)


@dataclass
class _Hit:
    score: int
    strand: str
    contig_index: int
    pos: int  # 0-based in contig
    alignment: Alignment
    method: str


class ReadMapper:
    """Seed-and-extend short-read mapper.

    Args:
        index: FM-index of the reference (used for coordinates and windows).
        config: Parameters; defaults to :class:`MapperConfig`.
        seeder: Alternative seeder for ``kmer`` seeding (e.g. the hash
            baseline); defaults to the FM-index.
    """

    def __init__(
        self, index: FMIndex, config: MapperConfig | None = None, seeder: Seeder | None = None
    ) -> None:
        self.index = index
        self.config = config or MapperConfig()
        self.seeder: Seeder = seeder if seeder is not None else index
        self.stats: dict[str, float] = {}
        self.timings: dict[str, float] = {}
        index.timings = self.timings  # FMIndex.locate reports into this

    def _count(self, key: str, amount: float = 1) -> None:
        self.stats[key] = self.stats.get(key, 0) + amount

    # ------------------------------------------------------------------
    def _seed_strands(self, seq: str, max_occ: int) -> tuple[list[tuple[Candidate, str]], int]:
        cfg = self.config
        found: list[tuple[Candidate, str]] = []
        repetitive = 0
        for strand, s in (("+", seq), ("-", reverse_complement(seq))):
            with stage_timer(self.timings, "seeding"):
                res = collect_seeds(
                    self.seeder, s, cfg.seed_method, cfg.k, cfg.step, cfg.min_seed_len, max_occ
                )
            self._count("seeds", res.looked_up)
            self._count("extend_steps", res.extend_steps)
            self._count("seed_hits", len(res.hits))
            self._count("repetitive_seeds", res.repetitive)
            repetitive += res.repetitive
            with stage_timer(self.timings, "clustering"):
                found.extend((c, s) for c in cluster_diagonals(res.hits, strand, cfg.band))
        return found, repetitive

    def candidates(self, seq: str) -> tuple[list[tuple[Candidate, str]], int]:
        """Top candidate loci over both strands.

        Args:
            seq: Read sequence.

        Returns:
            ``(candidates with the strand's sequence, repetitive seeds)``.
        """
        cfg = self.config
        found, repetitive = self._seed_strands(seq, cfg.max_occ)
        if not found and repetitive and cfg.repeat_fallback_occ > cfg.max_occ:
            self._count("repeat_fallback")
            found, _ = self._seed_strands(seq, cfg.repeat_fallback_occ)
        found.sort(key=lambda cs: (-cs[0].support, cs[0].strand, cs[0].diagonal))
        return found[: cfg.max_candidates], repetitive

    def _extend(self, cand: Candidate, s: str) -> _Hit | None:
        cfg, idx = self.config, self.index
        L = len(s)
        k = idx.contig_of(max(cand.diagonal, 0))
        lo, hi = idx.contig_bounds(k)
        d = cand.diagonal
        if lo <= d and d + L <= hi:
            with stage_timer(self.timings, "ungapped"):
                mm = ungapped_mismatches(s, idx.reference(d, d + L))
            if mm <= cfg.ungapped_max_mismatches:
                self._count("ungapped")
                sc = cfg.scoring
                aln = Alignment(sc.match * (L - mm) + sc.mismatch * mm, 0, L, f"{L}M", mm)
                return _Hit(aln.score, cand.strand, k, d - lo, aln, "ungapped")
        start, end = max(lo, d - cfg.band), min(hi, d + L + cfg.band)
        if end - start < L // 2:
            return None
        self._count("dp")
        with stage_timer(self.timings, "dp"):
            window = idx.reference(start, end)
            if cfg.aligner == "banded":
                aln = banded_align(s, window, cfg.scoring, cfg.band, (d - start) - cfg.band)
            else:
                aln = semiglobal_align(s, window, cfg.scoring)
        return _Hit(aln.score, cand.strand, k, start + aln.ref_start - lo, aln, "dp")

    def map_read(self, name: str, seq: str, quality: str = "") -> Mapping:
        """Map one read.

        Args:
            name: Read name.
            seq: Read sequence.
            quality: Quality string (defaults to all ``I``).

        Returns:
            The :class:`Mapping` (``mapped`` False if no alignment passed).
        """
        cfg = self.config
        out = Mapping(name, seq, quality or "I" * len(seq))
        cands, repetitive = self.candidates(seq)
        out.candidates, out.repetitive = len(cands), repetitive
        hits: dict[tuple[str, int, int], _Hit] = {}
        for cand, s in cands:
            h = self._extend(cand, s)
            if h is None:
                continue
            key = (h.strand, h.contig_index, h.pos)
            if key not in hits or hits[key].score < h.score:
                hits[key] = h
        self._count("reads")
        with stage_timer(self.timings, "decide"):
            ranked = sorted(hits.values(), key=lambda h: (-h.score, h.strand, h.pos))
            if not ranked or ranked[0].score < cfg.min_score_frac * cfg.scoring.max_score(len(seq)):
                self._count("unmapped")
                return out
            best = ranked[0]
            # a hit overlapping the best one is the same locus, not a rival
            rivals = [
                h
                for h in ranked[1:]
                if not (
                    h.strand == best.strand
                    and h.contig_index == best.contig_index
                    and abs(h.pos - best.pos) < len(seq) // 2
                )
            ]
            alt = rivals[0].score if rivals else None
            unit = cfg.scoring.match - cfg.scoring.mismatch
            out.mapped = True
            out.contig = self.index.names[best.contig_index]
            out.pos, out.strand = best.pos, best.strand
            out.cigar, out.score = best.alignment.cigar, best.score
            out.nm, out.alt_score = best.alignment.edit_distance, alt
            out.mapq = cfg.mapq.mapq(best.score, alt, repetitive, unit)
            out.method = best.method
        return out

    def map_reads(
        self,
        reads: Iterable[FastqRecord | tuple[str, str]],
        progress_every: int = 10_000,
    ) -> list[Mapping]:
        """Map reads in order.

        Args:
            reads: FASTQ records or ``(name, sequence)`` pairs.
            progress_every: Log progress every this many reads (0 = never).

        Returns:
            One :class:`Mapping` per read, in input order.
        """
        results: list[Mapping] = []
        start = time.perf_counter()
        for i, r in enumerate(reads, 1):
            if isinstance(r, FastqRecord):
                results.append(self.map_read(r.name, r.sequence, r.quality))
            else:
                results.append(self.map_read(r[0], r[1]))
            if progress_every and i % progress_every == 0:
                rate = i / (time.perf_counter() - start)
                log.info("mapped %d reads (%.0f reads/s)", i, rate)
        elapsed = time.perf_counter() - start
        self.timings["total"] = self.timings.get("total", 0.0) + elapsed
        log.info("mapped %d reads in %.2f s", len(results), elapsed)
        return results

    def summary(self) -> dict[str, float]:
        """Counters, stage times and derived rates."""
        reads = max(1, self.stats.get("reads", 0))
        out = dict(self.stats)
        out.update({f"time_{k}_s": v for k, v in self.timings.items()})
        if self.timings.get("total"):
            out["reads_per_s"] = self.stats.get("reads", 0) / self.timings["total"]
        out["dp_per_read"] = self.stats.get("dp", 0) / reads
        return out


def map_sequences(
    index: FMIndex, reads: Sequence[FastqRecord], config: MapperConfig | None = None
) -> list[Mapping]:
    """Convenience wrapper: map reads with a fresh :class:`ReadMapper`."""
    return ReadMapper(index, config).map_reads(reads)
