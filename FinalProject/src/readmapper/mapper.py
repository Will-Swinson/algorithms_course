"""
ReadMapper: seed → cluster → extend → choose, on both strands.

For each read:
  1. seed the read and its reverse complement (exact k-mers every
     `step` bases, located through the FM-index or the hash baseline);
  2. cluster hits by diagonal into candidate loci and keep the
     `max_candidates` best supported;
  3. extend each candidate: ungapped comparison first; if it has more
     than `ungapped_max_mismatches` mismatches (an indel, or many
     errors), banded semi-global DP over the diagonal ± `band`;
  4. report the best alignment if it scores at least
     `min_score_frac` of the perfect score, with a mapping quality
     from the gap to the second-best distinct locus.

MAPQ (prototype heuristic, calibration is an experiment):
    unique locus, no repetitive seeds skipped      → 60
    unique locus, but repetitive seeds skipped     → 20
    otherwise min(60, 10·Δscore / (match − mismatch)),
    i.e. 10 per mismatch separating best from second best; 0 on a tie.
"""
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from readmapper.align import Alignment, Scoring, semiglobal_align, ungapped_mismatches
from readmapper.index.fm_index import FMIndex
from readmapper.io import FastqRecord, reverse_complement
from readmapper.logutil import get_logger, stage_timer
from readmapper.seeding import Candidate, Seeder, cluster_diagonals, collect_seeds

log = get_logger(__name__)


@dataclass
class MapperConfig:
    k: int = 20
    step: int = 10
    max_occ: int = 50
    band: int = 15
    max_candidates: int = 5
    ungapped_max_mismatches: int = 3
    min_score_frac: float = 0.5
    scoring: Scoring = field(default_factory=Scoring)


@dataclass
class Mapping:
    name: str
    sequence: str                 # as given (forward read)
    quality: str
    mapped: bool = False
    contig: str = "*"
    pos: int = -1                 # 0-based leftmost reference position
    strand: str = "+"
    cigar: str = "*"
    score: int = 0
    mapq: int = 0
    nm: int = 0
    candidates: int = 0
    method: str = ""              # "ungapped" / "dp" / ""

    def as_dict(self) -> Dict:
        return asdict(self)


@dataclass
class _Hit:
    score: int
    strand: str
    contig_index: int
    pos: int                      # 0-based in contig
    alignment: Alignment
    method: str


class ReadMapper:

    def __init__(self, index: FMIndex, config: Optional[MapperConfig] = None,
                 seeder: Optional[Seeder] = None):
        self.index = index
        self.config = config or MapperConfig()
        self.seeder: Seeder = seeder if seeder is not None else index
        self.stats: Dict[str, float] = {}
        self.timings: Dict[str, float] = {}

    def _count(self, key: str, amount: float = 1) -> None:
        self.stats[key] = self.stats.get(key, 0) + amount

    # ------------------------------------------------------------------
    def candidates(self, seq: str) -> Tuple[List[Tuple[Candidate, str]], int]:
        """Top candidates over both strands, and repetitive seeds skipped."""
        cfg = self.config
        found: List[Tuple[Candidate, str]] = []
        repetitive = 0
        for strand, s in (("+", seq), ("-", reverse_complement(seq))):
            res = collect_seeds(self.seeder, s, cfg.k, cfg.step, cfg.max_occ)
            self._count("seeds", res.looked_up)
            self._count("repetitive_seeds", res.repetitive)
            repetitive += res.repetitive
            found.extend((c, s) for c in cluster_diagonals(res.hits, strand, cfg.band))
        found.sort(key=lambda cs: -cs[0].votes)
        return found[:cfg.max_candidates], repetitive

    def _extend(self, cand: Candidate, s: str) -> Optional[_Hit]:
        cfg, idx = self.config, self.index
        L = len(s)
        k = idx.contig_of(max(cand.diagonal, 0))
        lo, hi = idx.contig_bounds(k)
        d = cand.diagonal
        if lo <= d and d + L <= hi:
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
        aln = semiglobal_align(s, idx.reference(start, end), cfg.scoring)
        return _Hit(aln.score, cand.strand, k, start + aln.ref_start - lo, aln, "dp")

    def map_read(self, name: str, seq: str, quality: str = "") -> Mapping:
        cfg = self.config
        out = Mapping(name, seq, quality or "I" * len(seq))
        with stage_timer(self.timings, "seeding"):
            cands, repetitive = self.candidates(seq)
        out.candidates = len(cands)
        hits: Dict[Tuple[str, int, int], _Hit] = {}
        with stage_timer(self.timings, "extension"):
            for cand, s in cands:
                h = self._extend(cand, s)
                if h is None:
                    continue
                key = (h.strand, h.contig_index, h.pos)
                if key not in hits or hits[key].score < h.score:
                    hits[key] = h
        self._count("reads")
        ranked = sorted(hits.values(), key=lambda h: -h.score)
        if not ranked or ranked[0].score < cfg.min_score_frac * cfg.scoring.max_score(len(seq)):
            self._count("unmapped")
            return out
        best = ranked[0]
        # a second hit overlapping the best one is the same locus, not a rival
        rivals = [h for h in ranked[1:] if not (h.strand == best.strand
                  and h.contig_index == best.contig_index
                  and abs(h.pos - best.pos) < len(seq) // 2)]
        if not rivals:
            mapq = 20 if repetitive else 60
        else:
            delta = best.score - rivals[0].score
            unit = cfg.scoring.match - cfg.scoring.mismatch
            mapq = max(0, min(60, round(10 * delta / unit)))
        out.mapped = True
        out.contig = self.index.names[best.contig_index]
        out.pos, out.strand = best.pos, best.strand
        out.cigar, out.score, out.nm = best.alignment.cigar, best.score, best.alignment.edit_distance
        out.mapq, out.method = mapq, best.method
        return out

    def map_reads(self, reads: Iterable[Union[FastqRecord, Tuple[str, str]]],
                  progress_every: int = 10_000) -> List[Mapping]:
        results: List[Mapping] = []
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

    def summary(self) -> Dict[str, float]:
        reads = max(1, self.stats.get("reads", 0))
        out = dict(self.stats)
        out.update({f"time_{k}_s": v for k, v in self.timings.items()})
        if self.timings.get("total"):
            out["reads_per_s"] = self.stats.get("reads", 0) / self.timings["total"]
        out["dp_per_read"] = self.stats.get("dp", 0) / reads
        return out


def map_sequences(index: FMIndex, reads: Sequence[FastqRecord],
                  config: Optional[MapperConfig] = None) -> List[Mapping]:
    return ReadMapper(index, config).map_reads(reads)
