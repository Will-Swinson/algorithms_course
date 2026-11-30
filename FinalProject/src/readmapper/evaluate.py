"""
Accuracy against simulated truth.

A mapping is correct when contig and strand match and the reported
leftmost position is within `tolerance` bases of the true one (the
usual criterion in mapper comparisons; indels near the read start
shift the leftmost aligned base slightly).

    mapped rate   mapped / reads
    precision     correct / mapped     (how far to trust an answer)
    recall        correct / reads      (sensitivity)
    MAPQ curve    for each MAPQ threshold q: fraction of reads kept
                  with MAPQ ≥ q, and error rate among them — a
                  calibrated MAPQ keeps errors near 10^(−q/10)
"""
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from readmapper.mapper import Mapping
from readmapper.simulate import parse_truth


@dataclass
class Evaluation:
    reads: int
    mapped: int
    correct: int
    with_truth: int

    @property
    def mapped_rate(self) -> float:
        return self.mapped / self.reads if self.reads else 0.0

    @property
    def precision(self) -> float:
        return self.correct / self.mapped if self.mapped else 0.0

    @property
    def recall(self) -> float:
        return self.correct / self.with_truth if self.with_truth else 0.0

    def as_dict(self) -> Dict[str, float]:
        return {"reads": self.reads, "mapped": self.mapped, "correct": self.correct,
                "mapped_rate": self.mapped_rate, "precision": self.precision,
                "recall": self.recall}


def is_correct(m: Mapping, tolerance: int = 10) -> bool:
    truth = parse_truth(m.name)
    if truth is None or not m.mapped:
        return False
    contig, pos, strand = truth
    return m.contig == contig and m.strand == strand and abs(m.pos - pos) <= tolerance


def evaluate(mappings: Sequence[Mapping], tolerance: int = 10) -> Evaluation:
    mapped = sum(m.mapped for m in mappings)
    correct = sum(is_correct(m, tolerance) for m in mappings)
    with_truth = sum(parse_truth(m.name) is not None for m in mappings)
    return Evaluation(len(mappings), mapped, correct, with_truth)


def mapq_curve(mappings: Sequence[Mapping], thresholds: Sequence[int] = (0, 1, 10, 20, 30, 40, 50, 60),
               tolerance: int = 10) -> List[Tuple[int, float, float]]:
    """(threshold, fraction of all reads kept, error rate among kept)."""
    total = len(mappings) or 1
    out = []
    for q in thresholds:
        kept = [m for m in mappings if m.mapped and m.mapq >= q]
        wrong = sum(not is_correct(m, tolerance) for m in kept)
        out.append((q, len(kept) / total, wrong / len(kept) if kept else 0.0))
    return out
