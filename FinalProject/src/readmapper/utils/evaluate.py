"""Accuracy against simulated truth.

A mapping is correct when contig and strand match and the reported
leftmost position is within ``tolerance`` bases of the true one. This is
the usual criterion in mapper comparisons, because indels near the read
start shift the leftmost aligned base slightly.

* **mapped rate**: mapped / reads.
* **precision**: correct / mapped (how far an answer can be trusted).
* **recall**: correct / reads (sensitivity).
* **MAPQ curve**: for each threshold q, the fraction of reads kept with
  MAPQ ≥ q and the error rate among them. A calibrated MAPQ keeps errors
  near ``10^(−q/10)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from readmapper.algorithms.mapper import Mapping
from readmapper.utils.simulate import parse_truth

DEFAULT_THRESHOLDS = (0, 1, 10, 20, 30, 40, 50, 60)


@dataclass
class Evaluation:
    """Counts behind the accuracy metrics."""

    reads: int
    mapped: int
    correct: int
    with_truth: int

    @property
    def mapped_rate(self) -> float:
        """mapped / reads."""
        return self.mapped / self.reads if self.reads else 0.0

    @property
    def precision(self) -> float:
        """correct / mapped."""
        return self.correct / self.mapped if self.mapped else 0.0

    @property
    def recall(self) -> float:
        """correct / reads with known truth."""
        return self.correct / self.with_truth if self.with_truth else 0.0

    def as_dict(self) -> dict[str, float]:
        """All counts and rates as a flat dict."""
        return {
            "reads": self.reads,
            "mapped": self.mapped,
            "correct": self.correct,
            "mapped_rate": self.mapped_rate,
            "precision": self.precision,
            "recall": self.recall,
        }


def is_correct(m: Mapping, tolerance: int = 10) -> bool:
    """Whether a mapping agrees with the truth in its read name."""
    truth = parse_truth(m.name)
    if truth is None or not m.mapped:
        return False
    contig, pos, strand = truth
    return m.contig == contig and m.strand == strand and abs(m.pos - pos) <= tolerance


def evaluate(mappings: Sequence[Mapping], tolerance: int = 10) -> Evaluation:
    """Score mappings of simulated reads.

    Args:
        mappings: Mapper output.
        tolerance: Allowed position difference in bases.

    Returns:
        The :class:`Evaluation`.
    """
    mapped = sum(m.mapped for m in mappings)
    correct = sum(is_correct(m, tolerance) for m in mappings)
    with_truth = sum(parse_truth(m.name) is not None for m in mappings)
    return Evaluation(len(mappings), mapped, correct, with_truth)


def mapq_curve(
    mappings: Sequence[Mapping],
    thresholds: Sequence[int] = DEFAULT_THRESHOLDS,
    tolerance: int = 10,
) -> list[tuple[int, float, float]]:
    """``(threshold, fraction of reads kept, error rate among kept)`` rows."""
    total = len(mappings) or 1
    out = []
    for q in thresholds:
        kept = [m for m in mappings if m.mapped and m.mapq >= q]
        wrong = sum(not is_correct(m, tolerance) for m in kept)
        out.append((q, len(kept) / total, wrong / len(kept) if kept else 0.0))
    return out
