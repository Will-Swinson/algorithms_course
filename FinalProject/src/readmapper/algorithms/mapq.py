"""Mapping quality: how likely the reported locus is wrong, in Phred units.

MAPQ ``q`` claims ``P(wrong) ≈ 10^(−q/10)``. The mapper sees three cases:

* **unique**: one locus and no seed was skipped as repetitive. The value is ``unique``.
* **unique, repeats skipped**: one locus was found, but repetitive seeds were
  dropped, so an unseen copy may exist. The value is ``repeat_cap``.
* **rival**: a second distinct locus scored ``Δ`` below the best. The value is
  ``min(cap, round(scale · Δ / (match − mismatch)))``, i.e. ``scale``
  Phred units per mismatch of separation, or 0 on a tie.

:func:`calibrate` refits ``scale``, ``repeat_cap`` and ``unique`` from
mappings of simulated reads (experiment X4): it measures the empirical
error rate in each class and per Δ bin and converts it back to Phred.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

from readmapper.utils.simulate import parse_truth


@dataclass(frozen=True)
class MapqModel:
    """Parameters of the MAPQ heuristic.

    Attributes:
        scale: Phred units per mismatch of score separation.
        cap: Maximum MAPQ for the rival case.
        unique: MAPQ of a unique locus with no repetitive seeds skipped.
        repeat_cap: MAPQ of a unique locus found after skipping repeats.
    """

    scale: float = 10.0
    cap: int = 60
    unique: int = 60
    repeat_cap: int = 20

    def mapq(self, best: int, alt: int | None, repetitive: int, unit: int) -> int:
        """MAPQ of one read.

        Args:
            best: Best alignment score.
            alt: Score of the best distinct rival locus, or None.
            repetitive: Repetitive seeds skipped.
            unit: Score separation of one mismatch (``match − mismatch``).

        Returns:
            MAPQ in ``0..cap``.
        """
        if alt is None:
            return self.repeat_cap if repetitive else self.unique
        delta = max(0, best - alt)
        return max(0, min(self.cap, round(self.scale * delta / max(1, unit))))

    def as_dict(self) -> dict[str, float]:
        """Parameters as a dict."""
        return asdict(self)


def phred(error_rate: float, cap: int = 60) -> float:
    """Convert an error probability to Phred, clamped to ``[0, cap]``."""
    if error_rate <= 0:
        return float(cap)
    return max(0.0, min(float(cap), -10.0 * math.log10(error_rate)))


@dataclass
class CalibrationBin:
    """Observed accuracy of one MAPQ class or Δ bin."""

    label: str
    reads: int
    wrong: int
    nominal: float

    @property
    def error_rate(self) -> float:
        """Laplace-smoothed error rate ``(wrong + 0.5)/(reads + 1)``."""
        return (self.wrong + 0.5) / (self.reads + 1)

    @property
    def empirical_q(self) -> float:
        """Empirical Phred quality."""
        return phred(self.error_rate)


def calibration_bins(
    mappings: Iterable, unit: int, model: MapqModel, tolerance: int = 10
) -> list[CalibrationBin]:
    """Group mapped reads into MAPQ classes and Δ bins and count errors.

    Args:
        mappings: :class:`~readmapper.algorithms.mapper.Mapping` objects of
            simulated reads.
        unit: ``match − mismatch``.
        model: Model whose nominal MAPQ is reported per bin.
        tolerance: Position tolerance for correctness.

    Returns:
        Bins ``unique``, ``repeat`` and ``delta=0, 1, 2, ...`` (in mismatches).
    """
    bins: dict[str, list[int]] = {}
    for m in mappings:
        if not m.mapped:
            continue
        truth = parse_truth(m.name)
        if truth is None:
            continue
        contig, pos, strand = truth
        ok = m.contig == contig and m.strand == strand and abs(m.pos - pos) <= tolerance
        if m.alt_score is None:
            label = "repeat" if m.repetitive else "unique"
        else:
            label = f"delta={min(6, (m.score - m.alt_score) // unit)}"
        b = bins.setdefault(label, [0, 0])
        b[0] += 1
        b[1] += not ok
    out = []
    for label, (reads, wrong) in sorted(bins.items(), key=lambda kv: _bin_order(kv[0])):
        if label == "unique":
            nominal = float(model.unique)
        elif label == "repeat":
            nominal = float(model.repeat_cap)
        else:
            d = int(label.split("=")[1])
            nominal = float(min(model.cap, round(model.scale * d)))
        out.append(CalibrationBin(label, reads, wrong, nominal))
    return out


def _bin_order(label: str) -> tuple[int, int]:
    if label.startswith("delta="):
        return (0, int(label.split("=")[1]))
    return (1, 0 if label == "repeat" else 1)


def calibrate(bins: Sequence[CalibrationBin], base: MapqModel = MapqModel()) -> MapqModel:
    """Refit the MAPQ model to observed error rates.

    The per-mismatch ``scale`` is the weighted least-squares slope through
    the origin of empirical Phred against Δ over the ``delta ≥ 1`` bins
    (``delta=6`` pools ≥ 6). Weights are read counts. ``unique`` and
    ``repeat_cap`` become the empirical Phred of their classes.

    Args:
        bins: Output of :func:`calibration_bins`.
        base: Model supplying the cap and fallback values.

    Returns:
        The recalibrated model.
    """
    num = den = 0.0
    for b in bins:
        if b.label.startswith("delta="):
            d = int(b.label.split("=")[1])
            if d >= 1:
                num += b.reads * d * b.empirical_q
                den += b.reads * d * d
    scale = num / den if den else base.scale
    by_label = {b.label: b for b in bins}
    unique = round(by_label["unique"].empirical_q) if "unique" in by_label else base.unique
    repeat = round(by_label["repeat"].empirical_q) if "repeat" in by_label else base.repeat_cap
    return MapqModel(
        scale=round(scale, 2), cap=base.cap, unique=int(unique), repeat_cap=int(repeat)
    )
