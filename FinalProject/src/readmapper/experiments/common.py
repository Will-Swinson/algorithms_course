"""Shared infrastructure for experiments X1–X6.

An :class:`ExperimentContext` carries the parsed YAML config and the
output folders, and caches references, suffix arrays and indexes. Each
experiment builds them once per dataset. Experiments write:

* ``results/raw/<exp>_*.csv``: one row per trial (seed) and setting;
* ``results/processed/<exp>_*.csv``: mean, standard deviation and n over
  trials (:func:`aggregate`);
* ``analysis/tables/<name>.{csv,md,tex}``: report-ready tables;
* ``analysis/charts/<name>.png``: the figures.

Reads for trial ``t`` are simulated with ``seeds[t]``, so rerunning a
config reproduces every non-timing column exactly.
"""

from __future__ import annotations

import csv
import math
import os
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from readmapper.data_structures.alphabet import encode
from readmapper.data_structures.fm_index import FMIndex, concatenate
from readmapper.data_structures.suffix_array import suffix_array
from readmapper.utils.datasets import PROJECT_ROOT, load_reference
from readmapper.utils.io import FastaRecord, FastqRecord
from readmapper.utils.logutil import get_logger
from readmapper.utils.simulate import ReadSimulator, error_profile

log = get_logger(__name__)

Row = dict[str, Any]


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Recursively overlay ``over`` on ``base`` (lists are replaced)."""
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


@dataclass
class _SA:
    text: str
    sa: np.ndarray
    names: list[str]
    offsets: list[int]
    lengths: list[int]
    seconds: float


@dataclass
class ExperimentContext:
    """Config, output paths and caches for one experiment run.

    Args:
        config: Parsed ``experiments.yaml`` (``quick`` overrides already merged).
        quick: Whether this is a smoke-test run.
    """

    config: dict[str, Any]
    quick: bool = False
    _refs: dict[str, list[FastaRecord]] = field(default_factory=dict)
    _sas: dict[str, _SA] = field(default_factory=dict)
    _indexes: dict[tuple[Any, ...], FMIndex] = field(default_factory=dict)

    def __post_init__(self) -> None:
        out = self.config.get("output", {})

        def path(key: str, default: str) -> str:
            p = out.get(key, default)
            return p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p)

        self.raw_dir = path("raw", "results/raw")
        self.processed_dir = path("processed", "results/processed")
        self.charts_dir = path("charts", "analysis/charts")
        self.tables_dir = path("tables", "analysis/tables")
        self.summary_path = path("summary", "results/summary.md")
        for d in (self.raw_dir, self.processed_dir, self.charts_dir, self.tables_dir):
            os.makedirs(d, exist_ok=True)

    # ------------------------------------------------------------------
    @property
    def seeds(self) -> list[int]:
        """One RNG seed per trial."""
        n = int(self.config["trials"])
        seeds = [int(s) for s in self.config["seeds"]]
        if len(seeds) < n:
            raise ValueError(f"{n} trials need {n} seeds, config has {len(seeds)}")
        return seeds[:n]

    def exp(self, name: str) -> dict[str, Any]:
        """The config section of one experiment."""
        return self.config["experiments"][name]

    def reference(self, name: str) -> list[FastaRecord]:
        """Load (once) the dataset ``name`` from the config."""
        if name not in self._refs:
            spec = dict(self.config["datasets"][name])
            spec.setdefault("name", name)
            self._refs[name] = load_reference(spec)
        return self._refs[name]

    def genome_length(self, name: str) -> int:
        """Total bases of a dataset."""
        return sum(len(r) for r in self.reference(name))

    def suffix_array(self, name: str) -> _SA:
        """Suffix array of a dataset's text (built once, timed)."""
        if name not in self._sas:
            text, names, offsets, lengths = concatenate(self.reference(name))
            t0 = time.perf_counter()
            sa = suffix_array(encode(text))
            secs = time.perf_counter() - t0
            log.info("%s: suffix array of %d symbols in %.2f s", name, len(text), secs)
            self._sas[name] = _SA(text, sa, names, offsets, lengths, secs)
        return self._sas[name]

    def index(self, name: str, **params: Any) -> FMIndex:
        """FM-index of a dataset for the given build parameters (cached)."""
        key = (name, tuple(sorted(params.items())))
        if key not in self._indexes:
            s = self.suffix_array(name)
            self._indexes[key] = FMIndex.from_suffix_array(
                s.text, s.sa, s.names, s.offsets, s.lengths, **params
            )
        return self._indexes[key]

    def reads(
        self,
        name: str,
        count: int,
        error: float,
        seed: int,
        length: int | None = None,
        indel_share: float | None = None,
    ) -> list[FastqRecord]:
        """Simulated reads from dataset ``name`` (deterministic in ``seed``)."""
        rd = self.config.get("reads", {})
        length = int(length or rd.get("length", 100))
        share = float(indel_share if indel_share is not None else rd.get("indel_share", 0.1))
        sub, ins, dels = error_profile(error, share)
        sim = ReadSimulator(self.reference(name), length, sub, ins, dels, seed=seed)
        return [r.record for r in sim.simulate(count)]

    # ------------------------------------------------------------------
    def write_raw(self, name: str, rows: Sequence[Row]) -> str:
        """Write per-trial rows to ``results/raw/<name>.csv``."""
        return write_csv(os.path.join(self.raw_dir, f"{name}.csv"), rows)

    def write_processed(self, name: str, rows: Sequence[Row]) -> str:
        """Write aggregated rows to ``results/processed/<name>.csv``."""
        return write_csv(os.path.join(self.processed_dir, f"{name}.csv"), rows)

    def load_processed(self, name: str) -> list[Row]:
        """Read ``results/processed/<name>.csv`` back (for ``--charts-only``).

        Raises:
            FileNotFoundError: If the experiment has not been run yet.
        """
        return read_csv(os.path.join(self.processed_dir, f"{name}.csv"))

    def chart(self, name: str) -> str:
        """Path of chart ``name``."""
        return os.path.join(self.charts_dir, f"{name}.png")

    def table(
        self,
        name: str,
        rows: Sequence[Row],
        columns: Sequence[tuple[str, str, str]],
        caption: str,
    ) -> None:
        """Write a report table as CSV, Markdown and LaTeX.

        Args:
            name: File stem in ``analysis/tables``.
            rows: Data rows.
            columns: ``(key, header, format spec)`` triples, e.g.
                ``("recall", "Recall", ".3f")``.
            caption: Table caption (Markdown heading and LaTeX caption).
        """
        write_table(os.path.join(self.tables_dir, name), rows, columns, caption)


# ----------------------------------------------------------------------
def write_csv(path: str, rows: Sequence[Row]) -> str:
    """Write dict rows (union of keys, first-seen order) to CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys: list[str] = []
    for r in rows:
        keys.extend(k for k in r if k not in keys)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt_csv(r.get(k, "")) for k in keys})
    return path


def _fmt_csv(v: Any) -> Any:
    if isinstance(v, float):
        return f"{v:.6g}"
    return v


def read_csv(path: str) -> list[Row]:
    """Read a CSV written by :func:`write_csv`, converting numbers."""
    with open(path, newline="") as fh:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(fh)]


def _num(v: str) -> Any:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f


def aggregate(rows: Iterable[Row], keys: Sequence[str], metrics: Sequence[str]) -> list[Row]:
    """Group rows by ``keys`` and report mean, std and n of each metric.

    Args:
        rows: Per-trial rows.
        keys: Grouping columns (kept, in first-seen order of groups).
        metrics: Numeric columns to summarise.

    Returns:
        One row per group with ``<metric>`` (mean), ``<metric>_std`` and ``n``.
    """
    groups: dict[tuple[Any, ...], list[Row]] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for gk, grp in groups.items():
        row: Row = dict(zip(keys, gk))
        for m in metrics:
            vals = [float(r[m]) for r in grp if r.get(m) not in (None, "")]
            vals = [v for v in vals if not math.isnan(v)]
            row[m] = statistics.fmean(vals) if vals else float("nan")
            row[f"{m}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        row["n"] = len(grp)
        out.append(row)
    return out


def write_table(
    stem: str, rows: Sequence[Row], columns: Sequence[tuple[str, str, str]], caption: str
) -> None:
    """Write ``stem.csv``, ``stem.md`` and ``stem.tex`` for a report table."""
    os.makedirs(os.path.dirname(stem), exist_ok=True)

    def cell(r: Row, key: str, spec: str) -> str:
        v = r.get(key, "")
        if v == "" or v is None:
            return "–"
        if spec and isinstance(v, (int, float)):
            if isinstance(v, float) and math.isnan(v):
                return "–"
            return format(v, spec)
        return str(v)

    with open(stem + ".csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([h for _, h, _ in columns])
        for r in rows:
            w.writerow([cell(r, k, s) for k, _, s in columns])
    md = [f"**{caption}**", "", "| " + " | ".join(h for _, h, _ in columns) + " |"]
    md.append("|" + "|".join("---" if not s else "---:" for _, _, s in columns) + "|")
    md += ["| " + " | ".join(cell(r, k, s) for k, _, s in columns) + " |" for r in rows]
    with open(stem + ".md", "w") as fh:
        fh.write("\n".join(md) + "\n")

    def tex(s: str) -> str:
        for a, b in (
            ("\\", r"\textbackslash{}"),
            ("&", r"\&"),
            ("%", r"\%"),
            ("_", r"\_"),
            ("#", r"\#"),
            ("≥", r"$\geq$"),
            ("≤", r"$\leq$"),
            ("×", r"$\times$"),
            ("µ", r"$\mu$"),
            ("Δ", r"$\Delta$"),
            ("–", "--"),
            ("±", r"$\pm$"),
        ):
            s = s.replace(a, b)
        return s

    align = "".join("r" if s else "l" for _, _, s in columns)
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        f"\\caption{{{tex(caption)}}}",
        f"\\begin{{tabular}}{{{align}}}",
        r"\hline",
        " & ".join(tex(h) for _, h, _ in columns) + r" \\",
        r"\hline",
    ]
    lines += [" & ".join(tex(cell(r, k, s)) for k, _, s in columns) + r" \\" for r in rows]
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    with open(stem + ".tex", "w") as fh:
        fh.write("\n".join(lines) + "\n")


def per_read_us(seconds: float, reads: int) -> float:
    """Microseconds per read."""
    return 1e6 * seconds / max(1, reads)


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    """Run ``fn`` and return ``(result, seconds)``."""
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0
