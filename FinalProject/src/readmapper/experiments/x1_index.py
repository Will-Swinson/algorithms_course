"""X1: index memory versus search speed.

Every configuration is built from one cached suffix array, so build time
measures only the FM-index layer: occurrence table, rank directory and
packed text. Per trial (seed) we measure:

* bytes per base, by component;
* ``count``: microseconds per backward search of a present 20-mer;
* ``locate``: microseconds per located occurrence;
* end-to-end mapping throughput and recall on simulated reads.

Configurations sweep the occurrence backend (dense, checkpoint at four
rates, wavelet), the SA sample rate, and the reference layout.
"""

from __future__ import annotations

import random
import time

import matplotlib.pyplot as plt

from readmapper.algorithms.mapper import MapperConfig, ReadMapper
from readmapper.data_structures.fm_index import FMIndex
from readmapper.experiments.common import ExperimentContext, Row, aggregate
from readmapper.utils import plotting
from readmapper.utils.evaluate import evaluate
from readmapper.utils.logutil import get_logger

log = get_logger(__name__)

COMPONENTS = ["bwt+occ", "sa_samples", "sa_marks", "reference_text"]
COMPONENT_LABELS = ["BWT + occ table", "SA samples", "SA marks (rank bit vector)", "Reference text"]
METRICS = [
    "bytes_per_base",
    *[f"bpb_{c}" for c in COMPONENTS],
    "build_s",
    "count_us",
    "locate_us",
    "reads_per_s",
    "recall",
]


def _label(c: dict) -> str:
    if "label" in c:
        return str(c["label"])
    occ = c.get("occ", "checkpoint")
    name = f"checkpoint/{c.get('occ_rate', 64)}" if occ == "checkpoint" else occ
    return f"{name}, SA/{c.get('sa_sample', 32)}, {c.get('reference', 'packed')}"


def run(ctx: ExperimentContext) -> list[Row]:
    """Run X1 and write raw/processed CSVs, tables and charts."""
    cfg = ctx.exp("X1")
    ds = cfg["dataset"]
    s = ctx.suffix_array(ds)
    genome = ctx.genome_length(ds)
    rows: list[Row] = []
    for trial, seed in enumerate(ctx.seeds):
        rng = random.Random(seed)
        text = s.text
        queries = []
        while len(queries) < int(cfg["queries"]):
            p = rng.randrange(0, len(text) - 20)
            q = text[p : p + 20]
            if "$" not in q and "N" not in q:
                queries.append(q)
        reads = ctx.reads(ds, int(cfg["reads"]), float(cfg["error"]), seed)
        for c in cfg["configs"]:
            params = {k: c[k] for k in ("occ", "occ_rate", "sa_sample", "reference") if k in c}
            t0 = time.perf_counter()
            idx = FMIndex.from_suffix_array(s.text, s.sa, s.names, s.offsets, s.lengths, **params)
            build = time.perf_counter() - t0
            parts = idx.nbytes()
            t0 = time.perf_counter()
            ranges = [idx.sa_range(q) for q in queries]
            count_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            located = sum(len(idx.locate(lo, hi)) for lo, hi in ranges)
            locate_s = time.perf_counter() - t0
            mapper = ReadMapper(idx, MapperConfig())
            t0 = time.perf_counter()
            maps = mapper.map_reads(reads, progress_every=0)
            map_s = time.perf_counter() - t0
            row: Row = {
                "config": _label(c),
                "occ": params.get("occ", "checkpoint"),
                "occ_rate": params.get("occ_rate", 64),
                "sa_sample": params.get("sa_sample", 32),
                "reference": params.get("reference", "packed"),
                "group": c.get("group", ""),
                "trial": trial,
                "seed": seed,
                "dataset": ds,
                "genome_bases": genome,
                "bytes_per_base": parts["total"] / genome,
                "build_s": build,
                "count_us": 1e6 * count_s / len(queries),
                "locate_us": 1e6 * locate_s / max(1, located),
                "reads_per_s": len(reads) / map_s,
                "recall": evaluate(maps).recall,
            }
            for comp in COMPONENTS:
                row[f"bpb_{comp}"] = parts[comp] / genome
            rows.append(row)
            log.info(
                "X1 %s trial %d: %.2f B/base, count %.1f us",
                row["config"],
                trial,
                row["bytes_per_base"],
                row["count_us"],
            )
            del idx, mapper
    ctx.write_raw("x1_index", rows)
    agg = aggregate(rows, ["config", "group", "occ", "occ_rate", "sa_sample", "reference"], METRICS)
    ctx.write_processed("x1_index", agg)
    ctx.table(
        "x1_index",
        agg,
        [
            ("config", "Configuration", ""),
            ("bytes_per_base", "Bytes/base", ".2f"),
            ("bpb_bwt+occ", "BWT+occ", ".2f"),
            ("build_s", "Build from SA (s)", ".2f"),
            ("count_us", "count µs/20-mer", ".1f"),
            ("locate_us", "locate µs/occ", ".1f"),
            ("reads_per_s", "Reads/s", ".0f"),
            ("recall", "Recall", ".3f"),
        ],
        f"X1: index configurations on {ds} (mean of {len(ctx.seeds)} trials)",
    )
    _charts(ctx, agg, ds)
    return agg


def _charts(ctx: ExperimentContext, agg: list[Row], ds: str) -> None:
    plotting.apply_style()
    # 1. memory breakdown (stacked horizontal bars)
    rows = sorted(agg, key=lambda r: r["bytes_per_base"])
    fig, ax = plt.subplots(figsize=(8.2, 0.42 * len(rows) + 1.4))
    y = range(len(rows))
    left = [0.0] * len(rows)
    for i, (comp, lab) in enumerate(zip(COMPONENTS, COMPONENT_LABELS)):
        vals = [r[f"bpb_{comp}"] for r in rows]
        ax.barh(
            list(y),
            vals,
            left=left,
            height=0.62,
            label=lab,
            color=plotting.SERIES[i],
            edgecolor="white",
            linewidth=1.0,
        )
        left = [a + b for a, b in zip(left, vals)]
    # Linear axis so segment lengths are comparable; bars past the cut (dense occ)
    # are clipped and labelled with their full size.
    cut = 1.25 * max(t for t in left if t < 10)
    for yi, tot in zip(y, left):
        if tot > cut:
            ax.text(
                cut * 0.995,
                yi,
                f"{tot:.2f} (off scale)",
                va="center",
                ha="right",
                fontsize=8.5,
                color="white",
                fontweight="semibold",
            )
        else:
            ax.text(tot + 0.03, yi, f"{tot:.2f}", va="center", fontsize=8.5, color=plotting.TEXT)
    ax.set_yticks(list(y), [r["config"] for r in rows], fontsize=8.5)
    ax.set_xlim(0, cut)
    ax.set_xlabel("Index size (bytes per reference base; axis cut, dense bar continues)")
    ax.set_title(f"X1 · Index memory by component ({ds})", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncol=1)
    plotting.save(fig, ctx.chart("x1_memory_breakdown"))

    # 2. trade-offs: occ backend (size vs count time) and SA sampling (size vs locate)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    occ_rows = [r for r in agg if "occ" in str(r["group"]).split("+")]
    for r in occ_rows:
        a1.scatter(r["bpb_bwt+occ"], r["count_us"], s=55, color=plotting.SERIES[0], zorder=3)
        # checkpoint points sit close together: fan their labels out
        rate = int(r["occ_rate"]) if r["occ"] == "checkpoint" else 0
        offset, ha = {32: ((6, -12), "left"), 128: ((-7, 4), "right")}.get(rate, ((6, 4), "left"))
        a1.annotate(
            r["occ"] if r["occ"] != "checkpoint" else f"checkpoint/{rate}",
            (r["bpb_bwt+occ"], r["count_us"]),
            textcoords="offset points",
            xytext=offset,
            ha=ha,
            fontsize=8.5,
            color=plotting.TEXT,
        )
        a1.errorbar(
            r["bpb_bwt+occ"],
            r["count_us"],
            yerr=r["count_us_std"],
            fmt="none",
            ecolor=plotting.NEUTRAL,
            elinewidth=1,
        )
    a1.set_xscale("log")
    a1.set_xlabel("BWT + occurrence table (bytes/base, log)")
    a1.set_ylabel("count(): µs per 20-mer")
    a1.set_title("Occurrence backend: size vs search time", loc="left")
    sa_rows = sorted(
        [r for r in agg if "sa" in str(r["group"]).split("+")], key=lambda r: r["sa_sample"]
    )
    a2.plot(
        [r["sa_sample"] for r in sa_rows],
        [r["locate_us"] for r in sa_rows],
        **plotting.series(0),
        label="locate µs/occurrence",
    )
    for r in sa_rows:
        a2.annotate(
            f"{r['bpb_sa_samples']:.2f} B/base",
            (r["sa_sample"], r["locate_us"]),
            textcoords="offset points",
            xytext=(8, -10),
            fontsize=8,
            color=plotting.TEXT_2,
        )
    a2.set_xscale("log", base=2)
    a2.set_xlabel("SA sample rate s (one position kept per s)")
    a2.set_ylabel("locate(): µs per occurrence")
    a2.set_title("SA sampling: locate time grows ~linearly in s", loc="left")
    a2.set_xlim(right=max(r["sa_sample"] for r in sa_rows) * 1.6)  # room for the last label
    a2.set_ylim(bottom=0)
    fig.suptitle(
        f"X1 · Index trade-offs ({ds})", x=0.01, ha="left", fontsize=12, fontweight="semibold"
    )
    fig.tight_layout()
    plotting.save(
        fig,
        ctx.chart("x1_tradeoffs"),
        note=f"{ds}; checkpoint/64 occ for the SA sweep; labels give SA-sample bytes/base.",
    )


def replot(ctx: ExperimentContext) -> None:
    """Redraw the X1 charts from ``results/processed/x1_index.csv``."""
    _charts(ctx, ctx.load_processed("x1_index"), ctx.exp("X1")["dataset"])
