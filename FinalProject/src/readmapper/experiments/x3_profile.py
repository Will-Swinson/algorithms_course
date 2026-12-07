"""X3: where the time goes.

A. **Stage breakdown** against read error rate with the default
   configuration: backward search, locate, clustering, ungapped check,
   DP extension, decision. Times come from the mapper's stage timers.
B. **Band sweep** on indel-rich reads: recall and speed against the DP
   band half-width.
C. **Ungapped-threshold sweep**: how many reads skip the DP, and what that
   buys.
D. **Banded vs full-window DP**: same recall, cost per DP call.
"""

from __future__ import annotations

import time
from typing import Any

import matplotlib.pyplot as plt

from readmapper.algorithms.mapper import MapperConfig, ReadMapper
from readmapper.experiments.common import ExperimentContext, Row, aggregate
from readmapper.utils import plotting
from readmapper.utils.evaluate import evaluate
from readmapper.utils.logutil import get_logger

log = get_logger(__name__)

STAGES = ["search", "locate", "clustering", "ungapped", "dp", "decide", "other"]
STAGE_LABELS = [
    "Backward search",
    "Locate",
    "Clustering",
    "Ungapped check",
    "DP extension",
    "Decide + MAPQ",
    "Other (I/O, revcomp)",
]


def _measure(idx: Any, reads: list, **params: Any) -> Row:
    mapper = ReadMapper(idx, MapperConfig(**params))
    t0 = time.perf_counter()
    maps = mapper.map_reads(reads, progress_every=0)
    secs = time.perf_counter() - t0
    t = mapper.timings
    n = len(reads)
    seeding = t.get("seeding", 0.0)
    known = seeding + sum(t.get(k, 0.0) for k in ("clustering", "ungapped", "dp", "decide"))
    stage_s = {
        "search": seeding - t.get("locate", 0.0),
        "locate": t.get("locate", 0.0),
        "clustering": t.get("clustering", 0.0),
        "ungapped": t.get("ungapped", 0.0),
        "dp": t.get("dp", 0.0),
        "decide": t.get("decide", 0.0),
        "other": max(0.0, secs - known),
    }
    dp_calls = mapper.stats.get("dp", 0)
    row: Row = {f"us_{k}": 1e6 * v / n for k, v in stage_s.items()}
    ev = evaluate(maps)
    row.update(
        {
            "us_total": 1e6 * secs / n,
            "reads_per_s": n / secs,
            "recall": ev.recall,
            "precision": ev.precision,
            "dp_per_read": dp_calls / n,
            "us_per_dp": 1e6 * t.get("dp", 0.0) / max(1, dp_calls),
            "ungapped_frac": mapper.stats.get("ungapped", 0) / n,
        }
    )
    return row


def run(ctx: ExperimentContext) -> dict[str, list[Row]]:
    """Run X3 and write raw/processed CSVs, tables and charts."""
    cfg = ctx.exp("X3")
    ds = cfg["dataset"]
    idx = ctx.index(ds)
    stage_rows, band_rows, ung_rows, aln_rows = [], [], [], []
    for trial, seed in enumerate(ctx.seeds):
        for err in cfg["errors"]:
            reads = ctx.reads(ds, int(cfg["reads"]), float(err), seed)
            stage_rows.append({"error": err, "trial": trial, "seed": seed, **_measure(idx, reads)})
        indel_reads = ctx.reads(
            ds,
            int(cfg["reads"]),
            float(cfg["band_error"]),
            seed,
            indel_share=float(cfg["band_indel_share"]),
        )
        for band in cfg["bands"]:
            band_rows.append(
                {
                    "band": band,
                    "trial": trial,
                    "seed": seed,
                    **_measure(idx, indel_reads, band=band),
                }
            )
        for aligner in ("banded", "full"):
            aln_rows.append(
                {
                    "aligner": aligner,
                    "trial": trial,
                    "seed": seed,
                    **_measure(idx, indel_reads, aligner=aligner),
                }
            )
        ung_reads = ctx.reads(ds, int(cfg["reads"]), float(cfg["ungapped_error"]), seed)
        for thr in cfg["ungapped_thresholds"]:
            ung_rows.append(
                {
                    "threshold": thr,
                    "trial": trial,
                    "seed": seed,
                    **_measure(idx, ung_reads, ungapped_max_mismatches=thr),
                }
            )
        log.info("X3 trial %d done", trial)
    metrics = [f"us_{s}" for s in STAGES] + [
        "us_total",
        "reads_per_s",
        "recall",
        "precision",
        "dp_per_read",
        "us_per_dp",
        "ungapped_frac",
    ]
    out = {}
    for name, rows, key in (
        ("x3_stages", stage_rows, "error"),
        ("x3_band", band_rows, "band"),
        ("x3_ungapped", ung_rows, "threshold"),
        ("x3_aligner", aln_rows, "aligner"),
    ):
        ctx.write_raw(name, rows)
        out[name] = aggregate(rows, [key], metrics)
        ctx.write_processed(name, out[name])
    ctx.table(
        "x3_stages",
        out["x3_stages"],
        [("error", "Error", ".2f")]
        + [(f"us_{s}", lab, ".0f") for s, lab in zip(STAGES[:6], STAGE_LABELS[:6])]
        + [("us_total", "Total µs/read", ".0f"), ("dp_per_read", "DP/read", ".2f")],
        f"X3: time per read by stage on {ds} (µs, mean of {len(ctx.seeds)} trials)",
    )
    ctx.table(
        "x3_sweeps",
        [{"setting": f"band = {r['band']}", **r} for r in out["x3_band"]]
        + [{"setting": f"{r['aligner']} DP", **r} for r in out["x3_aligner"]]
        + [{"setting": f"ungapped ≤ {r['threshold']}", **r} for r in out["x3_ungapped"]],
        [
            ("setting", "Setting", ""),
            ("recall", "Recall", ".3f"),
            ("reads_per_s", "Reads/s", ".0f"),
            ("dp_per_read", "DP/read", ".2f"),
            ("us_per_dp", "µs per DP", ".0f"),
        ],
        f"X3: band, aligner and ungapped-threshold sweeps on {ds}",
    )
    _charts(ctx, out, cfg, ds)
    return out


def _charts(
    ctx: ExperimentContext, out: dict[str, list[Row]], cfg: dict[str, Any], ds: str
) -> None:
    plotting.apply_style()
    rows = sorted(out["x3_stages"], key=lambda r: r["error"])
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = [f"{100 * r['error']:.0f}%" for r in rows]
    bottom = [0.0] * len(rows)
    for i, (st, lab) in enumerate(zip(STAGES, STAGE_LABELS)):
        vals = [r[f"us_{st}"] for r in rows]
        color = plotting.NEUTRAL if st == "other" else plotting.SERIES[i]
        ax.bar(
            x,
            vals,
            bottom=bottom,
            width=0.62,
            label=lab,
            color=color,
            edgecolor="white",
            linewidth=1.2,
        )
        bottom = [b + v for b, v in zip(bottom, vals)]
    for xi, tot in zip(x, bottom):
        ax.text(
            xi,
            tot * 1.01,
            f"{tot:.0f} µs",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=plotting.TEXT,
        )
    ax.set_xlabel("read error rate")
    ax.set_ylabel("µs per read")
    ax.set_title(f"X3 · Time per read by pipeline stage ({ds})", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2)
    ax.set_ylim(0, max(bottom) * 1.35)
    plotting.save(
        fig,
        ctx.chart("x3_time_breakdown"),
        note=f"Default config (k-mer 20/10, band 15, banded affine DP); {cfg['reads']} reads × {len(ctx.seeds)} seeds.",
    )

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
    band = sorted(out["x3_band"], key=lambda r: r["band"])
    ung = sorted(out["x3_ungapped"], key=lambda r: r["threshold"])
    panels = [
        (axes[0, 0], band, "band", "recall", "Recall vs DP band", "band half-width (bases)"),
        (
            axes[0, 1],
            band,
            "band",
            "us_per_dp",
            "Cost of one DP call vs band",
            "band half-width (bases)",
        ),
        (
            axes[1, 0],
            ung,
            "threshold",
            "dp_per_read",
            "DP calls per read vs ungapped threshold",
            "max mismatches accepted without DP",
        ),
        (
            axes[1, 1],
            ung,
            "threshold",
            "reads_per_s",
            "Throughput vs ungapped threshold",
            "max mismatches accepted without DP",
        ),
    ]
    for ax, rs, xk, yk, title, xlabel in panels:
        ax.errorbar(
            [r[xk] for r in rs],
            [r[yk] for r in rs],
            yerr=[r[f"{yk}_std"] for r in rs],
            capsize=2,
            **plotting.series(0),
        )
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
    axes[0, 0].set_ylabel("recall")
    axes[0, 1].set_ylabel("µs per DP call")
    axes[1, 0].set_ylabel("DP calls per read")
    axes[1, 1].set_ylabel("reads / second")
    axes[1, 1].set_ylim(bottom=0)
    axes[0, 1].set_ylim(bottom=0)
    lo = min(r["recall"] for r in band)  # keep a flat line looking flat: ≥ 0.1 recall span
    axes[0, 0].set_ylim(max(0.0, min(lo - 0.02, 1.0 - 0.1)), 1.0)
    fig.suptitle(
        f"X3 · Extension parameter sweeps ({ds})",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="semibold",
    )
    fig.tight_layout()
    plotting.save(
        fig,
        ctx.chart("x3_sweeps"),
        note=f"Band: {cfg['band_error']:.0%} error, {cfg['band_indel_share']:.0%} indels. Ungapped: {cfg['ungapped_error']:.0%} error. ±1 s.d. over seeds.",
    )


def replot(ctx: ExperimentContext) -> None:
    """Redraw the X3 charts from ``results/processed/x3_*.csv``."""
    cfg = ctx.exp("X3")
    out = {n: ctx.load_processed(n) for n in ("x3_stages", "x3_band", "x3_ungapped", "x3_aligner")}
    _charts(ctx, out, cfg, cfg["dataset"])
