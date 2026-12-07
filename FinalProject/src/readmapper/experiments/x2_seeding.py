"""X2: seeding sensitivity versus cost.

Sweeps fixed k-mer seeding over ``k × step``, greedy MEM and exact SMEM
seeding over ``min_len``, and the repeat threshold ``max_occ``. Each
setting runs against read error rates from 2 % to 10 %. Reads are
identical across settings within a trial (same seed), so differences
come from seeding alone. Measured: recall, precision, reads/s, seed
lookups and backward-extension steps per read, and DP calls per read.
"""

from __future__ import annotations

import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from readmapper.algorithms.mapper import MapperConfig, ReadMapper
from readmapper.experiments.common import ExperimentContext, Row, aggregate
from readmapper.utils import plotting
from readmapper.utils.evaluate import evaluate
from readmapper.utils.logutil import get_logger

log = get_logger(__name__)

METRICS = ["recall", "precision", "reads_per_s", "seeds_per_read", "steps_per_read", "dp_per_read"]


def _settings(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for k in cfg["kmer"]["k"]:
        for step in cfg["kmer"]["step"]:
            out.append(
                {
                    "family": "kmer",
                    "seed_method": "kmer",
                    "k": k,
                    "step": step,
                    "label": f"k-mer k={k} s={step}",
                }
            )
    for m in ("mem", "smem"):
        for ml in cfg.get(m, {}).get("min_len", []):
            out.append(
                {"family": m, "seed_method": m, "min_seed_len": ml, "label": f"{m.upper()} ≥{ml}"}
            )
    for mo in cfg.get("max_occ", []):
        out.append(
            {
                "family": "max_occ",
                "seed_method": "kmer",
                "max_occ": mo,
                "label": f"k-mer 20/10 max_occ={mo}",
            }
        )
    return out


def run(ctx: ExperimentContext) -> list[Row]:
    """Run X2 and write raw/processed CSVs, tables and charts."""
    cfg = ctx.exp("X2")
    ds = cfg["dataset"]
    idx = ctx.index(ds)
    settings = _settings(cfg)
    rows: list[Row] = []
    for trial, seed in enumerate(ctx.seeds):
        for err in cfg["errors"]:
            reads = ctx.reads(ds, int(cfg["reads"]), float(err), seed)
            for st in settings:
                params = {k: v for k, v in st.items() if k not in ("family", "label")}
                mapper = ReadMapper(idx, MapperConfig(**params))
                t0 = time.perf_counter()
                maps = mapper.map_reads(reads, progress_every=0)
                secs = time.perf_counter() - t0
                ev = evaluate(maps)
                n = len(reads)
                rows.append(
                    {
                        "label": st["label"],
                        "family": st["family"],
                        "k": st.get("k", ""),
                        "step": st.get("step", ""),
                        "min_len": st.get("min_seed_len", ""),
                        "max_occ": st.get("max_occ", 50),
                        "error": err,
                        "trial": trial,
                        "seed": seed,
                        "recall": ev.recall,
                        "precision": ev.precision,
                        "reads_per_s": n / secs,
                        "seeds_per_read": mapper.stats.get("seeds", 0) / n,
                        "steps_per_read": mapper.stats.get("extend_steps", 0) / n,
                        "dp_per_read": mapper.stats.get("dp", 0) / n,
                    }
                )
            log.info("X2 trial %d error %.2f done", trial, err)
    ctx.write_raw("x2_seeding", rows)
    agg = aggregate(rows, ["label", "family", "k", "step", "min_len", "max_occ", "error"], METRICS)
    ctx.write_processed("x2_seeding", agg)
    focus = [r for r in agg if r["label"] in cfg["highlight"]]
    focus.sort(key=lambda r: (cfg["highlight"].index(r["label"]), r["error"]))
    ctx.table(
        "x2_seeding",
        focus,
        [
            ("label", "Seeding", ""),
            ("error", "Error rate", ".2f"),
            ("recall", "Recall", ".3f"),
            ("precision", "Precision", ".3f"),
            ("reads_per_s", "Reads/s", ".0f"),
            ("steps_per_read", "Ext. steps/read", ".0f"),
            ("dp_per_read", "DP/read", ".2f"),
        ],
        f"X2: seeding strategies on {ds} (mean of {len(ctx.seeds)} trials)",
    )
    _charts(ctx, agg, cfg, ds)
    return agg


def _charts(ctx: ExperimentContext, agg: list[Row], cfg: dict[str, Any], ds: str) -> None:
    plotting.apply_style()
    err_h = float(cfg["heatmap_error"])
    ks, steps = cfg["kmer"]["k"], cfg["kmer"]["step"]
    grid = {
        (r["k"], r["step"]): r
        for r in agg
        if r["family"] == "kmer" and abs(r["error"] - err_h) < 1e-9
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, metric, title, fmt in (
        (axes[0], "recall", f"Recall at {err_h:.0%} error", "{:.3f}"),
        (axes[1], "reads_per_s", f"Reads/s at {err_h:.0%} error", "{:.0f}"),
    ):
        m = np.array([[grid[(k, s)][metric] for s in steps] for k in ks])
        im = ax.imshow(m, cmap=plotting.BLUES, aspect="auto", origin="lower")
        ax.set_xticks(range(len(steps)), [str(s) for s in steps])
        ax.set_yticks(range(len(ks)), [str(k) for k in ks])
        ax.set_xlabel("step between seeds")
        ax.set_ylabel("k (seed length)")
        ax.grid(False)
        ax.set_title(title, loc="left")
        lo, hi = float(m.min()), float(m.max())
        for i in range(len(ks)):
            for j in range(len(steps)):
                dark = (m[i, j] - lo) / ((hi - lo) or 1) > 0.55
                ax.text(
                    j,
                    i,
                    fmt.format(m[i, j]),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if dark else plotting.TEXT,
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle(
        f"X2 · Fixed k-mer seeding grid ({ds})",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="semibold",
    )
    fig.tight_layout()
    plotting.save(
        fig,
        ctx.chart("x2_kmer_grid"),
        note=f"{cfg['reads']} reads × {len(ctx.seeds)} seeds per cell; 100 bp reads, 10% of errors are indels.",
    )

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4))
    for i, label in enumerate(cfg["highlight"]):
        pts = sorted([r for r in agg if r["label"] == label], key=lambda r: r["error"])
        if not pts:
            continue
        x = [100 * r["error"] for r in pts]
        a1.errorbar(
            x,
            [r["recall"] for r in pts],
            yerr=[r["recall_std"] for r in pts],
            label=label,
            capsize=2,
            **plotting.series(i),
        )
        a2.plot(x, [r["reads_per_s"] for r in pts], label=label, **plotting.series(i))
    a1.set_xlabel("read error rate (%)")
    a1.set_ylabel("recall")
    a1.set_title("Sensitivity", loc="left")
    a2.set_xlabel("read error rate (%)")
    a2.set_ylabel("reads / second (single core)")
    a2.set_title("Cost", loc="left")
    a2.set_ylim(bottom=0)
    a1.legend(loc="lower left")
    fig.suptitle(
        f"X2 · Seeding strategies vs read error ({ds})",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="semibold",
    )
    fig.tight_layout()
    plotting.save(
        fig,
        ctx.chart("x2_methods"),
        note="Error bars: ±1 s.d. over seeds. MEM/SMEM: variable-length exact matches ≥ min length.",
    )


def replot(ctx: ExperimentContext) -> None:
    """Redraw the X2 charts from ``results/processed/x2_seeding.csv``."""
    cfg = ctx.exp("X2")
    _charts(ctx, ctx.load_processed("x2_seeding"), cfg, cfg["dataset"])
