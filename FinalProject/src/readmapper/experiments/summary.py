"""Generate ``results/summary.md`` from the processed results.

Every number in the summary is read from ``results/processed`` and
``analysis/tables``, so the file is regenerated after each run and
never drifts from the data. Each finding is computed by its own small
function, which returns None when its experiment has not run.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable

from readmapper.experiments.common import ExperimentContext, Row, read_csv

TABLES = [
    ("X1 · Index memory vs speed", "x1_index", "x1_memory_breakdown", "x1_tradeoffs"),
    ("X2 · Seeding sensitivity vs cost", "x2_seeding", "x2_kmer_grid", "x2_methods"),
    ("X3 · Where the time goes", "x3_stages", "x3_time_breakdown", None),
    ("X3 · Extension sweeps", "x3_sweeps", "x3_sweeps", None),
    ("X4 · MAPQ calibration", "x4_calibration", "x4_mapq_calibration", None),
    ("X4 · Accuracy on repeat-rich genomes", "x4_divergence", None, None),
    ("X5 · Scaling with genome size", "x5_scaling", "x5_scaling", None),
    ("X5 · Parallel mapping", "x5_parallel", "x5_parallel", None),
    ("X5 · Baselines", "x5_baselines", "x5_baselines", None),
    ("X6 · Long-read pre-filter", "x6_prefilter", "x6_prefilter", None),
]


def _load(ctx: ExperimentContext, name: str) -> list[dict[str, Any]] | None:
    path = os.path.join(ctx.processed_dir, f"{name}.csv")
    return read_csv(path) if os.path.exists(path) else None


def _f_x1(ctx: ExperimentContext) -> str | None:
    rows = _load(ctx, "x1_index")
    if not rows:
        return None
    by = {r["config"]: r for r in rows}
    small = min(rows, key=lambda r: r["bytes_per_base"])
    big = max(rows, key=lambda r: r["bytes_per_base"])
    default = next(
        (
            r
            for r in rows
            if r["occ"] == "checkpoint"
            and r["occ_rate"] == 64
            and r["sa_sample"] == 32
            and r["reference"] == "packed"
        ),
        None,
    )
    s = (
        f"**X1.** Index size spans {small['bytes_per_base']:.2f}–{big['bytes_per_base']:.1f} "
        f"bytes/base ({small['config']} → {big['config']}). "
    )
    if default:
        s += (
            f"The default (checkpoint/64, SA/32, packed) takes {default['bytes_per_base']:.2f} "
            f"B/base with {default['count_us']:.1f} µs per 20-mer count, against "
            f"{big['count_us']:.1f} µs for {big['config']} and {small['count_us']:.1f} µs for "
            f"{small['config']}. "
        )
    mapped = [r["reads_per_s"] for r in rows]
    s += (
        f"End-to-end throughput varies only {min(mapped):,.0f}–{max(mapped):,.0f} reads/s "
        "across all configurations, so the compact layouts cost little in practice."
    )
    del by
    return s


def _f_x2(ctx: ExperimentContext) -> str | None:
    rows = _load(ctx, "x2_seeding")
    if not rows:
        return None
    hi_err = max(r["error"] for r in rows)
    at_hi = [r for r in rows if r["error"] == hi_err]
    best = max(at_hi, key=lambda r: r["recall"])
    default = next((r for r in at_hi if r["label"] == "k-mer k=20 s=10"), None)
    s = (
        f"**X2.** At {hi_err:.0%} error the most sensitive setting is {best['label']} "
        f"(recall {best['recall']:.3f}, {best['reads_per_s']:,.0f} reads/s)"
    )
    if default:
        s += (
            f" versus {default['recall']:.3f} for the default k-mer 20/10 "
            f"({default['reads_per_s']:,.0f} reads/s)"
        )
    return s + "."


def _f_x3(ctx: ExperimentContext) -> str | None:
    rows = _load(ctx, "x3_stages")
    if not rows:
        return None
    lo = min(rows, key=lambda r: r["error"])
    hi = max(rows, key=lambda r: r["error"])

    def share(r: dict[str, Any], k: str) -> float:
        return r[f"us_{k}"] / r["us_total"]

    seed_lo = share(lo, "search") + share(lo, "locate")
    return (
        f"**X3.** At {lo['error']:.0%} error seeding (search + locate) takes {seed_lo:.0%} "
        f"of {lo['us_total']:.0f} µs/read and DP {share(lo, 'dp'):.0%}; at "
        f"{hi['error']:.0%} error DP takes {share(hi, 'dp'):.0%} of {hi['us_total']:.0f} "
        f"µs/read ({hi['dp_per_read']:.1f} DP calls per read)."
    )


def _f_x4(ctx: ExperimentContext) -> str | None:
    fit = _load(ctx, "x4_fitted_model")
    bins = _load(ctx, "x4_calibration_bins")
    div = _load(ctx, "x4_mapq")
    if not fit or not bins or not div:
        return None
    after = next(r for r in fit if r["model"] == "after")

    def unique(model: str) -> Row:
        return next(r for r in bins if r["model"] == model and r["bin"] == "unique")

    exact = min(div, key=lambda r: r["divergence"])
    return (
        f"**X4.** With exact repeats (divergence {exact['divergence']:.2f}) precision is "
        f"{exact['precision']:.3f}, but {exact['wrong_at_q0']:.0%} of the wrong placements "
        f"carry MAPQ 0 and the error rate among MAPQ ≥ 1 reads is {exact['err_q1']:.4f}. "
        f"The prototype model is over-confident for unique reads (nominal "
        f"{unique('before')['nominal_q']:.0f}, empirical {unique('before')['empirical_q']:.1f}); "
        f"refitting on held-out seeds gives {after['scale']} Phred per mismatch of separation "
        f"and unique MAPQ {after['unique']} (empirical {unique('after')['empirical_q']:.1f})."
    )


def _f_x5(ctx: ExperimentContext) -> str | None:
    sc = _load(ctx, "x5_scaling")
    par = _load(ctx, "x5_parallel")
    if not sc:
        return None
    big = max(sc, key=lambda r: r["genome_bases"])
    s = (
        f"**X5.** Building the {big['dataset']} index ({big['genome_bases']:,} bases) takes "
        f"{big['build_s']:.1f} s with a peak of {big['peak_build_bytes_per_base']:.0f} B/base, "
        f"stored at {big['bytes_per_base']:.2f} B/base. "
    )
    ec = next((r for r in sc if r["dataset"] == "ecoli"), None)
    if ec:
        s += (
            f"On E. coli at 2% error recall is {ec['recall']:.4f} overall and "
            f"{ec['recall_unique']:.4f} on uniquely placeable reads. "
        )
    if par:
        top = max(par, key=lambda r: r["workers"])
        s += (
            f"{int(top['workers'])} workers give a {top['speedup']:.1f}× speed-up "
            f"({top['reads_per_s']:,.0f} reads/s)."
        )
    return s


def _f_x6(ctx: ExperimentContext) -> str | None:
    rows = _load(ctx, "x6_prefilter")
    if not rows:
        return None
    L = max(r["length"] for r in rows)
    e = max(r["error"] for r in rows)
    pick = {r["method"]: r for r in rows if r["length"] == L and r["error"] == e}
    parts = [
        f"{m}: {r['loci_per_read']:.1f} loci/read, recall {r['recall']:.2f}"
        for m, r in pick.items()
    ]
    return f"**X6.** For {L:,} bp reads at {e:.0%} error — " + "; ".join(parts) + "."


FINDINGS: list[Callable[[ExperimentContext], str | None]] = [
    _f_x1,
    _f_x2,
    _f_x3,
    _f_x4,
    _f_x5,
    _f_x6,
]


def write_summary(ctx: ExperimentContext) -> str:
    """Write ``results/summary.md`` and return its path."""
    env_path = os.path.join(ctx.raw_dir, "environment.json")
    env = json.load(open(env_path)) if os.path.exists(env_path) else {}
    lines = ["# Experimental results — summary", ""]
    lines.append(
        "Generated by `python src/main.py experiments` from `results/processed/`. "
        "Do not edit by hand; rerun the experiments to refresh it."
    )
    lines.append("")
    if env:
        d = env.get("detected", {})
        lines += [
            "## Setup",
            "",
            f"- Config: `{os.path.relpath(env.get('config', ''), os.path.dirname(ctx.summary_path) + '/..')}`"
            f"{' (quick mode)' if env.get('quick') else ''}",
            f"- Seeds (one trial each): {env.get('seeds')}",
            f"- Hardware (detected): {d.get('cpu')}, {d.get('cores')} cores, "
            f"{d.get('memory_gb')} GB RAM, {d.get('os')}",
            f"- Software: Python {d.get('python')}, numpy {d.get('numpy')}",
            f"- Run started: {env.get('started')}",
            "",
        ]
    found = [f for f in (fn(ctx) for fn in FINDINGS) if f]
    if found:
        lines += ["## Key findings", ""] + [f"- {f}" for f in found] + [""]
    lines += ["## Results by experiment", ""]
    charts_rel = os.path.relpath(ctx.charts_dir, os.path.dirname(ctx.summary_path))
    tables_rel = os.path.relpath(ctx.tables_dir, os.path.dirname(ctx.summary_path))
    for title, table, chart1, chart2 in TABLES:
        md = os.path.join(ctx.tables_dir, f"{table}.md")
        if not os.path.exists(md):
            continue
        lines += [f"### {title}", ""]
        for c in (chart1, chart2):
            if c and os.path.exists(os.path.join(ctx.charts_dir, f"{c}.png")):
                lines += [f"![{c}]({charts_rel}/{c}.png)", ""]
        lines += [
            open(md).read().strip(),
            "",
            f"Also as [CSV]({tables_rel}/{table}.csv) and [LaTeX]({tables_rel}/{table}.tex).",
            "",
        ]
    run_log = os.path.join(ctx.raw_dir, "run_log.csv")
    if os.path.exists(run_log):
        lines += ["## Run time", "", "| Experiment | Seconds |", "|---|---:|"]
        lines += [f"| {r['experiment']} | {r['seconds']} |" for r in read_csv(run_log)]
        lines.append("")
    with open(ctx.summary_path, "w") as fh:
        fh.write("\n".join(lines))
    return ctx.summary_path
