"""X4: MAPQ calibration.

Synthetic genomes with 15 % planted repeats at copy divergence 0–5 %
make placement genuinely ambiguous. Reads are mapped with the prototype
MAPQ model. Trial 0 is the **training** set: its mappings, pooled over
divergences, refit the model (:func:`readmapper.algorithms.mapq.calibrate`).
The remaining trials are the **test** set, where MAPQ is recomputed with
both models from the stored scores (no remapping), so before and after
see identical alignments.

Calibration is judged by:

* empirical Phred versus nominal MAPQ per bin (should lie on y = x);
* error rate among reads kept at MAPQ ≥ q versus the nominal ``10^(−q/10)``.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import matplotlib.pyplot as plt

from readmapper.algorithms.mapper import MapperConfig, Mapping, ReadMapper
from readmapper.algorithms.mapq import MapqModel, calibrate, calibration_bins
from readmapper.data_structures.fm_index import FMIndex
from readmapper.experiments.common import ExperimentContext, Row, aggregate
from readmapper.utils import plotting
from readmapper.utils.evaluate import evaluate, is_correct
from readmapper.utils.logutil import get_logger
from readmapper.utils.simulate import ReadSimulator, error_profile, random_genome

log = get_logger(__name__)
THRESHOLDS = [1, 10, 20, 30, 40, 50, 60]


def _remap(maps: list[Mapping], model: MapqModel, unit: int) -> list[Mapping]:
    return [
        replace(m, mapq=model.mapq(m.score, m.alt_score, m.repetitive, unit)) if m.mapped else m
        for m in maps
    ]


def _curve(maps: list[Mapping]) -> list[Row]:
    total = len(maps) or 1
    out = []
    for q in THRESHOLDS:
        kept = [m for m in maps if m.mapped and m.mapq >= q]
        wrong = sum(not is_correct(m) for m in kept)
        out.append(
            {
                "q": q,
                "kept": len(kept) / total,
                "wrong": wrong,
                "n": len(kept),
                "error_rate": wrong / len(kept) if kept else 0.0,
            }
        )
    return out


def run(ctx: ExperimentContext) -> dict[str, Any]:
    """Run X4 and write raw/processed CSVs, tables and charts."""
    cfg = ctx.exp("X4")
    base = MapperConfig()
    unit = base.scoring.match - base.scoring.mismatch
    sub, ins, dels = error_profile(float(cfg["error"]))
    by_trial: dict[int, list[Mapping]] = {}
    rows: list[Row] = []
    for div in cfg["divergences"]:
        genome = random_genome(
            int(cfg["length"]),
            repeat_fraction=float(cfg["repeat_fraction"]),
            repeat_length=int(cfg["repeat_length"]),
            repeat_divergence=float(div),
            seed=int(cfg["genome_seed"]),
            name=f"rep{div}",
        )
        idx = FMIndex.build([genome])
        for trial, seed in enumerate(ctx.seeds):
            sim = ReadSimulator([genome], 100, sub, ins, dels, seed=seed)
            reads = [r.record for r in sim.simulate(int(cfg["reads"]))]
            maps = ReadMapper(idx, base).map_reads(reads, progress_every=0)
            by_trial.setdefault(trial, []).extend(maps)
            ev = evaluate(maps)
            wrong = [m for m in maps if m.mapped and not is_correct(m)]
            row: Row = {
                "divergence": div,
                "trial": trial,
                "seed": seed,
                "precision": ev.precision,
                "recall": ev.recall,
                "mapped_rate": ev.mapped_rate,
                "wrong_at_q0": sum(m.mapq == 0 for m in wrong) / max(1, len(wrong)),
            }
            for c in _curve(maps):
                row[f"kept_q{c['q']}"] = c["kept"]
                row[f"err_q{c['q']}"] = c["error_rate"]
            rows.append(row)
        log.info("X4 divergence %.2f done", div)
    ctx.write_raw("x4_mapq", rows)
    metrics = ["precision", "recall", "mapped_rate", "wrong_at_q0"] + [
        f"{p}_q{q}" for q in THRESHOLDS for p in ("kept", "err")
    ]
    agg = aggregate(rows, ["divergence"], metrics)
    ctx.write_processed("x4_mapq", agg)

    train = by_trial[0]
    test = [m for t, ms in by_trial.items() if t != 0 for m in ms] or train
    fitted = calibrate(calibration_bins(train, unit, base.mapq), base.mapq)
    log.info("X4 fitted MAPQ model: %s", fitted)
    cal_rows: list[Row] = []
    curves: dict[str, list[Row]] = {}
    for name, model in (("before", base.mapq), ("after", fitted)):
        maps = _remap(test, model, unit)
        for b in calibration_bins(maps, unit, model):
            cal_rows.append(
                {
                    "model": name,
                    "bin": b.label,
                    "reads": b.reads,
                    "wrong": b.wrong,
                    "nominal_q": b.nominal,
                    "empirical_q": b.empirical_q,
                }
            )
        curves[name] = _curve(maps)
    curve_rows = [{"model": k, **c} for k, cs in curves.items() for c in cs]
    ctx.write_processed("x4_calibration_bins", cal_rows)
    ctx.write_processed("x4_calibration_curve", curve_rows)
    ctx.write_processed(
        "x4_fitted_model",
        [{"model": "before", **base.mapq.as_dict()}, {"model": "after", **fitted.as_dict()}],
    )
    ctx.table(
        "x4_calibration",
        cal_rows,
        [
            ("model", "Model", ""),
            ("bin", "Class / Δ mismatches", ""),
            ("reads", "Reads", "d"),
            ("wrong", "Wrong", "d"),
            ("nominal_q", "Nominal MAPQ", ".0f"),
            ("empirical_q", "Empirical Q", ".1f"),
        ],
        "X4: MAPQ calibration on held-out trials (before and after refitting)",
    )
    ctx.table(
        "x4_divergence",
        agg,
        [
            ("divergence", "Repeat divergence", ".2f"),
            ("precision", "Precision", ".3f"),
            ("recall", "Recall", ".3f"),
            ("wrong_at_q0", "Wrong reads at MAPQ 0", ".2f"),
            ("kept_q1", "Kept MAPQ≥1", ".3f"),
            ("err_q1", "Error MAPQ≥1", ".4f"),
            ("kept_q30", "Kept MAPQ≥30", ".3f"),
            ("err_q30", "Error MAPQ≥30", ".4f"),
        ],
        f"X4: accuracy on genomes with {float(cfg['repeat_fraction']):.0%} repeats (prototype MAPQ)",
    )
    _charts(ctx, cal_rows, curves, fitted, cfg)
    return {"divergence": agg, "bins": cal_rows, "fitted": fitted.as_dict()}


def _size(n: int) -> str:
    return f"{n / 1e6:g} Mb" if n >= 1_000_000 else f"{n / 1e3:g} kb"


def _charts(
    ctx: ExperimentContext,
    cal_rows: list[Row],
    curves: dict[str, list[Row]],
    fitted: MapqModel,
    cfg: dict[str, Any],
) -> None:
    plotting.apply_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    a1.plot([0, 60], [0, 60], color=plotting.NEUTRAL, linewidth=1.2, label="perfect calibration")
    for i, name in enumerate(("before", "after")):
        pts = [r for r in cal_rows if r["model"] == name and r["reads"] >= 20]
        sizes = [12 + 60 * math.sqrt(r["reads"] / max(p["reads"] for p in pts)) for r in pts]
        a1.scatter(
            [r["nominal_q"] for r in pts],
            [r["empirical_q"] for r in pts],
            s=sizes,
            color=plotting.SERIES[i],
            marker=plotting.MARKERS[i],
            alpha=0.9,
            edgecolor="white",
            linewidth=1,
            label="prototype model" if name == "before" else "recalibrated model",
        )
    a1.set_xlim(-2, 63)
    a1.set_ylim(-2, 63)
    a1.set_xlabel("nominal MAPQ of the bin")
    a1.set_ylabel("empirical quality  −10·log₁₀(error)")
    a1.set_title("Per-bin calibration (held-out reads)", loc="left")
    a1.legend(loc="upper left")
    for i, name in enumerate(("before", "after")):
        c = [r for r in curves[name] if r["n"] > 0]
        a2.plot(
            [r["q"] for r in c],
            [max(r["error_rate"], 1e-5) for r in c],
            label="prototype model" if name == "before" else "recalibrated model",
            **plotting.series(i),
        )
    qs = list(range(1, 61))
    a2.plot(
        qs,
        [10 ** (-q / 10) for q in qs],
        color=plotting.NEUTRAL,
        linewidth=1.2,
        label="nominal 10^(−q/10)",
    )
    a2.set_yscale("log")
    a2.set_xlabel("MAPQ threshold q")
    a2.set_ylabel("error rate among reads with MAPQ ≥ q")
    a2.set_title("Errors kept at each MAPQ threshold", loc="left")
    a2.legend(loc="upper right")
    fig.suptitle(
        "X4 · MAPQ calibration on repeat-rich genomes",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="semibold",
    )
    fig.tight_layout()
    plotting.save(
        fig,
        ctx.chart("x4_mapq_calibration"),
        note=(
            f"{_size(int(cfg['length']))} genomes, {float(cfg['repeat_fraction']):.0%} repeats, "
            f"divergence {cfg['divergences']}; fit on seed 1, plotted on the other seeds. "
            f"Zero-error points drawn at 1e-5. Fitted: {fitted.scale} Q/mismatch, "
            f"unique {fitted.unique}, repeat-capped {fitted.repeat_cap}."
        ),
    )


def replot(ctx: ExperimentContext) -> None:
    """Redraw the X4 chart from ``results/processed/x4_*.csv``."""
    curve_rows = ctx.load_processed("x4_calibration_curve")
    curves = {m: [r for r in curve_rows if r["model"] == m] for m in ("before", "after")}
    after = next(r for r in ctx.load_processed("x4_fitted_model") if r["model"] == "after")
    fitted = MapqModel(**{k: after[k] for k in ("scale", "cap", "unique", "repeat_cap")})
    _charts(ctx, ctx.load_processed("x4_calibration_bins"), curves, fitted, ctx.exp("X4"))
