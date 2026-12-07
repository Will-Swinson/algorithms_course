"""Run experiments X1–X6 from a YAML config and write the summary.

``run_experiments`` loads ``configs/experiments.yaml``. With ``quick``, it
merges the file's ``quick:`` section, which shrinks every dataset and
read count for smoke tests. It then records the detected hardware next
to the declared hardware, runs the selected experiments in order, and
regenerates ``results/summary.md`` from the processed CSVs. Wall time per
experiment goes to ``results/raw/run_log.csv``.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

from readmapper.experiments import (
    summary,
    x1_index,
    x2_seeding,
    x3_profile,
    x4_mapq,
    x5_scaling,
    x6_prefilter,
)
from readmapper.experiments.common import ExperimentContext, deep_merge, write_csv
from readmapper.utils.config import DEFAULT_EXPERIMENTS, detect_hardware, load_experiment_config
from readmapper.utils.datasets import PROJECT_ROOT
from readmapper.utils.logutil import get_logger

log = get_logger(__name__)

EXPERIMENTS: dict[str, Callable[[ExperimentContext], Any]] = {
    "X1": x1_index.run,
    "X2": x2_seeding.run,
    "X3": x3_profile.run,
    "X4": x4_mapq.run,
    "X5": x5_scaling.run,
    "X6": x6_prefilter.run,
}

REPLOT: dict[str, Callable[[ExperimentContext], None]] = {
    "X1": x1_index.replot,
    "X2": x2_seeding.replot,
    "X3": x3_profile.replot,
    "X4": x4_mapq.replot,
    "X5": x5_scaling.replot,
    "X6": x6_prefilter.replot,
}


def run_experiments(
    config_path: str = DEFAULT_EXPERIMENTS,
    only: list[str] | None = None,
    quick: bool = False,
    charts_only: bool = False,
) -> ExperimentContext:
    """Run the configured experiments.

    Args:
        config_path: YAML file.
        only: Subset of experiment names (default: all).
        quick: Merge the config's ``quick`` overrides (tiny sizes).
        charts_only: Do not measure anything; redraw the charts and the
            summary from the existing ``results/processed`` CSVs.

    Returns:
        The context (paths, caches) used for the run.

    Raises:
        KeyError: For an unknown experiment name.
    """
    cfg = load_experiment_config(config_path)
    if quick:
        cfg = deep_merge(cfg, cfg.get("quick", {}))
    ctx = ExperimentContext(cfg, quick=quick)
    names = only or list(EXPERIMENTS)
    for n in names:
        if n not in EXPERIMENTS:
            raise KeyError(f"unknown experiment {n}; choose from {sorted(EXPERIMENTS)}")
    if charts_only:
        for n in names:
            REPLOT[n](ctx)
            log.info("%s charts redrawn", n)
        summary.write_summary(ctx)
        return ctx
    env = {
        "declared": cfg["hardware"],
        "detected": detect_hardware(),
        "config": os.path.relpath(cfg["_path"], PROJECT_ROOT),
        "quick": quick,
        "seeds": ctx.seeds,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(ctx.raw_dir, "environment.json"), "w") as fh:
        json.dump(env, fh, indent=2)
    log.info("hardware: %s", env["detected"])
    timings = []
    for n in names:
        t0 = time.perf_counter()
        log.info("=== %s ===", n)
        EXPERIMENTS[n](ctx)
        secs = time.perf_counter() - t0
        timings.append({"experiment": n, "seconds": round(secs, 1)})
        log.info("%s finished in %.1f s", n, secs)
    log_path = os.path.join(ctx.raw_dir, "run_log.csv")
    write_csv(log_path, _merge_run_log(log_path, timings))
    summary.write_summary(ctx)
    return ctx


def _merge_run_log(path: str, new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from readmapper.experiments.common import read_csv

    old = read_csv(path) if os.path.exists(path) else []
    done = {r["experiment"] for r in new}
    return [r for r in old if r["experiment"] not in done] + new
