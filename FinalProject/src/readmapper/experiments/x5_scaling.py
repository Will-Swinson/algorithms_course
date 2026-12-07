"""X5: scaling with genome size, parallel speed-up, and the baselines.

A. **Genome size**: λ (48 kb) → 1 Mb synthetic → E. coli (4.6 Mb) →
   10 Mb synthetic. Measures suffix-array and total build time, peak build
   memory (tracemalloc, separate run), stored index size, search times,
   and mapping throughput/recall. Recall is also reported on *uniquely
   placeable* reads, whose true 100-mer occurs once in the genome on
   either strand, because reads from exact repeats cannot be placed
   correctly by any mapper.
B. **Parallel**: reads/s with 1–8 worker processes (index transfer time
   reported separately as start-up).
C. **Baselines**: FM-index vs k-mer hash index vs brute force, on memory
   and throughput.
"""

from __future__ import annotations

import random
import time
from typing import Any

import matplotlib.pyplot as plt

from readmapper.algorithms.baseline import BruteForceMapper
from readmapper.algorithms.mapper import MapperConfig, ReadMapper
from readmapper.algorithms.parallel import map_reads_parallel
from readmapper.data_structures.alphabet import encode
from readmapper.data_structures.fm_index import FMIndex, concatenate
from readmapper.data_structures.hash_index import HashKmerIndex
from readmapper.data_structures.suffix_array import suffix_array
from readmapper.experiments.common import ExperimentContext, Row, aggregate
from readmapper.utils import plotting
from readmapper.utils.evaluate import evaluate, is_correct
from readmapper.utils.io import reverse_complement
from readmapper.utils.logutil import get_logger
from readmapper.utils.profiling import peak_memory
from readmapper.utils.simulate import parse_truth

log = get_logger(__name__)


def _unique_recall(idx: FMIndex, refs: list, maps: list) -> tuple[float, int]:
    seqs = {r.name: r.sequence for r in refs}
    ok = total = 0
    for m in maps:
        contig, pos, _ = parse_truth(m.name)  # type: ignore[misc]
        window = seqs[contig][pos : pos + len(m.sequence)]
        if idx.count(window) + idx.count(reverse_complement(window)) != 1:
            continue
        total += 1
        ok += is_correct(m)
    return (ok / total if total else 0.0), total


def _scaling(ctx: ExperimentContext, cfg: dict[str, Any]) -> list[Row]:
    rows: list[Row] = []
    for ds in cfg["datasets"]:
        refs = ctx.reference(ds)
        genome = ctx.genome_length(ds)
        _, peak = peak_memory(lambda: FMIndex.build(refs))
        for trial, seed in enumerate(ctx.seeds):
            t0 = time.perf_counter()
            idx = FMIndex.build(refs)
            build = time.perf_counter() - t0
            text = concatenate(refs)[0]
            t0 = time.perf_counter()
            suffix_array(encode(text))
            sa_s = time.perf_counter() - t0
            rng = random.Random(seed)
            queries = []
            while len(queries) < int(cfg["queries"]):
                p = rng.randrange(0, len(text) - 20)
                q = text[p : p + 20]
                if "$" not in q and "N" not in q:
                    queries.append(q)
            t0 = time.perf_counter()
            ranges = [idx.sa_range(q) for q in queries]
            count_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            located = sum(len(idx.locate(lo, hi)) for lo, hi in ranges)
            locate_s = time.perf_counter() - t0
            reads = ctx.reads(ds, int(cfg["reads"]), float(cfg["error"]), seed)
            mapper = ReadMapper(idx, MapperConfig())
            t0 = time.perf_counter()
            maps = mapper.map_reads(reads, progress_every=0)
            map_s = time.perf_counter() - t0
            ev = evaluate(maps)
            urec, uniq = _unique_recall(idx, refs, maps)
            rows.append(
                {
                    "dataset": ds,
                    "genome_bases": genome,
                    "trial": trial,
                    "seed": seed,
                    "build_s": build,
                    "sa_s": sa_s,
                    "peak_build_bytes_per_base": peak / genome,
                    "bytes_per_base": idx.bytes_per_base(),
                    "count_us": 1e6 * count_s / len(queries),
                    "locate_us": 1e6 * locate_s / max(1, located),
                    "reads_per_s": len(reads) / map_s,
                    "recall": ev.recall,
                    "precision": ev.precision,
                    "recall_unique": urec,
                    "unique_frac": uniq / len(maps),
                }
            )
            log.info(
                "X5 %s trial %d: build %.2f s, %.0f reads/s",
                ds,
                trial,
                build,
                rows[-1]["reads_per_s"],
            )
    return rows


def _parallel(ctx: ExperimentContext, cfg: dict[str, Any]) -> list[Row]:
    ds = cfg["parallel_dataset"]
    idx = ctx.index(ds)
    rows: list[Row] = []
    for trial, seed in enumerate(ctx.seeds):
        reads = ctx.reads(ds, int(cfg["parallel_reads"]), float(cfg["error"]), seed)
        base_rate = None
        for w in cfg["workers"]:
            _, st = map_reads_parallel(
                idx, reads, MapperConfig(), workers=int(w), chunk=int(cfg["parallel_chunk"])
            )
            rate = len(reads) / max(1e-9, st["wall_s"] - st["startup_s"])
            base_rate = base_rate or rate
            rows.append(
                {
                    "workers": w,
                    "trial": trial,
                    "seed": seed,
                    "reads_per_s": rate,
                    "speedup": rate / base_rate,
                    "startup_s": st["startup_s"],
                    "wall_s": st["wall_s"],
                }
            )
            log.info("X5 parallel %d workers: %.0f reads/s", w, rate)
    return rows


def _baselines(ctx: ExperimentContext, cfg: dict[str, Any]) -> list[Row]:
    b = cfg["baselines"]
    rows: list[Row] = []
    for trial, seed in enumerate(ctx.seeds):
        for ds in b["datasets"]:
            refs = ctx.reference(ds)
            genome = ctx.genome_length(ds)
            idx = ctx.index(ds)
            reads = ctx.reads(ds, int(b["reads"]), float(cfg["error"]), seed)
            methods: list[tuple[str, Any, float]] = [("FM-index", None, idx.bytes_per_base())]
            t0 = time.perf_counter()
            h = HashKmerIndex(refs, k=20)
            hash_build = time.perf_counter() - t0
            methods.append(("k-mer hash", h, h.nbytes() / genome))
            for name, seeder, bpb in methods:
                mapper = ReadMapper(idx, MapperConfig(), seeder=seeder)
                t0 = time.perf_counter()
                maps = mapper.map_reads(reads, progress_every=0)
                secs = time.perf_counter() - t0
                rows.append(
                    {
                        "method": name,
                        "dataset": ds,
                        "trial": trial,
                        "seed": seed,
                        "bytes_per_base": bpb,
                        "reads_per_s": len(reads) / secs,
                        "recall": evaluate(maps).recall,
                        "build_s": hash_build if seeder is not None else "",
                    }
                )
            del h
            if ds in b.get("brute_datasets", []):
                sub = reads[: int(b["brute_reads"])]
                bf = BruteForceMapper(refs)
                t0 = time.perf_counter()
                maps = bf.map_reads(sub)
                secs = time.perf_counter() - t0
                rows.append(
                    {
                        "method": "brute force",
                        "dataset": ds,
                        "trial": trial,
                        "seed": seed,
                        "bytes_per_base": 1.0,
                        "reads_per_s": len(sub) / secs,
                        "recall": evaluate(maps).recall,
                    }
                )
        log.info("X5 baselines trial %d done", trial)
    return rows


def run(ctx: ExperimentContext) -> dict[str, list[Row]]:
    """Run X5 and write raw/processed CSVs, tables and charts."""
    cfg = ctx.exp("X5")
    out: dict[str, list[Row]] = {}
    scaling = _scaling(ctx, cfg)
    ctx.write_raw("x5_scaling", scaling)
    out["scaling"] = aggregate(
        scaling,
        ["dataset", "genome_bases"],
        [
            "build_s",
            "sa_s",
            "peak_build_bytes_per_base",
            "bytes_per_base",
            "count_us",
            "locate_us",
            "reads_per_s",
            "recall",
            "precision",
            "recall_unique",
            "unique_frac",
        ],
    )
    ctx.write_processed("x5_scaling", out["scaling"])
    par = _parallel(ctx, cfg)
    ctx.write_raw("x5_parallel", par)
    out["parallel"] = aggregate(par, ["workers"], ["reads_per_s", "speedup", "startup_s", "wall_s"])
    ctx.write_processed("x5_parallel", out["parallel"])
    base = _baselines(ctx, cfg)
    ctx.write_raw("x5_baselines", base)
    out["baselines"] = aggregate(
        base, ["method", "dataset"], ["bytes_per_base", "reads_per_s", "recall"]
    )
    ctx.write_processed("x5_baselines", out["baselines"])
    ctx.table(
        "x5_scaling",
        out["scaling"],
        [
            ("dataset", "Genome", ""),
            ("genome_bases", "Bases", ",d"),
            ("sa_s", "SA build (s)", ".2f"),
            ("build_s", "Index build (s)", ".2f"),
            ("peak_build_bytes_per_base", "Peak build B/base", ".1f"),
            ("bytes_per_base", "Index B/base", ".2f"),
            ("count_us", "count µs", ".1f"),
            ("reads_per_s", "Reads/s", ".0f"),
            ("recall", "Recall", ".4f"),
            ("recall_unique", "Recall (unique)", ".4f"),
        ],
        f"X5: scaling with genome size ({float(cfg['error']):.0%} read error)",
    )
    ctx.table(
        "x5_parallel",
        out["parallel"],
        [
            ("workers", "Workers", "d"),
            ("reads_per_s", "Reads/s", ".0f"),
            ("speedup", "Speed-up", ".2f"),
            ("startup_s", "Start-up (s)", ".2f"),
        ],
        f"X5: parallel mapping on {cfg['parallel_dataset']} ({cfg['parallel_reads']} reads)",
    )
    ctx.table(
        "x5_baselines",
        out["baselines"],
        [
            ("method", "Method", ""),
            ("dataset", "Genome", ""),
            ("bytes_per_base", "Index B/base", ".2f"),
            ("reads_per_s", "Reads/s", ".0f"),
            ("recall", "Recall", ".3f"),
        ],
        "X5: FM-index vs baselines",
    )
    _charts(ctx, out, cfg)
    return out


def _charts(ctx: ExperimentContext, out: dict[str, list[Row]], cfg: dict[str, Any]) -> None:
    plotting.apply_style()
    sc = sorted(out["scaling"], key=lambda r: r["genome_bases"])
    mb = [r["genome_bases"] / 1e6 for r in sc]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4))
    a = axes[0]
    a.errorbar(
        mb,
        [r["build_s"] for r in sc],
        yerr=[r["build_s_std"] for r in sc],
        label="full index build",
        capsize=2,
        **plotting.series(0),
    )
    a.errorbar(
        mb,
        [r["sa_s"] for r in sc],
        yerr=[r["sa_s_std"] for r in sc],
        label="suffix array only",
        capsize=2,
        **plotting.series(1),
    )
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("genome size (Mb, log)")
    a.set_ylabel("seconds (log)")
    a.set_title("Build time", loc="left")
    a.legend(loc="upper left")
    a = axes[1]
    a.plot(
        mb,
        [r["peak_build_bytes_per_base"] for r in sc],
        label="peak during build",
        **plotting.series(0),
    )
    a.plot(mb, [r["bytes_per_base"] for r in sc], label="stored index", **plotting.series(1))
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("genome size (Mb, log)")
    a.set_ylabel("bytes per base (log)")
    a.set_title("Memory", loc="left")
    a.legend(loc="center right")
    a = axes[2]
    a.errorbar(
        mb,
        [r["reads_per_s"] for r in sc],
        yerr=[r["reads_per_s_std"] for r in sc],
        capsize=2,
        **plotting.series(0),
    )
    for x, r in zip(mb, sc):
        a.annotate(
            r["dataset"],
            (x, r["reads_per_s"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            color=plotting.TEXT_2,
        )
    a.set_xscale("log")
    a.set_ylim(0, max(r["reads_per_s"] for r in sc) * 1.25)
    a.set_xlabel("genome size (Mb, log)")
    a.set_ylabel("reads / second (single core)")
    a.set_title("Mapping throughput", loc="left")
    fig.suptitle(
        "X5 · Scaling with genome size", x=0.01, ha="left", fontsize=12, fontweight="semibold"
    )
    fig.tight_layout()
    plotting.save(
        fig,
        ctx.chart("x5_scaling"),
        note=f"Default index (checkpoint/64, SA/32, packed). {cfg['reads']} reads at {float(cfg['error']):.0%} error × {len(ctx.seeds)} seeds.",
    )

    par = sorted(out["parallel"], key=lambda r: r["workers"])
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ws = [r["workers"] for r in par]
    ax.plot(ws, ws, color=plotting.NEUTRAL, linewidth=1.2, label="ideal (linear)")
    ax.errorbar(
        ws,
        [r["speedup"] for r in par],
        yerr=[r["speedup_std"] for r in par],
        capsize=2,
        label="measured",
        **plotting.series(0),
    )
    for w, r in zip(ws, par):
        ax.annotate(
            f"{r['reads_per_s']:,.0f}/s",
            (w, r["speedup"]),
            textcoords="offset points",
            xytext=(8, -12),
            fontsize=8,
            color=plotting.TEXT_2,
        )
    ax.set_xticks(ws)
    ax.set_xlabel("worker processes")
    ax.set_ylabel("speed-up over 1 process")
    ax.set_title(f"X5 · Parallel mapping ({cfg['parallel_dataset']})", loc="left")
    ax.legend(loc="upper left")
    plotting.save(
        fig,
        ctx.chart("x5_parallel"),
        note=f"{cfg['parallel_reads']} reads; excludes worker start-up (index transfer).",
    )

    bl = out["baselines"]
    methods = ["FM-index", "k-mer hash", "brute force"]
    dss = list(dict.fromkeys(r["dataset"] for r in bl))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9))
    width = 0.26
    for i, m in enumerate(methods):
        for ax, key in ((a1, "bytes_per_base"), (a2, "reads_per_s")):
            xs, ys = [], []
            for j, d in enumerate(dss):
                r = next((r for r in bl if r["method"] == m and r["dataset"] == d), None)
                if r is not None:
                    xs.append(j + (i - 1) * width)
                    ys.append(r[key])
            # dots, not bars: a log axis has no zero for a bar to start from
            ax.scatter(
                xs,
                ys,
                s=70,
                color=plotting.SERIES[i],
                marker=plotting.MARKERS[i],
                label=m,
                zorder=3,
            )
            for x, y in zip(xs, ys):
                ax.annotate(
                    f"{y:,.1f}" if y < 10 else f"{y:,.0f}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 9),
                    ha="center",
                    fontsize=8,
                    color=plotting.TEXT,
                )
    for ax, title, ylab in (
        (a1, "Index memory", "bytes per base (log)"),
        (a2, "Throughput", "reads / second (log)"),
    ):
        ax.set_yscale("log")
        ax.set_xticks(range(len(dss)), dss)
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.6, len(dss) - 0.4)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo / 1.5, hi * 2.5)  # room for the value labels
    handles, labels = a1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, bbox_to_anchor=(0.995, 1.0))
    fig.suptitle(
        "X5 · FM-index vs baselines", x=0.01, ha="left", fontsize=12, fontweight="semibold"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    plotting.save(
        fig,
        ctx.chart("x5_baselines"),
        note="Brute force needs only the 1 B/base reference; it is run on λ only (O(n·L) per read).",
    )


def replot(ctx: ExperimentContext) -> None:
    """Redraw the X5 charts from ``results/processed/x5_*.csv``."""
    out = {k: ctx.load_processed(f"x5_{k}") for k in ("scaling", "parallel", "baselines")}
    _charts(ctx, out, ctx.exp("X5"))
