"""X6: candidate pre-filtering for long, noisy reads.

Reads of 1–10 kb at 5–15 % error (one third each substitutions,
insertions and deletions, as in early nanopore data) are simulated from
the reference. Four candidate generators are compared:

* ``FM k-mer``: FM-index 15-mers every 5 bases, clustered by diagonal;
* ``minimizer``: (w = 10, k = 15) minimizer hits, clustered by diagonal;
* each of the above followed by the MinHash screen.

The metrics are the loci that would have to be verified by alignment
per read, recall (true locus among the candidates), and candidate
generation time per read. No alignment is run, because the question is
how much verification work each generator leaves.
"""

from __future__ import annotations

import time
from typing import Any

import matplotlib.pyplot as plt

from readmapper.algorithms.prefilter import fm_candidates, minhash_filter, minimizer_candidates
from readmapper.data_structures.minimizer_index import MinimizerIndex
from readmapper.experiments.common import ExperimentContext, Row, aggregate
from readmapper.utils import plotting
from readmapper.utils.logutil import get_logger
from readmapper.utils.simulate import ReadSimulator, parse_truth

log = get_logger(__name__)
METHODS = ["FM k-mer", "FM k-mer + MinHash", "minimizer", "minimizer + MinHash"]


def run(ctx: ExperimentContext) -> list[Row]:
    """Run X6 and write raw/processed CSVs, tables and charts."""
    cfg = ctx.exp("X6")
    ds = cfg["dataset"]
    refs = ctx.reference(ds)
    idx = ctx.index(ds)
    mz = cfg["minimizer"]
    t0 = time.perf_counter()
    mi = MinimizerIndex(refs, k=int(mz["k"]), w=int(mz["w"]))
    mi_build = time.perf_counter() - t0
    genome = ctx.genome_length(ds)
    log.info(
        "X6 minimizer index: %d entries, %.2f B/base, %.1f s",
        len(mi),
        mi.nbytes() / genome,
        mi_build,
    )
    offsets = {name: off for name, off in zip(idx.names, idx.offsets)}
    fm, mh = cfg["fm"], cfg["minhash"]
    rows: list[Row] = []
    for trial, seed in enumerate(ctx.seeds):
        for length in cfg["lengths"]:
            for err in cfg["errors"]:
                e = float(err)
                sim = ReadSimulator(refs, int(length), e / 3, e / 3, e / 3, seed=seed)
                reads = sim.simulate(int(cfg["reads"]))
                acc = {m: {"loci": 0, "hit": 0, "secs": 0.0} for m in METHODS}
                for r in reads:
                    contig, pos, strand = parse_truth(r.record.name)  # type: ignore[misc]
                    truth = offsets[contig] + pos
                    tol = max(50, int(0.1 * int(length)))
                    seq = r.record.sequence
                    t0 = time.perf_counter()
                    c_fm = fm_candidates(
                        idx,
                        seq,
                        int(fm["k"]),
                        int(fm["step"]),
                        int(cfg["band"]),
                        int(cfg["max_occ"]),
                    )
                    t_fm = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    c_mz = minimizer_candidates(mi, seq, int(cfg["band"]), int(cfg["max_occ"]))
                    t_mz = time.perf_counter() - t0
                    results = {"FM k-mer": (c_fm, t_fm), "minimizer": (c_mz, t_mz)}
                    for base_name, (cands, t_base) in list(results.items()):
                        t0 = time.perf_counter()
                        f = minhash_filter(
                            idx,
                            seq,
                            cands,
                            int(mh["k"]),
                            int(mh["size"]),
                            float(mh["ratio"]),
                            float(mh["min_jaccard"]),
                            int(mh["max_screen"]),
                        )
                        results[f"{base_name} + MinHash"] = (
                            f.kept,
                            t_base + time.perf_counter() - t0,
                        )
                    for m, (cands, secs) in results.items():
                        a = acc[m]
                        a["loci"] += len(cands)
                        a["secs"] += secs
                        a["hit"] += any(
                            c.strand == strand and abs(c.diagonal - truth) <= tol for c in cands
                        )
                n = len(reads)
                for m, a in acc.items():
                    rows.append(
                        {
                            "method": m,
                            "length": length,
                            "error": err,
                            "trial": trial,
                            "seed": seed,
                            "loci_per_read": a["loci"] / n,
                            "recall": a["hit"] / n,
                            "ms_per_read": 1e3 * a["secs"] / n,
                        }
                    )
                log.info("X6 L=%d error=%.2f trial %d done", length, e, trial)
    ctx.write_raw("x6_prefilter", rows)
    agg = aggregate(rows, ["method", "length", "error"], ["loci_per_read", "recall", "ms_per_read"])
    ctx.write_processed("x6_prefilter", agg)
    ctx.write_processed(
        "x6_minimizer_index",
        [
            {
                "dataset": ds,
                "k": mz["k"],
                "w": mz["w"],
                "entries": len(mi),
                "bytes_per_base": mi.nbytes() / genome,
                "build_s": mi_build,
                "fraction_sampled": len(mi) / genome,
            }
        ],
    )
    ctx.table(
        "x6_prefilter",
        sorted(agg, key=lambda r: (r["length"], r["error"], METHODS.index(r["method"]))),
        [
            ("length", "Read length", "d"),
            ("error", "Error", ".2f"),
            ("method", "Candidates", ""),
            ("loci_per_read", "Loci/read", ".1f"),
            ("recall", "Recall", ".3f"),
            ("ms_per_read", "ms/read", ".1f"),
        ],
        f"X6: candidate generation for long noisy reads on {ds}",
    )
    _chart(ctx, agg, cfg, ds)
    return agg


def _chart(ctx: ExperimentContext, agg: list[Row], cfg: dict[str, Any], ds: str) -> None:
    plotting.apply_style()
    lengths = list(cfg["lengths"])
    fig, axes = plt.subplots(2, len(lengths), figsize=(4 * len(lengths), 6.4), squeeze=False)
    for j, L in enumerate(lengths):
        for i, m in enumerate(METHODS):
            pts = sorted(
                [r for r in agg if r["method"] == m and r["length"] == L], key=lambda r: r["error"]
            )
            x = [100 * r["error"] for r in pts]
            axes[0, j].plot(
                x, [max(r["loci_per_read"], 0.1) for r in pts], label=m, **plotting.series(i)
            )
            axes[1, j].plot(x, [r["ms_per_read"] for r in pts], label=m, **plotting.series(i))
        for row in (0, 1):
            axes[row, j].set_yscale("log")
            axes[row, j].set_xticks([100 * e for e in cfg["errors"]])
        axes[0, j].set_title(f"{L:,} bp reads", loc="left")
        axes[1, j].set_xlabel("read error rate (%)")
    axes[0, 0].set_ylabel("loci to verify per read (log)")
    axes[1, 0].set_ylabel("candidate time, ms per read (log)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        ncol=len(METHODS),
        fontsize=9,
        bbox_to_anchor=(0.995, 1.0),
    )
    fig.suptitle(
        f"X6 · Long-read candidate generation and MinHash screening ({ds})",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="semibold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    worst = min(r["recall"] for r in agg)
    plotting.save(
        fig,
        ctx.chart("x6_prefilter"),
        note=(
            f"{cfg['reads']} reads × {len(ctx.seeds)} seeds per point; errors split equally into "
            f"substitutions, insertions and deletions. Recall (true locus kept) "
            f"{'is' if worst >= 1 else '≥'} {worst:.2f} for every method and setting "
            f"(analysis/tables/x6_prefilter.md)."
        ),
    )


def replot(ctx: ExperimentContext) -> None:
    """Redraw the X6 chart from ``results/processed/x6_prefilter.csv``."""
    cfg = ctx.exp("X6")
    _chart(ctx, ctx.load_processed("x6_prefilter"), cfg, cfg["dataset"])
