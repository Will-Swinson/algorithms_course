"""
Early benchmark and sanity checks (the Week-1 prototype baseline).

    E1 index     build time and bytes per base by component, for the
                 checkpoint and dense occurrence tables, on lambda,
                 synthetic genomes, and E. coli if downloaded
    E2 accuracy  precision / recall / reads per second against read
                 error rate, FM-index seeding vs k-mer hash seeding
    E3 baseline  brute-force Hamming mapper vs the FM-index mapper
                 (same reads): agreement and speed-up
    E4 repeats   a synthetic genome with planted repeats: precision
                 and the MAPQ curve (is low MAPQ where the errors are?)

Writes results/early_benchmark.csv and results/early_benchmark.png.
Every number is produced by the same functions the notebook calls.
"""
import csv
import os
import time
from typing import Dict, List, Optional, Sequence

from readmapper.baseline import BruteForceMapper
from readmapper.datasets import RESULTS_DIR, path_for
from readmapper.evaluate import evaluate, is_correct, mapq_curve
from readmapper.index.fm_index import FMIndex
from readmapper.index.hash_index import HashKmerIndex
from readmapper.io import FastaRecord, read_fasta
from readmapper.logutil import get_logger
from readmapper.mapper import MapperConfig, ReadMapper
from readmapper.simulate import ReadSimulator, random_genome

log = get_logger(__name__)

FIELDS = ["experiment", "dataset", "method", "parameter", "value", "value2", "value3", "note"]
ERROR_LEVELS = [(0.0, 0.0), (0.01, 0.0), (0.02, 0.001), (0.03, 0.002), (0.05, 0.003),
                (0.08, 0.004)]


def row(**kw) -> Dict:
    r = {f: "" for f in FIELDS}
    r.update(kw)
    return r


def lambda_reference() -> List[FastaRecord]:
    return read_fasta(path_for("lambda"))


def bench_index(datasets: Dict[str, Sequence[FastaRecord]]) -> List[Dict]:
    rows = []
    for name, refs in datasets.items():
        bases = sum(len(r) for r in refs)
        for occ in ("checkpoint", "dense"):
            if occ == "dense" and bases > 2_000_000:
                continue                         # 24 B/base: skip on large genomes
            start = time.perf_counter()
            idx = FMIndex.build(refs, occ=occ)
            build = time.perf_counter() - start
            parts = idx.nbytes()
            rows.append(row(experiment="index", dataset=name, method=occ, parameter=bases,
                            value=build, value2=parts["total"] / bases,
                            value3=(parts["bwt+occ"]) / bases,
                            note="value=build s, value2=bytes/base, value3=bwt+occ bytes/base"))
            log.info("index %s %s: %.2f s, %.2f B/base", name, occ, build, parts["total"] / bases)
    return rows


def bench_accuracy(refs: Sequence[FastaRecord], dataset: str, reads_per_level: int = 1000,
                   levels=ERROR_LEVELS, read_length: int = 100) -> List[Dict]:
    idx = FMIndex.build(refs)
    cfg = MapperConfig()
    hash_idx = HashKmerIndex(refs, cfg.k)
    rows = []
    for sub, indel in levels:
        reads = [r.record for r in ReadSimulator(refs, read_length, sub, indel, indel,
                                                 seed=int(sub * 1000) + 7).simulate(reads_per_level)]
        for method, seeder in (("FM-index seeds", idx), ("hash seeds", hash_idx)):
            mapper = ReadMapper(idx, cfg, seeder=seeder)
            start = time.perf_counter()
            res = mapper.map_reads(reads, progress_every=0)
            dt = time.perf_counter() - start
            ev = evaluate(res)
            rows.append(row(experiment="accuracy", dataset=dataset, method=method,
                            parameter=sub + 2 * indel, value=ev.precision, value2=ev.recall,
                            value3=len(reads) / dt,
                            note=f"sub={sub} indel={indel}; value=precision value2=recall "
                                 f"value3=reads/s; dp/read={mapper.summary()['dp_per_read']:.2f}"))
    return rows


def bench_baseline(refs: Sequence[FastaRecord], dataset: str, reads: int = 100) -> List[Dict]:
    sim = [r.record for r in ReadSimulator(refs, 100, 0.02, seed=11).simulate(reads)]
    idx = FMIndex.build(refs)
    fm = ReadMapper(idx)
    bf = BruteForceMapper(refs)
    t0 = time.perf_counter()
    fm_res = fm.map_reads(sim, progress_every=0)
    t1 = time.perf_counter()
    bf_res = bf.map_reads(sim)
    t2 = time.perf_counter()
    agree = sum(a.mapped and b.mapped and (a.contig, a.pos, a.strand) == (b.contig, b.pos, b.strand)
                for a, b in zip(fm_res, bf_res))
    return [row(experiment="baseline", dataset=dataset, method="FM-index mapper",
                parameter=reads, value=reads / (t1 - t0), value2=evaluate(fm_res).precision,
                value3=agree / reads, note="value=reads/s value2=precision value3=agreement"),
            row(experiment="baseline", dataset=dataset, method="brute-force Hamming",
                parameter=reads, value=reads / (t2 - t1), value2=evaluate(bf_res).precision,
                value3=agree / reads, note="value=reads/s value2=precision value3=agreement")]


def bench_repeats(length: int = 200_000, repeat_fraction: float = 0.15, reads: int = 1000,
                  divergences=(0.0, 0.01, 0.03)) -> List[Dict]:
    rows = []
    for div in divergences:
        ref = random_genome(length, gc=0.45, repeat_fraction=repeat_fraction,
                            repeat_length=400, repeat_divergence=div, seed=5,
                            name=f"repeats_div{div}")
        idx = FMIndex.build([ref])
        sim = [r.record for r in ReadSimulator([ref], 100, 0.01, seed=3).simulate(reads)]
        res = ReadMapper(idx).map_reads(sim, progress_every=0)
        ev = evaluate(res)
        rows.append(row(experiment="repeats", dataset=ref.name, method="overall",
                        parameter=div, value=ev.precision, value2=ev.recall,
                        value3=sum(m.mapq == 0 for m in res if m.mapped) / max(1, ev.mapped),
                        note="value=precision value2=recall value3=fraction MAPQ 0"))
        for q, kept, err in mapq_curve(res):
            rows.append(row(experiment="mapq_curve", dataset=ref.name, method=f"div {div}",
                            parameter=q, value=kept, value2=err,
                            note="value=fraction kept, value2=error rate"))
        wrong_mapq = [m.mapq for m in res if m.mapped and not is_correct(m)]
        log.info("repeats div=%s: precision %.4f, wrong-read MAPQs %s", div, ev.precision,
                 sorted(wrong_mapq)[:20])
    return rows


def write_csv(rows: List[Dict], path: str) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def plot(rows: List[Dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    ax = axes[0, 0]
    idx_rows = [r for r in rows if r["experiment"] == "index"]
    labels = [f"{r['dataset']}\n{r['method']}" for r in idx_rows]
    ax.bar(labels, [r["value2"] for r in idx_rows], color=["#1f77b4" if r["method"] == "checkpoint"
                                                          else "#ff7f0e" for r in idx_rows])
    for i, r in enumerate(idx_rows):
        ax.text(i, r["value2"], f"{r['value2']:.1f}\n{r['value']:.2f}s", ha="center",
                va="bottom", fontsize=8)
    ax.set_ylabel("index bytes per base")
    ax.set_title("E1  Index size (label: B/base, build time)")
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylim(0, max([r["value2"] for r in idx_rows] + [1]) * 1.25)
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[0, 1]
    acc = [r for r in rows if r["experiment"] == "accuracy"]
    for method, color in (("FM-index seeds", "#1f77b4"), ("hash seeds", "#2ca02c")):
        pts = sorted((r["parameter"], r["value2"], r["value"]) for r in acc if r["method"] == method)
        if pts:
            ax.plot([100 * p[0] for p in pts], [p[1] for p in pts], "o-", color=color,
                    label=f"recall, {method}")
            ax.plot([100 * p[0] for p in pts], [p[2] for p in pts], "s--", color=color,
                    alpha=0.6, label=f"precision, {method}")
    ax.set_xlabel("read error rate (% of bases)")
    ax.set_ylabel("fraction")
    ax.set_ylim(0.5, 1.02)
    ax.set_title("E2  Accuracy vs error rate (λ, 100 bp; both seeders find identical seeds)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    for method, color in (("FM-index seeds", "#1f77b4"), ("hash seeds", "#2ca02c")):
        pts = sorted((r["parameter"], r["value3"]) for r in acc if r["method"] == method)
        if pts:
            ax.plot([100 * p[0] for p in pts], [p[1] for p in pts], "o-", color=color, label=method)
    base = [r for r in rows if r["experiment"] == "baseline"]
    for r in base:
        if r["method"] == "brute-force Hamming":
            ax.axhline(r["value"], color="#d62728", ls=":", label="brute force (2% error)")
    ax.set_yscale("log")
    ax.set_xlabel("read error rate (% of bases)")
    ax.set_ylabel("reads per second (single core, Python)")
    ax.set_title("E2/E3  Throughput")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1, 1]
    curve = [r for r in rows if r["experiment"] == "mapq_curve"]
    for method in dict.fromkeys(r["method"] for r in curve):
        pts = [(r["value"], r["value2"]) for r in curve if r["method"] == method]
        ax.plot([p[0] for p in pts], [max(p[1], 1e-4) for p in pts], "o-",
                label=f"repeat {method}")
    ax.set_yscale("log")
    ax.set_xlabel("fraction of reads kept (MAPQ ≥ threshold)")
    ax.set_ylabel("error rate among kept (floor 1e-4)")
    ax.set_title("E4  MAPQ curve, 15% repeats")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.suptitle("readmapper prototype — early benchmark", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(results_dir: str = RESULTS_DIR, quick: bool = False,
        include_ecoli: Optional[bool] = None) -> List[Dict]:
    os.makedirs(results_dir, exist_ok=True)
    lam = lambda_reference()
    datasets: Dict[str, Sequence[FastaRecord]] = {
        "lambda": lam,
        "synthetic 1 Mb" if not quick else "synthetic 200 kb":
            [random_genome(200_000 if quick else 1_000_000, seed=1)],
    }
    ecoli = path_for("ecoli")
    if (include_ecoli is None and os.path.exists(ecoli) and not quick) or include_ecoli:
        datasets["E. coli"] = read_fasta(ecoli)
    rows = bench_index(datasets)
    rows += bench_accuracy(lam, "lambda", reads_per_level=200 if quick else 1000,
                           levels=ERROR_LEVELS[::2] if quick else ERROR_LEVELS)
    rows += bench_baseline(lam, "lambda", reads=20 if quick else 100)
    rows += bench_repeats(length=50_000 if quick else 200_000, reads=200 if quick else 1000,
                          divergences=(0.0, 0.03) if quick else (0.0, 0.01, 0.03))
    write_csv(rows, os.path.join(results_dir, "early_benchmark.csv"))
    plot(rows, os.path.join(results_dir, "early_benchmark.png"))
    return rows
