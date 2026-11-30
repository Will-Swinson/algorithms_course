"""
Generate and execute analysis/experiments.ipynb.

The notebook is the experimental plan: hypotheses, datasets, metrics,
hardware, procedure, and the first measurements from the prototype.
It is built from this script (so the plan is reviewable as code) and
executed with nbclient so the saved notebook contains real outputs.

    python analysis/build_notebook.py            # build + execute (~1 min)
    python analysis/build_notebook.py --no-run   # write cells only
"""
import argparse
import os

import nbformat
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "experiments.ipynb")


def md(text: str):
    return nbformat.v4.new_markdown_cell(text.strip("\n"))


def code(text: str):
    return nbformat.v4.new_code_cell(text.strip("\n"))


CELLS = [
    md("""
# readmapper — Experimental Plan and First Measurements

Final-project notebook for **Fast short-read mapping with compressed
full-text indexes**. It records the questions the project must answer,
how each will be measured, and the first numbers from the prototype in
`src/readmapper/`. Every result below is computed when the notebook
runs; the same functions back `python -m readmapper bench`.

**Contents**
1. Research questions and hypotheses
2. Datasets
3. Metrics
4. Hardware and software
5. Procedure and controls
6. Prototype sanity checks (run now)
7. Early measurements (run now)
8. Planned experiments and status
"""),
    md("""
## 1. Research questions and hypotheses

| # | Question | Hypothesis | Experiment |
|---|---|---|---|
| Q1 | How much memory does an FM-index need per base, and what does each component cost? | Checkpointed occurrence tables keep the index under 4 bytes/base (vs ≥ 24 for dense tables and > 50 for a k-mer hash); a wavelet-tree occ backend (Week 13) reaches < 1.5 bytes/base at a 2–4× query slowdown. | X1 |
| Q2 | How do seed length *k*, seed spacing and `max_occ` trade sensitivity against speed? | Recall falls sharply once the expected error-free run (≈ 1/error rate) drops below *k*; shorter or denser seeds recover recall at a roughly linear cost in candidates. | X2 |
| Q3 | How much of the run time is seeding vs extension, and does the ungapped fast path pay off? | At ≤ 1 % error > 95 % of reads skip DP; at 5 % error DP dominates and banding keeps it to O(L·band). | X3 |
| Q4 | Is MAPQ calibrated on repetitive genomes? | Misplaced reads concentrate at MAPQ 0; reads with MAPQ ≥ 30 have an error rate within 10× of the nominal 10^(−MAPQ/10). | X4 |
| Q5 | How does the mapper scale from a 48 kb phage to a 4.6 Mb bacterium? | Seeding cost is independent of genome length (backward search is O(k)); locate and repeats grow with genome size; index build is O(n log n). | X5 |
| Q6 | Can a MinHash/minimizer pre-filter (Week 7) cut candidate verification for long, noisy reads? | For ≥ 1 kb reads at 10 % error, sketch-based candidate filtering verifies ≥ 5× fewer loci at equal recall. | X6 (stretch) |
"""),
    md("""
## 2. Datasets

| Dataset | Size | Source | Use |
|---|---|---|---|
| Phage λ (NC_001416.1) | 48,502 bp | NCBI, committed in `data/` | development, unit tests, accuracy sweeps |
| *E. coli* K-12 MG1655 (NC_000913.3) | 4,641,652 bp | NCBI, `python -m readmapper fetch ecoli` | scaling, realistic repeats (7 rRNA operons, IS elements) |
| Synthetic genomes | 50 kb – 10 Mb | `simulate.random_genome` | controlled GC content and repeat fraction / divergence |
| Simulated reads | 10³ – 10⁶ reads, 50–250 bp | `simulate.ReadSimulator` | ground truth in read names; substitution / indel rates 0–10 % |
| Real reads (stretch) | E. coli MiSeq run from SRA | downloaded if time allows | sanity check on real error profiles (no truth: compare with BWA-MEM if available) |

Simulated reads are the standard way to measure mapping accuracy because real reads have no ground truth.
"""),
    md("""
## 3. Metrics

* **Accuracy**: a read is *correct* if contig and strand match and the reported leftmost position is within 10 bp of the truth.
  *Precision* = correct / mapped, *recall* = correct / reads.
* **MAPQ calibration**: for each threshold *q*, the fraction of reads kept with MAPQ ≥ *q* and the error rate among them.
* **Throughput**: reads per second, single thread, after the index is loaded; broken down into seeding and extension time.
* **Memory**: index bytes per base by component (occurrence table, SA samples, marks, reference text), and peak RSS / tracemalloc while building.
* **Build time**: seconds to build the index from FASTA.
* **Work counters**: seeds looked up, repetitive seeds skipped, candidates per read, DP alignments per read.
"""),
    code("""
import os, sys, platform, time
ROOT = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "analysis" else os.getcwd()
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display

import readmapper
from readmapper.datasets import path_for
from readmapper.io import read_fasta
from readmapper.index.fm_index import FMIndex
from readmapper.index.hash_index import HashKmerIndex
from readmapper.mapper import ReadMapper, MapperConfig
from readmapper.simulate import ReadSimulator, random_genome
from readmapper.evaluate import evaluate, mapq_curve
from readmapper.baseline import BruteForceMapper
print("readmapper", readmapper.__version__, "| python", platform.python_version(),
      "| numpy", np.__version__, "| matplotlib", matplotlib.__version__)
"""),
    md("""
## 4. Hardware and software

All timings are single-threaded CPython on the machine below; the cell prints it at run time.
Absolute speeds are far below C mappers (BWA-MEM, Bowtie 2); the experiments compare
*algorithms and parameters within one implementation*, where constant factors cancel.
"""),
    code("""
import subprocess
def sysctl(key):
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
    except OSError:
        return "n/a"
print("CPU:", sysctl("machdep.cpu.brand_string") or platform.processor())
mem = sysctl("hw.memsize")
print("RAM:", f"{int(mem) / 2**30:.0f} GiB" if mem.isdigit() else "n/a")
print("Cores:", os.cpu_count(), "| OS:", platform.platform())
"""),
    md("""
## 5. Procedure and controls

1. **Fixed seeds.** Every simulation takes an explicit RNG seed; each configuration is repeated over 3 seeds and reported as mean ± range.
2. **Warm timing.** Index built and loaded once; throughput measured over ≥ 1,000 reads after a 50-read warm-up; garbage collector paused during timed loops.
3. **One factor at a time.** Defaults: k = 20, step = 10, max_occ = 50, band = 15, 100 bp reads, 1 % substitutions. Each experiment varies one parameter.
4. **Oracle checks.** Brute-force Hamming mapping (substitution-only reads, λ) and the plain-Python DP must agree with the fast paths before any timing is reported.
5. **External reference (stretch).** If BWA or Bowtie 2 can be installed, map the same simulated reads and compare accuracy (not speed).
"""),
    md("## 6. Prototype sanity checks"),
    code("""
refs = read_fasta(path_for("lambda"))
genome = refs[0].sequence
t = time.perf_counter()
idx = FMIndex.build(refs)
print(f"λ: {len(genome):,} bp, index built in {time.perf_counter() - t:.3f} s,",
      f"{idx.bytes_per_base():.2f} bytes/base", idx.nbytes())

# backward search vs brute force on random substrings and random patterns
rng = np.random.default_rng(0)
checks = 0
for _ in range(200):
    i = int(rng.integers(0, len(genome) - 30)); m = int(rng.integers(5, 30))
    p = genome[i:i + m]
    brute = [j for j in range(len(genome) - m + 1) if genome.startswith(p, j)]
    assert idx.find(p) == brute
    checks += 1
print("FM-index find() agrees with brute force on", checks, "patterns")
"""),
    code("""
sims = ReadSimulator(refs, read_length=100, sub_rate=0.02, seed=1).simulate(50)
reads = [r.record for r in sims]
fm_res = ReadMapper(idx).map_reads(reads, progress_every=0)
bf_res = BruteForceMapper(refs).map_reads(reads)
agree = sum((a.pos, a.strand) == (b.pos, b.strand) for a, b in zip(fm_res, bf_res))
print(f"FM-index mapper vs brute-force oracle: {agree}/50 identical placements")
for s, a, b in zip(sims, fm_res, bf_res):
    if (a.pos, a.strand) != (b.pos, b.strand):
        cfg = MapperConfig()
        seeds = list(range(0, 100 - cfg.k + 1, cfg.step))
        true = genome[s.position:s.position + 100]
        fwd = s.record.sequence if s.strand == "+" else readmapper.reverse_complement(s.record.sequence)
        clean = [o for o in seeds if fwd[o:o + cfg.k] == true[o:o + cfg.k]]
        print(f"  disagreement: {s.record.name} has {s.edits} substitutions; "
              f"error-free {cfg.k}-mer seeds: {len(clean)}/{len(seeds)} "
              f"→ mapper: {'unmapped' if not a.mapped else a.pos}, brute force: {b.pos}{b.strand}")
print("example:", fm_res[0].name, fm_res[0].contig, fm_res[0].pos, fm_res[0].strand,
      fm_res[0].cigar, "MAPQ", fm_res[0].mapq)
"""),
    md("## 7. Early measurements"),
    code("""
rows = []
for sub, indel in [(0.0, 0), (0.01, 0), (0.02, 0.001), (0.03, 0.002), (0.05, 0.003), (0.08, 0.004)]:
    reads = [r.record for r in ReadSimulator(refs, 100, sub, indel, indel, seed=3).simulate(500)]
    m = ReadMapper(idx)
    t = time.perf_counter(); res = m.map_reads(reads, progress_every=0); dt = time.perf_counter() - t
    ev = evaluate(res); s = m.summary()
    rows.append((sub + 2 * indel, ev.precision, ev.recall, len(reads) / dt, s["dp_per_read"],
                 s.get("time_seeding_s", 0) / dt))
print(f"{'error':>6} {'precision':>9} {'recall':>7} {'reads/s':>8} {'DP/read':>8} {'seed share':>10}")
for e, p, r, rps, dp, share in rows:
    print(f"{e:6.3f} {p:9.4f} {r:7.4f} {rps:8.0f} {dp:8.2f} {share:10.0%}")
"""),
    code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
err = [100 * r[0] for r in rows]
ax[0].plot(err, [r[2] for r in rows], "o-", label="recall")
ax[0].plot(err, [r[1] for r in rows], "s--", label="precision")
ax[0].set_xlabel("read error rate (%)"); ax[0].set_ylim(0.5, 1.02); ax[0].legend(); ax[0].grid(alpha=.3)
ax[0].set_title("Accuracy, λ, 100 bp, k = 20 / step 10")
ax[1].plot(err, [r[3] for r in rows], "o-", color="C2")
ax[1].set_xlabel("read error rate (%)"); ax[1].set_ylabel("reads / s"); ax[1].grid(alpha=.3)
ax[1].set_title("Throughput (DP takes over as errors grow)")
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results", "notebook_accuracy.png"), dpi=120)
display(Image(os.path.join(ROOT, "results", "notebook_accuracy.png")))
"""),
    md("""
**Reading the result.** Precision stays at 1.0 because a wrong locus rarely out-scores the right one on a
non-repetitive genome. Recall is what errors cost: with k = 20 and step 10 a 100 bp read has 9 seeds, and
at 5–8 % error most of them contain an error, so some reads get no seed at all — the same failure as the
single oracle disagreement above, where brute force (no seeds) still finds the read. This is the motivation
for X2 (seed length and spacing) and for variable-length maximal exact matches in the roadmap.
"""),
    code("""
# index components: checkpoint vs dense occurrence table vs k-mer hash
syn = random_genome(1_000_000, seed=1)
for name, ref in [("λ", refs), ("synthetic 1 Mb", [syn])]:
    bases = sum(len(r) for r in ref)
    for occ in ("checkpoint", "dense"):
        t = time.perf_counter(); ix = FMIndex.build(ref, occ=occ); dt = time.perf_counter() - t
        print(f"{name:15s} {occ:10s} build {dt:5.2f} s  {ix.bytes_per_base():5.2f} B/base  {ix.nbytes()}")
h = HashKmerIndex(refs, 20)
print(f"{'λ':15s} {'k-mer hash':10s} {h.nbytes() / len(genome):5.1f} B/base (Python dict, k = 20)")
"""),
    code("""
# repeats: does MAPQ separate right from wrong?
rep = random_genome(200_000, gc=0.45, repeat_fraction=0.15, repeat_length=400, repeat_divergence=0.0, seed=5)
ridx = FMIndex.build([rep])
res = ReadMapper(ridx).map_reads([r.record for r in ReadSimulator([rep], 100, 0.01, seed=3).simulate(1000)],
                                 progress_every=0)
ev = evaluate(res)
print(f"15% exact repeats: precision {ev.precision:.3f}, recall {ev.recall:.3f}")
for q, kept, e in mapq_curve(res):
    print(f"  MAPQ >= {q:2d}: keep {kept:6.1%}  error {e:.4f}")
"""),
    md("""
## 8. Planned experiments and status

| ID | Experiment | Variables | Output | Status |
|---|---|---|---|---|
| X1 | Index memory / time trade-off | occ backend (dense, checkpoint 32/64/128, wavelet), SA sample 8–128 | bytes/base vs seeds/s Pareto plot | checkpoint + dense **done**; wavelet backend week 1 |
| X2 | Seeding sensitivity | k ∈ {12…28}, step ∈ {1…k}, max_occ, MEM seeds | recall & reads/s heatmaps over error rate | fixed-k **done**; sweep + MEMs week 1–2 |
| X3 | Where the time goes | error rate, band width, ungapped threshold | stacked seeding / locate / DP time | counters **done**; profile week 2 |
| X4 | MAPQ calibration | repeat fraction, divergence | MAPQ curve vs nominal 10^(−q/10) | first curve **done**; recalibrate week 2 |
| X5 | Scaling λ → E. coli → 10 Mb synthetic | genome size | build time, B/base, reads/s, recall | E. coli index **done**; mapping week 2 |
| X6 | MinHash/minimizer pre-filter (stretch) | read length 1–10 kb, error 5–15 % | candidates verified, recall | week 3 if time allows |

Final figures: Pareto (memory vs speed), recall heatmaps, time-breakdown bars, MAPQ calibration curves,
scaling lines, and the architecture diagram from the proposal.
"""),
]


def build(run: bool = True) -> str:
    nb = nbformat.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    if run:
        NotebookClient(nb, timeout=600, kernel_name="python3",
                       resources={"metadata": {"path": HERE}}).execute()
    nbformat.write(nb, OUT)
    return OUT


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--no-run", action="store_true")
    print(build(run=not ap.parse_args().no_run))
