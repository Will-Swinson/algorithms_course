# readmapper: Fast Short-Read Mapping with Compressed Full-Text Indexes

Final project (capstone) for Advanced Algorithms. **readmapper** is a seed-and-extend DNA short-read mapper. It places sequencing reads on a reference genome and writes SAM. It is built from:

- **Index:** a suffix array (prefix doubling) and the Burrows–Wheeler transform. The FM-index on top has three interchangeable occurrence tables: checkpointed, dense, and a wavelet matrix over rank bit vectors. The suffix array is sampled by text position, and the reference is packed at 2 bits per base. The default index takes 1.9 bytes/base.
- **Seeding:** fixed k-mers, greedy MEMs, or exact SMEMs, followed by diagonal clustering ranked by support.
- **Extension:** an ungapped fast path, then banded affine-gap (Gotoh) semi-global DP, vectorised by rows.
- **Mapping quality:** a MAPQ model calibrated against simulated truth.
- **Long reads:** a minimizer index and a MinHash prefilter.
- **Throughput:** multiprocess mapping.
- **Baselines:** a k-mer hash index and a brute-force mapper.

This README covers the Chapter 14 deliverable: the full implementation, the experiments X1–X6, the draft final report, and the draft presentation. The Chapter 13 proposal is still at `docs/proposal.pdf`.

## Layout

```
FinalProject/
├── src/
│   ├── main.py                  entry point: python src/main.py <command>
│   └── readmapper/
│       ├── algorithms/          seeding (k-mer, MEM, SMEM), align (banded affine DP),
│       │                        mapper, mapq (model + calibration), parallel,
│       │                        prefilter (minimizer + MinHash), baseline (brute force)
│       ├── data_structures/     suffix_array, fm_index, occ (checkpoint | dense | wavelet),
│       │                        rank_bitvector, wavelet_matrix, packed_sequence,
│       │                        hash_index, minimizer_index, alphabet
│       ├── utils/               io (FASTA/FASTQ), simulate, sam, evaluate, config (YAML),
│       │                        datasets (NCBI fetch, synthetic genomes), logutil,
│       │                        profiling, plotting
│       ├── experiments/         x1_index … x6_prefilter, runner, summary, common
│       └── cli.py               fetch | simulate | index | map | evaluate | calibrate | experiments
├── configs/
│   ├── mapper.yaml              default index + mapper parameters
│   └── experiments.yaml         datasets, seeds, trials, X1–X6 settings, hardware
├── data/                        lambda_phage.fasta (committed); E. coli fetched here
├── tests/                       test_correctness.py, test_performance.py, test_edge_cases.py
├── results/
│   ├── raw/                     one row per trial + environment.json, run_log.csv, experiments.log
│   ├── processed/               mean, std and n over trials
│   └── summary.md               findings computed from processed/
├── analysis/
│   ├── charts/                  11 figures (x1_*.png … x6_*.png)
│   ├── tables/                  report tables as .csv, .md and .tex
│   └── experiments.ipynb        executed analysis notebook
├── docs/
│   ├── final_report_draft.pdf   draft final report (15 pages)
│   ├── proposal.pdf             Chapter 13 proposal
│   └── references.bib           bibliography (30 entries)
├── slides/
│   └── draft_presentation.pptx  12-slide draft presentation with speaker notes
├── pyproject.toml               black/isort (line length 100), pytest markers
└── requirements.txt
```

## Installation

You need Python 3.11 or later. From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate      # or reuse the course venv
pip install -r FinalProject/requirements.txt
cd FinalProject
```

Running `python src/main.py` puts `src/` on the path itself, so you do not need an install or `PYTHONPATH`. To install it as a package instead, run `pip install -e .`, which provides a `readmapper` command.

## Datasets

| Name | Source | Size | Notes |
|---|---|---|---|
| `lambda` | NCBI NC_001416.1 (phage λ) | 48.5 kb | committed in `data/` |
| `ecoli` | NCBI NC_000913.3 (*E. coli* K-12 MG1655) | 4.6 Mb | `python src/main.py fetch ecoli` (not committed) |
| `synth_1mb`, `synth_10mb` | uniform random, GC 0.5, fixed seed | 1 / 10 Mb | generated on the fly from `configs/experiments.yaml` |

All reads are simulated by `utils/simulate.py`, which writes the true position and strand into each read name. Evaluation therefore needs no external truth file. Tests that need *E. coli* are marked `ecoli` and are skipped when the FASTA is missing.

## Usage

```bash
python src/main.py fetch ecoli
python src/main.py simulate data/ecoli_k12_mg1655.fasta -n 10000 --error 0.02 --seed 1 -o results/reads.fq
python src/main.py index data/ecoli_k12_mg1655.fasta -o results/ecoli.idx.npz --config configs/mapper.yaml
python src/main.py -v --log results/map.log map results/ecoli.idx.npz results/reads.fq \
    --config configs/mapper.yaml --seed-method smem --workers 8 -o results/out.sam
python src/main.py evaluate results/out.sam                 # precision / recall / MAPQ table
python src/main.py calibrate results/out.sam                # refit the MAPQ model
```

Command-line flags override the YAML values. Each tunable parameter is listed with a comment in `configs/mapper.yaml`. `-v` logs each stage with timings, and `--log FILE` writes the same log to a file as well.

```python
from readmapper import FMIndex, MapperConfig, ReadMapper, read_fasta, read_fastq

idx = FMIndex.build(read_fasta("data/lambda_phage.fasta"))
mapper = ReadMapper(idx, MapperConfig(seed_method="smem", min_seed_len=15))
mappings = mapper.map_reads(read_fastq("results/reads.fq"))
print(mapper.summary())
```

## Reproducing the results

```bash
python src/main.py -v experiments                        # X1–X6, ~9 min on an M3 Pro
python src/main.py -v experiments --only X2,X4           # a subset
python src/main.py experiments --quick                   # smoke test into results/quick/
python src/main.py experiments --charts-only             # redraw charts + summary, no measuring
```

How runs are kept reproducible:

- Trial *t* simulates its reads with `seeds[t]` from the config, and each synthetic genome has its own seed. A rerun therefore reproduces every non-timing column in `results/raw` exactly, and `tests/test_correctness.py::test_quick_experiments_are_reproducible` checks this.
- Each run records the detected machine, the Python and NumPy versions, the seeds, and the config path in `results/raw/environment.json`.

| Experiment | Question |
|---|---|
| X1 | Index memory vs query speed across the three occ tables and SA sampling rates |
| X2 | Seeding sensitivity and speed (k-mer grid, MEM, SMEM) as read error grows |
| X3 | Where the time goes: stage profile, banded vs full DP, band width, ungapped fast path |
| X4 | Is MAPQ calibrated? Repeat divergence, binned empirical quality, fitted model |
| X5 | Scaling from λ to 10 Mb, parallel speed-up, hash and brute-force baselines |
| X6 | Minimizer + MinHash prefilter for 1–10 kb reads |

## Tests

```bash
python -m pytest -v                          # all 316 tests
python -m pytest -v tests/test_correctness.py
python -m pytest -v -m "not stress"          # skip the large / randomized cases
```

| File | What it covers |
|---|---|
| `test_correctness.py` (219 tests) | Every data structure and algorithm against a brute-force oracle; SAM round trip; config; CLI end to end; reproducibility |
| `test_performance.py` (14 tests) | Build rate, throughput, complexity claims (count independent of genome size, linear in pattern length, MEM steps O(L)), bytes per base, peak memory |
| `test_edge_cases.py` (83 tests) | Empty and degenerate input, homopolymers, tandem repeats, contig ends, high error, 2 Mb genomes, 1 kb reads, randomized sweeps |

The code is formatted with `black` and `isort`, using the settings in `pyproject.toml`. It has type hints and Google-style docstrings.

## Key results (*E. coli*, 100 bp reads, single core unless stated)

| | Result |
|---|---|
| Index size | 1.91 bytes/base by default (Week 14 prototype: 3.88); 0.91 at the smallest setting; 25.5 with a dense table |
| Search | `count` of a 20-mer takes 10.6 µs (checkpoint/64) vs 38.8 µs (wavelet), and 8 → 12 µs from λ to 10 Mb |
| Seeding at 10 % error | k-mer 20/10 gives recall 0.611; SMEM ≥ 15 gives 0.935 |
| Time profile | DP takes 73 % of the time at 5 % error; accepting ≤ 3 mismatches without DP doubles throughput |
| MAPQ | 99 % of reads misplaced in exact repeats get MAPQ 0; fitted model is 5.57 Phred per mismatch |
| Scaling | 4.1× on 8 workers (9,609 reads/s); recall on uniquely placeable reads 0.998 |
| Long reads | MinHash cuts candidate loci per 10 kb read from 23 to 1.2 at 5 % error, keeping the true locus every time |

`results/summary.md` and the notebook give the complete findings, and `docs/final_report_draft.pdf` §8 discusses the failure cases.
