# readmapper — Fast Short-Read Mapping with Compressed Full-Text Indexes

Final project (capstone) for Advanced Algorithms. **readmapper** is a seed-and-extend DNA short-read mapper. It places sequencing reads on a reference genome, using:

- a suffix array and Burrows–Wheeler transform (Week 11 string algorithms);
- an FM-index with checkpointed occurrence tables and a sampled suffix array (Week 13 succinct structures);
- k-mer seeds clustered by diagonal;
- banded semi-global dynamic programming (Weeks 5–6);
- MAPQ mapping qualities;
- a k-mer hash index and a brute-force mapper as baselines.

This is the Chapter 13 deliverable: the project proposal, a working prototype, and the experimental plan.

## Layout

```
FinalProject/
├── src/readmapper/        prototype package
│   ├── io.py              FASTA / FASTQ ingestion, reverse complement
│   ├── simulate.py        reference + read simulator (truth in read names)
│   ├── index/             suffix_array, occ (checkpoint | dense), fm_index, hash_index
│   ├── seeding.py         k-mer seeds, diagonal clustering
│   ├── align.py           vectorized semi-global DP + CIGAR traceback
│   ├── mapper.py          ReadMapper: seed → cluster → extend → MAPQ
│   ├── sam.py             SAM writer / parser
│   ├── evaluate.py        precision, recall, MAPQ curves
│   ├── baseline.py        brute-force Hamming mapper (oracle)
│   ├── benchmark.py       early benchmark (E1–E4)
│   ├── datasets.py        NCBI downloads (λ committed, E. coli on demand)
│   ├── logutil.py         logging setup + stage timers
│   └── cli.py             python -m readmapper {fetch,simulate,index,map,evaluate,bench}
├── data/                  lambda_phage.fasta (NC_001416.1); E. coli fetched here
├── docs/
│   ├── proposal.pdf       project proposal (11 pages)
│   ├── references.bib     bibliography (25 entries)
│   └── proposal_src/      proposal.html + build_pdf.py (headless Chrome)
├── analysis/
│   ├── experiments.ipynb  experimental plan + first measurements (executed)
│   └── build_notebook.py  regenerates and executes the notebook
├── tests/                 pytest suite (105 tests)
├── results/               early_benchmark.{csv,png,log}, notebook figures
└── README.md
```

## Setup

From the repository root, using the course virtual environment:

```bash
pip install -r FinalProject/requirements.txt
cd FinalProject
export PYTHONPATH=src            # makes `readmapper` importable
```

## Usage

```bash
python -m readmapper fetch ecoli                                   # optional, 4.6 Mb genome
python -m readmapper simulate data/lambda_phage.fasta -n 10000 --sub 0.01 -o results/reads.fq
python -m readmapper index data/lambda_phage.fasta -o results/lambda.idx.npz
python -m readmapper -v map results/lambda.idx.npz results/reads.fq -o results/out.sam
python -m readmapper evaluate results/out.sam
python -m readmapper -v --log results/early_benchmark.log bench    # early benchmark (~20 s)
```

```python
from readmapper import FMIndex, ReadMapper, MapperConfig, read_fasta, read_fastq
idx = FMIndex.build(read_fasta("data/lambda_phage.fasta"))
mapper = ReadMapper(idx, MapperConfig(k=20, step=10, max_occ=50, band=15))
mappings = mapper.map_reads(read_fastq("results/reads.fq"))
print(mapper.summary())
```

## Tests, notebook and proposal

```bash
python -m pytest tests                      # 105 tests, ~2 s
python analysis/build_notebook.py           # rebuild + execute experiments.ipynb
python docs/proposal_src/build_pdf.py       # re-render docs/proposal.pdf
```

## Early results (prototype)

These numbers come from 100 bp simulated reads on phage λ, single-threaded Python on an Apple M3 Pro.

| | Result |
|---|---|
| Index size | 3.9 bytes/base with checkpoint occ; 27.5 with a dense table; 217 for a k-mer hash |
| Index build time | λ 0.02 s · 1 Mb 0.67 s · *E. coli* 10.5 s |
| Precision | 1.000 at every error rate from 0 to 8.8 % |
| Recall | 1.000 at 1 % error · 0.933 at 5.6 % · 0.728 at 8.8 % (seeding sensitivity limit) |
| Throughput | 6,800 reads/s at 0 % error · 1,700 at 5.6 %; brute force manages 215 |
| Repeats (15 % exact copies) | every misplaced read has MAPQ 0; MAPQ ≥ 1 keeps 88 % of reads at 0.11 % error |

See `docs/proposal.pdf` §6–8 for the experimental plan (X1–X6) and the three-week implementation roadmap.
