"""
Command line:

    python -m readmapper fetch ecoli
    python -m readmapper simulate data/lambda_phage.fasta -n 10000 --sub 0.01 -o reads.fq
    python -m readmapper index data/lambda_phage.fasta -o results/lambda.idx.npz
    python -m readmapper map results/lambda.idx.npz reads.fq -o out.sam
    python -m readmapper evaluate out.sam
    python -m readmapper bench [--quick]

-v / -vv raise the log level (INFO / DEBUG); --log FILE also writes it
to a file. Run from FinalProject/ with PYTHONPATH=src (or install the
folder) so `readmapper` is importable.
"""
import argparse
import json
import sys
import time
from typing import List, Optional

from readmapper import datasets
from readmapper.io import read_fasta, read_fastq, write_fastq
from readmapper.logutil import configure_logging, get_logger

log = get_logger("cli")


def _cmd_fetch(a) -> int:
    print(datasets.fetch(a.dataset, force=a.force))
    return 0


def _cmd_simulate(a) -> int:
    from readmapper.simulate import ReadSimulator
    refs = read_fasta(a.reference)
    sim = ReadSimulator(refs, a.length, a.sub, a.ins, a.dels, seed=a.seed)
    reads = sim.simulate(a.count)
    write_fastq([r.record for r in reads], a.output)
    log.info("wrote %d reads to %s", len(reads), a.output)
    return 0


def _cmd_index(a) -> int:
    from readmapper.index.fm_index import FMIndex
    start = time.perf_counter()
    idx = FMIndex.build(read_fasta(a.reference), sa_sample=a.sa_sample, occ=a.occ,
                        occ_rate=a.occ_rate)
    idx.save(a.output)
    log.info("index built in %.2f s, %.2f bytes/base", time.perf_counter() - start,
             idx.bytes_per_base())
    return 0


def _cmd_map(a) -> int:
    from readmapper.index.fm_index import FMIndex
    from readmapper.mapper import MapperConfig, ReadMapper
    from readmapper.sam import write_sam
    idx = FMIndex.load(a.index)
    cfg = MapperConfig(k=a.k, step=a.step, max_occ=a.max_occ, band=a.band)
    mapper = ReadMapper(idx, cfg)
    reads = read_fastq(a.reads)
    results = mapper.map_reads(reads)
    out = open(a.output, "w") if a.output != "-" else sys.stdout
    try:
        write_sam(results, out, idx.names, idx.lengths, " ".join(sys.argv))
    finally:
        if out is not sys.stdout:
            out.close()
    log.info("summary: %s", json.dumps({k: round(v, 4) for k, v in mapper.summary().items()}))
    return 0


def _cmd_evaluate(a) -> int:
    from readmapper.evaluate import evaluate, mapq_curve
    from readmapper.sam import parse_sam
    with open(a.sam) as fh:
        maps = parse_sam(fh)
    ev = evaluate(maps, a.tolerance)
    print(json.dumps(ev.as_dict(), indent=2))
    for q, kept, err in mapq_curve(maps, tolerance=a.tolerance):
        print(f"MAPQ >= {q:2d}: kept {kept:.3f}, error rate {err:.4f}")
    return 0


def _cmd_bench(a) -> int:
    from readmapper import benchmark
    rows = benchmark.run(a.results, quick=a.quick)
    print(f"wrote {len(rows)} rows to {a.results}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="readmapper", description="Short-read DNA mapper")
    p.add_argument("-v", "--verbose", action="count", default=0)
    p.add_argument("--log", help="also write the log to this file")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("fetch", help="download a reference genome into data/")
    s.add_argument("dataset", choices=sorted(datasets.DATASETS))
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=_cmd_fetch)

    s = sub.add_parser("simulate", help="simulate reads with truth in their names")
    s.add_argument("reference")
    s.add_argument("-n", "--count", type=int, default=1000)
    s.add_argument("--length", type=int, default=100)
    s.add_argument("--sub", type=float, default=0.01)
    s.add_argument("--ins", type=float, default=0.0)
    s.add_argument("--dels", type=float, default=0.0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("-o", "--output", required=True)
    s.set_defaults(func=_cmd_simulate)

    s = sub.add_parser("index", help="build an FM-index")
    s.add_argument("reference")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--sa-sample", type=int, default=32)
    s.add_argument("--occ", choices=["checkpoint", "dense"], default="checkpoint")
    s.add_argument("--occ-rate", type=int, default=64)
    s.set_defaults(func=_cmd_index)

    s = sub.add_parser("map", help="map FASTQ reads, write SAM")
    s.add_argument("index")
    s.add_argument("reads")
    s.add_argument("-o", "--output", default="-")
    s.add_argument("-k", type=int, default=20)
    s.add_argument("--step", type=int, default=10)
    s.add_argument("--max-occ", type=int, default=50)
    s.add_argument("--band", type=int, default=15)
    s.set_defaults(func=_cmd_map)

    s = sub.add_parser("evaluate", help="accuracy of a SAM file of simulated reads")
    s.add_argument("sam")
    s.add_argument("--tolerance", type=int, default=10)
    s.set_defaults(func=_cmd_evaluate)

    s = sub.add_parser("bench", help="run the early benchmark")
    s.add_argument("--quick", action="store_true")
    s.add_argument("--results", default=datasets.RESULTS_DIR)
    s.set_defaults(func=_cmd_bench)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose, args.log)
    return args.func(args)
