"""Command-line interface.

Run from ``FinalProject/``::

    python src/main.py fetch ecoli
    python src/main.py simulate data/lambda_phage.fasta -n 10000 --error 0.02 -o reads.fq
    python src/main.py index data/lambda_phage.fasta -o results/lambda.idx.npz
    python src/main.py map results/lambda.idx.npz reads.fq -o out.sam --config configs/mapper.yaml
    python src/main.py evaluate out.sam
    python src/main.py calibrate out.sam
    python src/main.py experiments --config configs/experiments.yaml [--only X1,X3] [--quick]
    python src/main.py experiments --charts-only        # redraw charts from results/processed

``-v``/``-vv`` raise the log level (INFO/DEBUG). ``--log FILE`` also
writes the log to a file. Options given on the command line override
the YAML config.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from readmapper.utils import datasets
from readmapper.utils.io import read_fasta, read_fastq, write_fastq
from readmapper.utils.logutil import configure_logging, get_logger

log = get_logger("cli")


def _cmd_fetch(a: argparse.Namespace) -> int:
    print(datasets.fetch(a.dataset, force=a.force))
    return 0


def _cmd_simulate(a: argparse.Namespace) -> int:
    from readmapper.utils.simulate import ReadSimulator, error_profile

    sub, ins, dels = (a.sub, a.ins, a.dels) if a.error is None else error_profile(a.error)
    sim = ReadSimulator(read_fasta(a.reference), a.length, sub, ins, dels, seed=a.seed)
    reads = sim.simulate(a.count)
    write_fastq([r.record for r in reads], a.output)
    log.info("wrote %d reads to %s", len(reads), a.output)
    return 0


def _cmd_index(a: argparse.Namespace) -> int:
    from readmapper.data_structures.fm_index import FMIndex

    params = {"sa_sample": 32, "occ": "checkpoint", "occ_rate": 64, "reference": "packed"}
    if a.config:
        from readmapper.utils.config import load_yaml

        params.update(load_yaml(a.config).get("index", {}))
    given = {
        "sa_sample": a.sa_sample,
        "occ": a.occ,
        "occ_rate": a.occ_rate,
        "reference": a.reference_mode,
    }
    params.update({k: v for k, v in given.items() if v is not None})
    start = time.perf_counter()
    idx = FMIndex.build(read_fasta(a.reference), **params)
    idx.save(a.output)
    log.info(
        "index built in %.2f s, %.2f bytes/base",
        time.perf_counter() - start,
        idx.bytes_per_base(),
    )
    return 0


def _cmd_map(a: argparse.Namespace) -> int:
    from readmapper.algorithms.parallel import map_reads_parallel
    from readmapper.data_structures.fm_index import FMIndex
    from readmapper.utils.config import mapper_config
    from readmapper.utils.sam import write_sam

    cfg = mapper_config(
        a.config,
        seed_method=a.seed_method,
        k=a.k,
        step=a.step,
        min_seed_len=a.min_seed_len,
        max_occ=a.max_occ,
        band=a.band,
    )
    idx = FMIndex.load(a.index)
    reads = read_fastq(a.reads)
    results, stats = map_reads_parallel(idx, reads, cfg, workers=a.workers)
    out = open(a.output, "w") if a.output != "-" else sys.stdout
    try:
        write_sam(results, out, idx.names, idx.lengths, " ".join(sys.argv))
    finally:
        if out is not sys.stdout:
            out.close()
    log.info("summary: %s", json.dumps({k: round(float(v), 4) for k, v in stats.items()}))
    return 0


def _cmd_evaluate(a: argparse.Namespace) -> int:
    from readmapper.utils.evaluate import evaluate, mapq_curve
    from readmapper.utils.sam import parse_sam

    with open(a.sam) as fh:
        maps = parse_sam(fh)
    print(json.dumps(evaluate(maps, a.tolerance).as_dict(), indent=2))
    for q, kept, err in mapq_curve(maps, tolerance=a.tolerance):
        print(f"MAPQ >= {q:2d}: kept {kept:.3f}, error rate {err:.4f}")
    return 0


def _cmd_calibrate(a: argparse.Namespace) -> int:
    from readmapper.algorithms.mapper import MapperConfig
    from readmapper.algorithms.mapq import MapqModel, calibrate, calibration_bins
    from readmapper.utils.sam import parse_sam

    with open(a.sam) as fh:
        maps = parse_sam(fh)
    sc = MapperConfig().scoring
    bins = calibration_bins(maps, sc.match - sc.mismatch, MapqModel(), a.tolerance)
    for b in bins:
        print(
            f"{b.label:9s} reads {b.reads:6d} wrong {b.wrong:5d} "
            f"nominal Q{b.nominal:4.0f} empirical Q{b.empirical_q:5.1f}"
        )
    print(json.dumps({"mapq": calibrate(bins).as_dict()}, indent=2))
    return 0


def _cmd_experiments(a: argparse.Namespace) -> int:
    from readmapper.experiments.runner import run_experiments

    only = [x.strip().upper() for x in a.only.split(",")] if a.only else None
    run_experiments(a.config, only=only, quick=a.quick, charts_only=a.charts_only)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The argument parser (exposed for tests and ``--help``)."""
    from readmapper.utils.config import DEFAULT_EXPERIMENTS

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
    s.add_argument("--error", type=float, help="total error rate (90%% substitutions)")
    s.add_argument("--sub", type=float, default=0.01)
    s.add_argument("--ins", type=float, default=0.0)
    s.add_argument("--dels", type=float, default=0.0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("-o", "--output", required=True)
    s.set_defaults(func=_cmd_simulate)

    s = sub.add_parser("index", help="build an FM-index")
    s.add_argument("reference")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--config", help="YAML file with an index: section")
    s.add_argument("--sa-sample", type=int)
    s.add_argument("--occ", choices=["checkpoint", "dense", "wavelet"])
    s.add_argument("--occ-rate", type=int)
    s.add_argument("--reference-mode", choices=["packed", "bytes"], dest="reference_mode")
    s.set_defaults(func=_cmd_index)

    s = sub.add_parser("map", help="map FASTQ reads, write SAM")
    s.add_argument("index")
    s.add_argument("reads")
    s.add_argument("-o", "--output", default="-")
    s.add_argument("--config", help="YAML file with a mapper: section")
    s.add_argument("--seed-method", choices=["kmer", "mem", "smem"])
    s.add_argument("-k", type=int)
    s.add_argument("--step", type=int)
    s.add_argument("--min-seed-len", type=int)
    s.add_argument("--max-occ", type=int)
    s.add_argument("--band", type=int)
    s.add_argument("--workers", type=int, default=1)
    s.set_defaults(func=_cmd_map)

    s = sub.add_parser("evaluate", help="accuracy of a SAM file of simulated reads")
    s.add_argument("sam")
    s.add_argument("--tolerance", type=int, default=10)
    s.set_defaults(func=_cmd_evaluate)

    s = sub.add_parser("calibrate", help="fit the MAPQ model to a SAM of simulated reads")
    s.add_argument("sam")
    s.add_argument("--tolerance", type=int, default=10)
    s.set_defaults(func=_cmd_calibrate)

    s = sub.add_parser("experiments", help="run experiments X1–X6 from a YAML config")
    s.add_argument("--config", default=DEFAULT_EXPERIMENTS)
    s.add_argument("--only", help="comma-separated subset, e.g. X1,X3")
    s.add_argument("--quick", action="store_true", help="tiny sizes, for smoke tests")
    s.add_argument(
        "--charts-only",
        action="store_true",
        help="redraw charts + summary from results/processed (no measuring)",
    )
    s.set_defaults(func=_cmd_experiments)
    return p


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, configure logging and run the subcommand."""
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose, args.log)
    return int(args.func(args))
