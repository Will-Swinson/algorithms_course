"""Seeding, the end-to-end mapper, SAM I/O, evaluation, baseline, CLI."""
import io
import os
import subprocess
import sys

import pytest

from readmapper.baseline import BruteForceMapper
from readmapper.evaluate import evaluate, is_correct, mapq_curve
from readmapper.index.fm_index import FMIndex
from readmapper.index.hash_index import HashKmerIndex
from readmapper.io import FastaRecord, reverse_complement
from readmapper.mapper import Mapping, MapperConfig, ReadMapper
from readmapper.sam import parse_sam, write_sam
from readmapper.seeding import cluster_diagonals, collect_seeds
from readmapper.simulate import ReadSimulator, random_genome, truth_name

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_seeds_and_clusters(lambda_index, lambda_refs):
    s = lambda_refs[0].sequence
    read = s[5000:5100]
    res = collect_seeds(lambda_index, read, k=20, step=10, max_occ=50)
    assert res.looked_up == 9 and res.repetitive == 0
    assert set(p - off for off, p in res.hits) == {5000}
    cands = cluster_diagonals(res.hits + [(0, 30_000)], "+", band=15)
    assert cands[0].diagonal == 5000 and cands[0].votes == 9
    assert len(cands) == 2


def test_seeding_reads_with_n_and_short_reads(lambda_index):
    res = collect_seeds(lambda_index, "N" * 30, 20, 10, 50)
    assert res.looked_up == 0 and res.skipped_n == 2
    assert collect_seeds(lambda_index, "ACGT", 20, 10, 50).hits == []


@pytest.mark.parametrize("sub, indel", [(0.0, 0.0), (0.02, 0.0), (0.02, 0.002)])
def test_mapper_accuracy_on_lambda(lambda_index, lambda_refs, sub, indel):
    reads = ReadSimulator(lambda_refs, 100, sub, indel, indel, seed=9).simulate(300)
    res = ReadMapper(lambda_index).map_reads([r.record for r in reads])
    ev = evaluate(res)
    assert ev.precision == 1.0
    assert ev.recall >= 0.98


def test_mapper_reports_alignment_details(lambda_index, lambda_refs):
    s = lambda_refs[0].sequence
    read = s[20_000:20_050] + s[20_051:20_101]              # one deleted base
    m = ReadMapper(lambda_index).map_read("q", reverse_complement(read))
    assert m.mapped and m.strand == "-" and m.pos == 20_000
    assert m.nm == 1 and "D" in m.cigar and m.method == "dp" and m.mapq == 60


def test_unmappable_read(lambda_index):
    rnd = random_genome(100, seed=99).sequence
    m = ReadMapper(lambda_index).map_read("junk", rnd)
    assert not m.mapped and m.pos == -1


def test_repeats_get_low_mapq():
    unit = random_genome(300, seed=1).sequence
    genome = random_genome(5000, seed=2).sequence + unit + random_genome(5000, seed=3).sequence \
        + unit + random_genome(5000, seed=4).sequence
    idx = FMIndex.build([FastaRecord("rep", genome)])
    read = unit[100:200]
    m = ReadMapper(idx).map_read("r", read)
    assert m.mapped and m.mapq == 0 and m.pos in (5100, 10_400)


def test_hash_seeder_gives_same_answers(lambda_index, lambda_refs):
    reads = [r.record for r in ReadSimulator(lambda_refs, 100, 0.01, seed=3).simulate(100)]
    fm = ReadMapper(lambda_index).map_reads(reads)
    hs = ReadMapper(lambda_index, seeder=HashKmerIndex(lambda_refs, 20)).map_reads(reads)
    assert [(a.pos, a.strand) for a in fm] == [(b.pos, b.strand) for b in hs]


def test_summary_counters(lambda_index, lambda_refs):
    reads = [r.record for r in ReadSimulator(lambda_refs, 100, 0.0, seed=4).simulate(20)]
    m = ReadMapper(lambda_index, MapperConfig(step=20))
    m.map_reads(reads)
    s = m.summary()
    assert s["reads"] == 20 and s["seeds"] == 20 * 2 * 5 and s["reads_per_s"] > 0


def test_sam_roundtrip(lambda_index, lambda_refs):
    reads = [r.record for r in ReadSimulator(lambda_refs, 100, 0.01, seed=6).simulate(30)]
    res = ReadMapper(lambda_index).map_reads(reads)
    res.append(Mapping("unmapped_read", "ACGT", "IIII"))
    buf = io.StringIO()
    write_sam(res, buf, lambda_index.names, lambda_index.lengths)
    text = buf.getvalue()
    assert text.startswith("@HD") and "@SQ\tSN:NC_001416.1\tLN:48502" in text
    back = parse_sam(text.splitlines())
    assert [(m.mapped, m.pos, m.strand, m.cigar, m.mapq, m.nm, m.sequence) for m in back] == \
        [(m.mapped, m.pos, m.strand, m.cigar, m.mapq, m.nm, m.sequence) for m in res]


def test_evaluation_and_mapq_curve():
    good = Mapping(truth_name(0, "c", 100, "+"), "A", "I", True, "c", 105, "+", mapq=60)
    off = Mapping(truth_name(1, "c", 100, "+"), "A", "I", True, "c", 200, "+", mapq=3)
    lost = Mapping(truth_name(2, "c", 100, "-"), "A", "I")
    ev = evaluate([good, off, lost])
    assert (ev.mapped, ev.correct) == (2, 1)
    assert ev.precision == 0.5 and ev.recall == pytest.approx(1 / 3)
    assert is_correct(good) and not is_correct(off)
    curve = dict((q, (kept, err)) for q, kept, err in mapq_curve([good, off, lost]))
    assert curve[0] == (2 / 3, 0.5) and curve[10] == (1 / 3, 0.0)


def test_brute_force_agrees_with_mapper(lambda_refs, lambda_index):
    reads = [r.record for r in ReadSimulator(lambda_refs, 100, 0.02, seed=8).simulate(10)]
    bf = BruteForceMapper(lambda_refs).map_reads(reads)
    fm = ReadMapper(lambda_index).map_reads(reads)
    assert [(a.pos, a.strand) for a in bf] == [(b.pos, b.strand) for b in fm]
    assert evaluate(bf).precision == 1.0


def test_cli_end_to_end(tmp_path):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    ref = os.path.join(ROOT, "data", "lambda_phage.fasta")
    fq, idx, sam = (str(tmp_path / n) for n in ("r.fq", "lambda.idx.npz", "out.sam"))

    def run(*args):
        return subprocess.run([sys.executable, "-m", "readmapper", *args], env=env,
                              capture_output=True, text=True, check=True).stdout

    run("simulate", ref, "-n", "50", "--sub", "0.01", "--seed", "2", "-o", fq)
    run("index", ref, "-o", idx)
    run("map", idx, fq, "-o", sam)
    out = run("evaluate", sam)
    assert '"precision": 1.0' in out and "MAPQ >= 60" in out
