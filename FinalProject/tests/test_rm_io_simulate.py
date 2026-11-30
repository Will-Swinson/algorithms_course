"""Ingestion (FASTA/FASTQ) and the read simulator."""
import pytest

from readmapper.io import (
    FastaRecord, FastqRecord, normalize, read_fasta, read_fastq, reverse_complement,
    write_fasta, write_fastq,
)
from readmapper.simulate import ReadSimulator, parse_truth, random_genome, truth_name


def test_fasta_roundtrip(tmp_path):
    recs = [FastaRecord("a", "ACGT" * 40), FastaRecord("b", "GGCCN")]
    path = tmp_path / "x.fa"
    write_fasta(recs, str(path), width=13)
    assert read_fasta(str(path)) == recs


def test_fasta_from_text_and_normalization():
    recs = read_fasta(">chr1 description\nacgtRY\nNNac\n>chr2\nTTTT\n")
    assert [r.name for r in recs] == ["chr1", "chr2"]
    assert recs[0].sequence == "ACGTNNNNAC"
    assert normalize("acgt-x") == "ACGTNN"
    with pytest.raises(ValueError):
        read_fasta("ACGT\n>late\nAC\n")


def test_fastq_roundtrip_and_errors(tmp_path):
    recs = [FastqRecord("r1", "ACGT", "IIII"), FastqRecord("r2", "GGNA", "##I+")]
    path = tmp_path / "x.fq"
    write_fastq(recs, str(path))
    assert read_fastq(str(path)) == recs
    with pytest.raises(ValueError):
        read_fastq("@r\nACG\n+\nII\n")
    with pytest.raises(ValueError):
        read_fastq("@r\nACG\n+\n")


def test_lambda_genome_on_disk(lambda_refs):
    assert len(lambda_refs) == 1 and len(lambda_refs[0]) == 48_502
    assert lambda_refs[0].sequence.startswith("GGGCGGCGACCTCGCGGG")


def test_reverse_complement():
    assert reverse_complement("AACGTN") == "NACGTT"
    assert reverse_complement(reverse_complement("GATTACA")) == "GATTACA"


def test_random_genome_gc_and_repeats():
    g = random_genome(100_000, gc=0.6, seed=1)
    gc = (g.sequence.count("G") + g.sequence.count("C")) / len(g)
    assert abs(gc - 0.6) < 0.01
    rep = random_genome(50_000, repeat_fraction=0.2, repeat_length=200, seed=2)
    unit = rep.sequence  # some 30-mer must occur many times with repeats planted
    counts = {}
    for i in range(0, len(unit) - 30, 7):
        counts[unit[i:i + 30]] = counts.get(unit[i:i + 30], 0) + 1
    assert max(counts.values()) >= 3


def test_truth_names():
    name = truth_name(7, "chr|weird", 10, "+")
    assert parse_truth(truth_name(42, "lambda", 1234, "-")) == ("lambda", 1234, "-")
    assert parse_truth("plain_read") is None
    assert parse_truth(name) is None             # '|' inside a contig name is rejected


def test_simulator_exact_reads_match_reference(small_genome):
    reads = ReadSimulator([small_genome], 80, 0, 0, 0, seed=4).simulate(100)
    for r in reads:
        frag = small_genome.sequence[r.position:r.position + 80]
        seq = r.record.sequence if r.strand == "+" else reverse_complement(r.record.sequence)
        assert seq == frag and r.edits == 0
    assert {r.strand for r in reads} == {"+", "-"}


def test_simulator_error_rate(small_genome):
    reads = ReadSimulator([small_genome], 100, 0.05, seed=5).simulate(400)
    rate = sum(r.edits for r in reads) / (400 * 100)
    assert 0.04 < rate < 0.06
    assert all(len(r.record.sequence) == len(r.record.quality) == 100 for r in reads)


def test_simulator_rejects_short_reference():
    with pytest.raises(ValueError):
        ReadSimulator([FastaRecord("t", "ACGT" * 10)], 100)
