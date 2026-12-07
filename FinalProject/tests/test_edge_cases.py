"""Stress and edge cases: worst-case inputs, large data, randomized sweeps."""

from __future__ import annotations

import random

import pytest

from readmapper.algorithms.align import NEG, Scoring, banded_align, semiglobal_align
from readmapper.algorithms.mapper import MapperConfig, Mapping, ReadMapper
from readmapper.algorithms.seeding import collect_seeds, smem_seeds
from readmapper.data_structures.fm_index import FMIndex
from readmapper.data_structures.packed_sequence import PackedSequence
from readmapper.data_structures.rank_bitvector import RankBitVector
from readmapper.data_structures.suffix_array import suffix_array, suffix_array_naive
from readmapper.utils.evaluate import evaluate
from readmapper.utils.io import FastaRecord, read_fasta, read_fastq, reverse_complement
from readmapper.utils.simulate import ReadSimulator, random_genome

pytestmark = pytest.mark.stress


# ----------------------------------------------------------------------
# degenerate and empty inputs
# ----------------------------------------------------------------------
class TestDegenerateInputs:
    def test_empty_files(self, tmp_path):
        (tmp_path / "e.fa").write_text("")
        (tmp_path / "e.fq").write_text("")
        assert read_fasta(str(tmp_path / "e.fa")) == []
        assert read_fastq(str(tmp_path / "e.fq")) == []

    def test_malformed_fastq_is_rejected(self, tmp_path):
        (tmp_path / "bad.fq").write_text("@r1\nACGT\n+\nII\n")
        with pytest.raises(ValueError):
            read_fastq(str(tmp_path / "bad.fq"))

    def test_single_base_genome(self):
        idx = FMIndex.build("A", sa_sample=4)
        assert idx.find("A") == [0] and idx.count("AA") == 0 and idx.count("C") == 0

    def test_empty_pattern_matches_every_row(self, lambda_index):
        assert lambda_index.count("") == lambda_index.n

    def test_pattern_longer_than_text(self):
        assert FMIndex.build("ACGT").count("ACGTACGT") == 0

    def test_empty_read_and_short_read(self, lambda_index):
        m = ReadMapper(lambda_index)
        assert not m.map_read("empty", "").mapped
        assert not m.map_read("tiny", "ACGT").mapped  # shorter than every seed

    def test_all_n_read_and_genome(self, lambda_index):
        assert not ReadMapper(lambda_index).map_read("n", "N" * 100).mapped
        idx = FMIndex.build("N" * 500 + "ACGT" * 10)
        assert idx.count("NNNN") == 0  # N never matches, not even itself
        assert idx.reference(0, 504) == "N" * 500 + "ACGT"

    def test_reads_with_n_runs_still_map(self, lambda_index, lambda_refs):
        s = lambda_refs[0].sequence[12_000:12_100]
        read = s[:40] + "N" * 10 + s[50:]
        m = ReadMapper(lambda_index).map_read("r", read)
        assert m.mapped and m.pos == 12_000 and m.nm == 10

    def test_alignment_of_empty_and_unreachable(self):
        assert semiglobal_align("ACGT", "").score < 0
        aln = banded_align("ACGTACGT", "AC", Scoring(), band=0, offset=5)
        assert aln.score == NEG and aln.cigar == ""

    def test_config_validation(self):
        for bad in ({"k": 0}, {"seed_method": "spaced"}, {"aligner": "gpu"}, {"band": -1}):
            with pytest.raises(ValueError):
                MapperConfig.from_dict(bad)

    def test_rank_bitvector_empty(self):
        bv = RankBitVector([])
        assert len(bv) == 0 and bv.rank1(0) == 0


# ----------------------------------------------------------------------
# worst-case structure
# ----------------------------------------------------------------------
class TestWorstCase:
    def test_homopolymer_suffix_array(self):
        codes = [1] * 3000 + [0]  # all-equal ranks: doubling's worst case
        assert suffix_array(codes).tolist() == list(range(3000, -1, -1))

    def test_periodic_text(self):
        text = "AC" * 5000
        idx = FMIndex.build(text, sa_sample=16)
        assert idx.count("ACAC") == 4999
        assert idx.find("CA")[:3] == [1, 3, 5]

    def test_tandem_repeat_genome_maps_with_mapq_zero(self):
        unit = random_genome(150, seed=9).sequence
        genome = (
            random_genome(3000, seed=1).sequence + unit * 40 + random_genome(3000, seed=2).sequence
        )
        idx = FMIndex.build([FastaRecord("tandem", genome)])
        m = ReadMapper(idx).map_read("r", (unit * 2)[20:120])
        assert m.mapped and m.mapq == 0 and 3000 <= m.pos < 3000 + 150 * 40

    def test_highly_repetitive_seeds_are_capped(self):
        idx = FMIndex.build("A" * 2000 + "CGT")
        res = collect_seeds(idx, "A" * 100, "kmer", k=20, step=10, max_occ=50)
        assert res.hits == [] and res.repetitive == res.looked_up

    def test_smem_on_repeat_rich_read(self):
        idx = FMIndex.build("ACGT" * 500 + random_genome(2000, seed=3).sequence)
        res = smem_seeds(idx, "ACGT" * 25, 12, 10_000)
        assert res.hits and all(length == 100 for _, _, length in res.hits)

    def test_reads_at_contig_ends_and_boundaries(self):
        refs = [random_genome(2000, seed=i, name=f"c{i}") for i in range(3)]
        idx = FMIndex.build(refs)
        mapper = ReadMapper(idx)
        for i, rec in enumerate(refs):
            first, last = rec.sequence[:100], rec.sequence[-100:]
            m = mapper.map_read("a", first)
            assert (m.contig, m.pos, m.strand) == (f"c{i}", 0, "+")
            m = mapper.map_read("b", reverse_complement(last))
            assert (m.contig, m.pos, m.strand) == (f"c{i}", 1900, "-")

    def test_high_error_reads_degrade_gracefully(self, lambda_index, lambda_refs):
        reads = [r.record for r in ReadSimulator(lambda_refs, 100, 0.25, seed=7).simulate(100)]
        res = ReadMapper(lambda_index).map_reads(reads)
        ev = evaluate(res)
        assert ev.mapped - ev.correct <= 2  # mostly unmapped, rarely wrong
        assert all(0 <= m.mapq <= 60 for m in res)

    def test_random_reads_are_mostly_unmapped(self, lambda_index):
        rng = random.Random(0)
        reads = ["".join(rng.choice("ACGT") for _ in range(100)) for _ in range(100)]
        mapper = ReadMapper(lambda_index)
        res = [mapper.map_read(f"rand{i}", r) for i, r in enumerate(reads)]
        assert sum(m.mapped for m in res) <= 2


# ----------------------------------------------------------------------
# large inputs
# ----------------------------------------------------------------------
class TestLarge:
    def test_two_megabase_genome(self):
        g = random_genome(2_000_000, seed=42, name="big")
        idx = FMIndex.build([g])
        rng = random.Random(1)
        for _ in range(50):
            p = rng.randrange(2_000_000 - 30)
            assert p in idx.find(g.sequence[p : p + 30])
        reads = [r.record for r in ReadSimulator([g], 100, 0.02, seed=3).simulate(200)]
        ev = evaluate(ReadMapper(idx).map_reads(reads))
        assert ev.recall >= 0.99 and ev.precision == 1.0

    def test_long_reads_through_full_dp(self, lambda_index, lambda_refs):
        sim = ReadSimulator(lambda_refs, 1000, 0.01, 0.001, 0.001, seed=4)
        cfg = MapperConfig(seed_method="smem", band=30)
        res = ReadMapper(lambda_index, cfg).map_reads([r.record for r in sim.simulate(10)])
        assert evaluate(res).recall == 1.0

    def test_many_contigs(self):
        refs = [random_genome(500, seed=i, name=f"ctg{i}") for i in range(300)]
        idx = FMIndex.build(refs)
        assert len(idx.names) == 300
        m = ReadMapper(idx).map_read("r", refs[217].sequence[200:300])
        assert (m.contig, m.pos) == ("ctg217", 200)

    def test_packed_reference_of_large_text(self):
        g = random_genome(1_000_000, seed=5).sequence
        text = g[:400_000] + "N" * 1000 + g[401_000:]
        ps = PackedSequence(text.encode())
        assert ps.extract(399_990, 401_010) == text[399_990:401_010]
        assert ps.nbytes() < 0.3 * len(text)


# ----------------------------------------------------------------------
# randomized sweeps
# ----------------------------------------------------------------------
class TestRandomized:
    @pytest.mark.parametrize("seed", range(30))
    def test_random_suffix_arrays(self, seed):
        rng = random.Random(1000 + seed)
        n = rng.randint(1, 400)
        alpha = rng.randint(1, 5)
        codes = [rng.randint(1, alpha) for _ in range(n)] + [0]
        assert suffix_array(codes).tolist() == suffix_array_naive(codes)

    @pytest.mark.parametrize("seed", range(10))
    def test_random_genomes_map_correctly(self, seed):
        rng = random.Random(seed)
        g = random_genome(
            rng.randint(5_000, 30_000),
            gc=rng.uniform(0.3, 0.7),
            seed=seed,
            repeat_fraction=rng.choice([0.0, 0.1]),
        )
        idx = FMIndex.build(
            [g],
            occ=rng.choice(["checkpoint", "wavelet", "dense"]),
            sa_sample=rng.choice([1, 8, 64]),
        )
        cfg = MapperConfig(
            seed_method=rng.choice(["kmer", "mem", "smem"]), aligner=rng.choice(["banded", "full"])
        )
        reads = ReadSimulator([g], 100, 0.02, 0.002, 0.002, seed=seed).simulate(40)
        res = ReadMapper(idx, cfg).map_reads([r.record for r in reads])
        unique_wrong = [m for m in res if m.mapped and m.mapq >= 20 and not _ok(m)]
        assert not unique_wrong

    @pytest.mark.parametrize("seed", range(20))
    def test_random_texts_find(self, seed):
        rng = random.Random(seed)
        text = "".join(
            rng.choice("ACGTN" if seed % 4 == 0 else "ACGT") for _ in range(rng.randint(10, 3000))
        )
        idx = FMIndex.build(
            text,
            sa_sample=rng.choice([1, 3, 32]),
            occ=rng.choice(["checkpoint", "wavelet", "dense"]),
        )
        for _ in range(20):
            i = rng.randrange(len(text))
            p = text[i : i + rng.randint(1, 15)]
            expect = [j for j in range(len(text)) if text.startswith(p, j)] if "N" not in p else []
            assert idx.find(p) == expect


def _ok(m: Mapping) -> bool:
    from readmapper.utils.evaluate import is_correct

    return is_correct(m)
