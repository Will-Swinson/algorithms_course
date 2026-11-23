"""Test suite for the DNA index: positional wavelet tree (base counts,
k-th smallest base, GC content) and the FM-index (backward search,
locate through a sampled suffix array)."""

import os
import random

import pytest

from src.advds.applications import DNAIndex
from src.advds.applications.dna_index import read_genome

GENOME = os.path.join(os.path.dirname(__file__), "..", "examples", "string_inputs",
                      "sample_genome.fasta")


def positions(s, p):
    return [i for i in range(len(s) - len(p) + 1) if s.startswith(p, i)]


def random_dna(n, seed):
    rng = random.Random(seed)
    return "".join(rng.choice("ACGT") for _ in range(n))


class TestPositional:

    def test_small(self):
        idx = DNAIndex("GATTACAGGC")
        assert idx.base(3) == "T" and len(idx) == 10
        assert idx.count("A", 0, 10) == 3 and idx.count("g", 6, 10) == 2
        assert idx.composition(0, 4) == {"A": 1, "C": 0, "G": 1, "T": 2}
        assert idx.kth_smallest(0, 10, 0) == "A" and idx.kth_smallest(0, 10, 9) == "T"
        assert idx.median_base(0, 4) == "G"                           # A G T T
        assert idx.gc_content(0, 10) == pytest.approx(0.5)                # G G G C C
        assert idx.gc_content(5, 5) == 0.0

    @pytest.mark.parametrize("seed", range(10))
    def test_random_windows(self, seed):
        s = random_dna(500, seed)
        idx = DNAIndex(s, fm_index=False)
        rng = random.Random(seed)
        for _ in range(50):
            l = rng.randrange(500)
            r = rng.randint(l + 1, 500)
            b = rng.choice("ACGT")
            assert idx.count(b, l, r) == s.count(b, l, r)
            k = rng.randrange(r - l)
            assert idx.kth_smallest(l, r, k) == sorted(s[l:r])[k]

    def test_other_symbols(self):
        idx = DNAIndex("ACGNNT")
        assert idx.count("N", 0, 6) == 2
        assert idx.composition(0, 6)["N"] == 2


class TestFMIndex:

    def test_count_and_locate_small(self):
        s = "ACGTACGTTACG"
        idx = DNAIndex(s, sa_sample=4)
        assert idx.count_pattern("ACG") == 3
        assert idx.locate("ACG") == [0, 4, 9]
        assert idx.count_pattern("TT") == 1 and idx.locate("GTT") == [6]
        assert idx.count_pattern("GGG") == 0 and idx.locate("GGG") == []
        assert idx.count_pattern("X") == 0
        assert idx.count_pattern("") == len(s) + 1

    @pytest.mark.parametrize("sample", [1, 3, 32])
    def test_random_against_brute_force(self, sample):
        s = random_dna(3000, sample)
        idx = DNAIndex(s, sa_sample=sample)
        rng = random.Random(sample)
        pats = [s[i:i + m] for i, m in ((rng.randrange(2990), rng.randint(1, 10))
                                       for _ in range(40))]
        pats += ["".join(rng.choice("ACGT") for _ in range(6)) for _ in range(20)]
        for p in pats:
            occ = positions(s, p)
            assert idx.count_pattern(p) == len(occ)
            assert idx.locate(p) == occ
        assert len(idx.locate("A", limit=5)) == 5

    def test_overlapping_and_kmers(self):
        idx = DNAIndex("AAAAA")
        assert idx.count_pattern("AA") == 4
        spec = DNAIndex("ACGTAC").kmer_spectrum(2)
        assert len(spec) == 16 and spec["AC"] == 2 and spec["CG"] == 1 and spec["GG"] == 0
        assert sum(spec.values()) == 5
        assert idx.pattern_frequencies(["A", "AAA"]) == {"A": 5, "AAA": 3}

    def test_fasta_genome(self):
        genome = read_genome(GENOME)
        assert len(genome) > 10_000 and set(genome) <= set("ACGTN")
        idx = DNAIndex(genome)
        probe = genome[1000:1012]
        assert idx.count_pattern(probe) == len(positions(genome, probe))
        assert 1000 in idx.locate(probe)
        mem = idx.memory_report()
        assert mem["positional_bits_per_base"] < 3                    # ~2.2 bits/base
        assert mem["fm_index_bytes"] < mem["suffix_array_bytes"] / 5

    def test_errors(self):
        with pytest.raises(ValueError):
            DNAIndex("AC$GT")
        with pytest.raises(RuntimeError):
            DNAIndex("ACGT", fm_index=False).count_pattern("A")
