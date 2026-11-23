"""Test suite for the balanced (level-wise) wavelet tree, the
Huffman-shaped wavelet tree, and the entropy helper."""

import math
import random
from collections import Counter

import pytest

from src.advds.succinct import HuffmanWaveletTree, WaveletTree, entropy_h0
from src.advds.succinct.wavelet_tree import huffman_codes


def brute_quantile(seq, l, r, k):
    return sorted(seq[l:r])[k]


class TestWaveletTree:

    def test_dna_example(self):
        s = "ACGTTGCAAC"
        wt = WaveletTree.from_sequence(s)
        assert [wt.access(i) for i in range(len(s))] == list(s)
        assert wt.rank("A", 10) == 3 and wt.count("C", 1, 8) == 2
        assert wt.frequency("T") == 2
        assert wt.select("A", 3) == 8
        assert wt.quantile(0, 4, 0) == "A" and wt.quantile(0, 4, 3) == "T"
        assert wt.range_frequencies(0, 4) == {"A": 1, "C": 1, "G": 1, "T": 1}
        assert wt.range_count(0, 10, "C", "T") == 5           # C and G
        assert wt.rank("N", 5) == 0                            # absent symbol

    @pytest.mark.parametrize("seed", range(30))
    def test_random_integers_against_brute_force(self, seed):
        rng = random.Random(seed)
        sigma = rng.choice([1, 2, 3, 5, 8, 13, 64])
        n = rng.randint(1, 200)
        seq = [rng.randrange(sigma) for _ in range(n)]
        wt = WaveletTree(seq, sigma)
        assert [wt.access(i) for i in range(n)] == seq
        for _ in range(40):
            c = rng.randrange(sigma)
            i = rng.randint(0, n)
            assert wt.rank(c, i) == seq[:i].count(c)
            occ = [p for p, x in enumerate(seq) if x == c]
            if occ:
                k = rng.randint(1, len(occ))
                assert wt.select(c, k) == occ[k - 1]
            l = rng.randrange(n)
            r = rng.randint(l + 1, n)
            k = rng.randrange(r - l)
            assert wt.quantile(l, r, k) == brute_quantile(seq, l, r, k)
            lo, hi = sorted((rng.randrange(sigma + 1), rng.randrange(sigma + 1)))
            assert wt.range_count(l, r, lo, hi) == sum(lo <= x < hi for x in seq[l:r])
            assert wt.range_frequencies(l, r) == dict(Counter(seq[l:r]))

    def test_open_range_count(self):
        wt = WaveletTree([0, 5, 2, 7, 3], 8)
        assert wt.range_count(0, 5, None, 3) == 2
        assert wt.range_count(0, 5, 3, None) == 3
        assert wt.range_count(0, 5) == 5

    def test_size(self):
        wt = WaveletTree.from_sequence("ACGT" * 1000)
        assert wt.bits_total() == 2 * 4000                    # ⌈log₂ 4⌉ bits / symbol
        assert 2.0 < wt.bits_per_symbol() < 2.5               # + rank directories

    def test_errors(self):
        wt = WaveletTree([0, 1, 1], 2)
        with pytest.raises(IndexError):
            wt.access(3)
        with pytest.raises(ValueError):
            wt.select(0, 2)
        with pytest.raises(IndexError):
            wt.quantile(0, 2, 2)
        with pytest.raises(ValueError):
            WaveletTree([0, 4], 3)
        with pytest.raises(ValueError):
            WaveletTree([-1])


class TestHuffmanWaveletTree:

    def test_codes_are_prefix_free_and_optimal_shape(self):
        freq = {"a": 45, "b": 13, "c": 12, "d": 16, "e": 9, "f": 5}
        codes = huffman_codes(freq)
        words = sorted(codes.values())
        assert not any(b.startswith(a) for a, b in zip(words, words[1:]))
        assert sum(freq[s] * len(c) for s, c in codes.items()) == 224   # CLRS example

    @pytest.mark.parametrize("seed", range(20))
    def test_random_against_brute_force(self, seed):
        rng = random.Random(seed)
        alphabet = "etaoinshrdlu"[: rng.randint(1, 12)]
        weights = [2 ** -i for i in range(len(alphabet))]
        seq = rng.choices(alphabet, weights, k=rng.randint(1, 300))
        h = HuffmanWaveletTree(seq)
        assert h.decode() == seq
        for _ in range(30):
            c = rng.choice(alphabet)
            i = rng.randint(0, len(seq))
            assert h.rank(c, i) == seq[:i].count(c)
            occ = [p for p, x in enumerate(seq) if x == c]
            if occ:
                k = rng.randint(1, len(occ))
                assert h.select(c, k) == occ[k - 1]

    def test_compresses_to_entropy(self):
        rng = random.Random(3)
        seq = rng.choices("abcdefgh", [50, 20, 10, 8, 5, 4, 2, 1], k=20_000)
        h = HuffmanWaveletTree(seq)
        h0 = entropy_h0(seq)
        assert h0 <= h.bits_per_symbol() < h0 + 1             # Huffman bound
        assert h.bits_per_symbol() < WaveletTree.from_sequence(seq).bits_total() / len(seq)

    def test_single_symbol(self):
        h = HuffmanWaveletTree("aaaa")
        assert h.decode() == list("aaaa") and h.rank("a", 3) == 3


def test_entropy_h0():
    assert entropy_h0("aaaa") == 0
    assert entropy_h0("abab") == pytest.approx(1.0)
    assert entropy_h0("ACGT" * 10) == pytest.approx(2.0)
    assert entropy_h0("aab") == pytest.approx(-(2 / 3) * math.log2(2 / 3) - (1 / 3) * math.log2(1 / 3))
