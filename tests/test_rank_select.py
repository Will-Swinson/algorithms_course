"""Test suite for the packed bit vector and the constant-time rank /
select directory (superblocks, blocks, lookup tables, select samples)."""

import random

import numpy as np
import pytest

from src.advds.succinct import BitVector, RankSelect
from src.advds.succinct.rank_select import (
    BLOCK, SUPERBLOCK, naive_rank1, naive_select1, popcount64, select_in_word,
)


class TestBitVector:

    def test_constructors_agree(self):
        bits = "1011001110001"
        a = BitVector.from_bits(bits)
        b = BitVector.from_positions(len(bits), [i for i, c in enumerate(bits) if c == "1"])
        c = BitVector.from_numpy(np.array([int(x) for x in bits], dtype=np.uint8))
        assert a == b == c
        assert str(a) == bits and a.to_list() == [int(x) for x in bits]
        assert a.count() == 7 and len(a) == 13

    def test_set_and_get(self):
        bv = BitVector(130)
        bv.set(0)
        bv.set(64)
        bv.set(129)
        bv.set(64, 0)
        assert [i for i, b in enumerate(bv) if b] == [0, 129]
        with pytest.raises(IndexError):
            bv[130]

    def test_packed_size(self):
        assert BitVector(1000).nbytes() == 8 * 16       # ⌈1000/64⌉ words


class TestHelpers:

    def test_popcount_and_select_in_word(self):
        rng = random.Random(0)
        for _ in range(200):
            w = rng.getrandbits(64)
            assert popcount64(w) == bin(w).count("1")
            ones = [i for i in range(64) if w >> i & 1]
            for r, pos in enumerate(ones, start=1):       # r is 1-based
                assert select_in_word(w, r) == pos
        with pytest.raises(ValueError):
            select_in_word(0b101, 3)


class TestRankSelect:

    @pytest.mark.parametrize("n", [0, 1, 63, 64, 65, BLOCK, BLOCK + 1, SUPERBLOCK,
                                   SUPERBLOCK + 1, 3 * SUPERBLOCK, 3 * SUPERBLOCK + 37])
    @pytest.mark.parametrize("density", [0.0, 0.03, 0.5, 0.97, 1.0])
    def test_exhaustive_against_prefix_sums(self, n, density):
        rng = np.random.default_rng(n * 7 + int(density * 100))
        bits = (rng.random(n) < density).astype(np.uint8)
        rs = RankSelect(BitVector.from_numpy(bits))
        prefix = np.concatenate(([0], np.cumsum(bits)))
        assert [rs.rank1(i) for i in range(n + 1)] == prefix.tolist()
        assert all(rs.rank0(i) == i - prefix[i] for i in range(0, n + 1, 7))
        ones, zeros = np.flatnonzero(bits), np.flatnonzero(bits == 0)
        assert [rs.select1(k) for k in range(1, len(ones) + 1)] == ones.tolist()
        assert [rs.select0(k) for k in range(1, len(zeros) + 1)] == zeros.tolist()
        assert rs.ones == len(ones) and rs.zeros == len(zeros)

    def test_inverse_relations(self):
        rng = np.random.default_rng(5)
        bits = (rng.random(50_000) < 0.3).astype(np.uint8)
        rs = RankSelect(BitVector.from_numpy(bits))
        for k in rng.integers(1, rs.ones + 1, 300):
            p = rs.select1(int(k))
            assert rs.access(p) == 1 and rs.rank1(p) == k - 1 and rs.rank1(p + 1) == k
        for k in rng.integers(1, rs.zeros + 1, 300):
            p = rs.select0(int(k))
            assert rs.access(p) == 0 and rs.rank0(p + 1) == k

    def test_generic_and_naive(self):
        bv = BitVector.from_bits("0110100111")
        rs = RankSelect(bv)
        assert rs.rank(1, 5) == 3 and rs.rank(0, 5) == 2
        assert rs.select(1, 4) == 7 and rs.select(0, 3) == 5
        assert naive_rank1(bv, 5) == 3 and naive_select1(bv, 4) == 7

    def test_overhead_is_small(self):
        bits = np.random.default_rng(1).integers(0, 2, 1 << 20, dtype=np.uint8)
        rs = RankSelect(BitVector.from_numpy(bits))
        assert 0.05 < rs.overhead() < 0.15             # ~9.4 % of n bits

    def test_errors(self):
        rs = RankSelect(BitVector.from_bits("101"))
        with pytest.raises(IndexError):
            rs.rank1(4)
        with pytest.raises(ValueError):
            rs.select1(3)
        with pytest.raises(ValueError):
            rs.select0(2)
