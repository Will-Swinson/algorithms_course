"""Test suite for the Fenwick tree (point update / prefix sum) and the
two-BIT range-update variant."""

import random

import pytest

from src.advds.trees import FenwickTree, RangeFenwick


class TestFenwickTree:

    def test_basic(self):
        f = FenwickTree([3, 2, -1, 6, 5, 4, -3, 3])
        assert f.prefix_sum(0) == 0
        assert f.prefix_sum(4) == 10
        assert f.range_sum(2, 6) == 14
        f.add(3, 4)
        assert f[3] == 10 and f.range_sum(0, 8) == 23
        f.set(0, 0)
        assert f.values() == [0, 2, -1, 10, 5, 4, -3, 3]

    def test_from_size(self):
        f = FenwickTree(5)
        assert f.values() == [0] * 5
        f.add(4, 7)
        assert f.prefix_sum(5) == 7

    def test_linear_build_matches_incremental(self):
        rng = random.Random(1)
        data = [rng.randint(-100, 100) for _ in range(257)]
        built = FenwickTree(data)
        inc = FenwickTree(len(data))
        for i, x in enumerate(data):
            inc.add(i, x)
        assert built.tree == inc.tree

    @pytest.mark.parametrize("seed", range(30))
    def test_random_against_list(self, seed):
        rng = random.Random(seed)
        n = rng.randint(1, 80)
        a = [rng.randint(-30, 30) for _ in range(n)]
        f = FenwickTree(a)
        for _ in range(200):
            if rng.random() < 0.5:
                i, d = rng.randrange(n), rng.randint(-10, 10)
                a[i] += d
                f.add(i, d)
            else:
                l = rng.randrange(n + 1)
                r = rng.randint(l, n)
                assert f.range_sum(l, r) == sum(a[l:r])
        assert f.values() == a

    def test_find_prefix(self):
        f = FenwickTree([2, 0, 3, 1, 4])
        # smallest count with prefix_sum(count) >= target
        assert f.find_prefix(1) == 1
        assert f.find_prefix(2) == 1
        assert f.find_prefix(3) == 3
        assert f.find_prefix(6) == 4
        assert f.find_prefix(10) == 5
        assert f.find_prefix(11) == 6                   # n + 1: total too small

    def test_find_prefix_random(self):
        rng = random.Random(7)
        a = [rng.randint(0, 5) for _ in range(100)]
        f = FenwickTree(a)
        total = sum(a)
        for target in range(1, total + 1):
            k = f.find_prefix(target)
            assert sum(a[:k]) >= target and sum(a[:k - 1]) < target

    def test_space_is_n(self):
        assert FenwickTree(1000).nbytes() == 8 * 1001

    def test_errors(self):
        f = FenwickTree([1, 2])
        with pytest.raises(IndexError):
            f.add(2, 1)
        with pytest.raises(IndexError):
            f.prefix_sum(3)
        with pytest.raises(IndexError):
            f.range_sum(1, 0)
        with pytest.raises(ValueError):
            FenwickTree(-1)


class TestRangeFenwick:

    def test_range_add_range_sum(self):
        f = RangeFenwick([1, 2, 3, 4, 5])
        f.range_add(1, 4, 10)
        assert f.values() == [1, 12, 13, 14, 5]
        assert f.range_sum(0, 5) == 45
        assert f.range_sum(2, 3) == 13
        f.add(4, -5)
        assert f[4] == 0

    @pytest.mark.parametrize("seed", range(30))
    def test_random_against_list(self, seed):
        rng = random.Random(seed)
        n = rng.randint(1, 60)
        a = [rng.randint(-30, 30) for _ in range(n)]
        f = RangeFenwick(a)
        for _ in range(200):
            l = rng.randrange(n + 1)
            r = rng.randint(l, n)
            if rng.random() < 0.5:
                d = rng.randint(-9, 9)
                f.range_add(l, r, d)
                for i in range(l, r):
                    a[i] += d
            else:
                assert f.range_sum(l, r) == sum(a[l:r])
        assert f.values() == a
