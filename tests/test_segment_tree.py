"""Test suite for the iterative segment tree and the lazy-propagation
segment tree (range add / assign, sum / min / max)."""

import math
import random

import pytest

from src.advds.trees import LazySegmentTree, SegmentTree


class TestSegmentTree:

    def test_small_sum(self):
        t = SegmentTree([5, 3, 8, 1, 9, 2])
        assert t.query(0, 6) == 28
        assert t.query(1, 4) == 12
        assert t.query(2, 2) == 0                       # empty range → identity
        t.update(2, 0)
        assert t.query(0, 3) == 8
        assert t.values() == [5, 3, 0, 1, 9, 2]

    @pytest.mark.parametrize("op, ref", [("sum", sum), ("min", min), ("max", max)])
    @pytest.mark.parametrize("seed", range(15))
    def test_random_against_list(self, op, ref, seed):
        rng = random.Random(seed)
        n = rng.randint(1, 70)
        a = [rng.randint(-50, 50) for _ in range(n)]
        t = SegmentTree(a, op)
        for _ in range(150):
            if rng.random() < 0.4:
                i, v = rng.randrange(n), rng.randint(-50, 50)
                a[i] = v
                t.update(i, v)
            else:
                l = rng.randrange(n)
                r = rng.randint(l + 1, n)
                assert t.query(l, r) == ref(a[l:r])
        assert t.values() == a

    def test_custom_combine(self):
        t = SegmentTree([3, 5, 6], combine=math.gcd, identity=0)
        assert t.query(0, 3) == 1
        assert t.query(1, 3) == 1
        t.update(0, 9)
        assert t.query(0, 2) == 1 and t.query(0, 1) == 9
        t2 = SegmentTree([12, 18, 24], combine=math.gcd, identity=0)
        assert t2.query(0, 3) == 6

    def test_non_power_of_two_and_single(self):
        assert SegmentTree([7]).query(0, 1) == 7
        t = SegmentTree(list(range(13)), "max")
        assert t.query(0, 13) == 12 and t.query(3, 5) == 4

    def test_errors(self):
        t = SegmentTree([1, 2, 3])
        with pytest.raises(IndexError):
            t.query(-1, 2)
        with pytest.raises(IndexError):
            t.query(0, 4)
        with pytest.raises(IndexError):
            t.update(3, 1)
        with pytest.raises(ValueError):
            SegmentTree([1], op="product")


class TestLazySegmentTree:

    def test_range_add_and_query(self):
        t = LazySegmentTree([5, 3, 8, 1, 9, 2, 7, 4])
        t.range_add(2, 6, 10)
        assert t.values() == [5, 3, 18, 11, 19, 12, 7, 4]
        assert t.query(0, 8) == (79, 3, 19)
        assert t.range_sum(3, 5) == 30
        assert t.range_min(2, 6) == 11 and t.range_max(0, 3) == 18

    def test_assign_overrides_pending_add(self):
        t = LazySegmentTree([1] * 8)
        t.range_add(0, 8, 5)
        t.range_assign(2, 6, 0)
        t.range_add(3, 8, 1)
        assert t.values() == [6, 6, 0, 1, 1, 1, 7, 7]
        assert t.query(0, 8) == (29, 0, 7)

    def test_lazy_tags_stop_high(self):
        """A range update touches O(log n) nodes, not every leaf."""
        n = 1 << 10
        t = LazySegmentTree([0] * n)
        t.visits = 0
        t.range_add(1, n - 1, 3)
        assert t.visits <= 4 * math.log2(n) + 4
        tagged = [node for node, *_ in t.nodes() if t.add_tag[node]]
        assert 0 < len(tagged) <= 2 * math.log2(n)

    @pytest.mark.parametrize("seed", range(40))
    def test_random_against_list(self, seed):
        rng = random.Random(seed)
        n = rng.randint(1, 60)
        a = [rng.randint(-20, 20) for _ in range(n)]
        t = LazySegmentTree(a)
        for _ in range(200):
            op = rng.random()
            l = rng.randrange(n)
            r = rng.randint(l, n)
            if op < 0.25:
                d = rng.randint(-5, 5)
                t.range_add(l, r, d)
                for i in range(l, r):
                    a[i] += d
            elif op < 0.4:
                v = rng.randint(-20, 20)
                t.range_assign(l, r, v)
                for i in range(l, r):
                    a[i] = v
            elif op < 0.5:
                i, v = rng.randrange(n), rng.randint(-20, 20)
                t.update(i, v)
                a[i] = v
            elif r > l:
                assert t.query(l, r) == (sum(a[l:r]), min(a[l:r]), max(a[l:r]))
        assert t.values() == a

    def test_floats(self):
        t = LazySegmentTree([0.5, 1.5, 2.5])
        t.range_add(0, 3, 0.25)
        assert t.range_sum(0, 3) == pytest.approx(5.25)

    def test_empty_query_and_errors(self):
        t = LazySegmentTree([1, 2, 3])
        assert t.query(1, 1) == (0, math.inf, -math.inf)
        with pytest.raises(IndexError):
            t.range_add(0, 4, 1)
        with pytest.raises(IndexError):
            t[3]

    def test_render_and_nodes(self):
        t = LazySegmentTree([1, 2, 3, 4])
        nodes = t.nodes()
        assert len(nodes) == 7
        assert nodes[0][1:] == (0, 0, 4)                # root: depth 0, [0, 4)
        text = t.render()
        assert "[0,4)" in text and "10" in text
