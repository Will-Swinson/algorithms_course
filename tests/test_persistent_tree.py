"""Test suite for the persistent segment tree (path copying, every
version queryable, diffs) and the Merkle PersistentArray."""

import math
import random

import pytest

from src.advds.trees import PersistentArray, PersistentSegmentTree


class TestPersistentSegmentTree:

    def test_versions_are_independent(self):
        t = PersistentSegmentTree([5, 3, 8, 1])
        v1 = t.set(0, 2, 0, "zero a[2]")
        v2 = t.range_add(v1, 0, 4, 10, "add 10")
        v3 = t.set(0, 0, 100)                          # branch from version 0
        assert t.values(0) == [5, 3, 8, 1]
        assert t.values(v1) == [5, 3, 0, 1]
        assert t.values(v2) == [15, 13, 10, 11]
        assert t.values(v3) == [100, 3, 8, 1]
        assert t.query(v2, 1, 3) == (23, 10, 13)
        assert t.labels[v1] == "zero a[2]" and t.num_versions == 4 and t.latest == v3

    @pytest.mark.parametrize("seed", range(40))
    def test_random_history_against_lists(self, seed):
        rng = random.Random(seed)
        n = rng.randint(1, 40)
        hist = [[rng.randint(-20, 20) for _ in range(n)]]
        t = PersistentSegmentTree(hist[0])
        for _ in range(60):
            base = rng.randrange(len(hist))
            a = list(hist[base])
            if rng.random() < 0.5:
                i, v = rng.randrange(n), rng.randint(-20, 20)
                a[i] = v
                t.set(base, i, v)
            else:
                l = rng.randrange(n + 1)
                r = rng.randint(l, n)
                d = rng.randint(-5, 5)
                for i in range(l, r):
                    a[i] += d
                t.range_add(base, l, r, d)
            hist.append(a)
        for v, a in enumerate(hist):
            assert t.values(v) == a
            l = rng.randrange(n)
            r = rng.randint(l + 1, n)
            assert t.query(v, l, r) == (sum(a[l:r]), min(a[l:r]), max(a[l:r]))
            assert t.get(v, l) == a[l]

    def test_path_copying_node_counts(self):
        n = 1 << 10
        t = PersistentSegmentTree([0] * n)
        assert t.num_nodes == 2 * n - 1
        before = t.num_nodes
        t.set(0, 123, 1)
        assert t.num_nodes - before == int(math.log2(n)) + 1     # one path
        before = t.num_nodes
        t.range_add(1, 100, 900, 1)
        assert t.num_nodes - before <= 4 * math.log2(n)
        assert t.reachable(2) == 2 * n - 1
        assert t.shared_nodes(0, 1) == 2 * n - 1 - (int(math.log2(n)) + 1)

    def test_stats(self):
        t = PersistentSegmentTree(list(range(64)))
        for k in range(50):
            t.set(t.latest, k, -k)
        s = t.stats()
        assert s["versions"] == 51
        assert s["nodes_per_update"] == 7
        assert s["sharing_ratio"] > 10

    def test_diff(self):
        t = PersistentSegmentTree(list(range(32)))
        v1 = t.set(0, 5, 50)
        v2 = t.set(v1, 20, 200)
        assert t.diff(0, v2) == [(5, 5, 50), (20, 20, 200)]
        assert t.diff(v1, v1) == []
        v3 = t.range_add(v2, 8, 12, 1)
        assert [i for i, _, _ in t.diff(v2, v3)] == [8, 9, 10, 11]
        # untouched subtrees are skipped, so the walk is much smaller than 2n
        t.diff(0, v1)
        assert t.diff_visits < 2 * 32

    def test_errors(self):
        t = PersistentSegmentTree([1, 2, 3])
        with pytest.raises(IndexError):
            t.values(1)
        with pytest.raises(IndexError):
            t.set(0, 3, 1)
        with pytest.raises(IndexError):
            t.query(0, 2, 4)
        with pytest.raises(ValueError):
            PersistentSegmentTree([])


class TestPersistentArray:

    def test_set_get_versions(self):
        pa = PersistentArray(8)
        r0 = pa.empty_root()
        r1 = pa.set(r0, 3, "x")
        r2 = pa.set(r1, 5, "y")
        assert pa.get(r0, 3) is None
        assert pa.get(r1, 3) == "x" and pa.get(r1, 5) is None
        assert list(pa.items(r2)) == [(3, "x"), (5, "y")]

    def test_equal_contents_equal_hashes(self):
        pa = PersistentArray(16)
        a = pa.set(pa.set(pa.empty_root(), 1, "p"), 9, "q")
        b = pa.set(pa.set(pa.empty_root(), 9, "q"), 1, "p")
        assert a.hash == b.hash
        assert pa.set(a, 1, None).hash == pa.set(pa.empty_root(), 9, "q").hash

    def test_diff_prunes_equal_subtrees(self):
        pa = PersistentArray(1024)
        root = pa.empty_root()
        for i in range(1024):
            root = pa.set(root, i, i)
        changed = pa.set(root, 700, -1)
        out, visits = pa.diff(root, changed)
        assert out == [(700, 700, -1)]
        assert visits <= 2 * 10 + 1                     # one path, plus siblings

    def test_grow_and_lift(self):
        pa = PersistentArray(2)
        old = pa.set(pa.set(pa.empty_root(), 0, "a"), 1, "b")
        old_height = pa.height
        new = pa.grow(old)
        new = pa.set(new, 3, "d")
        assert pa.capacity == 4
        assert list(pa.items(new)) == [(0, "a"), (1, "b"), (3, "d")]
        lifted = pa.lift(old, old_height)               # old root at the new height
        assert list(pa.items(lifted)) == [(0, "a"), (1, "b")]
        assert pa.diff(lifted, new)[0] == [(3, None, "d")]

    def test_errors(self):
        pa = PersistentArray(4)
        with pytest.raises(IndexError):
            pa.set(pa.empty_root(), 4, 1)
        with pytest.raises(IndexError):
            pa.get(pa.empty_root(), -1)
        with pytest.raises(ValueError):
            PersistentArray(0)
