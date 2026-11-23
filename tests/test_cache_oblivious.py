"""Test suite for the cache simulator, cache-oblivious matrix
operations (traversal, transpose, multiplication) and the BFS /
in-order / van Emde Boas search-tree layouts."""

import random

import numpy as np
import pytest

from src.advds.cache_oblivious import LRUCache, StaticSearchTree, count_misses, veb_order
from src.advds.cache_oblivious import matrix_ops as MO
from src.advds.cache_oblivious.layouts import (
    average_blocks, bfs_order, blocks_touched, inorder_order, simulated_misses,
    theoretical_blocks,
)


class TestLRUCache:

    def test_hits_and_misses(self):
        c = LRUCache(cache_bytes=128, block_bytes=64)          # two lines
        assert c.access(0) is False and c.access(8) is True    # same block
        c.access(64)
        c.access(128)                                          # evicts block 0
        assert c.access(0) is False
        assert c.misses == 4 and c.hits == 1
        assert c.miss_rate == pytest.approx(0.8)

    def test_lru_order(self):
        c = LRUCache(cache_bytes=128, block_bytes=64)
        c.run([0, 64, 0, 128])                                 # 64 is least recent
        assert c.access(0) is True and c.access(64) is False

    def test_reset_and_count(self):
        c = LRUCache(256, 64)
        c.run(range(0, 1024, 8))
        assert c.misses == 16
        c.reset(keep_contents=True)
        assert c.hits == c.misses == 0
        assert count_misses(range(0, 1024, 8), 256, 64) == 16

    def test_bad_geometry(self):
        with pytest.raises(ValueError):
            LRUCache(32, 64)


class TestTraversal:

    def test_morton_roundtrip(self):
        for i in range(20):
            for j in range(20):
                assert MO.morton_decode(MO.morton_encode(i, j)) == (i, j)
        assert [MO.morton_encode(i, j) for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)]] == \
            [0, 1, 2, 3]

    @pytest.mark.parametrize("rows, cols", [(1, 1), (4, 4), (5, 3), (8, 13), (16, 16)])
    def test_recursive_traversal_visits_every_cell_once(self, rows, cols):
        cells = list(MO.recursive_traversal(rows, cols))
        assert sorted(cells) == [(i, j) for i in range(rows) for j in range(cols)]

    def test_z_order_for_powers_of_two(self):
        cells = list(MO.recursive_traversal(4))
        assert [MO.morton_encode(i, j) for i, j in cells] == list(range(16))

    def test_recursive_traversal_beats_column_major(self):
        n = 128
        col = count_misses(MO.traversal_trace(MO.column_major(n), n), 4096, 64)
        rec = count_misses(MO.traversal_trace(MO.recursive_traversal(n), n), 4096, 64)
        row = count_misses(MO.traversal_trace(MO.row_major(n), n), 4096, 64)
        assert row == rec == n * n // 8 < col


class TestTranspose:

    @pytest.mark.parametrize("n", [1, 2, 7, 16, 33])
    def test_list_versions(self, n):
        A = np.arange(n * n, dtype=float).reshape(n, n)
        assert np.array_equal(MO.transpose_naive_lists(A.tolist()), A.T)
        assert np.array_equal(MO.transpose_recursive_lists(A.tolist(), base=4), A.T)

    @pytest.mark.parametrize("shape", [(64, 64), (100, 37), (1, 5)])
    def test_numpy_versions(self, shape):
        A = np.random.default_rng(0).random(shape)
        assert np.array_equal(MO.transpose_tiled_numpy(A, base=16), A.T)
        if shape[0] == shape[1]:
            assert np.array_equal(MO.transpose_naive_numpy(A), A.T)

    def test_traces_touch_same_addresses(self):
        n = 32
        assert sorted(MO.transpose_naive_trace(n)) == sorted(MO.transpose_recursive_trace(n))

    def test_recursive_transpose_reaches_ideal_misses(self):
        n, B = 256, 64
        ideal = 2 * n * n * MO.ELEM // B
        naive = count_misses(MO.transpose_naive_trace(n), 8192, B)
        rec = count_misses(MO.transpose_recursive_trace(n), 8192, B)
        assert rec == ideal and naive >= 4 * ideal

    def test_square_required(self):
        with pytest.raises(ValueError):
            MO.transpose_naive_lists([[1, 2, 3], [4, 5, 6]])


class TestMatmul:

    @pytest.mark.parametrize("n", [1, 3, 8, 17])
    def test_all_versions_match_numpy(self, n):
        rng = np.random.default_rng(n)
        A, B = rng.random((n, n)), rng.random((n, n))
        ref = A @ B
        for order in ("ijk", "ikj"):
            assert np.allclose(MO.matmul_naive_lists(A.tolist(), B.tolist(), order), ref)
        assert np.allclose(MO.matmul_recursive_lists(A.tolist(), B.tolist(), base=4), ref)
        assert np.allclose(MO.matmul_tiled_numpy(A, B, base=4), ref)

    def test_recursive_trace_reads_same_cells(self):
        n = 16
        assert set(MO.matmul_naive_trace(n)) == set(MO.matmul_recursive_trace(n))

    def test_recursive_matmul_has_fewer_misses(self):
        n = 64
        naive = count_misses(MO.matmul_naive_trace(n), 8192, 64)
        rec = count_misses(MO.matmul_recursive_trace(n), 8192, 64)
        assert rec * 4 < naive

    def test_errors(self):
        with pytest.raises(ValueError):
            MO.matmul_naive_lists([[1]], [[1, 2], [3, 4]])
        with pytest.raises(ValueError):
            MO.matmul_naive_lists([[1]], [[1]], order="jki")


class TestLayouts:

    @pytest.mark.parametrize("h", range(1, 9))
    def test_orders_are_permutations(self, h):
        nodes = list(range(1, 1 << h))
        for order in (veb_order(h), inorder_order(h), bfs_order(h)):
            assert sorted(order) == nodes

    def test_veb_small(self):
        # top ⌈h/2⌉ levels first, then each bottom subtree laid out recursively
        assert veb_order(3) == [1, 2, 3, 4, 5, 6, 7]
        assert veb_order(4) == [1, 2, 3, 4, 8, 9, 5, 10, 11, 6, 12, 13, 7, 14, 15]
        # height 5: top subtree of height 3 (nodes 1–7), then height-2 bottoms
        assert veb_order(5)[:10] == [1, 2, 3, 4, 5, 6, 7, 8, 16, 17]
        assert inorder_order(3) == [4, 2, 5, 1, 6, 3, 7]

    @pytest.mark.parametrize("layout", ["bfs", "inorder", "veb"])
    def test_search_finds_every_key(self, layout):
        keys = list(range(0, 254, 2))                          # 127 keys, h = 7
        t = StaticSearchTree(keys, layout)
        assert sorted(x for x in t.array) == keys
        for k in keys:
            found, path = t.search(k)
            assert found and t.array[path[-1]] == k and len(path) <= 7
        assert not t.search(3)[0] and 5 not in t

    def test_veb_touches_fewer_blocks(self):
        h = 16
        n = (1 << h) - 1
        rng = random.Random(0)
        qs = [rng.randrange(n) for _ in range(500)]
        blocks = {lay: average_blocks(StaticSearchTree(range(n), lay), qs, 16)
                  for lay in ("bfs", "inorder", "veb")}
        assert blocks["veb"] < 0.6 * blocks["bfs"]
        assert blocks["veb"] < 0.6 * blocks["inorder"]
        sims = {lay: simulated_misses(StaticSearchTree(range(n), lay), qs, 4096, 64)
                for lay in ("bfs", "veb")}
        assert sims["veb"]["misses"] < sims["bfs"]["misses"]

    def test_helpers(self):
        assert blocks_touched([0, 1, 15, 16, 40], 16) == 3
        th = theoretical_blocks(2 ** 20 - 1, 16)
        assert th["veb"] < th["bfs"] == th["inorder"]

    def test_bad_input(self):
        with pytest.raises(ValueError):
            StaticSearchTree(range(10), "veb")                 # not 2^h − 1 keys
        with pytest.raises(ValueError):
            StaticSearchTree(range(7), "random")
