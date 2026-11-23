"""
Week 13 benchmark: advanced data structures — range-query trees,
persistence, succinct rank/select and wavelet trees, cache-oblivious
algorithms and layouts, and the three applications.

Every structure's answers are checked against a plain list / brute
force on the same operations, and the CSV records the check, so speed
is never reported for a wrong answer.

1. Range-query trees: build, point update, range sum and range add for
   a plain list, a prefix-sum array, the iterative segment tree, the
   lazy segment tree, the Fenwick tree (and its range-update variant)
   and the persistent segment tree; n = 2^10 … 2^17.
2. Persistence: new nodes per update vs log₂ n, total nodes vs full
   copies over many versions, query cost on old vs new versions, and
   tracemalloc memory of each tree.
3. Succinct: rank₁ / select₁ time with the two-level directory vs a
   linear scan, directory overhead; wavelet-tree size (balanced and
   Huffman-shaped) against the zero-order entropy H₀ for DNA, English
   and a skewed (Zipf) alphabet, plus access / rank / quantile times.
4. Cache-oblivious: simulated LRU misses for naive vs recursive
   transpose and matrix multiplication across n and block size,
   wall-clock numpy transpose (naive strided copy vs recursive tiles),
   and blocks touched per search for BFS / in-order / vEB layouts.
5. Applications: VCS storage sharing and Merkle-diff work vs files
   changed; DNA index build time, memory per base and query times.

Outputs (benchmarks/results/):
    advds_trees.png             build / update / query / range-add time
    advds_persistence.png       node sharing, version growth, memory
    advds_succinct.png          rank/select, overhead, compression, queries
    advds_cache_oblivious.png   simulated misses, block size, layouts
    advds_applications.png      VCS storage and diff, DNA index
    advds_memory_footprint.png  bytes per element of every structure
    advds_examples.png          lazy segment tree, persistent DAG, history
    advds_comparison_table.csv  one row per configuration

Usage:
    python benchmarks/week13_advds_benchmark.py          # ~1 min
    python benchmarks/week13_advds_benchmark.py --quick  # ~20 s
"""
import argparse
import csv
import gc
import glob
import math
import os
import random
import sys
import time
from typing import Callable, Dict, List, Sequence

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

from src.advds.applications import DNAIndex, Repository
from src.advds.applications.dna_index import read_genome
from src.advds.cache_oblivious import matrix_ops as MO
from src.advds.cache_oblivious.cache_sim import count_misses
from src.advds.cache_oblivious.layouts import (
    LAYOUTS, StaticSearchTree, average_blocks, simulated_misses, theoretical_blocks,
)
from src.advds.succinct import (
    BitVector, HuffmanWaveletTree, RankSelect, WaveletTree, entropy_h0,
)
from src.advds.succinct.rank_select import naive_rank1, naive_select1
from src.advds.trees import (
    FenwickTree, LazySegmentTree, PersistentSegmentTree, RangeFenwick, SegmentTree,
)
from src.advds.visualization import (
    plot_history_graph, plot_persistent_dag, plot_segment_tree,
)
from src.utils.timer import peak_memory, time_call

RESULTS_DIR = os.path.join(PROJECT_ROOT, "benchmarks", "results")
CSV_NAME = "advds_comparison_table.csv"
SEED = 13
GENOME_PATH = os.path.join(PROJECT_ROOT, "examples", "string_inputs", "sample_genome.fasta")

FIELDS = ["experiment", "method", "n", "parameter", "mean_time_s", "value",
          "value2", "valid", "note"]

COLORS = {"list": "#7f7f7f", "prefix-sum array": "#bcbd22",
          "segment tree": "#1f77b4", "lazy segment tree": "#ff7f0e",
          "Fenwick tree": "#2ca02c", "range Fenwick": "#17becf",
          "persistent segment tree": "#9467bd",
          "naive": "#d62728", "recursive": "#1f77b4", "ideal": "#2ca02c",
          "bfs": "#d62728", "inorder": "#ff7f0e", "veb": "#1f77b4",
          "rank/select directory": "#1f77b4", "linear scan": "#d62728",
          "naive ikj": "#ff7f0e", "numpy .T.copy()": "#2ca02c",
          "Merkle diff": "#9467bd", "snapshot walk + compare": "#7f7f7f",
          "wavelet count": "#1f77b4", "str.count scan": "#7f7f7f",
          "median base": "#ff7f0e", "count_pattern (m = 12)": "#9467bd",
          "scan (m = 12)": "#bcbd22",
          "FM-index backward search": "#9467bd", "scan (str.find loop)": "#7f7f7f"}
DASHED = {"naive ikj"}


def make_row(**kw) -> Dict:
    row = {f: "" for f in FIELDS}
    row.update(kw)
    return row


def timed(func: Callable[[], object], min_time: float = 0.03, repeats: int = 3) -> float:
    """Seconds per call: best of `repeats` averaged measurements, with
    the garbage collector paused so a collection triggered by earlier
    allocations (the persistent tree allocates many nodes) or a
    scheduler hiccup does not land in one data point."""
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        return min(time_call(func, min_time=min_time, max_runs=50) for _ in range(repeats))
    finally:
        if enabled:
            gc.enable()


# ----------------------------------------------------------------------
# 1. range-query trees
# ----------------------------------------------------------------------
class _ListRQ:
    """Plain list: O(1) update, O(n) range sum / range add."""

    def __init__(self, data):
        self.a = list(data)

    def update(self, i, v):
        self.a[i] = v

    def range_sum(self, l, r):
        return sum(self.a[l:r])

    def range_add(self, l, r, d):
        a = self.a
        for i in range(l, r):
            a[i] += d


class _PrefixRQ:
    """Prefix-sum array: O(1) range sum, O(n) update."""

    def __init__(self, data):
        self.a = list(data)
        self.p = [0]
        for x in self.a:
            self.p.append(self.p[-1] + x)

    def update(self, i, v):
        d = v - self.a[i]
        self.a[i] = v
        p = self.p
        for j in range(i + 1, len(p)):
            p[j] += d

    def range_sum(self, l, r):
        return self.p[r] - self.p[l]


class _SegRQ:
    def __init__(self, data):
        self.t = SegmentTree(data, "sum")

    def update(self, i, v):
        self.t.update(i, v)

    def range_sum(self, l, r):
        return self.t.query(l, r)


class _LazyRQ:
    def __init__(self, data):
        self.t = LazySegmentTree(data)

    def update(self, i, v):
        self.t.update(i, v)

    def range_sum(self, l, r):
        return self.t.range_sum(l, r)

    def range_add(self, l, r, d):
        self.t.range_add(l, r, d)


class _FenwickRQ:
    def __init__(self, data):
        self.t = FenwickTree(data)

    def update(self, i, v):
        self.t.set(i, v)

    def range_sum(self, l, r):
        return self.t.range_sum(l, r)


class _RangeFenwickRQ:
    def __init__(self, data):
        self.t = RangeFenwick(data)

    def update(self, i, v):
        self.t.add(i, v - self.t[i])

    def range_sum(self, l, r):
        return self.t.range_sum(l, r)

    def range_add(self, l, r, d):
        self.t.range_add(l, r, d)


class _PersistentRQ:
    def __init__(self, data):
        self.t = PersistentSegmentTree(data)
        self.v = 0

    def update(self, i, v):
        self.v = self.t.set(self.v, i, v)

    def range_sum(self, l, r):
        return self.t.range_sum(self.v, l, r)

    def range_add(self, l, r, d):
        self.v = self.t.range_add(self.v, l, r, d)


RQ_METHODS = {"list": _ListRQ, "prefix-sum array": _PrefixRQ,
              "segment tree": _SegRQ, "lazy segment tree": _LazyRQ,
              "Fenwick tree": _FenwickRQ, "range Fenwick": _RangeFenwickRQ,
              "persistent segment tree": _PersistentRQ}


def _ops(n: int, count: int, rng: random.Random):
    ups = [(rng.randrange(n), rng.randint(-1000, 1000)) for _ in range(count)]
    qs = []
    for _ in range(count):
        a, b = rng.randrange(n + 1), rng.randrange(n + 1)
        qs.append((min(a, b), max(a, b)))
    adds = [(l, r, rng.randint(-50, 50)) for l, r in qs]
    return ups, qs, adds


def _check_structure(cls, n: int, rng: random.Random) -> bool:
    """Interleave updates, range adds and queries against a list."""
    data = [rng.randint(-100, 100) for _ in range(n)]
    ref, s = list(data), cls(data)
    for _ in range(200):
        op = rng.random()
        l, r = sorted((rng.randrange(n + 1), rng.randrange(n + 1)))
        if op < 0.35:
            i, v = rng.randrange(n), rng.randint(-100, 100)
            ref[i] = v
            s.update(i, v)
        elif op < 0.6 and hasattr(s, "range_add"):
            d = rng.randint(-9, 9)
            for i in range(l, r):
                ref[i] += d
            s.range_add(l, r, d)
        elif s.range_sum(l, r) != sum(ref[l:r]):
            return False
    return True


def bench_trees(exponents: Sequence[int] = range(10, 18), ops: int = 300,
                naive_max: int = 1 << 15) -> List[Dict]:
    rng = random.Random(SEED)
    valid = {name: _check_structure(cls, 97, rng) for name, cls in RQ_METHODS.items()}
    rows = []
    for e in exponents:
        n = 1 << e
        data = [rng.randint(-1000, 1000) for _ in range(n)]
        ups, qs, adds = _ops(n, ops, rng)
        for name, cls in RQ_METHODS.items():
            slow_update = name == "prefix-sum array"
            slow_query = name == "list"
            if (slow_update or slow_query) and n > naive_max:
                continue
            build = timed(lambda: cls(data))
            s = cls(data)
            k = 30 if slow_update else ops
            t_up = timed(lambda: [s.update(i, v) for i, v in ups[:k]]) / k
            k = 30 if slow_query else ops
            t_q = timed(lambda: [s.range_sum(l, r) for l, r in qs[:k]]) / k
            rows.append(make_row(experiment="tree_build", method=name, n=n,
                                 mean_time_s=build, valid=valid[name]))
            rows.append(make_row(experiment="tree_update", method=name, n=n,
                                 mean_time_s=t_up, valid=valid[name]))
            rows.append(make_row(experiment="tree_query", method=name, n=n,
                                 mean_time_s=t_q, valid=valid[name]))
            if hasattr(s, "range_add"):
                k = 30 if name == "list" else ops
                t_add = timed(lambda: [s.range_add(l, r, d) for l, r, d in adds[:k]]) / k
                rows.append(make_row(experiment="tree_range_add", method=name, n=n,
                                     mean_time_s=t_add, valid=valid[name]))
    return rows


def bench_minmax(n: int = 1 << 14, ops: int = 300) -> List[Dict]:
    """Range min / max (which Fenwick cannot answer) for each tree."""
    rng = random.Random(SEED + 1)
    data = [rng.randint(-10 ** 6, 10 ** 6) for _ in range(n)]
    _, qs, _ = _ops(n, ops, rng)
    qs = [(l, r) for l, r in qs if r > l]
    seg_min, seg_max = SegmentTree(data, "min"), SegmentTree(data, "max")
    lazy, pers = LazySegmentTree(data), PersistentSegmentTree(data)
    ok = all(seg_min.query(l, r) == min(data[l:r]) == lazy.range_min(l, r)
             == pers.range_min(0, l, r) and seg_max.query(l, r) == max(data[l:r])
             == lazy.range_max(l, r) == pers.range_max(0, l, r) for l, r in qs[:100])
    cases = {"list": lambda l, r: min(data[l:r]),
             "segment tree": seg_min.query,
             "lazy segment tree": lazy.range_min,
             "persistent segment tree": lambda l, r: pers.range_min(0, l, r)}
    rows = []
    for name, f in cases.items():
        t = timed(lambda: [f(l, r) for l, r in qs]) / len(qs)
        rows.append(make_row(experiment="range_min", method=name, n=n, mean_time_s=t,
                             valid=ok))
    return rows


# ----------------------------------------------------------------------
# 2. persistence
# ----------------------------------------------------------------------
def bench_persistent_nodes(exponents: Sequence[int] = range(4, 18), updates: int = 200
                           ) -> List[Dict]:
    """New nodes per point update and per range add vs log₂ n."""
    rng = random.Random(SEED + 2)
    rows = []
    for e in exponents:
        n = 1 << e
        t = PersistentSegmentTree([0] * n)
        base = t.num_nodes
        for _ in range(updates):
            t.set(t.latest, rng.randrange(n), rng.randint(0, 9))
        per_set = (t.num_nodes - base) / updates
        base = t.num_nodes
        for _ in range(updates):
            l, r = sorted((rng.randrange(n + 1), rng.randrange(n + 1)))
            t.range_add(t.latest, l, r, 1)
        per_add = (t.num_nodes - base) / updates
        rows.append(make_row(experiment="persistent_nodes", method="point set", n=n,
                             value=per_set, value2=e + 1, valid=per_set <= e + 1))
        rows.append(make_row(experiment="persistent_nodes", method="range add", n=n,
                             value=per_add, value2=4 * e, valid=per_add <= 4 * (e + 1)))
    return rows


def bench_persistent_growth(n: int = 1 << 12, versions: int = 2000, step: int = 200
                            ) -> List[Dict]:
    """Total stored nodes as versions accumulate, vs full copies; and
    query time on the oldest vs the newest version."""
    rng = random.Random(SEED + 3)
    data = [rng.randint(0, 100) for _ in range(n)]
    t = PersistentSegmentTree(data)
    original, cur = list(data), list(data)
    rows = []
    for v in range(1, versions + 1):
        i, x = rng.randrange(n), rng.randint(0, 100)
        t.set(v - 1, i, x)
        cur[i] = x
        if v % step == 0:
            s = t.stats()
            rows.append(make_row(experiment="persistent_growth", method="persistent",
                                 n=n, parameter=v, value=s["nodes"],
                                 value2=s["nodes_if_copied"], valid=True))
    qs = [tuple(sorted((rng.randrange(n + 1), rng.randrange(n + 1)))) for _ in range(300)]
    ok = all(t.range_sum(0, l, r) == sum(original[l:r]) for l, r in qs[:50]) and \
        all(t.range_sum(t.latest, l, r) == sum(cur[l:r]) for l, r in qs[:50])
    lazy = LazySegmentTree(cur)
    for label, f in (("persistent, version 0", lambda l, r: t.range_sum(0, l, r)),
                     ("persistent, latest", lambda l, r: t.range_sum(t.latest, l, r)),
                     ("lazy segment tree (current only)", lazy.range_sum)):
        tq = timed(lambda: [f(l, r) for l, r in qs]) / len(qs)
        rows.append(make_row(experiment="persistent_query", method=label, n=n,
                             parameter=versions, mean_time_s=tq, valid=ok))
    return rows


def bench_memory(n: int = 1 << 14) -> List[Dict]:
    """tracemalloc peak while building each structure on n integers,
    plus the model size (cells × 8 bytes)."""
    rng = random.Random(SEED + 4)
    data = [rng.randint(-1000, 1000) for _ in range(n)]
    bits = np.random.default_rng(SEED).integers(0, 2, n, dtype=np.uint8)
    dna = "".join(rng.choice("ACGT") for _ in range(n))
    cases = {
        "Python list": (lambda: list(data), 8 * n),
        "Fenwick tree": (lambda: FenwickTree(data), 8 * (n + 1)),
        "segment tree": (lambda: SegmentTree(data), 8 * 2 * n),
        "lazy segment tree": (lambda: LazySegmentTree(data), 8 * 5 * 4 * n),
        "persistent segment tree": (lambda: PersistentSegmentTree(data), 8 * 5 * (2 * n - 1)),
        "bit vector + rank/select": (lambda: RankSelect(BitVector.from_numpy(bits)),
                                     None),
        "wavelet tree (DNA, σ=4)": (lambda: WaveletTree.from_sequence(dna, "ACGT"), None),
    }
    rows = []
    for name, (build, model) in cases.items():
        peak, obj = peak_memory(build)
        if model is None:
            model = obj.bv.nbytes() + obj.nbytes() if isinstance(obj, RankSelect) \
                else obj.nbytes()
        rows.append(make_row(experiment="memory", method=name, n=n,
                             value=peak / n, value2=model / n, valid=True,
                             note="value = tracemalloc bytes/elem, value2 = model bytes/elem"))
    return rows


# ----------------------------------------------------------------------
# 3. succinct
# ----------------------------------------------------------------------
def bench_rank_select(exponents: Sequence[int] = range(12, 24, 2), queries: int = 2000,
                      naive_max: int = 1 << 18) -> List[Dict]:
    rng = np.random.default_rng(SEED)
    rows = []
    for e in exponents:
        n = 1 << e
        bits = (rng.random(n) < 0.5).astype(np.uint8)
        bv = BitVector.from_numpy(bits)
        start = time.perf_counter()
        rs = RankSelect(bv)
        build = time.perf_counter() - start
        prefix = np.concatenate(([0], np.cumsum(bits)))
        ones = np.flatnonzero(bits)
        iq = rng.integers(0, n + 1, queries).tolist()
        kq = rng.integers(1, len(ones) + 1, queries).tolist()
        ok = all(rs.rank1(i) == prefix[i] for i in iq[:500]) and \
            all(rs.select1(k) == ones[k - 1] for k in kq[:500])
        t_rank = timed(lambda: [rs.rank1(i) for i in iq]) / queries
        t_sel = timed(lambda: [rs.select1(k) for k in kq]) / queries
        common = dict(n=n, valid=ok)
        rows.append(make_row(experiment="rank", method="rank/select directory",
                             mean_time_s=t_rank, **common))
        rows.append(make_row(experiment="select", method="rank/select directory",
                             mean_time_s=t_sel, **common))
        rows.append(make_row(experiment="rs_overhead", method="rank/select directory",
                             value=rs.overhead(), value2=build, **common))
        if n <= naive_max:
            few = 20
            ok_n = all(naive_rank1(bv, i) == prefix[i] for i in iq[:few]) and \
                all(naive_select1(bv, k) == ones[k - 1] for k in kq[:few])
            t_nr = timed(lambda: [naive_rank1(bv, i) for i in iq[:few]]) / few
            t_ns = timed(lambda: [naive_select1(bv, k) for k in kq[:few]]) / few
            rows.append(make_row(experiment="rank", method="linear scan", n=n,
                                 mean_time_s=t_nr, valid=ok_n))
            rows.append(make_row(experiment="select", method="linear scan", n=n,
                                 mean_time_s=t_ns, valid=ok_n))
    return rows


def _english_text(limit: int) -> str:
    parts = []
    for path in sorted(glob.glob(os.path.join(PROJECT_ROOT, "analysis", "*.md"))):
        with open(path, encoding="utf-8") as fh:
            parts.append(fh.read())
    text = "\n".join(parts)
    text = "".join(ch for ch in text if ch.isascii())
    return (text * (limit // max(len(text), 1) + 1))[:limit]


def _datasets(n: int) -> Dict[str, list]:
    rng = np.random.default_rng(SEED)
    genome = read_genome(GENOME_PATH)
    dna = (genome * (n // len(genome) + 1))[:n]
    ranks = np.arange(1, 65)
    p = 1.0 / ranks ** 1.2
    zipf = rng.choice(64, size=n, p=p / p.sum()).tolist()
    return {"DNA (σ=4)": list(dna), "English text": list(_english_text(n)),
            "Zipf, σ=64": zipf}


def bench_wavelet(n: int = 1 << 16, queries: int = 500) -> List[Dict]:
    rng = random.Random(SEED + 5)
    rows = []
    for name, seq in _datasets(n).items():
        alphabet = sorted(set(seq))
        sigma = len(alphabet)
        start = time.perf_counter()
        wt = WaveletTree.from_sequence(seq, alphabet)
        build = time.perf_counter() - start
        start = time.perf_counter()
        hwt = HuffmanWaveletTree(seq)
        build_h = time.perf_counter() - start
        h0 = entropy_h0(seq)
        pos = [rng.randrange(n) for _ in range(queries)]
        syms = [seq[rng.randrange(n)] for _ in range(queries)]
        wins = [tuple(sorted((rng.randrange(n), rng.randrange(n) + 1))) for _ in range(queries)]
        wins = [(l, r) for l, r in wins if r > l]
        ok = all(wt.access(i) == seq[i] == hwt.access(i) for i in pos[:100]) and \
            all(wt.rank(c, i) == seq[:i].count(c) == hwt.rank(c, i)
                for c, i in zip(syms[:30], pos[:30])) and \
            all(wt.quantile(l, r, (r - l) // 2) == sorted(seq[l:r])[(r - l) // 2]
                for l, r in wins[:30])
        common = dict(n=n, parameter=sigma, valid=ok)
        rows.append(make_row(experiment="compression", method=name, value=h0,
                             value2=math.ceil(math.log2(sigma)), note="H0 vs ⌈log σ⌉",
                             **common))
        rows.append(make_row(experiment="wavelet_size", method=name,
                             value=wt.bits_total() / n, value2=wt.bits_per_symbol(),
                             mean_time_s=build, note="balanced: payload, with directories",
                             **common))
        rows.append(make_row(experiment="huffman_size", method=name,
                             value=hwt.bits_per_symbol(), value2=8 * hwt.nbytes() / n,
                             mean_time_s=build_h, note="Huffman: payload, with directories",
                             **common))
        for op, f in (("access", lambda: [wt.access(i) for i in pos]),
                      ("rank", lambda: [wt.rank(c, i) for c, i in zip(syms, pos)]),
                      ("quantile", lambda: [wt.quantile(l, r, (r - l) // 2)
                                            for l, r in wins]),
                      ("range_count", lambda: [wt.range_count(l, r, alphabet[0],
                                                              alphabet[sigma // 2])
                                               for l, r in wins])):
            k = len(wins) if op in ("quantile", "range_count") else queries
            rows.append(make_row(experiment="wavelet_query", method=name, note=op,
                                 mean_time_s=timed(f) / k, **common))
        rows.append(make_row(experiment="wavelet_query", method=name, note="huffman access",
                             mean_time_s=timed(lambda: [hwt.access(i) for i in pos]) / queries,
                             **common))
    return rows


# ----------------------------------------------------------------------
# 4. cache-oblivious
# ----------------------------------------------------------------------
def bench_transpose_misses(sizes=(32, 64, 128, 256, 512), cache_bytes: int = 8192,
                           block_bytes: int = 64) -> List[Dict]:
    rows = []
    for n in sizes:
        ideal = 2 * n * n * MO.ELEM // block_bytes
        A = np.arange(n * n, dtype=float).reshape(n, n)
        ok = np.array_equal(MO.transpose_recursive_lists(A.tolist()), A.T) if n <= 128 \
            else np.array_equal(MO.transpose_tiled_numpy(A, 16), A.T)
        for method, trace in (("naive", MO.transpose_naive_trace(n)),
                              ("recursive", MO.transpose_recursive_trace(n))):
            m = count_misses(trace, cache_bytes, block_bytes)
            rows.append(make_row(experiment="transpose_misses", method=method, n=n,
                                 parameter=block_bytes, value=m, value2=ideal, valid=ok))
    return rows


def bench_matmul_misses(sizes=(16, 32, 64, 96), cache_bytes: int = 8192,
                        block_bytes: int = 64) -> List[Dict]:
    rows = []
    for n in sizes:
        A = np.random.default_rng(SEED).random((n, n))
        ok = np.allclose(MO.matmul_recursive_lists(A.tolist(), A.tolist()), A @ A) \
            if n <= 64 else True
        for method, trace in (("naive", MO.matmul_naive_trace(n, "ijk")),
                              ("naive ikj", MO.matmul_naive_trace(n, "ikj")),
                              ("recursive", MO.matmul_recursive_trace(n))):
            m = count_misses(trace, cache_bytes, block_bytes)
            rows.append(make_row(experiment="matmul_misses", method=method, n=n,
                                 parameter=block_bytes, value=m,
                                 value2=n ** 3 / (block_bytes / MO.ELEM *
                                                  math.sqrt(cache_bytes / MO.ELEM)),
                                 valid=ok, note="value2 = n³/(B√M) bound"))
    return rows


def bench_block_sizes(n: int = 256, blocks=(16, 32, 64, 128, 256),
                      cache_bytes: int = 16384) -> List[Dict]:
    """The same recursive code is near-ideal for every block size."""
    rows = []
    for b in blocks:
        ideal = 2 * n * n * MO.ELEM // b
        for method, trace_fn in (("naive", lambda: MO.transpose_naive_trace(n)),
                                 ("recursive", lambda: MO.transpose_recursive_trace(n))):
            m = count_misses(trace_fn(), cache_bytes, b)
            rows.append(make_row(experiment="block_size", method=method, n=n, parameter=b,
                                 value=m, value2=ideal, valid=True))
    return rows


def bench_transpose_wall(sizes=(512, 1024, 2048, 4096)) -> List[Dict]:
    rows = []
    for n in sizes:
        A = np.random.default_rng(SEED).random((n, n))
        ok = np.array_equal(MO.transpose_tiled_numpy(A), A.T) and \
            np.array_equal(MO.transpose_naive_numpy(A), A.T)
        for method, f in (("naive", lambda: MO.transpose_naive_numpy(A)),
                          ("recursive", lambda: MO.transpose_tiled_numpy(A, 64)),
                          ("numpy .T.copy()", lambda: A.T.copy())):
            rows.append(make_row(experiment="transpose_wall", method=method, n=n,
                                 mean_time_s=timed(f, 0.1), valid=ok))
    return rows


def bench_matmul_wall(sizes=(32, 64, 96, 128)) -> List[Dict]:
    rows = []
    for n in sizes:
        A = np.random.default_rng(SEED).random((n, n))
        L = A.tolist()
        ok = np.allclose(MO.matmul_recursive_lists(L, L), A @ A) and \
            np.allclose(MO.matmul_naive_lists(L, L), A @ A)
        for method, f in (("naive", lambda: MO.matmul_naive_lists(L, L, "ijk")),
                          ("naive ikj", lambda: MO.matmul_naive_lists(L, L, "ikj")),
                          ("recursive", lambda: MO.matmul_recursive_lists(L, L))):
            rows.append(make_row(experiment="matmul_wall", method=method, n=n,
                                 mean_time_s=timed(f, 0.1), valid=ok))
    return rows


def bench_layouts(heights=range(8, 21, 2), block_elems: int = 16, queries: int = 2000,
                  blocks=(4, 8, 16, 32, 64, 128), fixed_height: int = 18) -> List[Dict]:
    rng = random.Random(SEED + 6)
    rows = []
    for h in heights:
        n = (1 << h) - 1
        keys = list(range(0, 2 * n, 2))
        qs = [rng.choice(keys) for _ in range(queries)]
        theory = theoretical_blocks(n, block_elems)
        for layout in LAYOUTS:
            t = StaticSearchTree(keys, layout)
            ok = all(t.search(q)[0] for q in qs[:200]) and not t.search(1)[0]
            rows.append(make_row(experiment="layout_blocks", method=layout, n=n,
                                 parameter=block_elems,
                                 value=average_blocks(t, qs, block_elems),
                                 value2=theory[layout], valid=ok))
            if h == heights[-1] or h == fixed_height:
                sim = simulated_misses(t, qs, cache_bytes=32 * 1024, block_bytes=64)
                rows.append(make_row(experiment="layout_lru", method=layout, n=n,
                                     parameter=64, value=sim["per_search"],
                                     value2=sim["miss_rate"], valid=ok))
    n = (1 << fixed_height) - 1
    keys = list(range(n))
    qs = [rng.randrange(n) for _ in range(queries)]
    trees = {layout: StaticSearchTree(keys, layout) for layout in LAYOUTS}
    for b in blocks:
        for layout, t in trees.items():
            rows.append(make_row(experiment="layout_block_size", method=layout, n=n,
                                 parameter=b, value=average_blocks(t, qs, b),
                                 value2=theoretical_blocks(n, b)[layout], valid=True))
    return rows


# ----------------------------------------------------------------------
# 5. applications
# ----------------------------------------------------------------------
def bench_vcs(files: int = 1000, commits: int = 100, edits_per_commit: int = 5,
              diff_sizes=(1, 4, 16, 64, 256)) -> List[Dict]:
    rng = random.Random(SEED + 7)
    repo = Repository()
    contents = {f"src/file_{i:04d}.txt": f"line {i}\n" for i in range(files)}
    for path, text in contents.items():
        repo.write(path, text)
    repo.commit("initial import")
    paths = list(contents)
    rows = []
    start = time.perf_counter()
    for c in range(1, commits):
        for path in rng.sample(paths, edits_per_commit):
            contents[path] += f"edit {c}\n"
            repo.write(path, contents[path])
        repo.commit(f"commit {c}")
        if c % max(1, commits // 5) == 0 or c == commits - 1:
            s = repo.storage_stats()
            rows.append(make_row(experiment="vcs_storage", method="Merkle tree",
                                 n=files, parameter=s["commits"],
                                 value=s["distinct_tree_nodes"], value2=s["nodes_if_copied"],
                                 valid=repo.files() == contents))
    commit_time = (time.perf_counter() - start) / (commits - 1)
    rows.append(make_row(experiment="vcs_commit", method="write + commit", n=files,
                         parameter=edits_per_commit, mean_time_s=commit_time, valid=True))
    head = repo.head_commit
    for k in diff_sizes:
        repo.branch(f"d{k}", at=head)
        repo.checkout(f"d{k}")
        changed = rng.sample(paths, k)
        for p in changed:
            repo.write(p, contents[p] + "diff\n")
        new = repo.commit(f"change {k}")
        changes = repo.diff(head, new, patches=False)
        ok = sorted(ch.path for ch in changes) == sorted(changed)
        visits = repo.last_diff_visits
        t_merkle = timed(lambda: repo.diff(head, new, patches=False))
        def full_compare():
            a, b = repo.files(head), repo.files(new)
            return [p for p in b if a.get(p) != b[p]]
        t_full = timed(full_compare)
        rows.append(make_row(experiment="vcs_diff", method="Merkle diff", n=files,
                             parameter=k, mean_time_s=t_merkle, value=visits, valid=ok))
        rows.append(make_row(experiment="vcs_diff", method="snapshot walk + compare",
                             n=files, parameter=k, mean_time_s=t_full,
                             value=2 * files, valid=ok))
        repo.checkout("main")
    return rows


def bench_dna(lengths=(25_000, 100_000, 400_000), queries: int = 200,
              pattern_lengths=(2, 4, 8, 16, 32, 64)) -> List[Dict]:
    rng = random.Random(SEED + 8)
    genome = read_genome(GENOME_PATH)
    rows = []
    for n in lengths:
        seq = (genome * (n // len(genome) + 1))[:n]
        # mutate the repeats so the sequence is not perfectly periodic
        seq = list(seq)
        for i in rng.sample(range(n), n // 20):
            seq[i] = rng.choice("ACGT")
        seq = "".join(seq)
        start = time.perf_counter()
        idx = DNAIndex(seq)
        build = time.perf_counter() - start
        mem = idx.memory_report()
        wins = [tuple(sorted((rng.randrange(n), rng.randrange(n) + 1))) for _ in range(queries)]
        ok = all(idx.count("G", l, r) == seq.count("G", l, r) for l, r in wins[:30])
        rows.append(make_row(experiment="dna_build", method="DNA index", n=n,
                             mean_time_s=build, valid=ok))
        for label, key in (("plain string (1 B/base)", "plain_string_bytes"),
                           ("2-bit packed", "two_bit_packed_bytes"),
                           ("positional wavelet tree", "positional_wavelet_bytes"),
                           ("FM-index (BWT wavelet + samples)", "fm_index_bytes"),
                           ("suffix array (int64)", "suffix_array_bytes")):
            rows.append(make_row(experiment="dna_memory", method=label, n=n,
                                 value=8 * mem[key] / n, valid=True))
        t_count = timed(lambda: [idx.count("A", l, r) for l, r in wins]) / len(wins)
        t_scan = timed(lambda: [seq.count("A", l, r) for l, r in wins[:50]]) / 50
        t_kth = timed(lambda: [idx.median_base(l, r) for l, r in wins]) / len(wins)
        rows.append(make_row(experiment="dna_query", method="wavelet count", n=n,
                             mean_time_s=t_count, valid=ok))
        rows.append(make_row(experiment="dna_query", method="str.count scan", n=n,
                             mean_time_s=t_scan, valid=ok))
        rows.append(make_row(experiment="dna_query", method="median base", n=n,
                             mean_time_s=t_kth, valid=ok))
        pats = [seq[s:s + 12] for s in rng.sample(range(n - 12), 20)]
        ok_p = all(idx.count_pattern(p) == _overlapping(seq, p) for p in pats[:5])
        rows.append(make_row(experiment="dna_query", method="count_pattern (m = 12)", n=n,
                             mean_time_s=timed(lambda: [idx.count_pattern(p) for p in pats]) / 20,
                             valid=ok_p))
        rows.append(make_row(experiment="dna_query", method="scan (m = 12)", n=n,
                             mean_time_s=timed(lambda: [_overlapping(seq, p) for p in pats[:5]]) / 5,
                             valid=ok_p))
        if n == lengths[-1]:
            for m in pattern_lengths:
                pats = []
                for _ in range(20):
                    s = rng.randrange(n - m)
                    pats.append(seq[s:s + m])
                ok_p = all(idx.count_pattern(p) == _overlapping(seq, p) for p in pats[:5])
                t_fm = timed(lambda: [idx.count_pattern(p) for p in pats]) / len(pats)
                t_bf = timed(lambda: [_overlapping(seq, p) for p in pats[:5]]) / 5
                rows.append(make_row(experiment="dna_pattern", method="FM-index backward search",
                                     n=n, parameter=m, mean_time_s=t_fm, valid=ok_p))
                rows.append(make_row(experiment="dna_pattern", method="scan (str.find loop)",
                                     n=n, parameter=m, mean_time_s=t_bf, valid=ok_p))
            loc = [seq[s:s + 12] for s in rng.sample(range(n - 12), 10)]
            ok_l = all(idx.locate(p) == _positions(seq, p) for p in loc[:3])
            occ = sum(idx.count_pattern(p) for p in loc) / len(loc)
            rows.append(make_row(experiment="dna_locate", method="FM-index locate", n=n,
                                 parameter=12,
                                 mean_time_s=timed(lambda: [idx.locate(p) for p in loc]) / 10,
                                 value=occ, valid=ok_l))
    return rows


def _positions(s: str, p: str) -> List[int]:
    out, i = [], s.find(p)
    while i != -1:
        out.append(i)
        i = s.find(p, i + 1)
    return out


def _overlapping(s: str, p: str) -> int:
    return len(_positions(s, p))


# ----------------------------------------------------------------------
# plots
# ----------------------------------------------------------------------
def _series(rows, experiment, key="n", value="mean_time_s", **match):
    out: Dict[str, list] = {}
    for r in rows:
        if r["experiment"] != experiment or r[value] == "" or \
                any(r[k] != v for k, v in match.items()):
            continue
        out.setdefault(r["method"], []).append((r[key], r[value]))
    return {m: ([p[0] for p in sorted(v)], [p[1] for p in sorted(v)]) for m, v in out.items()}


def _lines(ax, series, title, xlabel, ylabel, logx=True, logy=True, refs=None,
           base2=True):
    for label, (xs, ys) in series.items():
        ax.plot(xs, ys, marker="x" if label in DASHED else "o", ms=5, label=label,
                color=COLORS.get(label), ls="--" if label in DASHED else "-")
    for label, (xs, ys) in (refs or {}).items():
        color = next((c for k, c in COLORS.items() if label.endswith(" " + k)), "gray")
        ax.plot(xs, ys, ":", color=color, alpha=0.8, label=label)
    if logx:
        ax.set_xscale("log", base=2 if base2 else 10)
        if not base2:
            ticks = sorted({x for xs, _ in series.values() for x in xs})
            if 0 < len(ticks) <= 8:
                ax.set_xticks(ticks)
                ax.set_xticklabels([f"{t:,}" for t in ticks])
                ax.minorticks_off()
    if logy:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", alpha=0.3)
    if series:
        ax.legend(fontsize=8)


def _save(fig, path, title):
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_trees(rows, results_dir: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    us = lambda s: {k: (x, [v * 1e6 for v in y]) for k, (x, y) in s.items()}
    _lines(axes[0, 0], _series(rows, "tree_build"), "Build time", "n", "seconds")
    _lines(axes[0, 1], us(_series(rows, "tree_update")), "Point update", "n", "µs / op")
    _lines(axes[0, 2], us(_series(rows, "tree_query")), "Range sum query", "n", "µs / op")
    _lines(axes[1, 0], us(_series(rows, "tree_range_add")), "Range add a[l:r] += d", "n",
           "µs / op")
    # per-op cost of a 50/50 update/query workload
    up, q = _series(rows, "tree_update"), _series(rows, "tree_query")
    mixed = {m: (up[m][0], [(a + b) * 5e5 for a, b in zip(up[m][1], q[m][1])])
             for m in up if m in q}
    _lines(axes[1, 1], mixed, "Mixed workload (½ update, ½ query)", "n", "µs / op")
    rm = [r for r in rows if r["experiment"] == "range_min"]
    ax = axes[1, 2]
    ax.barh([r["method"] for r in rm], [r["mean_time_s"] * 1e6 for r in rm],
            color=[COLORS.get(r["method"], "#888") for r in rm])
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    for i, r in enumerate(rm):
        ax.text(r["mean_time_s"] * 1e6, i, f" {r['mean_time_s'] * 1e6:.2f}", va="center",
                fontsize=8)
    ax.set_xlabel("µs / query")
    ax.set_title(f"Range min, n = {rm[0]['n'] if rm else ''} (Fenwick cannot)")
    ax.grid(True, axis="x", alpha=0.3)
    _save(fig, os.path.join(results_dir, "advds_trees.png"),
          "Range-query trees: segment vs Fenwick vs persistent")


def plot_persistence(rows, results_dir: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    nodes = _series(rows, "persistent_nodes", value="value")
    refs = {}
    if "point set" in nodes:
        xs = nodes["point set"][0]
        refs["log₂ n + 1 (one root-to-leaf path)"] = (xs, [math.log2(x) + 1 for x in xs])
        refs["4 log₂ n (two boundary paths)"] = (xs, [4 * math.log2(x) for x in xs])
    _lines(axes[0, 0], nodes, "New nodes per update", "n", "nodes", logy=False, refs=refs)
    g = [r for r in rows if r["experiment"] == "persistent_growth"]
    ax = axes[0, 1]
    if g:
        ax.plot([r["parameter"] for r in g], [r["value"] for r in g], "o-",
                label="persistent (path copying)", color=COLORS["persistent segment tree"])
        ax.plot([r["parameter"] for r in g], [r["value2"] for r in g], "s--",
                label="full copy per version", color="#7f7f7f")
        ax.set_yscale("log")
        ax.set_title(f"Stored nodes vs versions (n = {g[0]['n']})")
        ax.set_xlabel("versions")
        ax.set_ylabel("tree nodes")
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.3)
    pq = [r for r in rows if r["experiment"] == "persistent_query"]
    ax = axes[1, 0]
    ax.barh([r["method"] for r in pq], [r["mean_time_s"] * 1e6 for r in pq],
            color=["#9467bd", "#c5b0d5", "#ff7f0e"][:len(pq)])
    ax.set_xlabel("µs / range-sum query")
    ax.set_title("Querying old vs new versions")
    ax.grid(True, axis="x", alpha=0.3)
    mem = [r for r in rows if r["experiment"] == "memory"]
    ax = axes[1, 1]
    y = np.arange(len(mem))
    ax.barh(y - 0.2, [r["value"] for r in mem], 0.4, label="peak while building (tracemalloc)",
            color="#1f77b4")
    ax.barh(y + 0.2, [r["value2"] for r in mem], 0.4, label="compact model (8 B cells)",
            color="#aec7e8")
    ax.set_yticks(y)
    ax.set_yticklabels([r["method"] for r in mem], fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("bytes per element")
    ax.set_title(f"Memory footprint, n = {mem[0]['n'] if mem else ''}")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, axis="x", alpha=0.3)
    _save(fig, os.path.join(results_dir, "advds_persistence.png"),
          "Persistent segment tree: sharing and overhead")


def plot_succinct(rows, results_dir: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    us = lambda s: {k: (x, [v * 1e6 for v in y]) for k, (x, y) in s.items()}
    rank = us(_series(rows, "rank"))
    sel = us(_series(rows, "select"))
    both = {f"rank₁, {k}": v for k, v in rank.items()}
    both.update({f"select₁, {k}": v for k, v in sel.items()})
    ax = axes[0, 0]
    for label, (xs, ys) in both.items():
        ax.plot(xs, ys, marker="o" if "rank" in label else "s", ms=4,
                ls="-" if "directory" in label else ":", label=label,
                color="#1f77b4" if "directory" in label else "#d62728")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title("rank / select: directory vs linear scan")
    ax.set_xlabel("bits n")
    ax.set_ylabel("µs / query")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    ov = [r for r in rows if r["experiment"] == "rs_overhead"]
    ax = axes[0, 1]
    ax.plot([r["n"] for r in ov], [100 * r["value"] for r in ov], "o-", color="#1f77b4",
            label="directory overhead (% of n)")
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, 20)
    ax.set_ylabel("% of n bits")
    ax.set_xlabel("bits n")
    ax2 = ax.twinx()
    ax2.plot([r["n"] for r in ov], [r["value2"] for r in ov], "s--", color="#ff7f0e",
             label="build time (s)")
    ax2.set_yscale("log")
    ax2.set_ylabel("build seconds")
    ax.set_title("Directory space and build time")
    lines = ax.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)
    comp = {r["method"]: r for r in rows if r["experiment"] == "compression"}
    bal = {r["method"]: r for r in rows if r["experiment"] == "wavelet_size"}
    huf = {r["method"]: r for r in rows if r["experiment"] == "huffman_size"}
    names = list(comp)
    ax = axes[1, 0]
    x = np.arange(len(names))
    bars = [("H₀ (entropy bound)", [comp[k]["value"] for k in names], "#2ca02c"),
            ("Huffman WT payload", [huf[k]["value"] for k in names], "#98df8a"),
            ("Huffman WT + directories", [huf[k]["value2"] for k in names], "#17becf"),
            ("balanced WT payload", [bal[k]["value"] for k in names], "#aec7e8"),
            ("balanced WT + directories", [bal[k]["value2"] for k in names], "#1f77b4"),
            ("plain (8 bits)", [8] * len(names), "#7f7f7f")]
    w = 0.13
    for j, (label, vals, color) in enumerate(bars):
        ax.bar(x + (j - 2.5) * w, vals, w, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("bits per symbol")
    ax.set_title("Wavelet-tree compression vs H₀")
    ax.set_ylim(0, 11)
    ax.legend(fontsize=7, ncol=3, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)
    wq = [r for r in rows if r["experiment"] == "wavelet_query"]
    ops = list(dict.fromkeys(r["note"] for r in wq))
    ax = axes[1, 1]
    for j, name in enumerate(names):
        vals = [next((r["mean_time_s"] * 1e6 for r in wq
                      if r["method"] == name and r["note"] == op), 0) for op in ops]
        ax.bar(np.arange(len(ops)) + (j - 1) * 0.27, vals, 0.27, label=name)
    ax.set_xticks(np.arange(len(ops)))
    ax.set_xticklabels(ops)
    ax.set_ylabel("µs / query")
    ax.set_title("Wavelet-tree query time (O(log σ) rank steps)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    _save(fig, os.path.join(results_dir, "advds_succinct.png"),
          "Succinct structures: rank/select and wavelet trees")


def plot_cache(rows, results_dir: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    tm = _series(rows, "transpose_misses", value="value")
    ideal = _series(rows, "transpose_misses", value="value2", method="naive")
    refs = {"ideal 2n²·8/B": ideal["naive"]} if "naive" in ideal else {}
    _lines(axes[0, 0], tm, "Transpose: simulated misses (M=8 KB, B=64 B)", "n",
           "cache misses", refs=refs)
    mm = _series(rows, "matmul_misses", value="value")
    bound = _series(rows, "matmul_misses", value="value2", method="recursive")
    refs = {"n³/(B√M)": bound["recursive"]} if "recursive" in bound else {}
    _lines(axes[0, 1], mm, "Matrix multiply: simulated misses (ijk = ikj under LRU)", "n",
           "cache misses", refs=refs, base2=False)
    bs = _series(rows, "block_size", key="parameter", value="value")
    ib = _series(rows, "block_size", key="parameter", value="value2", method="naive")
    refs = {"ideal 2n²·8/B": ib["naive"]} if "naive" in ib else {}
    n_bs = next((r["n"] for r in rows if r["experiment"] == "block_size"), "")
    _lines(axes[0, 2], bs, f"Transpose n={n_bs}: misses vs block size (M=16 KB)",
           "block bytes B", "cache misses", refs=refs)
    tw = {k: (x, [v * 1e3 for v in y]) for k, (x, y) in
          _series(rows, "transpose_wall").items()}
    _lines(axes[1, 0], tw, "Transpose wall time (numpy, real cache)", "n", "ms")
    lb = _series(rows, "layout_blocks", value="value")
    lt = _series(rows, "layout_blocks", value="value2")
    refs = {f"theory {k}": v for k, v in lt.items() if k in ("bfs", "veb")}
    B = next((r["parameter"] for r in rows if r["experiment"] == "layout_blocks"), "")
    _lines(axes[1, 1], lb, f"Search tree: blocks per search (B = {B} keys)", "keys n",
           "blocks touched", logy=False, refs=refs)
    lbs = _series(rows, "layout_block_size", key="parameter", value="value")
    nb = next((r["n"] for r in rows if r["experiment"] == "layout_block_size"), "")
    _lines(axes[1, 2], lbs, f"Blocks per search vs B (n = {nb})", "block size B (keys)",
           "blocks touched", logy=False)
    _save(fig, os.path.join(results_dir, "advds_cache_oblivious.png"),
          "Cache-oblivious algorithms and layouts")


def plot_applications(rows, results_dir: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    st = [r for r in rows if r["experiment"] == "vcs_storage"]
    ax = axes[0, 0]
    if st:
        ax.plot([r["parameter"] for r in st], [r["value"] for r in st], "o-",
                label="distinct Merkle nodes", color="#9467bd")
        ax.plot([r["parameter"] for r in st], [r["value2"] for r in st], "s--",
                label="full tree per commit", color="#7f7f7f")
        ax.set_yscale("log")
        ax.set_xlabel("commits")
        ax.set_ylabel("tree nodes")
        ax.set_title(f"VCS storage, {st[0]['n']} files, 5 edits / commit")
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.3)
    dt = {k: (x, [v * 1e3 for v in y]) for k, (x, y) in
          _series(rows, "vcs_diff", key="parameter").items()}
    _lines(axes[0, 1], dt, "VCS diff time vs files changed", "files changed", "ms",
           base2=False)
    dv = _series(rows, "vcs_diff", key="parameter", value="value")
    _lines(axes[0, 2], dv, "Diff work: nodes / entries compared", "files changed",
           "nodes visited", base2=False)
    mem = [r for r in rows if r["experiment"] == "dna_memory"]
    big = max((r["n"] for r in mem), default=0)
    mem = [r for r in mem if r["n"] == big]
    ax = axes[1, 0]
    ax.barh([r["method"] for r in mem], [r["value"] for r in mem],
            color=["#7f7f7f", "#bcbd22", "#1f77b4", "#9467bd", "#d62728"][:len(mem)])
    for i, r in enumerate(mem):
        ax.text(r["value"], i, f" {r['value']:.2f}", va="center", fontsize=8)
    ax.set_xlim(0, max((r["value"] for r in mem), default=1) * 1.15)
    ax.set_xlabel("bits per base")
    ax.set_title(f"DNA index memory, {big:,} bases")
    ax.grid(True, axis="x", alpha=0.3)
    dq = {k: (x, [v * 1e6 for v in y]) for k, (x, y) in _series(rows, "dna_query").items()}
    _lines(axes[1, 1], dq, "DNA queries vs genome length", "genome length", "µs / query",
           base2=False)
    dp = {k: (x, [v * 1e6 for v in y]) for k, (x, y) in
          _series(rows, "dna_pattern", key="parameter").items()}
    _lines(axes[1, 2], dp, f"Pattern count, {big:,} bases", "pattern length m",
           "µs / pattern")
    _save(fig, os.path.join(results_dir, "advds_applications.png"),
          "Applications: version control and DNA indexing")


def plot_memory_footprint(rows, results_dir: str) -> None:
    """One table-style bar chart: bytes / element across all parts."""
    entries = [(r["method"], r["value2"]) for r in rows if r["experiment"] == "memory"
               and not r["method"].startswith("wavelet tree")]
    for r in rows:
        if r["experiment"] in ("wavelet_size", "huffman_size"):
            kind = "balanced WT" if r["experiment"] == "wavelet_size" else "Huffman WT"
            entries.append((f"{kind}: {r['method']}", r["value2"] / 8))
    dna = [r for r in rows if r["experiment"] == "dna_memory"]
    if dna:
        big = max(r["n"] for r in dna)
        entries += [(f"DNA: {r['method']}", r["value"] / 8) for r in dna if r["n"] == big]
    fig, ax = plt.subplots(figsize=(11, 0.38 * len(entries) + 1.5))
    ax.barh([e[0] for e in entries], [e[1] for e in entries], color="#1f77b4")
    for i, (_, v) in enumerate(entries):
        ax.text(v, i, f" {v:.3g}", va="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("bytes per element (model size: arrays and bit vectors, no Python overhead)")
    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.3)
    ax.set_title("Memory footprint of every structure", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "advds_memory_footprint.png"), dpi=130)
    plt.close(fig)


def plot_examples(results_dir: str) -> None:
    tmp = os.path.join(results_dir, "_tmp_examples")
    os.makedirs(tmp, exist_ok=True)
    t = LazySegmentTree([5, 3, 8, 1, 9, 2, 7, 4])
    t.range_add(2, 6, 10)
    plot_segment_tree(t, "Lazy segment tree after a[2:6] += 10 (orange = pending tag)",
                      save_path=os.path.join(tmp, "seg.png"))
    p = PersistentSegmentTree([5, 3, 8, 1, 9, 2, 7, 4])
    p.set(0, 2, 0, "set a[2] = 0")
    p.range_add(1, 4, 8, 5, "add 5 to [4, 8)")
    plot_persistent_dag(p, save_path=os.path.join(tmp, "dag.png"))
    r = Repository()
    r.write("README", "hello")
    r.commit("init")
    r.write("main.py", "print(1)")
    r.commit("add main")
    r.branch("feature")
    r.checkout("feature")
    r.write("feat.py", "x = 1")
    r.commit("feature work")
    r.write("feat.py", "x = 2")
    r.commit("more feature")
    r.checkout("main")
    r.write("README", "hello world")
    r.commit("edit readme")
    r.merge("feature")
    r.write("main.py", "print(2)")
    r.commit("after merge")
    plot_history_graph(r, "Tiny VCS: commit DAG with a merged branch",
                       save_path=os.path.join(tmp, "hist.png"))
    images = [plt.imread(os.path.join(tmp, f)) for f in ("seg.png", "dag.png", "hist.png")]
    fig, axes = plt.subplots(3, 1, figsize=(14, 16),
                             gridspec_kw={"height_ratios": [1.1, 0.8, 0.7]})
    for ax, img in zip(axes, images):
        ax.imshow(img)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "advds_examples.png"), dpi=110)
    plt.close(fig)
    for f in ("seg.png", "dag.png", "hist.png"):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)


# ----------------------------------------------------------------------
# output
# ----------------------------------------------------------------------
def _fmt(v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (float, np.floating)):
        return f"{v:.6g}"
    return str(v)


def write_csv(rows: List[Dict], path: str) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})


def run(results_dir: str = RESULTS_DIR, quick: bool = False) -> List[Dict]:
    os.makedirs(results_dir, exist_ok=True)
    rows: List[Dict] = []
    print("1. Range-query trees")
    rows += bench_trees(range(10, 16) if quick else range(10, 18),
                        ops=150 if quick else 300)
    rows += bench_minmax(n=1 << 12 if quick else 1 << 14)
    print("2. Persistence")
    rows += bench_persistent_nodes(range(4, 15) if quick else range(4, 18))
    rows += bench_persistent_growth(versions=600 if quick else 2000,
                                    step=100 if quick else 200)
    rows += bench_memory(n=1 << 12 if quick else 1 << 14)
    print("3. Succinct structures")
    rows += bench_rank_select(range(12, 21, 2) if quick else range(12, 25, 2))
    rows += bench_wavelet(n=1 << 14 if quick else 1 << 16)
    print("4. Cache-oblivious")
    rows += bench_transpose_misses((32, 64, 128, 256) if quick else (32, 64, 128, 256, 512))
    rows += bench_matmul_misses((16, 32, 48) if quick else (16, 32, 48, 64, 96))
    rows += bench_block_sizes(n=128 if quick else 256)
    rows += bench_transpose_wall((512, 1024, 2048) if quick else (512, 1024, 2048, 4096))
    rows += bench_matmul_wall((32, 64) if quick else (32, 64, 96, 128))
    rows += bench_layouts(range(8, 17, 2) if quick else range(8, 21, 2),
                          fixed_height=14 if quick else 18)
    print("5. Applications")
    rows += bench_vcs(files=300 if quick else 1000, commits=40 if quick else 100,
                      diff_sizes=(1, 4, 16, 64) if quick else (1, 4, 16, 64, 256))
    rows += bench_dna((25_000, 100_000) if quick else (25_000, 100_000, 400_000))

    path = os.path.join(results_dir, CSV_NAME)
    write_csv(rows, path)
    print(f"\nSaved {path} ({len(rows)} rows)")
    bad = [r for r in rows if r["valid"] is False]
    print(f"Validation: {len(bad)} configuration(s) failed: "
          f"{[(r['experiment'], r['method'], r['n']) for r in bad]}" if bad
          else "Validation: every checked result matched its reference")
    plot_trees(rows, results_dir)
    plot_persistence(rows, results_dir)
    plot_succinct(rows, results_dir)
    plot_cache(rows, results_dir)
    plot_applications(rows, results_dir)
    plot_memory_footprint(rows, results_dir)
    plot_examples(results_dir)
    print(f"Saved plots to {results_dir}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--quick", action="store_true", help="smaller sizes, fewer trials")
    args = parser.parse_args()
    start = time.perf_counter()
    run(quick=args.quick)
    print(f"Total wall time: {(time.perf_counter() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
