"""
Week 13 demo: advanced data structures.

Run from the project root:

    python examples/week13_demo.py

Sections: (1) segment and Fenwick trees on a stream of updates,
(2) lazy propagation and the tree drawing, (3) a persistent segment
tree — every version still queryable, nodes shared between versions,
(4) bit vector rank/select and wavelet trees on text and DNA,
(5) cache-oblivious transpose, matrix multiply and the van Emde Boas
layout under a simulated cache, (6) the applications — a time-travel
range-query engine, a tiny Git, and a compressed DNA index.
Figures go to a temporary directory (printed at the end).
"""
import os
import random
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.advds.applications import DNAIndex, MergeConflict, RangeQueryEngine, Repository
from src.advds.applications.dna_index import read_genome
from src.advds.cache_oblivious import StaticSearchTree, count_misses
from src.advds.cache_oblivious import matrix_ops as MO
from src.advds.cache_oblivious.layouts import average_blocks
from src.advds.succinct import (
    BitVector, HuffmanWaveletTree, RankSelect, WaveletTree, entropy_h0,
)
from src.advds.trees import (
    FenwickTree, LazySegmentTree, PersistentSegmentTree, SegmentTree,
)
from src.advds.visualization import (
    plot_history_graph, plot_persistent_dag, plot_segment_tree,
)

OUT = tempfile.mkdtemp(prefix="advds_demo_")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENOME = os.path.join(ROOT, "examples", "string_inputs", "sample_genome.fasta")


def header(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def per_op(f, count):
    start = time.perf_counter()
    f()
    return (time.perf_counter() - start) / count * 1e6


def demo_range_trees():
    header("1. Segment tree vs Fenwick tree vs a plain list (n = 100,000)")
    rng = random.Random(0)
    n = 100_000
    data = [rng.randint(-1000, 1000) for _ in range(n)]
    seg, fen, plain = SegmentTree(data), FenwickTree(data), list(data)
    ups = [(rng.randrange(n), rng.randint(-1000, 1000)) for _ in range(2000)]
    qs = [tuple(sorted((rng.randrange(n + 1), rng.randrange(n + 1)))) for _ in range(2000)]

    def seg_run():
        for i, v in ups:
            seg.update(i, v)
        return [seg.query(l, r) for l, r in qs]

    def fen_run():
        for i, v in ups:
            fen.set(i, v)
        return [fen.range_sum(l, r) for l, r in qs]

    def list_run():
        for i, v in ups:
            plain[i] = v
        return [sum(plain[l:r]) for l, r in qs[:200]]

    t_seg, t_fen = per_op(seg_run, 4000), per_op(fen_run, 4000)
    t_list = per_op(list_run, 2200)
    assert [seg.query(l, r) for l, r in qs[:200]] == [sum(plain[l:r]) for l, r in qs[:200]] \
        == [fen.range_sum(l, r) for l, r in qs[:200]]
    print(f"  segment tree  {t_seg:6.2f} µs/op   (2n = {2 * n:,} cells, any associative op)")
    print(f"  Fenwick tree  {t_fen:6.2f} µs/op   (n + 1 = {n + 1:,} cells, sums only)")
    print(f"  plain list    {t_list:6.2f} µs/op   (O(1) update, O(n) sum)")
    print(f"  all three agree on {len(qs[:200])} checked range sums")
    mins = SegmentTree(data, "min")
    print(f"  range min [10, 90000) = {mins.query(10, 90_000)} "
          f"(min of the slice: {min(data[10:90_000])}); a Fenwick tree cannot do this")
    print(f"  Fenwick find_prefix: first prefix of |a| reaching 1,000,000 ends at index "
          f"{FenwickTree([abs(x) for x in data]).find_prefix(1_000_000) - 1}")


def demo_lazy():
    header("2. Lazy propagation: a range update stops high in the tree")
    t = LazySegmentTree([5, 3, 8, 1, 9, 2, 7, 4])
    t.range_add(2, 6, 10)
    print(t.render())
    print(f"  after a[2:6] += 10: values {t.values()}; (sum, min, max) of [0, 8) = {t.query(0, 8)}")
    big = LazySegmentTree([0] * (1 << 16))
    big.visits = 0
    big.range_add(1, (1 << 16) - 1, 1)
    print(f"  on 65,536 elements, adding to 65,534 of them visited {big.visits} nodes")
    plot_segment_tree(t, "a[2:6] += 10 — orange nodes hold pending tags",
                      save_path=os.path.join(OUT, "lazy_segment_tree.png"))


def demo_persistent():
    header("3. Persistent segment tree: every version stays queryable")
    t = PersistentSegmentTree([5, 3, 8, 1, 9, 2, 7, 4])
    v1 = t.set(0, 2, 0, "set a[2] = 0")
    v2 = t.range_add(v1, 4, 8, 5, "add 5 to [4, 8)")
    for v in range(t.num_versions):
        print(f"  v{v} ({t.labels[v] or 'initial':16s}) {t.values(v)}  sum = {t.range_sum(v, 0, 8)}")
    print(f"  diff v0 → v2: {t.diff(0, v2)}")
    plot_persistent_dag(t, save_path=os.path.join(OUT, "persistent_dag.png"))
    n = 1 << 16
    big = PersistentSegmentTree([0] * n)
    rng = random.Random(1)
    for _ in range(5000):
        big.set(big.latest, rng.randrange(n), rng.randint(1, 9))
    s = big.stats()
    print(f"  n = {n:,}, {s['versions']:,} versions: {s['nodes']:,} nodes stored vs "
          f"{s['nodes_if_copied']:,} for full copies ({s['sharing_ratio']:.0f}× less); "
          f"{s['nodes_per_update']:.0f} new nodes per update = log₂ n + 1")
    print(f"  version 0 still sums to {big.range_sum(0, 0, n)}, the latest to "
          f"{big.range_sum(big.latest, 0, n):,}")


def demo_succinct():
    header("4. Succinct structures: rank/select and wavelet trees")
    bits = np.random.default_rng(2).integers(0, 2, 10_000_000, dtype=np.uint8)
    start = time.perf_counter()
    rs = RankSelect(BitVector.from_numpy(bits))
    build = time.perf_counter() - start
    i, k = 7_654_321, 3_000_000
    print(f"  10M random bits: directory built in {build:.2f} s, overhead "
          f"{100 * rs.overhead():.1f}% of n")
    print(f"  rank1({i:,}) = {rs.rank1(i):,} (numpy: {int(bits[:i].sum()):,});  "
          f"select1({k:,}) = {rs.select1(k):,}")
    qs = np.random.default_rng(3).integers(0, len(bits), 20_000).tolist()
    print(f"  {per_op(lambda: [rs.rank1(q) for q in qs], len(qs)):.2f} µs per rank1, "
          f"independent of n (superblock + block + 16-bit table lookups)")

    text = open(os.path.join(ROOT, "analysis", "week12_report.md"), encoding="utf-8").read()
    text = "".join(ch for ch in text if ch.isascii())
    wt = WaveletTree.from_sequence(text)
    hwt = HuffmanWaveletTree(text)
    print(f"  Week 12 report as text ({len(text):,} chars, σ = {len(wt.alphabet)}): "
          f"H0 = {entropy_h0(text):.2f} bits/char")
    print(f"    balanced wavelet tree {wt.bits_total() / len(text):.2f} bits/char payload, "
          f"Huffman-shaped {hwt.bits_per_symbol():.2f} (8 bits uncompressed)")
    mid = len(text) // 2
    print(f"    'e' occurs {wt.count('e', 0, mid):,} times in the first half; "
          f"the 500th 'e' is at position {wt.select('e', 500):,}")
    print(f"    median character of text[1000:1100] = {wt.quantile(1000, 1100, 50)!r}; "
          f"characters in ['a', 'n') there: {wt.range_count(1000, 1100, 'a', 'n')}")


def demo_cache():
    header("5. Cache-oblivious algorithms under a simulated 8 KB cache (64-byte lines)")
    n = 256
    naive = count_misses(MO.transpose_naive_trace(n))
    rec = count_misses(MO.transpose_recursive_trace(n))
    print(f"  transpose {n}×{n}: naive {naive:,} misses, recursive {rec:,} "
          f"(ideal 2n²/B = {2 * n * n * 8 // 64:,})")
    n = 64
    naive = count_misses(MO.matmul_naive_trace(n))
    rec = count_misses(MO.matmul_recursive_trace(n))
    print(f"  matmul {n}×{n}: naive {naive:,} misses, recursive {rec:,} ({naive / rec:.1f}× fewer)")
    A = np.random.default_rng(4).random((4096, 4096))
    for name, f in (("row-by-row copy", MO.transpose_naive_numpy),
                    ("recursive tiles", MO.transpose_tiled_numpy)):
        start = time.perf_counter()
        f(A)
        print(f"  real hardware, 4096² transpose, {name:16s} {time.perf_counter() - start:.3f} s")
    h = 18
    keys = list(range((1 << h) - 1))
    qs = [random.Random(5).randrange(len(keys)) for _ in range(2000)]
    for layout in ("bfs", "inorder", "veb"):
        t = StaticSearchTree(keys, layout)
        print(f"  search tree of {len(keys):,} keys, {layout:7s} layout: "
              f"{average_blocks(t, qs, 64):.1f} 64-key blocks per search")


def demo_applications():
    header("6a. Range-query engine with time travel")
    prices = [100.0 + i % 7 for i in range(1000)]
    e = RangeQueryEngine(prices)
    e.tag("open")
    e.add(0, 500, 2.5)
    e.update(42, 90.0)
    e.tag("noon")
    e.add(250, 1000, -1.0)
    print(f"  now:  {e.stats(0, 1000)}")
    print(f"  open: sum {e.sum_at('open', 0, 1000):,.1f}, noon: max {e.max_at('noon', 0, 1000)}")
    print(f"  a[42] history: {e.value_history(42)}")
    print(f"  positions changed open → now: {len(e.diff('open', e.version))}")

    header("6b. Tiny Git on persistent Merkle trees")
    repo = Repository()
    repo.write("README.md", "# demo\n")
    repo.write("app.py", "print('v1')\n")
    repo.commit("initial commit")
    repo.branch("feature")
    repo.checkout("feature")
    repo.write("feature.py", "def f():\n    return 1\n")
    repo.commit("add feature")
    repo.checkout("main")
    repo.write("README.md", "# demo\n\nNow with docs.\n")
    repo.commit("docs")
    merged = repo.merge("feature")
    for c in repo.log():
        print(f"  {c.id[:8]}  {c.message:28s} parents {[p[:8] for p in c.parents]}")
    for ch in repo.diff(repo.log()[-1].id, merged):
        print(f"  {ch.kind:8s} {ch.path}")
        for line in ch.patch[2:]:
            print(f"           {line}")
    repo.branch("hotfix")
    repo.checkout("hotfix")
    repo.write("app.py", "print('hotfix')\n")
    repo.commit("hotfix")
    repo.checkout("main")
    repo.write("app.py", "print('v2')\n")
    repo.commit("v2")
    try:
        repo.merge("hotfix")
    except MergeConflict as err:
        print(f"  merging hotfix into main: {err}")
    plot_history_graph(repo, save_path=os.path.join(OUT, "history.png"))
    big = Repository()
    rng = random.Random(6)
    for i in range(1000):
        big.write(f"src/f{i:04d}.py", f"# {i}\n")
    first = big.commit("import")
    for c in range(99):
        for i in rng.sample(range(1000), 5):
            big.write(f"src/f{i:04d}.py", f"# {i} rev {c}\n")
        big.commit(f"commit {c}")
    s = big.storage_stats()
    print(f"  1,000 files × 100 commits: {s['distinct_tree_nodes']:,} tree nodes stored vs "
          f"{s['nodes_if_copied']:,} for full snapshots ({s['sharing_ratio']:.0f}× sharing)")
    changes = big.diff(first, big.head_commit, patches=False)
    print(f"  diff first → last: {len(changes)} files changed, "
          f"{big.last_diff_visits} Merkle nodes visited of {2 * 1024 - 1:,}")

    header("6c. DNA index: wavelet tree + FM-index")
    genome = read_genome(GENOME)
    start = time.perf_counter()
    idx = DNAIndex(genome)
    print(f"  {len(genome):,} bases from sample_genome.fasta indexed in "
          f"{time.perf_counter() - start:.3f} s")
    m = idx.memory_report()
    print(f"  memory: positional {m['positional_bits_per_base']:.2f} bits/base, FM-index "
          f"{m['fm_bits_per_base']:.2f} bits/base, suffix array 64 bits/base")
    print(f"  composition of [0, 1000): {idx.composition(0, 1000)}; "
          f"GC = {idx.gc_content(0, 1000):.1%}; median base = {idx.median_base(0, 1000)}")
    probe = genome[5000:5012]
    print(f"  pattern {probe}: {idx.count_pattern(probe)} occurrence(s) at {idx.locate(probe)}")
    top = sorted(idx.kmer_spectrum(3).items(), key=lambda kv: -kv[1])[:4]
    print(f"  most common 3-mers: {top}")


if __name__ == "__main__":
    demo_range_trees()
    demo_lazy()
    demo_persistent()
    demo_succinct()
    demo_cache()
    demo_applications()
    print(f"\nFigures written to {OUT}")
