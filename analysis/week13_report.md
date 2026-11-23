# Week 13 Technical Report: Advanced Data Structures

**Author:** Will Swinson
**Course:** Advanced Algorithms
**Assignment:** Range-query trees, persistence, succinct structures and cache-oblivious algorithms

## Executive Summary

`src/advds/` implements four parts:
- `trees`: segment, Fenwick and persistent trees;
- `succinct`: bit vector, rank/select and wavelet trees;
- `cache_oblivious`: matrix operations, search-tree layouts and an LRU cache simulator;
- `applications`: a range-query engine, a tiny Git and a DNA index.

The benchmark checks every answer against a list or brute force, and every check passed.

The results, in one line each:
- **Fenwick tree:** the fastest for sums, 0.97 µs per range sum at n = 131,072.
- **Segment tree:** answers min and max in 1.2 µs, where a list slice takes 43 µs.
- **Persistence:** each update adds exactly log₂ n + 1 nodes. 2,000 versions take 34,191 nodes instead of 16.4 million.
- **Rank/select:** costs 9.4 % extra space and takes about 0.7 µs at every size.
- **Wavelet trees:** a Huffman-shaped tree stores English at 4.98 bits/char, against an entropy (H₀) of 4.94.
- **Cache-oblivious algorithms:** the recursive transpose hits the ideal miss count exactly, and the van Emde Boas (vEB) layout halves the blocks touched per search.

The report follows the repo's `analysis/weekNN_report.md` naming, not the spec's `docs/chapter12_report.md`. Code runs from the repository root, so there is no `setup.py`.

## Overview

| Module | Contents |
|---|---|
| `trees/` | Iterative and lazy segment trees, Fenwick and range-Fenwick, persistent segment tree, Merkle `PersistentArray` |
| `succinct/` | Packed bit vector, rank/select directory, level-wise and Huffman wavelet trees |
| `cache_oblivious/` | Recursive transpose and multiply, address traces, LRU simulator, BFS/in-order/vEB layouts |
| `applications/` | `RangeQueryEngine`, `Repository`, `DNAIndex` |

## Tree-Based Range Queries

The **iterative segment tree** stores a 2n array with leaves at n…2n−1. It builds bottom-up in O(n) and works with any associative operation.

The **lazy tree** keeps sum, min and max in every node. A node that a range update fully covers gets a tag instead of being visited further down. One add over 65,534 of 65,536 elements visited 61 nodes.

The **Fenwick tree** is one array of n + 1 numbers, navigated with `i & −i`. Combining two such arrays (BITs) adds range updates.

Cost per operation at n = 131,072:

| Structure | Update | Range sum | Range add |
|---|---|---|---|
| Fenwick tree | 1.80 µs | **0.97 µs** | — |
| Segment tree | **1.31 µs** | 1.60 µs | — |
| Range Fenwick | 4.92 µs | 2.03 µs | **3.07 µs** |
| Lazy segment tree | 6.20 µs | 8.15 µs | 22.5 µs |
| Persistent segment tree | 5.79 µs | 5.86 µs | 13.1 µs |
| List (n = 32,768) | 0.03 µs | 68.6 µs | 305 µs |
| Prefix-sum array (n = 32,768) | 429 µs | 0.04 µs | — |

Each baseline is fast on one side only, so a mixed workload costs O(n) per operation. Every tree stays between 1 and 25 µs.

The iterative structures are 4–6× faster than the lazy tree because they avoid recursion. Choose by need:
- Fenwick for sums;
- the segment tree for min, max or a custom operation;
- the lazy tree only when range updates must coexist with min or max.

## Persistent Data Structures

An update copies the root-to-leaf path and shares everything else, so a version is just a root.

Range adds use **permanent tags**. Covered nodes are copied with a tag that is never pushed down, and queries add up the tags along their path. This keeps old versions immutable.

Measured costs:
- A point update created exactly log₂ n + 1 nodes (18 at n = 2¹⁷).
- A range add averaged 45 nodes, under the 4 log₂ n bound.
- 2,000 versions of a 4,096-element array stored 34,191 nodes, against 16,390,191 for full copies (479× less).

Querying version 0 costs the same as the latest version (4.0 µs), slightly less than the lazy tree, because reads push nothing. The price is memory: 80 bytes per element in the model, and 260 measured while building, since each node is five Python list cells. Diffs skip shared node ids, so comparing nearby versions visits only the changed paths.

## Succinct and Compressed Structures

The bit vector packs bits into 64-bit words. Its rank directory stores:
- 32-bit counts for each 2,048-bit superblock;
- 16-bit counts for each 256-bit block;
- a 16-bit popcount table for the last words.

`select` starts from a sample kept every 2,048 ones, binary-searches the counts, then scans bytes. Overhead is **9.4 % of n**. Rank takes 0.68 µs and select 1.68 µs, flat from 2¹² to 2²⁴ bits. A linear-scan rank takes 15.6 ms at 2¹⁸ bits.

The **wavelet tree** stores one bit vector per level, with no pointers. The node for symbols [a, b) occupies positions [C[a], C[b]) at every level, and each level is built with one stable numpy argsort.

Bits per symbol (n = 65,536):

| Sequence | H₀ | Huffman payload | Huffman total | Balanced total |
|---|---|---|---|---|
| DNA (σ = 4) | 2.00 | 2.00 | 2.19 | 2.20 |
| English (σ = 90) | 4.94 | 4.98 | 5.67 | 7.79 |
| Zipf (σ = 64) | 4.31 | 4.33 | 4.89 | 6.64 |

The Huffman shape comes within 0.05 bits of H₀. It is also faster: frequent symbols have short paths, so access on English takes 4.3 µs against 9.7 µs. The balanced tree adds range quantile and range count queries, at 15–18 µs on English and about 5 µs on DNA.

## Cache-Oblivious Methods

Each algorithm's address trace is replayed through an LRU simulator.

**Transpose** (n = 512, 8 KB cache, 64-byte lines):
- the recursive version caused 65,536 misses, exactly the ideal 2n²·8/B;
- the naive version caused 294,912.

For every line size from 16 to 256 bytes, the same recursive code stays at the ideal without being told B, which is the cache-oblivious property. The naive version reaches 16.5× the ideal at 256 bytes.

**Matrix multiply** (n = 96): recursive 18,432 misses, naive 112,896. Under LRU, ijk and ikj give identical counts because both reload B once per row.

Wall time tells a different story in pure Python. The recursive multiply takes 122 ms against 90 ms naive, because call overhead outweighs the misses saved. In numpy the tiled transpose of a 4096² matrix took 40 ms, against 96 ms naive and 59 ms for `A.T.copy()`.

**Layouts.** For 2²⁰ keys and 16-key blocks:
- BFS and in-order layouts touch 15.9 blocks per search, matching log₂ n − log₂ B + 1;
- vEB touches 7.7.

With a warm 32 KB cache, vEB caused 5.2 misses per search against 9.1 for BFS.

## Applications

**Range queries.** `RangeQueryEngine` sends sums to a range Fenwick, min and max to the lazy tree, and every write to the persistent tree as well. Each query goes to the cheapest structure for it, and the persistent tree adds time travel: `sum_at("open", …)`, `value_history(i)` and `diff`.

**Version control.** `Repository` maps paths to slots of a Merkle `PersistentArray`:
- blobs are stored once, under a content hash;
- a commit hashes the tree root, its parents and the message;
- `diff` prunes subtrees with equal hashes.

Merges are three-way. A path changed differently on both sides raises `MergeConflict`; identical changes merge cleanly.

With 1,000 files and 100 commits, the repository stored 6,333 tree nodes instead of 204,700 (32×). A one-file diff visited 21 nodes in 2.3 µs; walking both snapshots takes 514 µs. Diff cost grows with the number of changed files: 256 files took 183 µs.

**DNA index.** A positional wavelet tree answers base counts, the k-th smallest base and GC content.

An FM-index answers pattern queries. It stores the Burrows–Wheeler transform, built from the Week 11 suffix array, in a wavelet tree and counts with backward search. `locate` uses a suffix array sampled every 32 rows, with the sampled rows marked in a rank/select bit vector.

At 400,000 bases:

| Representation | Bits per base |
|---|---|
| Plain string | 8 |
| 2-bit packed | 2 |
| Positional wavelet tree | 2.19 |
| FM-index | 6.38 |
| Suffix array (int64) | 64 |

The index builds in 0.37 s. Query times:
- counting a base in a window: 4.1 µs, against 113 µs for `str.count`;
- counting a 12-mer: 85 µs, against 408 µs for a scan, independent of genome length.

At m = 64 the scan wins (347 µs against 448), because backward search does 2m rank operations however rare the pattern is.

## Benchmarks and Analysis

`benchmarks/week13_advds_benchmark.py` runs in about a minute. It writes five dashboards (trees, persistence, succinct, cache-oblivious, applications), a memory-footprint chart, example drawings, and a 457-row CSV.

Each timing is the best of three averaged runs with garbage collection paused. Remaining jitter of about 2× comes from the laptop's timer and changes no comparison.

There are 438 new tests:
- random operation sequences check every structure against brute force;
- rank/select is tested exhaustively at block and superblock boundaries and at densities from 0 to 1;
- the applications and the benchmark pipeline are tested end to end.

## Final Remarks

Asymptotic bounds did not decide the results:
- the Fenwick and lazy trees share O(log n) bounds but differ by 6× in constant factors;
- the recursive multiply wins on simulated misses and loses on Python wall time.

The space savings were concrete: 9.4 % overhead for constant-time rank, 0.05 bits above entropy for the Huffman tree, and 479× sharing from persistence. Where an operation needs a different structure, the applications combine several, as the range-query engine does with three trees.
