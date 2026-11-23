"""Test suite for the Week 13 benchmark pipeline, run on tiny sizes."""

import csv
import os

import pytest

from benchmarks import week13_advds_benchmark as bench


@pytest.fixture(scope="module")
def rows():
    return (bench.bench_trees(range(6, 9), ops=30, naive_max=1 << 8)
            + bench.bench_minmax(n=256, ops=40)
            + bench.bench_persistent_nodes(range(4, 9), updates=30)
            + bench.bench_persistent_growth(n=128, versions=60, step=20)
            + bench.bench_memory(n=512)
            + bench.bench_rank_select(range(10, 15, 2), queries=100, naive_max=1 << 12)
            + bench.bench_wavelet(n=2048, queries=50)
            + bench.bench_transpose_misses((32, 64))
            + bench.bench_matmul_misses((16, 32))
            + bench.bench_block_sizes(n=64, blocks=(16, 64))
            + bench.bench_transpose_wall((128,))
            + bench.bench_matmul_wall((16,))
            + bench.bench_layouts(range(6, 11, 2), queries=200, blocks=(4, 16),
                                  fixed_height=10)
            + bench.bench_vcs(files=64, commits=12, diff_sizes=(1, 8))
            + bench.bench_dna((5_000, 10_000), queries=30, pattern_lengths=(4, 8)))


def by(rows, experiment, **match):
    return [r for r in rows if r["experiment"] == experiment
            and all(r[k] == v for k, v in match.items())]


def test_all_checks_pass(rows):
    bad = [(r["experiment"], r["method"], r["n"]) for r in rows if r["valid"] is False]
    assert bad == []


def test_tree_rows(rows):
    assert {r["method"] for r in by(rows, "tree_query")} == set(bench.RQ_METHODS)
    # naive baselines skipped above naive_max
    assert {r["n"] for r in by(rows, "tree_query", method="list")} == {64, 128, 256}
    assert {r["method"] for r in by(rows, "tree_range_add")} == \
        {"list", "lazy segment tree", "range Fenwick", "persistent segment tree"}
    assert len(by(rows, "range_min")) == 4


def test_persistence_rows(rows):
    for r in by(rows, "persistent_nodes", method="point set"):
        assert r["value"] == r["value2"]                 # exactly one path of log₂n + 1
    growth = by(rows, "persistent_growth")
    assert all(r["value"] < r["value2"] for r in growth)
    assert len(by(rows, "persistent_query")) == 3
    assert {r["method"] for r in by(rows, "memory")} >= {"Fenwick tree", "segment tree"}


def test_succinct_rows(rows):
    assert {r["method"] for r in by(rows, "rank")} == {"rank/select directory", "linear scan"}
    for r in by(rows, "compression"):
        huff = by(rows, "huffman_size", method=r["method"])[0]
        assert r["value"] <= huff["value"] < r["value"] + 1        # H0 ≤ Huffman < H0 + 1
    assert len(by(rows, "wavelet_query")) == 3 * 5


def test_cache_rows(rows):
    t = {(r["method"], r["n"]): r["value"] for r in by(rows, "transpose_misses")}
    assert t[("recursive", 64)] <= t[("naive", 64)]
    m = {(r["method"], r["n"]): r["value"] for r in by(rows, "matmul_misses")}
    assert m[("recursive", 32)] < m[("naive", 32)]
    lay = {r["method"]: r["value"] for r in by(rows, "layout_blocks", n=1023)}
    assert lay["veb"] < lay["bfs"]
    assert len(by(rows, "layout_block_size")) == 6


def test_application_rows(rows):
    diff = {(r["method"], r["parameter"]): r["value"] for r in by(rows, "vcs_diff")}
    assert diff[("Merkle diff", 1)] < diff[("snapshot walk + compare", 1)]
    assert by(rows, "vcs_storage")[-1]["value"] < by(rows, "vcs_storage")[-1]["value2"]
    mem = {r["method"]: r["value"] for r in by(rows, "dna_memory", n=10_000)}
    assert mem["positional wavelet tree"] < mem["plain string (1 B/base)"]
    assert len(by(rows, "dna_pattern")) == 4 and len(by(rows, "dna_locate")) == 1


def test_plots_and_csv(rows, tmp_path):
    bench.write_csv(rows, str(tmp_path / bench.CSV_NAME))
    with open(tmp_path / bench.CSV_NAME) as fh:
        assert len(list(csv.DictReader(fh))) == len(rows)
    out = str(tmp_path)
    bench.plot_trees(rows, out)
    bench.plot_persistence(rows, out)
    bench.plot_succinct(rows, out)
    bench.plot_cache(rows, out)
    bench.plot_applications(rows, out)
    bench.plot_memory_footprint(rows, out)
    bench.plot_examples(out)
    for name in ("advds_trees.png", "advds_persistence.png", "advds_succinct.png",
                 "advds_cache_oblivious.png", "advds_applications.png",
                 "advds_memory_footprint.png", "advds_examples.png"):
        assert os.path.getsize(tmp_path / name) > 3000, name
    assert not os.path.exists(tmp_path / "_tmp_examples")
