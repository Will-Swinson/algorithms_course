"""Performance: runtime, memory and scalability.

Bounds are generous (about 5–10× the times measured on an M3 Pro) so the
tests catch complexity regressions, e.g. an O(n) step sneaking into
backward search, without failing on a slower machine. Exact numbers live
in the X1–X6 experiment results, not here.
"""

from __future__ import annotations

import random
import time

import numpy as np
import pytest

from readmapper.algorithms.align import Scoring, banded_align, semiglobal_align
from readmapper.algorithms.mapper import MapperConfig, ReadMapper
from readmapper.algorithms.seeding import mem_seeds, smem_seeds
from readmapper.data_structures.fm_index import FMIndex
from readmapper.data_structures.minimizer_index import MinimizerIndex
from readmapper.data_structures.occ import make_occ
from readmapper.data_structures.suffix_array import suffix_array
from readmapper.utils.profiling import peak_memory, time_call
from readmapper.utils.simulate import ReadSimulator, random_genome

pytestmark = pytest.mark.performance


def best_time(fn, repeat: int = 3) -> float:
    return time_call(fn, repeat).best


@pytest.fixture(scope="module")
def genomes() -> dict[int, FMIndex]:
    """FM-indexes of 50 kb and 800 kb random genomes."""
    return {n: FMIndex.build([random_genome(n, seed=n)]) for n in (50_000, 800_000)}


# ----------------------------------------------------------------------
# runtime
# ----------------------------------------------------------------------
class TestRuntime:
    def test_index_build_rate(self):
        g = random_genome(500_000, seed=1)
        elapsed = best_time(lambda: FMIndex.build([g]), repeat=1)
        assert elapsed < 5.0  # ≈ 0.5 s measured: ~1 Mb/s

    def test_mapping_throughput(self, lambda_index, lambda_refs):
        reads = [r.record for r in ReadSimulator(lambda_refs, 100, 0.02, seed=1).simulate(500)]
        mapper = ReadMapper(lambda_index)
        elapsed = best_time(lambda: mapper.map_reads(reads), repeat=1)
        assert 500 / elapsed > 500  # ≈ 4,000–5,000 reads/s measured

    def test_banded_dp_is_faster_than_full(self):
        rng = random.Random(2)
        ref = "".join(rng.choice("ACGT") for _ in range(130))
        read = ref[15:115]
        full = best_time(lambda: semiglobal_align(read, ref), repeat=5)
        band = best_time(lambda: banded_align(read, ref, Scoring(), 5, 10), repeat=5)
        assert band < full
        assert full < 0.02  # ≈ 0.8 ms measured


# ----------------------------------------------------------------------
# scalability
# ----------------------------------------------------------------------
class TestScalability:
    def test_count_time_independent_of_genome_size(self, genomes):
        """Backward search is O(m): a 16× larger text must not be 16× slower."""
        times = {}
        for n, idx in genomes.items():
            text = idx.reference(0, n)
            rng = random.Random(0)
            pats = [text[p : p + 20] for p in (rng.randrange(n - 20) for _ in range(300))]
            times[n] = best_time(lambda idx=idx, pats=pats: [idx.count(p) for p in pats])
        assert times[800_000] < 3 * times[50_000]

    def test_count_time_linear_in_pattern_length(self, genomes):
        idx = genomes[800_000]
        text = idx.reference(0, 800_000)
        short = [text[i : i + 10] for i in range(0, 50_000, 500)]
        long = [text[i : i + 80] for i in range(0, 50_000, 500)]
        t_short = best_time(lambda: [idx.count(p) for p in short])
        t_long = best_time(lambda: [idx.count(p) for p in long])
        assert 2 < t_long / t_short < 16  # 8× longer patterns

    def test_suffix_array_is_near_linear(self):
        rng = np.random.default_rng(0)
        t = {}
        for n in (100_000, 800_000):
            codes = np.append(rng.integers(1, 5, n), 0)
            t[n] = best_time(lambda codes=codes: suffix_array(codes), repeat=1)
        assert t[800_000] / t[100_000] < 8 * 3  # O(n log n) doubling, generous

    def test_mem_seeding_is_linear_in_read_length(self, lambda_index, lambda_refs):
        text = lambda_refs[0].sequence
        for length in (100, 400):
            read = text[10_000 : 10_000 + length]
            res = mem_seeds(lambda_index, read, 15, 50)
            assert res.extend_steps <= length + 5
        res = smem_seeds(lambda_index, text[10_000:10_400], 15, 50)
        assert res.hits  # exact SMEMs finish on long reads too


# ----------------------------------------------------------------------
# memory
# ----------------------------------------------------------------------
class TestMemory:
    def test_default_index_under_2_5_bytes_per_base(self, genomes):
        assert genomes[800_000].bytes_per_base() < 2.5  # 1.91 measured

    def test_wavelet_sampled_index_is_smallest(self):
        g = [random_genome(200_000, seed=4)]
        small = FMIndex.build(g, occ="wavelet", sa_sample=128).bytes_per_base()
        dense = FMIndex.build(g, occ="dense", sa_sample=1, reference="bytes").bytes_per_base()
        assert small < 1.2 and dense > 10 * small

    def test_occ_space_follows_checkpoint_rate(self):
        bwt = np.random.default_rng(1).integers(0, 6, 200_000).astype(np.uint8)
        s32 = make_occ(bwt, 6, "checkpoint", 32).nbytes()
        s256 = make_occ(bwt, 6, "checkpoint", 256).nbytes()
        assert s256 < s32

    def test_peak_memory_of_mapping_is_bounded(self, lambda_index, lambda_refs):
        reads = [r.record for r in ReadSimulator(lambda_refs, 100, 0.02, seed=2).simulate(300)]
        _, peak = peak_memory(lambda: ReadMapper(lambda_index).map_reads(reads))
        assert peak < 50 * 2**20  # mapping streams reads; ≈ a few MB measured

    def test_minimizer_index_samples_positions(self, lambda_refs):
        mi = MinimizerIndex(lambda_refs, k=15, w=10)
        assert mi.nbytes() < 8 * len(lambda_refs[0])

    def test_config_knobs_trade_memory_for_speed(self, lambda_refs):
        dense = FMIndex.build(lambda_refs, sa_sample=1)
        sparse = FMIndex.build(lambda_refs, sa_sample=128)
        assert sparse.nbytes()["sa_samples"] < dense.nbytes()["sa_samples"] / 50
        pats = [lambda_refs[0].sequence[i : i + 20] for i in range(0, 40_000, 400)]
        t_dense = best_time(lambda: [dense.find(p) for p in pats])
        t_sparse = best_time(lambda: [sparse.find(p) for p in pats])
        assert t_sparse > t_dense  # LF walks cost time


@pytest.mark.ecoli
def test_ecoli_index_and_map(ecoli_refs):
    start = time.perf_counter()
    idx = FMIndex.build(ecoli_refs)
    assert time.perf_counter() - start < 60  # 10.8 s measured
    assert idx.bytes_per_base() < 2.5
    reads = [r.record for r in ReadSimulator(ecoli_refs, 100, 0.02, seed=1).simulate(300)]
    res = ReadMapper(idx, MapperConfig(seed_method="smem")).map_reads(reads)
    assert sum(m.mapped for m in res) >= 295
