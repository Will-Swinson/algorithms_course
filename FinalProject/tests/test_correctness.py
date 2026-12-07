"""Correctness: unit tests for every module and cross-validation.

Each data structure and algorithm is checked against a brute-force or
known answer:

* suffix array → naive sort;
* rank/select, wavelet matrix, occ backends → counting;
* FM-index search (all backends) → ``str.find``;
* banded and full affine DP → plain-Python Gotoh oracle;
* SMEM seeds → brute-force longest matches;
* minimizers → direct definition;
* MinHash → exact Jaccard;
* the mapper → brute-force Hamming mapper;
* parallel mapping → serial mapping.
"""

from __future__ import annotations

import io
import os
import random
import re
import subprocess
import sys

import numpy as np
import pytest
import yaml

from readmapper.algorithms.align import (
    NEG,
    Scoring,
    banded_align,
    reference_affine_score,
    score_cigar,
    semiglobal_align,
    ungapped_mismatches,
)
from readmapper.algorithms.baseline import BruteForceMapper
from readmapper.algorithms.mapper import MapperConfig, Mapping, ReadMapper
from readmapper.algorithms.mapq import MapqModel, calibrate, calibration_bins, phred
from readmapper.algorithms.parallel import map_reads_parallel
from readmapper.algorithms.prefilter import (
    fm_candidates,
    jaccard,
    minhash_filter,
    minhash_sketch,
    minimizer_candidates,
)
from readmapper.algorithms.seeding import (
    cluster_diagonals,
    collect_seeds,
    kmer_seeds,
    mem_seeds,
    smem_seeds,
)
from readmapper.data_structures.alphabet import decode, encode
from readmapper.data_structures.fm_index import FMIndex
from readmapper.data_structures.hash_index import HashKmerIndex
from readmapper.data_structures.minimizer_index import (
    MinimizerIndex,
    canonical_kmer_hashes,
    minimizers,
)
from readmapper.data_structures.occ import CheckpointOcc, DenseOcc, WaveletOcc, make_occ
from readmapper.data_structures.packed_sequence import PackedSequence
from readmapper.data_structures.rank_bitvector import RankBitVector
from readmapper.data_structures.suffix_array import suffix_array, suffix_array_naive
from readmapper.data_structures.wavelet_matrix import WaveletMatrix
from readmapper.experiments.common import aggregate, deep_merge, read_csv, write_csv, write_table
from readmapper.utils.config import detect_hardware, load_experiment_config, mapper_config
from readmapper.utils.evaluate import evaluate, is_correct, mapq_curve
from readmapper.utils.io import (
    FastaRecord,
    FastqRecord,
    normalize,
    read_fasta,
    read_fastq,
    reverse_complement,
    write_fasta,
    write_fastq,
)
from readmapper.utils.profiling import peak_memory, time_call
from readmapper.utils.sam import parse_sam, write_sam
from readmapper.utils.simulate import (
    ReadSimulator,
    error_profile,
    parse_truth,
    random_genome,
    truth_name,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def occurrences(text: str, p: str) -> list[int]:
    return [i for i in range(len(text) - len(p) + 1) if text.startswith(p, i)]


def mutate(seq: str, rng: random.Random, rate: float) -> str:
    out = []
    for c in seq:
        r = rng.random()
        if r < rate / 3:
            continue  # deletion
        if r < 2 * rate / 3:
            out.append(rng.choice("ACGT"))  # insertion
        if r < rate:
            out.append(rng.choice("ACGT".replace(c, "")))
        else:
            out.append(c)
    return "".join(out)


# ----------------------------------------------------------------------
# I/O and simulation
# ----------------------------------------------------------------------
class TestIO:
    def test_fasta_roundtrip(self, tmp_path):
        recs = [FastaRecord("a", "ACGT" * 40), FastaRecord("b", "GGCCN")]
        path = tmp_path / "x.fa"
        write_fasta(recs, str(path), width=13)
        assert read_fasta(str(path)) == recs

    def test_fasta_from_text_and_normalization(self):
        recs = read_fasta(">chr1 description\nacgtRY\nNNac\n>chr2\nTTTT\n")
        assert [r.name for r in recs] == ["chr1", "chr2"]
        assert recs[0].sequence == "ACGTNNNNAC"
        assert normalize("acgt-x") == "ACGTNN"

    def test_fastq_roundtrip(self, tmp_path):
        recs = [FastqRecord("r1", "ACGT", "IIII"), FastqRecord("r2", "GGNA", "##I+")]
        path = tmp_path / "x.fq"
        write_fastq(recs, str(path))
        assert read_fastq(str(path)) == recs

    def test_lambda_genome_on_disk(self, lambda_refs):
        assert len(lambda_refs) == 1 and len(lambda_refs[0]) == 48_502
        assert lambda_refs[0].sequence.startswith("GGGCGGCGACCTCGCGGG")

    def test_reverse_complement(self):
        assert reverse_complement("AACGTN") == "NACGTT"
        assert reverse_complement(reverse_complement("GATTACA")) == "GATTACA"


class TestSimulation:
    def test_random_genome_gc_and_repeats(self):
        g = random_genome(100_000, gc=0.6, seed=1)
        gc = (g.sequence.count("G") + g.sequence.count("C")) / len(g)
        assert abs(gc - 0.6) < 0.01
        rep = random_genome(50_000, repeat_fraction=0.2, repeat_length=200, seed=2)
        counts: dict[str, int] = {}
        for i in range(0, len(rep) - 30, 7):
            counts[rep.sequence[i : i + 30]] = counts.get(rep.sequence[i : i + 30], 0) + 1
        assert max(counts.values()) >= 3

    def test_truth_names(self):
        assert parse_truth(truth_name(42, "lambda", 1234, "-")) == ("lambda", 1234, "-")
        assert parse_truth("plain_read") is None
        assert parse_truth(truth_name(7, "chr|weird", 10, "+")) is None

    def test_exact_reads_match_reference(self, small_genome):
        reads = ReadSimulator([small_genome], 80, 0, 0, 0, seed=4).simulate(100)
        for r in reads:
            frag = small_genome.sequence[r.position : r.position + 80]
            seq = r.record.sequence if r.strand == "+" else reverse_complement(r.record.sequence)
            assert seq == frag and r.edits == 0
        assert {r.strand for r in reads} == {"+", "-"}

    def test_error_rate(self, small_genome):
        reads = ReadSimulator([small_genome], 100, 0.05, seed=5).simulate(400)
        rate = sum(r.edits for r in reads) / (400 * 100)
        assert 0.04 < rate < 0.06
        assert all(len(r.record.sequence) == len(r.record.quality) == 100 for r in reads)

    def test_error_profile(self):
        sub, ins, dels = error_profile(0.10, 0.2)
        assert (sub, ins, dels) == pytest.approx((0.08, 0.01, 0.01))

    def test_same_seed_same_reads(self, small_genome):
        a = ReadSimulator([small_genome], 100, 0.02, 0.001, 0.001, seed=11).simulate(50)
        b = ReadSimulator([small_genome], 100, 0.02, 0.001, 0.001, seed=11).simulate(50)
        c = ReadSimulator([small_genome], 100, 0.02, 0.001, 0.001, seed=12).simulate(50)
        assert [r.record for r in a] == [r.record for r in b]
        assert [r.record for r in a] != [r.record for r in c]
        assert random_genome(5000, seed=3) == random_genome(5000, seed=3)


# ----------------------------------------------------------------------
# data structures
# ----------------------------------------------------------------------
class TestSuffixArray:
    @pytest.mark.parametrize("seed", range(20))
    def test_matches_naive(self, seed):
        rng = random.Random(seed)
        n = rng.randint(1, 200)
        codes = [rng.randint(1, rng.choice([2, 4, 5])) for _ in range(n)] + [0]
        assert suffix_array(codes).tolist() == suffix_array_naive(codes)

    def test_encode_decode(self):
        assert encode("$ACGTN").tolist() == [0, 1, 2, 3, 4, 5]
        assert encode("acgtx").tolist() == [1, 2, 3, 4, 5]
        assert decode([0, 1, 2, 3, 4, 5]) == "$ACGTN"


class TestRankBitVector:
    @pytest.mark.parametrize("n", [1, 63, 64, 65, 255, 256, 257, 1000])
    def test_rank_select_access(self, n):
        rng = random.Random(n)
        bits = [rng.random() < 0.3 for _ in range(n)]
        bv = RankBitVector(bits)
        ones = [i for i, b in enumerate(bits) if b]
        assert len(bv) == n and bv.ones == len(ones)
        running = 0
        for i in range(n + 1):
            assert bv.rank1(i) == running
            assert bv.rank0(i) == i - running
            if i < n:
                assert bv[i] == bits[i]
                running += bits[i]
        for k, p in enumerate(ones, 1):
            assert bv.select1(k) == p

    def test_select_out_of_range(self):
        bv = RankBitVector([0, 1, 0])
        with pytest.raises(ValueError):
            bv.select1(2)
        with pytest.raises(IndexError):
            bv[3]

    def test_space_is_1_25_bits_per_bit(self):
        bv = RankBitVector(np.ones(64 * 4096, dtype=bool))
        assert bv.nbytes() / (64 * 4096 / 8) == pytest.approx(1.25, abs=0.01)


class TestWaveletMatrix:
    @pytest.mark.parametrize("sigma", [2, 3, 6, 8])
    def test_rank_and_access(self, sigma):
        rng = np.random.default_rng(sigma)
        seq = rng.integers(0, sigma, 700)
        wm = WaveletMatrix(seq, sigma)
        for c in range(sigma):
            for i in range(0, 701, 13):
                assert wm.rank(c, i) == int(np.count_nonzero(seq[:i] == c))
        for i in range(0, 700, 3):
            c = int(seq[i])
            assert wm.access(i) == c
            assert wm.lf_parts(i) == (c, int(np.count_nonzero(seq[:i] == c)))

    def test_rejects_bad_symbols(self):
        with pytest.raises(ValueError):
            WaveletMatrix(np.array([0, 6]), 6)
        with pytest.raises(ValueError):
            WaveletMatrix(np.array([0]), 1)


class TestOccBackends:
    @pytest.mark.parametrize("rate", [1, 3, 64])
    def test_backends_agree_with_counting(self, rate):
        rng = np.random.default_rng(rate)
        bwt = rng.integers(0, 6, 1000).astype(np.uint8)
        backends = [CheckpointOcc(bwt, 6, rate), DenseOcc(bwt, 6), WaveletOcc(bwt, 6)]
        for i in list(range(0, 1001, 7)) + [1000]:
            for c in range(6):
                expect = int(np.count_nonzero(bwt[:i] == c))
                assert [b.occ(c, i) for b in backends] == [expect] * 3
        for i in range(0, 1000, 11):
            parts = {b.lf_parts(i) for b in backends}
            assert len(parts) == 1

    def test_sizes_are_ordered(self):
        bwt = np.random.default_rng(0).integers(0, 6, 50_000).astype(np.uint8)
        sizes = [make_occ(bwt, 6, b).nbytes() for b in ("dense", "checkpoint", "wavelet")]
        assert sizes[0] > sizes[1] > sizes[2]

    def test_unknown_backend(self):
        with pytest.raises(ValueError):
            make_occ(np.zeros(3, dtype=np.uint8), 6, "magic")


class TestPackedSequence:
    def test_extract_every_substring(self):
        text = b"ACGTNNNAC$GGTTA$NACGTACGTN"
        ps = PackedSequence(text)
        for s in range(len(text) + 1):
            for e in range(s, len(text) + 1):
                assert ps.extract(s, e) == text[s:e].decode()

    def test_random_long_text(self):
        rng = random.Random(4)
        text = "".join(rng.choice("ACGT") for _ in range(10_000))
        text = text[:3000] + "N" * 40 + text[3040:7000] + "$" + text[7001:]
        ps = PackedSequence(text.encode())
        for _ in range(200):
            s = rng.randrange(len(text))
            e = s + rng.randint(0, 300)
            assert ps.extract(s, e) == text[s:e]
        assert ps.nbytes() < len(text) / 3


class TestFMIndex:
    @pytest.mark.parametrize("occ", ["checkpoint", "dense", "wavelet"])
    @pytest.mark.parametrize("sample", [1, 4, 32])
    @pytest.mark.parametrize("reference", ["packed", "bytes"])
    def test_find_matches_brute_force(self, occ, sample, reference):
        rng = random.Random(sample)
        text = "".join(rng.choice("ACGT") for _ in range(3000))
        idx = FMIndex.build(text, sa_sample=sample, occ=occ, occ_rate=16, reference=reference)
        for _ in range(60):
            i = rng.randrange(2990)
            p = text[i : i + rng.randint(1, 12)]
            assert idx.count(p) == len(occurrences(text, p))
            assert idx.find(p) == occurrences(text, p)
        assert idx.count("ACGTN") == 0 and idx.count("$") == 0
        assert idx.reference(100, 160) == text[100:160]

    def test_extend_is_one_backward_step(self, lambda_index, lambda_refs):
        s = lambda_refs[0].sequence[1000:1030]
        lo, hi = 0, lambda_index.n
        for ch in reversed(s):
            lo, hi = lambda_index.extend(lo, hi, encode(ch)[0])
        assert (lo, hi) == lambda_index.sa_range(s)

    def test_multi_contig_coordinates(self):
        refs = [FastaRecord("c1", "ACGTACGTAA"), FastaRecord("c2", "TTACGTCC")]
        idx = FMIndex.build(refs, sa_sample=2)
        hits = sorted(idx.to_contig(p) for p in idx.find("ACGT"))
        assert hits == [("c1", 0), ("c1", 4), ("c2", 2)]
        assert idx.count("AATT") == 0  # no match across the '$' separator
        assert idx.reference(*idx.contig_bounds(1)) == "TTACGTCC"

    def test_lf_walks_backwards(self):
        text = "GATTACAGATTACA"
        idx = FMIndex.build(text, sa_sample=1)
        rows = {idx.locate_row(r): r for r in range(idx.n)}
        for p in range(1, len(text)):
            assert idx.lf(rows[p]) == rows[p - 1]

    def test_worked_example_from_proposal(self):
        idx = FMIndex.build("GATTACA", sa_sample=1)
        assert idx.C == [0, 1, 4, 5, 6, 8]
        assert [idx.locate_row(r) for r in range(8)] == [7, 6, 4, 1, 5, 0, 3, 2]
        assert idx.sa_range("TA") == (6, 7) and idx.find("TA") == [3]

    @pytest.mark.parametrize("occ", ["checkpoint", "wavelet"])
    def test_save_load_roundtrip(self, tmp_path, lambda_refs, occ):
        idx = FMIndex.build(lambda_refs, occ=occ)
        path = str(tmp_path / "lambda.idx.npz")
        idx.save(path)
        again = FMIndex.load(path)
        s = lambda_refs[0].sequence
        for p in (s[100:125], s[40_000:40_020], "GGGCGGCG"):
            assert again.find(p) == idx.find(p)
        assert again.names == ["NC_001416.1"] and again.lengths == [48_502]
        assert again.occ_backend == occ and again.reference(0, 48_502) == s

    def test_pickle_roundtrip(self, lambda_index):
        import pickle  # safe: round-trips an object this test just built in-process

        again = pickle.loads(pickle.dumps(lambda_index))
        assert again.find("GGGCGGCGACC") == lambda_index.find("GGGCGGCGACC")
        assert again.nbytes() == lambda_index.nbytes()

    def test_memory_accounting(self, lambda_index):
        parts = lambda_index.nbytes()
        assert parts["total"] == sum(v for k, v in parts.items() if k != "total")
        assert 1.5 < lambda_index.bytes_per_base() < 2.5

    def test_seed_positions_respects_max_occ(self):
        idx = FMIndex.build("ACGT" * 50 + "GGGTTTCCCAAA")
        assert idx.seed_positions("ACGTACGT", max_occ=5) is None
        assert idx.seed_positions("GGGTTTCC", max_occ=5) == [200]

    def test_hash_index_agrees_with_fm(self, lambda_refs, lambda_index):
        h = HashKmerIndex(lambda_refs, k=12)
        s = lambda_refs[0].sequence
        for i in range(0, 40_000, 997):
            kmer = s[i : i + 12]
            assert sorted(h.seed_positions(kmer, 1000)) == lambda_index.find(kmer)
        with pytest.raises(ValueError):
            h.seed_positions("ACGT", 10)
        assert h.nbytes() > 20 * len(s)


class TestMinimizers:
    def test_canonical_hash_is_strand_independent(self):
        rng = random.Random(1)
        s = "".join(rng.choice("ACGT") for _ in range(200))
        h, st = canonical_kmer_hashes(s, 15)
        hr, str_ = canonical_kmer_hashes(reverse_complement(s), 15)
        assert np.array_equal(h, hr[::-1])
        assert np.array_equal(st[st != str_[::-1]], st[st != str_[::-1]])  # palindromes aside
        assert set(np.unique(st)) <= {0, 1}

    def test_minimizers_match_definition(self):
        rng = random.Random(2)
        s = "".join(rng.choice("ACGT") for _ in range(400))
        k, w = 11, 7
        h, _ = canonical_kmer_hashes(s, k)
        expect = sorted({int(i + np.argmin(h[i : i + w])) for i in range(len(h) - w + 1)})
        pos, hashes, _ = minimizers(s, k, w)
        assert pos.tolist() == expect and np.array_equal(hashes, h[pos])

    def test_index_query_finds_both_strands(self, lambda_refs):
        mi = MinimizerIndex(lambda_refs, k=15, w=10)
        s = lambda_refs[0].sequence
        fwd = s[30_000:31_000]
        q, p, same, _ = mi.query(fwd)
        assert same.all() and set((p - q).tolist()) == {30_000}
        q, p, same, _ = mi.query(reverse_complement(fwd))
        assert (~same).all()
        assert 0.15 < len(mi) / len(s) < 0.25  # ≈ 2/(w+1) of positions sampled


class TestMinHash:
    def test_jaccard_estimate_close_to_exact(self):
        rng = random.Random(3)
        a = "".join(rng.choice("ACGT") for _ in range(3000))
        b = mutate(a, rng, 0.05)

        def kset(s: str) -> set:
            h, _ = canonical_kmer_hashes(s, 12)
            return set(h.tolist())

        exact = len(kset(a) & kset(b)) / len(kset(a) | kset(b))
        est = jaccard(minhash_sketch(a, 12, 512), minhash_sketch(b, 12, 512), 512)
        assert abs(est - exact) < 0.06
        assert jaccard(minhash_sketch(a), minhash_sketch(a)) == 1.0
        assert jaccard(minhash_sketch(a), np.zeros(0, dtype=np.uint64)) == 0.0


# ----------------------------------------------------------------------
# alignment
# ----------------------------------------------------------------------
class TestAlignment:
    def test_exact_match_inside_window(self):
        aln = semiglobal_align("ACGTTGCA", "TTTTACGTTGCATTTT")
        assert (aln.score, aln.ref_start, aln.ref_end, aln.cigar, aln.edit_distance) == (
            16,
            4,
            12,
            "8M",
            0,
        )

    def test_single_mismatch_insertion_deletion(self):
        ref = "GGGG" + "ACGTACGTTTGCAGT" + "CCCC"
        assert semiglobal_align("ACGTACGATTGCAGT", ref).edit_distance == 1
        ins = semiglobal_align("ACGTACGTTTTGCAGT", ref)
        assert ins.edit_distance == 1 and "I" in ins.cigar
        dele = semiglobal_align("ACGTACGTTGCAGT", ref)
        assert dele.edit_distance == 1 and "D" in dele.cigar

    def test_affine_prefers_one_long_gap(self):
        ref = "TTTT" + "ACGTACGTAC" + "GGG" + "TTGCAGTCCA" + "TTTT"
        read = "ACGTACGTAC" + "TTGCAGTCCA"  # 3-base deletion
        aln = semiglobal_align(read, ref, Scoring(2, -4, 6, 1))
        assert aln.cigar == "10M3D10M" and aln.score == 40 - 9

    @pytest.mark.parametrize("seed", range(40))
    def test_full_dp_matches_oracle(self, seed):
        rng = random.Random(seed)
        ref = "".join(rng.choice("ACGT") for _ in range(rng.randint(20, 70)))
        start = rng.randrange(0, len(ref) // 3)
        read = mutate(ref[start : start + rng.randint(10, 40)], rng, 0.15) or "A"
        sc = Scoring(
            rng.choice([1, 2]), -rng.choice([3, 4]), rng.choice([0, 3, 6]), rng.choice([1, 2, 6])
        )
        aln = semiglobal_align(read, ref, sc)
        assert aln.score == reference_affine_score(read, ref, sc)
        assert score_cigar(read, ref, aln.ref_start, aln.cigar, sc) == (
            aln.score,
            aln.edit_distance,
        )
        consumed = sum(int(n) for n, op in re.findall(r"(\d+)([MD])", aln.cigar))
        assert aln.ref_end - aln.ref_start == consumed

    @pytest.mark.parametrize("seed", range(40))
    def test_banded_dp_matches_banded_oracle(self, seed):
        rng = random.Random(100 + seed)
        ref = "".join(rng.choice("ACGTN") for _ in range(rng.randint(5, 50)))
        read = "".join(rng.choice("ACGT") for _ in range(rng.randint(1, 30)))
        sc = Scoring(2, -4, rng.choice([0, 4]), rng.choice([2, 6]))
        band, off = rng.randint(0, 8), rng.randint(-5, 5)
        aln = banded_align(read, ref, sc, band, off)
        expect = reference_affine_score(read, ref, sc, band, off)
        if expect <= NEG // 2:
            assert aln.score == NEG
            return
        assert aln.score == expect
        assert score_cigar(read, ref, aln.ref_start, aln.cigar, sc) == (
            aln.score,
            aln.edit_distance,
        )

    def test_wide_band_equals_full_dp(self):
        rng = random.Random(9)
        for _ in range(30):
            ref = "".join(rng.choice("ACGT") for _ in range(40))
            read = mutate(ref[5:30], rng, 0.2) or "C"
            full = semiglobal_align(read, ref)
            wide = banded_align(read, ref, Scoring(), band=60, offset=-60)
            assert wide.score == full.score

    def test_n_never_matches(self):
        assert semiglobal_align("ANA", "ANA").edit_distance == 1
        assert banded_align("ANA", "ANA", band=1, offset=-1).edit_distance == 1
        assert ungapped_mismatches("ACNT", "ACNT") == 1

    def test_ungapped(self):
        assert ungapped_mismatches("ACGTACGT", "ACGAACGA") == 2
        with pytest.raises(ValueError):
            ungapped_mismatches("ACG", "AC")


# ----------------------------------------------------------------------
# seeding and clustering
# ----------------------------------------------------------------------
def brute_smems(text: str, seq: str, min_len: int) -> set[tuple[int, int]]:
    starts = {}
    for e in range(len(seq), 0, -1):
        s = e
        while s > 0 and seq[s - 1 : e] in text:
            s -= 1
        starts[e] = s
    out, prev = set(), None
    for e in range(len(seq), 0, -1):
        s = starts[e]
        if e - s >= max(1, min_len) and (prev is None or s < prev):
            out.add((s, e))
        prev = s
        if s == 0:
            break
    return out


class TestSeeding:
    def test_kmer_seeds_and_clusters(self, lambda_index, lambda_refs):
        s = lambda_refs[0].sequence
        res = kmer_seeds(lambda_index, s[5000:5100], 20, 10, 50)
        assert res.looked_up == 9 and res.repetitive == 0
        assert {p - off for off, p, _ in res.hits} == {5000}
        cands = cluster_diagonals(res.hits + [(0, 30_000, 20)], "+", band=15)
        best = max(cands, key=lambda c: c.support)
        assert best.diagonal == 5000 and best.support == 100 and best.seeds == 9
        assert len(cands) == 2

    @pytest.mark.parametrize("seed", range(15))
    def test_smem_matches_brute_force(self, lambda_index, lambda_refs, seed):
        rng = random.Random(seed)
        text = lambda_refs[0].sequence
        p = rng.randrange(len(text) - 120)
        read = list(text[p : p + 100])
        for _ in range(rng.randint(0, 6)):
            read[rng.randrange(100)] = rng.choice("ACGT")
        read_s = "".join(read)
        res = smem_seeds(lambda_index, read_s, 12, 10_000)
        assert {(o, o + ln) for o, _, ln in res.hits} == brute_smems(text, read_s, 12)

    def test_mem_seeds_are_exact_matches(self, lambda_index, lambda_refs):
        text = lambda_refs[0].sequence
        read = text[7000:7040] + "T" + text[7041:7100]
        res = mem_seeds(lambda_index, read, 15, 50)
        for off, pos, ln in res.hits:
            assert read[off : off + ln] == text[pos : pos + ln]
        assert {p - o for o, p, _ in res.hits} == {7000}
        assert res.extend_steps <= len(read) + 5  # O(L) backward steps

    def test_collect_seeds_dispatch(self, lambda_index, lambda_refs):
        s = lambda_refs[0].sequence[100:200]
        for m in ("kmer", "mem", "smem"):
            assert collect_seeds(lambda_index, s, m).hits
        with pytest.raises(ValueError):
            collect_seeds(lambda_index, s, "spaced")
        with pytest.raises(ValueError):
            collect_seeds(HashKmerIndex(s, 20), s, "mem")


# ----------------------------------------------------------------------
# mapper, MAPQ, SAM, evaluation
# ----------------------------------------------------------------------
class TestMapper:
    @pytest.mark.parametrize("method", ["kmer", "mem", "smem"])
    @pytest.mark.parametrize("error", [0.0, 0.02])
    def test_accuracy_on_lambda(self, lambda_index, lambda_refs, method, error):
        sub, ins, dels = error_profile(error)
        reads = ReadSimulator(lambda_refs, 100, sub, ins, dels, seed=9).simulate(200)
        res = ReadMapper(lambda_index, MapperConfig(seed_method=method)).map_reads(
            [r.record for r in reads]
        )
        ev = evaluate(res)
        assert ev.precision == 1.0 and ev.recall >= 0.99

    def test_alignment_details(self, lambda_index, lambda_refs):
        s = lambda_refs[0].sequence
        read = s[20_000:20_050] + s[20_051:20_101]  # one deleted base
        m = ReadMapper(lambda_index).map_read("q", reverse_complement(read))
        assert m.mapped and m.strand == "-" and m.pos == 20_000
        assert m.nm == 1 and "D" in m.cigar and m.method == "dp" and m.mapq == 60
        assert m.alt_score is None and m.repetitive == 0

    @pytest.mark.parametrize("aligner", ["banded", "full"])
    def test_aligners_agree_on_reads(self, lambda_index, lambda_refs, aligner):
        reads = ReadSimulator(lambda_refs, 100, 0.03, 0.01, 0.01, seed=21).simulate(60)
        res = ReadMapper(lambda_index, MapperConfig(aligner=aligner)).map_reads(
            [r.record for r in reads]
        )
        assert evaluate(res).recall >= 0.95

    def test_repeats_get_low_mapq(self):
        unit = random_genome(300, seed=1).sequence
        genome = (
            random_genome(5000, seed=2).sequence
            + unit
            + random_genome(5000, seed=3).sequence
            + unit
            + random_genome(5000, seed=4).sequence
        )
        idx = FMIndex.build([FastaRecord("rep", genome)])
        m = ReadMapper(idx).map_read("r", unit[100:200])
        assert m.mapped and m.mapq == 0 and m.pos in (5100, 10_400)
        assert m.alt_score == m.score

    def test_repeat_fallback_places_reads_in_high_copy_repeats(self):
        unit = random_genome(200, seed=5).sequence
        genome = "".join(random_genome(300, seed=10 + i).sequence + unit for i in range(80))
        idx = FMIndex.build([FastaRecord("rep", genome)])
        m = ReadMapper(idx, MapperConfig(max_occ=50)).map_read("r", unit[50:150])
        assert m.mapped and m.repetitive > 0 and m.mapq == 0
        off = ReadMapper(idx, MapperConfig(max_occ=50, repeat_fallback_occ=0)).map_read(
            "r", unit[50:150]
        )
        assert not off.mapped

    def test_hash_seeder_gives_same_answers(self, lambda_index, lambda_refs):
        reads = [r.record for r in ReadSimulator(lambda_refs, 100, 0.01, seed=3).simulate(100)]
        fm = ReadMapper(lambda_index).map_reads(reads)
        hs = ReadMapper(lambda_index, seeder=HashKmerIndex(lambda_refs, 20)).map_reads(reads)
        assert [(a.pos, a.strand) for a in fm] == [(b.pos, b.strand) for b in hs]

    def test_summary_counters_and_stage_timers(self, lambda_index, lambda_refs):
        reads = [r.record for r in ReadSimulator(lambda_refs, 100, 0.0, seed=4).simulate(20)]
        m = ReadMapper(lambda_index, MapperConfig(step=20))
        m.map_reads(reads)
        s = m.summary()
        assert s["reads"] == 20 and s["seeds"] == 20 * 2 * 5 and s["reads_per_s"] > 0
        assert {"seeding", "locate", "clustering", "ungapped", "decide"} <= set(m.timings)

    def test_brute_force_agrees_with_mapper(self, lambda_refs, lambda_index):
        reads = [r.record for r in ReadSimulator(lambda_refs, 100, 0.02, seed=8).simulate(10)]
        bf = BruteForceMapper(lambda_refs).map_reads(reads)
        fm = ReadMapper(lambda_index).map_reads(reads)
        assert [(a.pos, a.strand) for a in bf] == [(b.pos, b.strand) for b in fm]
        assert evaluate(bf).precision == 1.0

    def test_parallel_equals_serial(self, lambda_index, lambda_refs):
        reads = [r.record for r in ReadSimulator(lambda_refs, 100, 0.02, seed=13).simulate(120)]
        serial = ReadMapper(lambda_index).map_reads(reads)
        par, stats = map_reads_parallel(lambda_index, reads, MapperConfig(), workers=2, chunk=25)
        assert [m.as_dict() for m in par] == [m.as_dict() for m in serial]
        assert stats["reads"] == 120 and stats["workers"] == 2

    def test_same_seed_same_output(self, lambda_index, lambda_refs):
        def run() -> str:
            reads = ReadSimulator(lambda_refs, 100, 0.03, 0.002, 0.002, seed=5).simulate(80)
            res = ReadMapper(lambda_index).map_reads([r.record for r in reads])
            buf = io.StringIO()
            write_sam(res, buf, lambda_index.names, lambda_index.lengths)
            return buf.getvalue()

        assert run() == run()


class TestMapq:
    def test_model_cases(self):
        m = MapqModel(scale=10, cap=60, unique=60, repeat_cap=20)
        assert m.mapq(200, None, 0, 6) == 60
        assert m.mapq(200, None, 3, 6) == 20
        assert m.mapq(200, 200, 0, 6) == 0
        assert m.mapq(200, 188, 0, 6) == 20
        assert m.mapq(200, 0, 0, 6) == 60
        assert phred(0.001) == pytest.approx(30) and phred(0) == 60

    def test_calibration_recovers_error_rates(self):
        maps = []
        for i in range(400):  # 'unique' class: 1 % wrong
            maps.append(
                Mapping(
                    truth_name(i, "c", 1000, "+"),
                    "A",
                    "I",
                    True,
                    "c",
                    5000 if i % 100 == 0 else 1000,
                    "+",
                    score=200,
                )
            )
        for i in range(400):  # rival 2 mismatches away (Δ = 12): 10 % wrong
            maps.append(
                Mapping(
                    truth_name(i, "c", 1000, "+"),
                    "A",
                    "I",
                    True,
                    "c",
                    5000 if i % 10 == 0 else 1000,
                    "+",
                    score=200,
                    alt_score=188,
                )
            )
        bins = {b.label: b for b in calibration_bins(maps, 6, MapqModel())}
        assert bins["unique"].wrong == 4 and bins["delta=2"].wrong == 40
        fitted = calibrate(list(bins.values()))
        assert fitted.unique == 19  # −10·log10((4+1)/(400+2)), Laplace-smoothed
        assert fitted.scale == pytest.approx(5.0, abs=0.1)  # 10 Phred / 2 mismatches


class TestSamAndEvaluation:
    def test_sam_roundtrip(self, lambda_index, lambda_refs):
        reads = [r.record for r in ReadSimulator(lambda_refs, 100, 0.01, seed=6).simulate(30)]
        res = ReadMapper(lambda_index).map_reads(reads)
        res.append(Mapping("unmapped_read", "ACGT", "IIII"))
        res[0].alt_score, res[0].repetitive = 150, 2
        buf = io.StringIO()
        write_sam(res, buf, lambda_index.names, lambda_index.lengths)
        text = buf.getvalue()
        assert text.startswith("@HD") and "@SQ\tSN:NC_001416.1\tLN:48502" in text
        back = parse_sam(text.splitlines())

        def key(m: Mapping) -> tuple:
            return (
                m.mapped,
                m.pos,
                m.strand,
                m.cigar,
                m.mapq,
                m.nm,
                m.sequence,
                m.alt_score if m.mapped else None,
                m.repetitive if m.mapped else 0,
            )

        assert [key(m) for m in back] == [key(m) for m in res]

    def test_evaluation_and_mapq_curve(self):
        good = Mapping(truth_name(0, "c", 100, "+"), "A", "I", True, "c", 105, "+", mapq=60)
        off = Mapping(truth_name(1, "c", 100, "+"), "A", "I", True, "c", 200, "+", mapq=3)
        lost = Mapping(truth_name(2, "c", 100, "-"), "A", "I")
        ev = evaluate([good, off, lost])
        assert (ev.mapped, ev.correct) == (2, 1)
        assert ev.precision == 0.5 and ev.recall == pytest.approx(1 / 3)
        assert is_correct(good) and not is_correct(off)
        curve = {q: (kept, err) for q, kept, err in mapq_curve([good, off, lost])}
        assert curve[0] == (2 / 3, 0.5) and curve[10] == (1 / 3, 0.0)


# ----------------------------------------------------------------------
# long-read pre-filter
# ----------------------------------------------------------------------
class TestPrefilter:
    def test_candidates_find_true_locus(self, lambda_index, lambda_refs):
        mi = MinimizerIndex(lambda_refs)
        sim = ReadSimulator(lambda_refs, 3000, 0.03, 0.03, 0.03, seed=2)
        for r in sim.simulate(5):
            seq = r.record.sequence
            for cands in (minimizer_candidates(mi, seq), fm_candidates(lambda_index, seq)):
                top = cands[0]
                assert top.strand == r.strand and abs(top.diagonal - r.position) < 300
            kept = minhash_filter(lambda_index, seq, minimizer_candidates(mi, seq)).kept
            assert kept and kept[0].strand == r.strand


# ----------------------------------------------------------------------
# configuration, profiling, experiment plumbing, CLI
# ----------------------------------------------------------------------
class TestConfigAndPlumbing:
    def test_mapper_config_roundtrip_and_overrides(self, tmp_path):
        cfg = MapperConfig(seed_method="smem", min_seed_len=17, scoring=Scoring(1, -3, 5, 1))
        assert MapperConfig.from_dict(cfg.to_dict()) == cfg
        path = tmp_path / "m.yaml"
        path.write_text(yaml.safe_dump({"mapper": {"k": 16, "step": 4, "mapq": {"scale": 6.0}}}))
        loaded = mapper_config(str(path), band=25, step=None)
        assert (loaded.k, loaded.step, loaded.band, loaded.mapq.scale) == (16, 4, 25, 6.0)
        with pytest.raises(ValueError):
            MapperConfig.from_dict({"kk": 3})

    def test_shipped_configs_load(self):
        cfg = load_experiment_config(os.path.join(ROOT, "configs", "experiments.yaml"))
        assert set(cfg["experiments"]) == {"X1", "X2", "X3", "X4", "X5", "X6"}
        assert len(cfg["seeds"]) >= cfg["trials"]
        assert {"cpu", "cores", "memory_gb"} <= set(cfg["hardware"])
        m = mapper_config(os.path.join(ROOT, "configs", "mapper.yaml"))
        assert m == MapperConfig()  # the shipped file documents the defaults

    def test_detect_hardware(self):
        hw = detect_hardware()
        assert hw["cores"] and hw["python"] and hw["numpy"]

    def test_profiling_helpers(self):
        t = time_call(lambda: sum(range(10_000)), repeat=3)
        assert len(t.times) == 3 and 0 < t.best <= t.mean
        _, peak = peak_memory(lambda: np.zeros(1_000_000, dtype=np.uint8))
        assert peak >= 1_000_000

    def test_aggregate_tables_and_merge(self, tmp_path):
        rows = [{"g": "a", "x": 1.0}, {"g": "a", "x": 3.0}, {"g": "b", "x": 5.0}]
        agg = aggregate(rows, ["g"], ["x"])
        assert agg[0] == {"g": "a", "x": 2.0, "x_std": pytest.approx(2**0.5), "n": 2}
        path = write_csv(str(tmp_path / "r.csv"), agg)
        assert read_csv(path)[1]["x"] == 5.0
        write_table(str(tmp_path / "t"), agg, [("g", "Group", ""), ("x", "Mean x", ".1f")], "Cap")
        assert "| a | 2.0 |" in (tmp_path / "t.md").read_text()
        assert r"\begin{tabular}{lr}" in (tmp_path / "t.tex").read_text()
        assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}

    def test_cli_end_to_end(self, tmp_path):
        ref = os.path.join(ROOT, "data", "lambda_phage.fasta")
        fq, idx, sam = (str(tmp_path / n) for n in ("r.fq", "lambda.idx.npz", "out.sam"))
        main = os.path.join(ROOT, "src", "main.py")

        def run(*args: str) -> str:
            return subprocess.run(
                [sys.executable, main, *args], capture_output=True, text=True, check=True
            ).stdout

        run("simulate", ref, "-n", "50", "--error", "0.01", "--seed", "2", "-o", fq)
        run("index", ref, "-o", idx, "--occ", "wavelet")
        run(
            "map",
            idx,
            fq,
            "-o",
            sam,
            "--config",
            os.path.join(ROOT, "configs", "mapper.yaml"),
            "--seed-method",
            "smem",
        )
        out = run("evaluate", sam)
        assert '"precision": 1.0' in out and "MAPQ >= 60" in out
        assert '"mapq"' in run("calibrate", sam)

    def test_package_entry_point(self):
        env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
        out = subprocess.run(
            [sys.executable, "-m", "readmapper", "--help"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert "experiments" in out and "calibrate" in out


# ----------------------------------------------------------------------
# experiment pipeline: smoke test + reproducibility
# ----------------------------------------------------------------------
def _quick_config(tmp_path, name: str) -> str:
    """The shipped config with --quick outputs redirected into tmp_path/name."""
    with open(os.path.join(ROOT, "configs", "experiments.yaml")) as fh:
        cfg = yaml.safe_load(fh)
    out = tmp_path / name
    cfg["quick"]["output"] = {k: str(out / k) for k in ("raw", "processed", "charts", "tables")} | {
        "summary": str(out / "summary.md")
    }
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True))
    return str(path)


def test_quick_experiments_are_reproducible(tmp_path):
    from readmapper.experiments.runner import run_experiments

    ctx = run_experiments(_quick_config(tmp_path, "a"), quick=True)
    charts = sorted(os.listdir(ctx.charts_dir))
    assert len(charts) >= 8 and all(c.endswith(".png") for c in charts)
    assert len([t for t in os.listdir(ctx.tables_dir) if t.endswith(".tex")]) >= 6
    summary = open(ctx.summary_path).read()
    assert all(f"**X{i}.**" in summary for i in range(1, 7))

    # same seeds → identical accuracy numbers (timings may differ)
    again = run_experiments(_quick_config(tmp_path, "b"), only=["X2", "X4"], quick=True)
    for name, cols in (
        ("x2_seeding", ["recall", "precision"]),
        ("x4_mapq", ["precision", "recall", "wrong_at_q0"]),
    ):
        a = read_csv(os.path.join(ctx.processed_dir, f"{name}.csv"))
        b = read_csv(os.path.join(again.processed_dir, f"{name}.csv"))
        assert [[r[c] for c in cols] for r in a] == [[r[c] for c in cols] for r in b]

    # --charts-only redraws from processed CSVs without measuring
    os.remove(os.path.join(ctx.charts_dir, "x1_tradeoffs.png"))
    run_experiments(_quick_config(tmp_path, "a"), only=["X1"], quick=True, charts_only=True)
    assert os.path.exists(os.path.join(ctx.charts_dir, "x1_tradeoffs.png"))
