"""Suffix array, occurrence tables, FM-index and the hash baseline."""
import random

import numpy as np
import pytest

from readmapper.index import (
    CheckpointOcc, DenseOcc, FMIndex, HashKmerIndex, encode, suffix_array, suffix_array_naive,
)
from readmapper.io import FastaRecord


def occurrences(text, p):
    return [i for i in range(len(text) - len(p) + 1) if text.startswith(p, i)]


@pytest.mark.parametrize("seed", range(20))
def test_suffix_array_matches_naive(seed):
    rng = random.Random(seed)
    codes = [rng.randint(1, rng.choice([2, 4, 5])) for _ in range(rng.randint(1, 200))] + [0]
    assert suffix_array(codes).tolist() == suffix_array_naive(codes)


def test_encode():
    assert encode("$ACGTN").tolist() == [0, 1, 2, 3, 4, 5]
    assert encode("acgtx").tolist() == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("rate", [1, 3, 64])
def test_occ_backends_agree(rate):
    rng = np.random.default_rng(rate)
    bwt = rng.integers(0, 6, 1000).astype(np.uint8)
    ck, dense = CheckpointOcc(bwt, 6, rate), DenseOcc(bwt, 6)
    for i in list(range(0, 1001, 7)) + [1000]:
        for c in range(6):
            expect = int(np.count_nonzero(bwt[:i] == c))
            assert ck.occ(c, i) == dense.occ(c, i) == expect
    assert dense.nbytes() >= ck.nbytes()          # equal when rate = 1


@pytest.mark.parametrize("occ", ["checkpoint", "dense"])
@pytest.mark.parametrize("sample", [1, 4, 32])
def test_fm_index_find_matches_brute_force(occ, sample):
    rng = random.Random(sample)
    text = "".join(rng.choice("ACGT") for _ in range(3000))
    idx = FMIndex.build(text, sa_sample=sample, occ=occ, occ_rate=16)
    for _ in range(60):
        i = rng.randrange(2990)
        p = text[i:i + rng.randint(1, 12)]
        assert idx.count(p) == len(occurrences(text, p))
        assert idx.find(p) == occurrences(text, p)
    assert idx.count("ACGTN") == 0 and idx.count("$") == 0


def test_multi_contig_coordinates():
    refs = [FastaRecord("c1", "ACGTACGTAA"), FastaRecord("c2", "TTACGTCC")]
    idx = FMIndex.build(refs, sa_sample=2)
    hits = sorted(idx.to_contig(p) for p in idx.find("ACGT"))
    assert hits == [("c1", 0), ("c1", 4), ("c2", 2)]
    assert idx.count("AATT") == 0                   # no match across the '$' separator
    assert idx.reference(*idx.contig_bounds(1)) == "TTACGTCC"


def test_lf_walks_backwards():
    text = "GATTACAGATTACA"
    idx = FMIndex.build(text, sa_sample=1)
    # row of the suffix at position p → LF gives the row of position p − 1
    rows = {idx.locate_row(r): r for r in range(idx.n)}
    for p in range(1, len(text)):
        assert idx.lf(rows[p]) == rows[p - 1]


def test_save_load_roundtrip(tmp_path, lambda_index, lambda_refs):
    path = str(tmp_path / "lambda.idx.npz")
    lambda_index.save(path)
    again = FMIndex.load(path)
    s = lambda_refs[0].sequence
    for p in (s[100:125], s[40_000:40_020], "GGGCGGCG"):
        assert again.find(p) == lambda_index.find(p)
    assert again.names == ["NC_001416.1"] and again.lengths == [48_502]


def test_memory_accounting(lambda_index):
    parts = lambda_index.nbytes()
    assert parts["total"] == sum(v for k, v in parts.items() if k != "total")
    assert 2 < lambda_index.bytes_per_base() < 6


def test_seed_positions_respects_max_occ():
    idx = FMIndex.build("ACGT" * 50 + "GGGTTTCCCAAA")
    assert idx.seed_positions("ACGTACGT", max_occ=5) is None
    assert idx.seed_positions("GGGTTTCC", max_occ=5) == [200]


def test_hash_index_agrees_with_fm(lambda_refs, lambda_index):
    h = HashKmerIndex(lambda_refs, k=12)
    s = lambda_refs[0].sequence
    for i in range(0, 40_000, 997):
        kmer = s[i:i + 12]
        assert sorted(h.seed_positions(kmer, 1000)) == lambda_index.find(kmer)
    with pytest.raises(ValueError):
        h.seed_positions("ACGT", 10)
    assert h.nbytes() > 20 * len(s)                # tens of bytes per base
