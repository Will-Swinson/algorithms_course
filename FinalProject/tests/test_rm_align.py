"""Semi-global alignment: vectorized DP vs the plain-Python oracle,
traceback validity, and the ungapped fast path."""
import random

import pytest

from readmapper.align import (
    Scoring, reference_semiglobal_score, score_cigar, semiglobal_align, ungapped_mismatches,
)


def mutate(seq, rng, rate):
    out = []
    for c in seq:
        r = rng.random()
        if r < rate / 3:
            continue                                     # deletion
        if r < 2 * rate / 3:
            out.append(rng.choice("ACGT"))               # insertion
        if r < rate:
            out.append(rng.choice("ACGT".replace(c, "")))
        else:
            out.append(c)
    return "".join(out)


def test_exact_match_inside_window():
    aln = semiglobal_align("ACGTTGCA", "TTTTACGTTGCATTTT")
    assert (aln.score, aln.ref_start, aln.ref_end, aln.cigar, aln.edit_distance) == \
        (16, 4, 12, "8M", 0)


def test_single_mismatch_insertion_deletion():
    ref = "GGGG" + "ACGTACGTTTGCAGT" + "CCCC"
    assert semiglobal_align("ACGTACGATTGCAGT", ref).edit_distance == 1
    ins = semiglobal_align("ACGTACGTTTTGCAGT", ref)          # one extra T
    assert ins.edit_distance == 1 and "I" in ins.cigar
    dele = semiglobal_align("ACGTACGTTGCAGT", ref)          # one T missing
    assert dele.edit_distance == 1 and "D" in dele.cigar


@pytest.mark.parametrize("seed", range(40))
def test_score_matches_oracle_and_traceback_is_consistent(seed):
    rng = random.Random(seed)
    ref = "".join(rng.choice("ACGT") for _ in range(rng.randint(20, 70)))
    start = rng.randrange(0, len(ref) // 3)
    read = mutate(ref[start:start + rng.randint(10, 40)], rng, 0.15) or "A"
    sc = Scoring(match=rng.choice([1, 2]), mismatch=-rng.choice([3, 4]), gap=rng.choice([5, 6]))
    aln = semiglobal_align(read, ref, sc)
    assert aln.score == reference_semiglobal_score(read, ref, sc)
    rescored, nm = score_cigar(read, ref, aln.ref_start, aln.cigar, sc)
    assert (rescored, nm) == (aln.score, aln.edit_distance)
    consumed = sum(int(n) for n, op in __import__("re").findall(r"(\d+)([MD])", aln.cigar))
    assert aln.ref_end - aln.ref_start == consumed


def test_n_never_matches():
    assert semiglobal_align("ANA", "ANA").edit_distance == 1
    assert ungapped_mismatches("ACNT", "ACNT") == 1


def test_ungapped():
    assert ungapped_mismatches("ACGTACGT", "ACGAACGA") == 2
    with pytest.raises(ValueError):
        ungapped_mismatches("ACG", "AC")


def test_empty_read():
    assert semiglobal_align("", "ACGT").cigar == ""
