"""
Extension: semi-global alignment of a read against a reference window.

The whole read must align (global in the read), but it may start and
end anywhere in the window (local in the reference) — the alignment
mode of short-read mappers. Linear gap penalty in this prototype
(affine gaps, Gotoh 1982, are on the roadmap).

    H[0][j] = 0                                    free reference start
    H[i][j] = max(H[i−1][j−1] + s(read_i, ref_j),  match / mismatch
                  H[i−1][j] − g,                   read base inserted
                  H[i][j−1] − g)                   reference base deleted
    score   = max_j H[L][j]                        free reference end

Vectorization: the left-neighbour term blocks a plain row-wise numpy
update, but unrolling it gives

    H[i][j] = max_{k ≤ j} (D[k] − g·(j − k)) = cummax(D[k] + g·k) − g·j

where D holds the diagonal and vertical terms — one
np.maximum.accumulate per row. A read of length L against a window of
width W costs O(L·W) work but only L numpy calls.

ungapped_mismatches() is the fast path: if seeding already put the
read on a diagonal with few mismatches, the DP is skipped.
"""
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

_LUT = np.full(256, 4, dtype=np.int8)
for _i, _c in enumerate("ACGT"):
    _LUT[ord(_c)] = _i


def _codes(seq: str) -> np.ndarray:
    return _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]


@dataclass(frozen=True)
class Scoring:
    match: int = 2
    mismatch: int = -4
    gap: int = 6                 # penalty per gap base (positive)

    def max_score(self, length: int) -> int:
        return self.match * length


@dataclass
class Alignment:
    score: int
    ref_start: int               # within the window / reference given
    ref_end: int
    cigar: str
    edit_distance: int           # NM: mismatches + inserted + deleted bases


def _cigar(ops: List[str]) -> str:
    if not ops:
        return ""
    out, run, last = [], 0, ops[0]
    for op in ops:
        if op == last:
            run += 1
        else:
            out.append(f"{run}{last}")
            last, run = op, 1
    out.append(f"{run}{last}")
    return "".join(out)


def semiglobal_align(read: str, ref: str, scoring: Scoring = Scoring()) -> Alignment:
    L, W = len(read), len(ref)
    if L == 0:
        return Alignment(0, 0, 0, "", 0)
    r, f = _codes(read), _codes(ref)
    g = scoring.gap
    H = np.zeros((L + 1, W + 1), dtype=np.int32)
    gj = g * np.arange(W + 1, dtype=np.int32)
    for i in range(1, L + 1):
        prev = H[i - 1]
        # N (code 4) never matches, even against N
        s = np.where((f == r[i - 1]) & (f != 4), scoring.match, scoring.mismatch)
        D = np.empty(W + 1, dtype=np.int32)
        D[0] = prev[0] - g
        np.maximum(prev[:-1] + s, prev[1:] - g, out=D[1:])
        H[i] = np.maximum.accumulate(D + gj) - gj
    j = int(np.argmax(H[L]))
    score, end = int(H[L, j]), j
    ops: List[str] = []
    nm = 0
    i = L
    while i > 0:
        h = H[i, j]
        if j > 0:
            match = r[i - 1] == f[j - 1] and r[i - 1] != 4
            diag = H[i - 1, j - 1] + (scoring.match if match else scoring.mismatch)
            if h == diag:
                ops.append("M")
                nm += 0 if match else 1
                i, j = i - 1, j - 1
                continue
        if h == H[i - 1, j] - g:
            ops.append("I")
            nm += 1
            i -= 1
            continue
        ops.append("D")                      # h == H[i][j−1] − g
        nm += 1
        j -= 1
    ops.reverse()
    return Alignment(score, j, end, _cigar(ops), nm)


def ungapped_mismatches(read: str, ref: str) -> int:
    """Hamming distance of equal-length strings (N counts as a mismatch)."""
    if len(read) != len(ref):
        raise ValueError("ungapped comparison needs equal lengths")
    a, b = _codes(read), _codes(ref)
    return int(np.count_nonzero((a != b) | (a == 4)))


def reference_semiglobal_score(read: str, ref: str, scoring: Scoring = Scoring()) -> int:
    """Plain O(L·W) Python DP (no vectorization) — the test oracle."""
    L, W = len(read), len(ref)
    g = scoring.gap
    prev = [0] * (W + 1)
    for i in range(1, L + 1):
        cur = [prev[0] - g] + [0] * W
        for j in range(1, W + 1):
            m = scoring.match if read[i - 1] == ref[j - 1] and read[i - 1] != "N" \
                else scoring.mismatch
            cur[j] = max(prev[j - 1] + m, prev[j] - g, cur[j - 1] - g)
        prev = cur
    return max(prev)


def score_cigar(read: str, ref: str, start: int, cigar: str,
                scoring: Scoring = Scoring()) -> Tuple[int, int]:
    """(score, edit distance) of an alignment given as CIGAR — used to
    check tracebacks."""
    import re
    i, j, score, nm = 0, start, 0, 0
    for n, op in re.findall(r"(\d+)([MID])", cigar):
        n = int(n)
        if op == "M":
            for _ in range(n):
                ok = read[i] == ref[j] and read[i] != "N"
                score += scoring.match if ok else scoring.mismatch
                nm += 0 if ok else 1
                i, j = i + 1, j + 1
        elif op == "I":
            score -= scoring.gap * n
            nm += n
            i += n
        else:
            score -= scoring.gap * n
            nm += n
            j += n
    if i != len(read):
        raise ValueError("CIGAR does not consume the whole read")
    return score, nm
