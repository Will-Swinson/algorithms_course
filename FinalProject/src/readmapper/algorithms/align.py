"""Extension: semi-global alignment of a read against a reference window.

The whole read must align (global in the read), but it may start and end
anywhere in the window (local in the reference). This is the alignment
mode of short-read mappers. Gaps are affine (Gotoh 1982): a gap of
length ``g`` costs ``gap_open + gap_extend·g``. Linear gaps are the
special case ``gap_open = 0``.

Recurrences (``s`` = match or mismatch score, ``o``/``e`` = open/extend)::

    F[i][j] = max(H[i−1][j] − o − e, F[i−1][j] − e)     read base inserted (I)
    E[i][j] = max(H[i][j−1] − o − e, E[i][j−1] − e)     reference base deleted (D)
    H[i][j] = max(H[i−1][j−1] + s, E[i][j], F[i][j])
    H[0][j] = 0  (free reference start),   score = max_j H[L][j]  (free end)

**Row vectorization.** ``F`` and the diagonal term depend only on row
``i − 1``. Only ``E`` runs along the row. Writing ``G = max(diag, F)``
and unrolling ``E`` gives

    E[i][j] = max_{k<j} (G[i][k] + e·k) − o − e·j

which is an exclusive running maximum: one ``np.maximum.accumulate``
per row (unrolling the H→E→H path is safe because opening twice is
never better than extending once when ``o ≥ 0``).

**Band.** :func:`banded_align` keeps only the ``2·band + 1`` cells per
row around the expected diagonal (Ukkonen 1985), stored in diagonal
coordinates ``b = j − i − offset``. The diagonal predecessor is then the
same ``b``, the vertical one ``b + 1`` and the horizontal one ``b − 1``,
so the same vectorization applies and the work drops from O(L·W) to
O(L·band).

:func:`ungapped_mismatches` is the fast path used when seeding already
put the read on a diagonal with few mismatches.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

NEG = -(1 << 28)  # "minus infinity" that cannot overflow int32 here

_LUT = np.full(256, 4, dtype=np.int8)
for _i, _c in enumerate("ACGT"):
    _LUT[ord(_c)] = _i


def _codes(seq: str) -> np.ndarray:
    return _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]


@dataclass(frozen=True)
class Scoring:
    """Alignment scores (penalties are positive numbers).

    Attributes:
        match: Score of a matching base pair.
        mismatch: Score of a mismatch (negative).
        gap_open: Extra penalty for opening a gap.
        gap_extend: Penalty per gap base.
    """

    match: int = 2
    mismatch: int = -4
    gap_open: int = 4
    gap_extend: int = 2

    def max_score(self, length: int) -> int:
        """Score of a perfect alignment of ``length`` bases."""
        return self.match * length

    def gap_cost(self, length: int) -> int:
        """Penalty of one gap of ``length`` bases."""
        return self.gap_open + self.gap_extend * length if length > 0 else 0


@dataclass
class Alignment:
    """Result of aligning a read to a reference window.

    Attributes:
        score: Alignment score.
        ref_start: First aligned window column (0-based, inclusive).
        ref_end: Last aligned window column (exclusive).
        cigar: CIGAR string over ``M``/``I``/``D``.
        edit_distance: Mismatches plus inserted and deleted bases (NM).
    """

    score: int
    ref_start: int
    ref_end: int
    cigar: str
    edit_distance: int


def _cigar(ops: list[str]) -> str:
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
    """Affine-gap semi-global alignment over the whole window.

    Args:
        read: Read sequence (aligned end to end).
        ref: Reference window (free start and end).
        scoring: Scores.

    Returns:
        The best alignment; ``ref_start``/``ref_end`` are window columns.
    """
    L, W = len(read), len(ref)
    if L == 0:
        return Alignment(0, 0, 0, "", 0)
    r, f = _codes(read), _codes(ref)
    o, e = scoring.gap_open, scoring.gap_extend
    # substitution scores for every (read base, window column) pair, once
    S = np.where((f[None, :] == r[:, None]) & (f[None, :] != 4), scoring.match, scoring.mismatch)
    S = S.astype(np.int32)
    H = np.empty((L + 1, W + 1), dtype=np.int32)
    E = np.full((L + 1, W + 1), NEG, dtype=np.int32)
    F = np.full((L + 1, W + 1), NEG, dtype=np.int32)
    H[0] = 0
    ej = (e * np.arange(W + 1)).astype(np.int32)
    oej = (o + ej[1:]).astype(np.int32)
    D = np.empty(W + 1, dtype=np.int32)
    D[0] = NEG
    G, T, t1, t2 = (np.empty(W + 1, dtype=np.int32) for _ in range(4))
    for i in range(1, L + 1):
        Hp = H[i - 1]
        np.subtract(Hp, o + e, out=t1)
        np.subtract(F[i - 1], e, out=t2)
        np.maximum(t1, t2, out=F[i])
        np.add(Hp[:-1], S[i - 1], out=D[1:])
        np.maximum(D, F[i], out=G)
        np.add(G, ej, out=T)
        np.maximum.accumulate(T, out=T)
        np.subtract(T[:-1], oej, out=E[i, 1:])
        np.maximum(G, E[i], out=H[i])
    end = int(np.argmax(H[L]))
    score = int(H[L, end])
    Hl, El, Fl, Sl = H.tolist(), E.tolist(), F.tolist(), S.tolist()

    def diag(i: int, j: int) -> int:
        return Hl[i - 1][j - 1] + Sl[i - 1][j - 1] if j > 0 else NEG

    ops: list[str] = []
    nm, i, j, state = 0, L, end, "H"
    while i > 0:
        if state in ("H", "G"):
            d = diag(i, j)
            g = max(d, Fl[i][j])
            if state == "H" and Hl[i][j] != g:
                state = "E"
                continue
            if g == d:
                ops.append("M")
                nm += r[i - 1] != f[j - 1] or r[i - 1] == 4
                i, j, state = i - 1, j - 1, "H"
            else:
                state = "F"
        elif state == "F":
            ops.append("I")
            nm += 1
            state = "H" if Fl[i][j] == Hl[i - 1][j] - o - e else "F"
            i -= 1
        else:  # E
            ops.append("D")
            nm += 1
            g_left = max(diag(i, j - 1), Fl[i][j - 1])
            state = "G" if El[i][j] == g_left - o - e else "E"
            j -= 1
    ops.reverse()
    return Alignment(score, j, end, _cigar(ops), int(nm))


def banded_align(
    read: str, ref: str, scoring: Scoring = Scoring(), band: int = 15, offset: int = 0
) -> Alignment:
    """Affine-gap semi-global alignment restricted to a diagonal band.

    Cell ``(i, j)`` is computed only when ``offset <= j − i <= offset + 2·band``.
    In the mapper the window starts ``band`` bases before the seeded
    diagonal, so ``offset = 0`` centres the band on it.

    Args:
        read: Read sequence.
        ref: Reference window.
        scoring: Scores.
        band: Half-width of the band.
        offset: Diagonal ``j − i`` of the band's left edge.

    Returns:
        The best alignment inside the band.
    """
    L, W = len(read), len(ref)
    if L == 0:
        return Alignment(0, 0, 0, "", 0)
    if band < 0:
        raise ValueError("band must be >= 0")
    r, f = _codes(read), _codes(ref)
    o, e = scoring.gap_open, scoring.gap_extend
    B = 2 * band + 1
    bs = np.arange(B)
    # window column of every band cell, its validity and substitution score, once
    J = np.arange(1, L + 1)[:, None] + offset + bs[None, :]
    invalid = (J < 0) | (J > W)
    refc = np.concatenate((f, [4])).astype(np.int8)[np.clip(J - 1, 0, W)]
    S = np.where((refc == r[:, None]) & (refc != 4), scoring.match, scoring.mismatch)
    S = np.where(J >= 1, S, NEG).astype(np.int32)  # column 0 has no diagonal predecessor
    eb = (e * bs).astype(np.int32)
    oeb = (o + eb[1:]).astype(np.int32)
    H = np.full((L + 1, B), NEG, dtype=np.int32)
    E = np.full((L + 1, B), NEG, dtype=np.int32)
    F = np.full((L + 1, B), NEG, dtype=np.int32)
    j0 = offset + bs
    H[0][(j0 >= 0) & (j0 <= W)] = 0
    D, G, T, t1, t2 = (np.empty(B, dtype=np.int32) for _ in range(5))
    for i in range(1, L + 1):
        Hp = H[i - 1]
        np.add(Hp, S[i - 1], out=D)
        np.subtract(Hp[1:], o + e, out=t1[:-1])
        np.subtract(F[i - 1, 1:], e, out=t2[:-1])
        np.maximum(t1[:-1], t2[:-1], out=F[i, :-1])
        np.maximum(D, F[i], out=G)
        np.copyto(G, NEG, where=invalid[i - 1])
        np.add(G, eb, out=T)
        np.maximum.accumulate(T, out=T)
        np.subtract(T[:-1], oeb, out=E[i, 1:])
        np.maximum(G, E[i], out=H[i])
        np.copyto(H[i], NEG, where=invalid[i - 1])
    last_j = L + offset + bs
    row = np.where((last_j >= 0) & (last_j <= W), H[L], NEG)
    b = int(np.argmax(row))
    score = int(row[b])
    end = L + offset + b
    if score <= NEG // 2:  # the band never reaches the window: no alignment
        return Alignment(NEG, 0, 0, "", L)
    Hl, El, Fl, Sl = H.tolist(), E.tolist(), F.tolist(), S.tolist()

    def diag(i: int, b: int) -> int:
        return Hl[i - 1][b] + Sl[i - 1][b] if i + offset + b >= 1 else NEG

    ops: list[str] = []
    nm, i, state = 0, L, "H"
    while i > 0:
        if state in ("H", "G"):
            d = diag(i, b)
            g = max(d, Fl[i][b])
            if state == "H" and Hl[i][b] != g:
                state = "E"
                continue
            if g == d:
                jj = i + offset + b
                ops.append("M")
                nm += r[i - 1] != f[jj - 1] or r[i - 1] == 4
                i, state = i - 1, "H"
            else:
                state = "F"
        elif state == "F":
            ops.append("I")
            nm += 1
            state = "H" if Fl[i][b] == Hl[i - 1][b + 1] - o - e else "F"
            i, b = i - 1, b + 1
        else:  # E
            ops.append("D")
            nm += 1
            g_left = max(diag(i, b - 1), Fl[i][b - 1])
            state = "G" if El[i][b] == g_left - o - e else "E"
            b -= 1
    ops.reverse()
    return Alignment(score, offset + b, end, _cigar(ops), int(nm))


def ungapped_mismatches(read: str, ref: str) -> int:
    """Hamming distance of equal-length strings (N counts as a mismatch).

    Raises:
        ValueError: If the lengths differ.
    """
    if len(read) != len(ref):
        raise ValueError("ungapped comparison needs equal lengths")
    a, b = _codes(read), _codes(ref)
    return int(np.count_nonzero((a != b) | (a == 4)))


def reference_affine_score(
    read: str,
    ref: str,
    scoring: Scoring = Scoring(),
    band: int | None = None,
    offset: int = 0,
) -> int:
    """Plain-Python Gotoh DP, the test oracle for both aligners.

    Args:
        read: Read sequence.
        ref: Reference window.
        scoring: Scores.
        band: If given, only cells with ``offset <= j − i <= offset + 2·band``.
        offset: Band's left diagonal.

    Returns:
        The optimal semi-global score.
    """
    L, W = len(read), len(ref)
    o, e = scoring.gap_open, scoring.gap_extend

    def inside(i: int, j: int) -> bool:
        return band is None or offset <= j - i <= offset + 2 * band

    H = [[0 if inside(0, j) else NEG for j in range(W + 1)]]
    Fp = [NEG] * (W + 1)
    for i in range(1, L + 1):
        Hc, Ec, Fc = [NEG] * (W + 1), [NEG] * (W + 1), [NEG] * (W + 1)
        for j in range(W + 1):
            if not inside(i, j):
                continue
            Fc[j] = max(H[i - 1][j] - o - e, Fp[j] - e)
            if j > 0:
                Ec[j] = max(Hc[j - 1] - o - e, Ec[j - 1] - e)
                m = scoring.match if read[i - 1] == ref[j - 1] and read[i - 1] != "N" else None
                diag = H[i - 1][j - 1] + (m if m is not None else scoring.mismatch)
            else:
                diag = NEG
            Hc[j] = max(diag, Ec[j], Fc[j])
        H.append(Hc)
        Fp = Fc
    return max((H[L][j] for j in range(W + 1) if inside(L, j)), default=NEG)


def score_cigar(
    read: str, ref: str, start: int, cigar: str, scoring: Scoring = Scoring()
) -> tuple[int, int]:
    """Score an alignment given as CIGAR (used to check tracebacks).

    Args:
        read: Read sequence.
        ref: Reference window.
        start: Window column of the first aligned base.
        cigar: CIGAR over ``M``/``I``/``D``.
        scoring: Scores.

    Returns:
        ``(score, edit distance)``.

    Raises:
        ValueError: If the CIGAR does not consume the whole read.
    """
    i, j, score, nm = 0, start, 0, 0
    for n_str, op in re.findall(r"(\d+)([MID])", cigar):
        n = int(n_str)
        if op == "M":
            for _ in range(n):
                ok = read[i] == ref[j] and read[i] != "N"
                score += scoring.match if ok else scoring.mismatch
                nm += 0 if ok else 1
                i, j = i + 1, j + 1
        elif op == "I":
            score -= scoring.gap_cost(n)
            nm += n
            i += n
        else:
            score -= scoring.gap_cost(n)
            nm += n
            j += n
    if i != len(read):
        raise ValueError("CIGAR does not consume the whole read")
    return score, nm
