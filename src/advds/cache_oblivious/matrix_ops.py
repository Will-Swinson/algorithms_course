"""
Cache-oblivious matrix algorithms: recursive divide-and-conquer that
is efficient for every cache size and block size at once, without
knowing either.

The idea: split the problem in halves along its largest dimension
until it is tiny. At *some* level of the recursion the subproblems fit
in the cache — whatever its size — and from then on they cost only
their compulsory block transfers.

    traversal       Z-order (Morton) visit of all n × n cells, versus
                    row-major and column-major
    transpose       naive: B[j][i] = A[i][j] row by row — reads A
                    contiguously but writes B down a column, one block
                    transfer per element once a column exceeds the cache:
                    Θ(n²) misses. Recursive: transpose the four quadrants
                    (or halves) separately: Θ(n²/B) misses (tall cache)
    multiplication  naive i-j-k: the inner loop walks B down a column,
                    Θ(n³) misses for large n; i-k-j walks rows (better
                    constant, still Θ(n³/B)); recursive 8-way split:
                    Θ(n³/(B√M)) — optimal

Every algorithm comes in two forms with identical control flow:
    *_lists     the computation on flat Python lists (row-major), for
                correctness and wall-clock timing
    *_trace     the byte addresses it touches, in order, for the cache
                simulator (8-byte elements; A, B, C at disjoint bases)
and numpy-tiled versions (transpose_tiled_numpy) show the effect on real
hardware, where numpy removes the interpreter overhead.
"""
from typing import Iterator, List, Tuple

import numpy as np

ELEM = 8                                   # bytes per element (float64)


# ----------------------------------------------------------------------
# traversal orders
# ----------------------------------------------------------------------
def morton_encode(i: int, j: int) -> int:
    """Interleave the bits of (i, j): Z-order index."""
    z, bit = 0, 0
    while i or j:
        z |= (j & 1) << (2 * bit) | (i & 1) << (2 * bit + 1)
        i >>= 1
        j >>= 1
        bit += 1
    return z


def morton_decode(z: int) -> Tuple[int, int]:
    i = j = bit = 0
    while z:
        j |= (z & 1) << bit
        i |= ((z >> 1) & 1) << bit
        z >>= 2
        bit += 1
    return i, j


def row_major(n: int) -> Iterator[Tuple[int, int]]:
    for i in range(n):
        for j in range(n):
            yield i, j


def column_major(n: int) -> Iterator[Tuple[int, int]]:
    for j in range(n):
        for i in range(n):
            yield i, j


def recursive_traversal(rows: int, cols: int = None, r0: int = 0,
                        c0: int = 0) -> Iterator[Tuple[int, int]]:
    """Visit every cell of a rows × cols block by recursive halving of
    the longer side (Z-order for powers of two, any shape otherwise)."""
    cols = rows if cols is None else cols
    if rows == 0 or cols == 0:
        return
    if rows == 1 and cols == 1:
        yield r0, c0
        return
    if rows >= cols:
        h = rows // 2
        yield from recursive_traversal(h, cols, r0, c0)
        yield from recursive_traversal(rows - h, cols, r0 + h, c0)
    else:
        h = cols // 2
        yield from recursive_traversal(rows, h, r0, c0)
        yield from recursive_traversal(rows, cols - h, r0, c0 + h)


def traversal_trace(order: Iterator[Tuple[int, int]], n: int) -> Iterator[int]:
    """Addresses read when visiting a row-major n × n matrix in `order`."""
    for i, j in order:
        yield (i * n + j) * ELEM


# ----------------------------------------------------------------------
# transpose
# ----------------------------------------------------------------------
def _flat(A) -> Tuple[List[float], int]:
    a = np.asarray(A, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("expected a square matrix")
    return a.ravel().tolist(), a.shape[0]


def transpose_naive_lists(A) -> np.ndarray:
    a, n = _flat(A)
    b = [0.0] * (n * n)
    for i in range(n):
        for j in range(n):
            b[j * n + i] = a[i * n + j]
    return np.array(b).reshape(n, n)


def transpose_recursive_lists(A, base: int = 8) -> np.ndarray:
    a, n = _flat(A)
    b = [0.0] * (n * n)

    def rec(r0, c0, rows, cols):
        if rows <= base and cols <= base:
            for i in range(r0, r0 + rows):
                for j in range(c0, c0 + cols):
                    b[j * n + i] = a[i * n + j]
        elif rows >= cols:
            h = rows // 2
            rec(r0, c0, h, cols)
            rec(r0 + h, c0, rows - h, cols)
        else:
            h = cols // 2
            rec(r0, c0, rows, h)
            rec(r0, c0 + h, rows, cols - h)

    rec(0, 0, n, n)
    return np.array(b).reshape(n, n)


def transpose_naive_trace(n: int) -> Iterator[int]:
    base_b = n * n * ELEM
    for i in range(n):
        for j in range(n):
            yield (i * n + j) * ELEM
            yield base_b + (j * n + i) * ELEM


def transpose_recursive_trace(n: int, base: int = 8) -> Iterator[int]:
    base_b = n * n * ELEM

    def rec(r0, c0, rows, cols):
        if rows <= base and cols <= base:
            for i in range(r0, r0 + rows):
                for j in range(c0, c0 + cols):
                    yield (i * n + j) * ELEM
                    yield base_b + (j * n + i) * ELEM
        elif rows >= cols:
            h = rows // 2
            yield from rec(r0, c0, h, cols)
            yield from rec(r0 + h, c0, rows - h, cols)
        else:
            h = cols // 2
            yield from rec(r0, c0, rows, h)
            yield from rec(r0, c0 + h, rows, cols - h)

    yield from rec(0, 0, n, n)


def transpose_naive_numpy(A: np.ndarray) -> np.ndarray:
    """Row of A → column of B, one numpy row copy at a time (each write
    lands in a different cache line of B)."""
    n = A.shape[0]
    B = np.empty((A.shape[1], n), dtype=A.dtype)
    for i in range(n):
        B[:, i] = A[i, :]
    return B


def transpose_tiled_numpy(A: np.ndarray, base: int = 64) -> np.ndarray:
    """Recursive halving down to base × base tiles, each transposed by
    one numpy copy — the cache-oblivious recursion on real hardware."""
    B = np.empty((A.shape[1], A.shape[0]), dtype=A.dtype)

    def rec(r0, c0, rows, cols):
        if rows <= base and cols <= base:
            B[c0:c0 + cols, r0:r0 + rows] = A[r0:r0 + rows, c0:c0 + cols].T
        elif rows >= cols:
            h = rows // 2
            rec(r0, c0, h, cols)
            rec(r0 + h, c0, rows - h, cols)
        else:
            h = cols // 2
            rec(r0, c0, rows, h)
            rec(r0, c0 + h, rows, cols - h)

    rec(0, 0, A.shape[0], A.shape[1])
    return B


# ----------------------------------------------------------------------
# multiplication
# ----------------------------------------------------------------------
def matmul_naive_lists(A, B, order: str = "ijk") -> np.ndarray:
    """Triple loop on flat lists; order 'ijk' (dot products, B walked by
    column) or 'ikj' (B walked by row)."""
    a, n = _flat(A)
    b, m = _flat(B)
    if n != m:
        raise ValueError("matrices must have the same size")
    c = [0.0] * (n * n)
    if order == "ijk":
        for i in range(n):
            for j in range(n):
                s = 0.0
                for k in range(n):
                    s += a[i * n + k] * b[k * n + j]
                c[i * n + j] = s
    elif order == "ikj":
        for i in range(n):
            for k in range(n):
                aik = a[i * n + k]
                row = k * n
                out = i * n
                for j in range(n):
                    c[out + j] += aik * b[row + j]
    else:
        raise ValueError("order must be 'ijk' or 'ikj'")
    return np.array(c).reshape(n, n)


def matmul_recursive_lists(A, B, base: int = 8) -> np.ndarray:
    """C = A·B by splitting the largest of the three dimensions in half
    (C += A_part · B_part), down to base-size blocks."""
    a, n = _flat(A)
    b, m = _flat(B)
    if n != m:
        raise ValueError("matrices must have the same size")
    c = [0.0] * (n * n)

    def rec(i0, j0, k0, ni, nj, nk):
        if ni <= base and nj <= base and nk <= base:
            for i in range(i0, i0 + ni):
                for k in range(k0, k0 + nk):
                    aik = a[i * n + k]
                    for j in range(j0, j0 + nj):
                        c[i * n + j] += aik * b[k * n + j]
            return
        if ni >= nj and ni >= nk:
            h = ni // 2
            rec(i0, j0, k0, h, nj, nk)
            rec(i0 + h, j0, k0, ni - h, nj, nk)
        elif nj >= nk:
            h = nj // 2
            rec(i0, j0, k0, ni, h, nk)
            rec(i0, j0 + h, k0, ni, nj - h, nk)
        else:
            h = nk // 2
            rec(i0, j0, k0, ni, nj, h)
            rec(i0, j0, k0 + h, ni, nj, nk - h)

    rec(0, 0, 0, n, n, n)
    return np.array(c).reshape(n, n)


def matmul_naive_trace(n: int, order: str = "ijk") -> Iterator[int]:
    base_b, base_c = n * n * ELEM, 2 * n * n * ELEM
    if order == "ijk":
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    yield (i * n + k) * ELEM
                    yield base_b + (k * n + j) * ELEM
                yield base_c + (i * n + j) * ELEM
    else:
        for i in range(n):
            for k in range(n):
                yield (i * n + k) * ELEM
                for j in range(n):
                    yield base_b + (k * n + j) * ELEM
                    yield base_c + (i * n + j) * ELEM


def matmul_recursive_trace(n: int, base: int = 8) -> Iterator[int]:
    base_b, base_c = n * n * ELEM, 2 * n * n * ELEM

    def rec(i0, j0, k0, ni, nj, nk):
        if ni <= base and nj <= base and nk <= base:
            for i in range(i0, i0 + ni):
                for k in range(k0, k0 + nk):
                    yield (i * n + k) * ELEM
                    for j in range(j0, j0 + nj):
                        yield base_b + (k * n + j) * ELEM
                        yield base_c + (i * n + j) * ELEM
            return
        if ni >= nj and ni >= nk:
            h = ni // 2
            yield from rec(i0, j0, k0, h, nj, nk)
            yield from rec(i0 + h, j0, k0, ni - h, nj, nk)
        elif nj >= nk:
            h = nj // 2
            yield from rec(i0, j0, k0, ni, h, nk)
            yield from rec(i0, j0 + h, k0, ni, nj - h, nk)
        else:
            h = nk // 2
            yield from rec(i0, j0, k0, ni, nj, h)
            yield from rec(i0, j0, k0 + h, ni, nj, nk - h)

    yield from rec(0, 0, 0, n, n, n)


def matmul_tiled_numpy(A: np.ndarray, B: np.ndarray, base: int = 64) -> np.ndarray:
    """Recursive splitting with numpy block products at the leaves."""
    n = A.shape[0]
    C = np.zeros((n, B.shape[1]))

    def rec(i0, j0, k0, ni, nj, nk):
        if ni <= base and nj <= base and nk <= base:
            C[i0:i0 + ni, j0:j0 + nj] += A[i0:i0 + ni, k0:k0 + nk] @ B[k0:k0 + nk, j0:j0 + nj]
            return
        if ni >= nj and ni >= nk:
            h = ni // 2
            rec(i0, j0, k0, h, nj, nk)
            rec(i0 + h, j0, k0, ni - h, nj, nk)
        elif nj >= nk:
            h = nj // 2
            rec(i0, j0, k0, ni, h, nk)
            rec(i0, j0 + h, k0, ni, nj - h, nk)
        else:
            h = nk // 2
            rec(i0, j0, k0, ni, nj, h)
            rec(i0, j0, k0 + h, ni, nj, nk - h)

    rec(0, 0, 0, n, B.shape[1], A.shape[1])
    return C
