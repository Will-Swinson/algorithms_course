"""
Fenwick tree (binary indexed tree): prefix sums with point updates.

One array t[1..n] of exactly n numbers — no pointers, no node
records. t[i] holds the sum of the lowbit(i) elements ending at i,
where lowbit(i) = i & −i is i's lowest set bit:

    prefix(i)   = t[i] + t[i − lowbit(i)] + …      (strip low bits)
    add(i, δ)   : t[i] += δ, then i += lowbit(i)   (climb to covering cells)

Both loops run at most ⌊log₂n⌋ + 1 times. The build is O(n): each
cell pushes its total to its parent i + lowbit(i) once. A range sum is
a difference of two prefixes.

Compared with a segment tree: half the memory (n vs 2n cells), a
tight loop with no recursion or branches on ranges — the fastest
choice for a stream of point updates and sum queries — but it only
works for invertible operations (sum, xor), not min/max.

RangeFenwick keeps two BITs so that both updates and queries can be
ranges: adding δ to [l, r) and asking sums of [l, r), each in O(log n).
find_prefix finds the smallest index whose prefix reaches a target in
O(log n) by binary lifting (order statistics on counts).
"""
from typing import List, Sequence, Union


class FenwickTree:

    def __init__(self, size_or_data: Union[int, Sequence[float]]):
        if isinstance(size_or_data, int):
            if size_or_data < 0:
                raise ValueError("size must be non-negative")
            self.n = size_or_data
            self.tree: List[float] = [0] * (self.n + 1)
        else:
            data = list(size_or_data)
            self.n = len(data)
            tree = [0] + data
            for i in range(1, self.n + 1):       # O(n) build
                parent = i + (i & -i)
                if parent <= self.n:
                    tree[parent] += tree[i]
            self.tree = tree

    def __len__(self) -> int:
        return self.n

    def _check(self, i: int) -> None:
        if not 0 <= i < self.n:
            raise IndexError(f"index {i} out of range for size {self.n}")

    def add(self, i: int, delta) -> None:
        """a[i] += delta (0-based i)."""
        self._check(i)
        tree, n = self.tree, self.n
        i += 1
        while i <= n:
            tree[i] += delta
            i += i & -i

    def prefix_sum(self, count: int):
        """a[0] + … + a[count − 1]."""
        if not 0 <= count <= self.n:
            raise IndexError(f"prefix length {count} out of range")
        tree = self.tree
        s = 0
        i = count
        while i:
            s += tree[i]
            i -= i & -i
        return s

    def range_sum(self, left: int, right: int):
        """a[left] + … + a[right − 1] (half-open)."""
        if not 0 <= left <= right <= self.n:
            raise IndexError(f"range [{left}, {right}) outside [0, {self.n})")
        return self.prefix_sum(right) - self.prefix_sum(left)

    def __getitem__(self, i: int):
        self._check(i)
        return self.range_sum(i, i + 1)

    def set(self, i: int, value) -> None:
        """a[i] = value."""
        self.add(i, value - self[i])

    def find_prefix(self, target) -> int:
        """
        Smallest count c with prefix_sum(c) ≥ target (values must be
        non-negative); returns n + 1 if the total is below target.
        O(log n) by descending powers of two.
        """
        if target <= 0:
            return 0
        pos, step = 0, 1 << self.n.bit_length()
        remaining = target
        while step:
            nxt = pos + step
            if nxt <= self.n and self.tree[nxt] < remaining:
                pos = nxt
                remaining -= self.tree[nxt]
            step >>= 1
        return pos + 1 if pos < self.n else self.n + 1

    def values(self) -> list:
        return [self[i] for i in range(self.n)]

    def nbytes(self) -> int:
        """Payload size if stored as 8-byte numbers (n + 1 cells)."""
        return 8 * (self.n + 1)


class RangeFenwick:
    """
    Range add and range sum, O(log n) each. With B1, B2 two Fenwick
    trees, adding δ to [l, r) does B1.add(l, δ), B1.add(r, −δ),
    B2.add(l, δ·l), B2.add(r, −δ·r); then
    prefix(p) = B1.prefix(p)·p − B2.prefix(p).
    """

    def __init__(self, size_or_data: Union[int, Sequence[float]]):
        if isinstance(size_or_data, int):
            n, data = size_or_data, None
        else:
            data = list(size_or_data)
            n = len(data)
        self.n = n
        self.b1 = FenwickTree(n + 1)
        self.b2 = FenwickTree(n + 1)
        if data:
            # initial values as differences: one O(n) pass per tree
            diff = [data[0]] + [data[i] - data[i - 1] for i in range(1, n)] + [-data[-1]]
            self.b1 = FenwickTree(diff)
            self.b2 = FenwickTree([d * i for i, d in enumerate(diff)])

    def __len__(self) -> int:
        return self.n

    def range_add(self, left: int, right: int, delta) -> None:
        if not 0 <= left <= right <= self.n:
            raise IndexError(f"range [{left}, {right}) outside [0, {self.n})")
        if left == right:
            return
        self.b1.add(left, delta)
        self.b1.add(right, -delta)
        self.b2.add(left, delta * left)
        self.b2.add(right, -delta * right)

    def add(self, i: int, delta) -> None:
        self.range_add(i, i + 1, delta)

    def prefix_sum(self, count: int):
        if not 0 <= count <= self.n:
            raise IndexError(f"prefix length {count} out of range")
        return self.b1.prefix_sum(count) * count - self.b2.prefix_sum(count)

    def range_sum(self, left: int, right: int):
        if not 0 <= left <= right <= self.n:
            raise IndexError(f"range [{left}, {right}) outside [0, {self.n})")
        return self.prefix_sum(right) - self.prefix_sum(left)

    def __getitem__(self, i: int):
        return self.range_sum(i, i + 1)

    def values(self) -> list:
        return [self[i] for i in range(self.n)]
