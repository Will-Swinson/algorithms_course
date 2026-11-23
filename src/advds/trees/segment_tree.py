"""
Segment trees: range queries over an array in O(log n).

A segment tree stores, for every node, an aggregate of a contiguous
range of the array; the root covers everything and each node's two
children split its range in half. Any query range is the disjoint
union of O(log n) node ranges, so one query visits O(log n) nodes.

SegmentTree (iterative, bottom-up)
    The tree lives in one array of size 2n: leaves at n … 2n − 1,
    node i's children at 2i and 2i + 1. Build fills the internal nodes
    from the leaves up — O(n). A point update rewrites one leaf and its
    log₂n ancestors; a query walks two pointers inward from the range
    ends. Works for any associative operation with an identity: sum,
    min, max (or a custom one).

LazySegmentTree (recursive, with lazy propagation)
    Supports *range* updates — add v to every element of [l, r), or
    assign v to all of them — in O(log n) instead of O(n). A node fully
    covered by an update is updated in place and remembers a pending tag
    instead of visiting its subtree; the tag is pushed to the children
    only when a later operation needs to go below that node. Each node
    keeps sum, min and max at once, so one tree answers all three
    queries. Tags compose: an assignment cancels pending adds; an add
    on top of an assignment just shifts the assigned value.

render() draws a small tree as text (each node with its range and
aggregate) — the optional visualization; the benchmark also plots one.
"""
import math
from typing import Callable, List, Optional, Sequence, Tuple

OPS = {
    "sum": (lambda a, b: a + b, 0),
    "min": (min, math.inf),
    "max": (max, -math.inf),
}


class SegmentTree:
    """Array-based segment tree for one associative operation."""

    def __init__(self, data: Sequence[float], op: str = "sum",
                 combine: Optional[Callable] = None, identity=None):
        if combine is None:
            if op not in OPS:
                raise ValueError(f"op must be one of {list(OPS)} or pass combine")
            combine, identity = OPS[op]
        self.op = op
        self.combine = combine
        self.identity = identity
        self.n = len(data)
        n = self.n
        self.tree = [identity] * (2 * n)
        self.tree[n:] = list(data)
        for i in range(n - 1, 0, -1):          # O(n) bottom-up build
            self.tree[i] = combine(self.tree[2 * i], self.tree[2 * i + 1])

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        return self.tree[self._index(i) + self.n]

    def _index(self, i: int) -> int:
        if not -self.n <= i < self.n:
            raise IndexError(f"index {i} out of range for size {self.n}")
        return i % self.n

    def update(self, i: int, value) -> None:
        """Set a[i] = value: O(log n)."""
        tree, f = self.tree, self.combine
        p = self._index(i) + self.n
        tree[p] = value
        p >>= 1
        while p:
            tree[p] = f(tree[2 * p], tree[2 * p + 1])
            p >>= 1

    def query(self, left: int, right: int):
        """Aggregate of a[left:right] (half-open): O(log n)."""
        if not 0 <= left <= right <= self.n:
            raise IndexError(f"range [{left}, {right}) outside [0, {self.n})")
        f, tree = self.combine, self.tree
        res_left, res_right = self.identity, self.identity
        lo, hi = left + self.n, right + self.n
        while lo < hi:
            if lo & 1:
                res_left = f(res_left, tree[lo])
                lo += 1
            if hi & 1:
                hi -= 1
                res_right = f(tree[hi], res_right)
            lo >>= 1
            hi >>= 1
        return f(res_left, res_right)

    def values(self) -> list:
        return self.tree[self.n:]


class LazySegmentTree:
    """
    Range add / range assign / point set, with range sum, min and max —
    all O(log n).
    """

    def __init__(self, data: Sequence[float]):
        self.n = len(data)
        size = 4 * max(self.n, 1)
        self.sum = [0] * size
        self.min = [math.inf] * size
        self.max = [-math.inf] * size
        self.add_tag = [0] * size
        self.set_tag: List[Optional[float]] = [None] * size
        self.visits = 0                          # nodes touched (for analysis)
        if self.n:
            self._build(1, 0, self.n, list(data))

    def __len__(self) -> int:
        return self.n

    # ------------------------------------------------------------------
    def _build(self, node: int, lo: int, hi: int, data: list) -> None:
        if hi - lo == 1:
            v = data[lo]
            self.sum[node] = self.min[node] = self.max[node] = v
            return
        mid = (lo + hi) // 2
        self._build(2 * node, lo, mid, data)
        self._build(2 * node + 1, mid, hi, data)
        self._pull(node)

    def _pull(self, node: int) -> None:
        a, b = 2 * node, 2 * node + 1
        self.sum[node] = self.sum[a] + self.sum[b]
        self.min[node] = min(self.min[a], self.min[b])
        self.max[node] = max(self.max[a], self.max[b])

    def _apply_set(self, node: int, length: int, value) -> None:
        self.sum[node] = value * length
        self.min[node] = self.max[node] = value
        self.set_tag[node] = value
        self.add_tag[node] = 0

    def _apply_add(self, node: int, length: int, delta) -> None:
        self.sum[node] += delta * length
        self.min[node] += delta
        self.max[node] += delta
        if self.set_tag[node] is not None:
            self.set_tag[node] += delta          # add on top of an assignment
        else:
            self.add_tag[node] += delta

    def _push(self, node: int, lo: int, hi: int) -> None:
        mid = (lo + hi) // 2
        a, b = 2 * node, 2 * node + 1
        if self.set_tag[node] is not None:
            v = self.set_tag[node]
            self._apply_set(a, mid - lo, v)
            self._apply_set(b, hi - mid, v)
            self.set_tag[node] = None
        if self.add_tag[node]:
            d = self.add_tag[node]
            self._apply_add(a, mid - lo, d)
            self._apply_add(b, hi - mid, d)
            self.add_tag[node] = 0

    def _check(self, left: int, right: int) -> None:
        if not 0 <= left <= right <= self.n:
            raise IndexError(f"range [{left}, {right}) outside [0, {self.n})")

    # ------------------------------------------------------------------
    def range_add(self, left: int, right: int, delta) -> None:
        """a[i] += delta for left ≤ i < right."""
        self._check(left, right)
        if left < right:
            self._update(1, 0, self.n, left, right, delta, False)

    def range_assign(self, left: int, right: int, value) -> None:
        """a[i] = value for left ≤ i < right."""
        self._check(left, right)
        if left < right:
            self._update(1, 0, self.n, left, right, value, True)

    def update(self, i: int, value) -> None:
        """Point assignment."""
        self.range_assign(i, i + 1, value)

    def _update(self, node, lo, hi, left, right, value, assign) -> None:
        self.visits += 1
        if left <= lo and hi <= right:
            if assign:
                self._apply_set(node, hi - lo, value)
            else:
                self._apply_add(node, hi - lo, value)
            return
        self._push(node, lo, hi)
        mid = (lo + hi) // 2
        if left < mid:
            self._update(2 * node, lo, mid, left, right, value, assign)
        if right > mid:
            self._update(2 * node + 1, mid, hi, left, right, value, assign)
        self._pull(node)

    def query(self, left: int, right: int) -> Tuple[float, float, float]:
        """(sum, min, max) of a[left:right]."""
        self._check(left, right)
        if left == right:
            return 0, math.inf, -math.inf
        return self._query(1, 0, self.n, left, right)

    def _query(self, node, lo, hi, left, right):
        self.visits += 1
        if left <= lo and hi <= right:
            return self.sum[node], self.min[node], self.max[node]
        self._push(node, lo, hi)
        mid = (lo + hi) // 2
        if right <= mid:
            return self._query(2 * node, lo, mid, left, right)
        if left >= mid:
            return self._query(2 * node + 1, mid, hi, left, right)
        s1, m1, x1 = self._query(2 * node, lo, mid, left, right)
        s2, m2, x2 = self._query(2 * node + 1, mid, hi, left, right)
        return s1 + s2, min(m1, m2), max(x1, x2)

    def range_sum(self, left: int, right: int):
        return self.query(left, right)[0]

    def range_min(self, left: int, right: int):
        return self.query(left, right)[1]

    def range_max(self, left: int, right: int):
        return self.query(left, right)[2]

    def __getitem__(self, i: int):
        if not 0 <= i < self.n:
            raise IndexError(i)
        return self.query(i, i + 1)[0]

    def values(self) -> list:
        return [self[i] for i in range(self.n)]

    # ------------------------------------------------------------------
    def nodes(self) -> List[Tuple[int, int, int, int]]:
        """(node, depth, lo, hi) for every node, preorder (for drawing)."""
        out = []
        stack = [(1, 0, 0, self.n)] if self.n else []
        while stack:
            node, depth, lo, hi = stack.pop()
            out.append((node, depth, lo, hi))
            if hi - lo > 1:
                mid = (lo + hi) // 2
                stack.append((2 * node + 1, depth + 1, mid, hi))
                stack.append((2 * node, depth + 1, lo, mid))
        return out

    def render(self, field: str = "sum") -> str:
        """Text drawing: one line per node, indented by depth."""
        values = {"sum": self.sum, "min": self.min, "max": self.max}[field]
        lines = []
        for node, depth, lo, hi in self.nodes():
            tag = ""
            if self.set_tag[node] is not None:
                tag = f"  [pending set {self.set_tag[node]}]"
            elif self.add_tag[node]:
                tag = f"  [pending add {self.add_tag[node]}]"
            lines.append(f"{'  ' * depth}[{lo},{hi}) {field}={values[node]}{tag}")
        return "\n".join(lines)
