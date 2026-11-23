"""
Persistent (immutable, versioned) trees by path copying.

An update never modifies a node. It copies the O(log n) nodes on the
path from the root to the changed position, and the copies point at
the *old* untouched subtrees. Each update therefore yields a new root
(a new version) while every earlier root still describes its version
exactly. All versions together form a DAG of shared nodes: k updates
on n elements cost 2n + O(k log n) nodes instead of k full copies.

PersistentSegmentTree
    sum / min / max over any version, point assignment and range add —
    each O(log n) time and O(log n) new nodes. Range add uses
    "permanent" tags (no lazy pushing, which would have to copy whole
    subtrees): a fully covered node stores the added amount in its tag,
    and a query adds up the tags of the ancestors on its path. Node
    aggregates include their own tag but not their ancestors'.

    diff(v1, v2) lists the positions whose values differ, descending
    only into subtrees whose node ids differ — shared subtrees are
    skipped wholesale, so two versions k updates apart are compared in
    O(k log n), not O(n).

PersistentArray (Merkle tree)
    A persistent array of arbitrary values whose nodes carry a content
    hash of their subtree (like Git trees). Equal hashes mean equal
    contents even when the nodes were built independently, which makes
    diffs O(d log n) for d differences, and the root hash identifies a
    whole snapshot. Capacity doubles by putting a new root above the
    old one, with a shared all-empty right subtree. The version-control
    application stores file states this way.
"""
import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple


class PersistentSegmentTree:
    """Versioned array with range sum/min/max, point set and range add."""

    def __init__(self, data: Sequence[float]):
        self.n = len(data)
        if self.n == 0:
            raise ValueError("need at least one element")
        # node pool (struct of arrays): children, own tag, aggregates
        self.left: List[int] = []
        self.right: List[int] = []
        self.tag: List[float] = []
        self.sum: List[float] = []
        self.min: List[float] = []
        self.max: List[float] = []
        root = self._build(list(data), 0, self.n)
        self.roots: List[int] = [root]
        self.labels: List[str] = ["initial"]

    # ------------------------------------------------------------------
    # node pool
    # ------------------------------------------------------------------
    def _new(self, left: int, right: int, tag, s, lo, hi) -> int:
        self.left.append(left)
        self.right.append(right)
        self.tag.append(tag)
        self.sum.append(s)
        self.min.append(lo)
        self.max.append(hi)
        return len(self.left) - 1

    def _leaf(self, value) -> int:
        return self._new(-1, -1, 0, value, value, value)

    def _inner(self, left: int, right: int, tag, length: int) -> int:
        return self._new(left, right, tag,
                         self.sum[left] + self.sum[right] + tag * length,
                         min(self.min[left], self.min[right]) + tag,
                         max(self.max[left], self.max[right]) + tag)

    def _build(self, data: list, lo: int, hi: int) -> int:
        if hi - lo == 1:
            return self._leaf(data[lo])
        mid = (lo + hi) // 2
        return self._inner(self._build(data, lo, mid), self._build(data, mid, hi),
                           0, hi - lo)

    @property
    def num_nodes(self) -> int:
        return len(self.left)

    @property
    def num_versions(self) -> int:
        return len(self.roots)

    @property
    def latest(self) -> int:
        return len(self.roots) - 1

    def _root(self, version: int) -> int:
        if not -len(self.roots) <= version < len(self.roots):
            raise IndexError(f"no version {version} (have {len(self.roots)})")
        return self.roots[version]

    def _check(self, left: int, right: int) -> None:
        if not 0 <= left <= right <= self.n:
            raise IndexError(f"range [{left}, {right}) outside [0, {self.n})")

    # ------------------------------------------------------------------
    # updates (each returns the new version number)
    # ------------------------------------------------------------------
    def set(self, version: int, i: int, value, label: str = "") -> int:
        """New version equal to `version` with a[i] = value."""
        if not 0 <= i < self.n:
            raise IndexError(f"index {i} out of range")
        root = self._set(self._root(version), 0, self.n, i, value, 0)
        return self._commit(root, label or f"set a[{i}] = {value}")

    def _set(self, node, lo, hi, i, value, acc) -> int:
        if hi - lo == 1:
            return self._leaf(value - acc)        # stored relative to ancestor tags
        mid = (lo + hi) // 2
        t = self.tag[node]
        if i < mid:
            return self._inner(self._set(self.left[node], lo, mid, i, value, acc + t),
                               self.right[node], t, hi - lo)
        return self._inner(self.left[node],
                           self._set(self.right[node], mid, hi, i, value, acc + t),
                           t, hi - lo)

    def range_add(self, version: int, left: int, right: int, delta,
                  label: str = "") -> int:
        """New version with a[left:right] += delta."""
        self._check(left, right)
        root = self._root(version)
        if left < right:
            root = self._add(root, 0, self.n, left, right, delta)
        return self._commit(root, label or f"add {delta} to [{left}, {right})")

    def _add(self, node, lo, hi, left, right, delta) -> int:
        if left <= lo and hi <= right:
            return self._new(self.left[node], self.right[node],
                             self.tag[node] + delta,
                             self.sum[node] + delta * (hi - lo),
                             self.min[node] + delta, self.max[node] + delta)
        mid = (lo + hi) // 2
        l, r = self.left[node], self.right[node]
        if left < mid:
            l = self._add(l, lo, mid, left, right, delta)
        if right > mid:
            r = self._add(r, mid, hi, left, right, delta)
        return self._inner(l, r, self.tag[node], hi - lo)

    def _commit(self, root: int, label: str) -> int:
        self.roots.append(root)
        self.labels.append(label)
        return len(self.roots) - 1

    # ------------------------------------------------------------------
    # queries on any version
    # ------------------------------------------------------------------
    def query(self, version: int, left: int, right: int) -> Tuple[float, float, float]:
        """(sum, min, max) of a[left:right] in the given version."""
        self._check(left, right)
        if left == right:
            return 0, math.inf, -math.inf
        return self._query(self._root(version), 0, self.n, left, right, 0)

    def _query(self, node, lo, hi, left, right, acc):
        if left <= lo and hi <= right:
            return (self.sum[node] + acc * (hi - lo), self.min[node] + acc,
                    self.max[node] + acc)
        acc += self.tag[node]
        mid = (lo + hi) // 2
        if right <= mid:
            return self._query(self.left[node], lo, mid, left, right, acc)
        if left >= mid:
            return self._query(self.right[node], mid, hi, left, right, acc)
        s1, m1, x1 = self._query(self.left[node], lo, mid, left, right, acc)
        s2, m2, x2 = self._query(self.right[node], mid, hi, left, right, acc)
        return s1 + s2, min(m1, m2), max(x1, x2)

    def range_sum(self, version: int, left: int, right: int):
        return self.query(version, left, right)[0]

    def range_min(self, version: int, left: int, right: int):
        return self.query(version, left, right)[1]

    def range_max(self, version: int, left: int, right: int):
        return self.query(version, left, right)[2]

    def get(self, version: int, i: int):
        if not 0 <= i < self.n:
            raise IndexError(i)
        return self.query(version, i, i + 1)[0]

    def values(self, version: int) -> list:
        out: list = []
        self._collect(self._root(version), 0, self.n, 0, out)
        return out

    def _collect(self, node, lo, hi, acc, out) -> None:
        if hi - lo == 1:
            out.append(self.sum[node] + acc)
            return
        acc += self.tag[node]
        mid = (lo + hi) // 2
        self._collect(self.left[node], lo, mid, acc, out)
        self._collect(self.right[node], mid, hi, acc, out)

    def diff(self, v1: int, v2: int) -> List[Tuple[int, float, float]]:
        """[(index, value in v1, value in v2)] for positions that differ.
        Identical (shared) subtrees under equal accumulated tags are
        skipped without being visited."""
        out: List[Tuple[int, float, float]] = []
        self.diff_visits = 0
        self._diff(self._root(v1), self._root(v2), 0, self.n, 0, 0, out)
        return out

    def _diff(self, a, b, lo, hi, acc_a, acc_b, out) -> None:
        self.diff_visits += 1
        if a == b and acc_a == acc_b:
            return
        if hi - lo == 1:
            va, vb = self.sum[a] + acc_a, self.sum[b] + acc_b
            if va != vb:
                out.append((lo, va, vb))
            return
        mid = (lo + hi) // 2
        ta, tb = acc_a + self.tag[a], acc_b + self.tag[b]
        self._diff(self.left[a], self.left[b], lo, mid, ta, tb, out)
        self._diff(self.right[a], self.right[b], mid, hi, ta, tb, out)

    # ------------------------------------------------------------------
    # structure statistics
    # ------------------------------------------------------------------
    def reachable(self, version: int) -> int:
        """Nodes reachable from one version's root (= 2n − 1)."""
        seen, stack = set(), [self._root(version)]
        while stack:
            u = stack.pop()
            if u in seen or u < 0:
                continue
            seen.add(u)
            stack.extend((self.left[u], self.right[u]))
        return len(seen)

    def shared_nodes(self, v1: int, v2: int) -> int:
        """Nodes that the two versions have in common."""
        def nodes(v):
            seen, stack = set(), [self._root(v)]
            while stack:
                u = stack.pop()
                if u >= 0 and u not in seen:
                    seen.add(u)
                    stack.extend((self.left[u], self.right[u]))
            return seen
        return len(nodes(v1) & nodes(v2))

    def stats(self) -> Dict[str, float]:
        full_copies = self.num_versions * (2 * self.n - 1)
        return {"versions": self.num_versions, "nodes": self.num_nodes,
                "nodes_if_copied": full_copies,
                "sharing_ratio": full_copies / self.num_nodes,
                "nodes_per_update": (self.num_nodes - (2 * self.n - 1))
                / max(1, self.num_versions - 1)}


# ----------------------------------------------------------------------
# Merkle persistent array
# ----------------------------------------------------------------------
def _digest(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest()


EMPTY_LEAF = _digest(b"\x00empty")


@dataclass(frozen=True)
class MerkleNode:
    hash: bytes
    left: Optional["MerkleNode"] = None
    right: Optional["MerkleNode"] = None
    value: Any = None                       # leaves only


class PersistentArray:
    """
    Immutable fixed-height Merkle tree over `capacity` slots (a power of
    two). Versions are just root nodes; set() returns a new root.
    """

    def __init__(self, capacity: int = 16):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.height = max(0, math.ceil(math.log2(capacity)))
        self._empty: List[MerkleNode] = [MerkleNode(EMPTY_LEAF)]
        for _ in range(self.height):
            self._extend_empty()
        self.nodes_created = 0

    def _extend_empty(self) -> None:
        child = self._empty[-1]
        self._empty.append(MerkleNode(_digest(child.hash + child.hash), child, child))

    @property
    def capacity(self) -> int:
        return 1 << self.height

    def empty_root(self) -> MerkleNode:
        return self._empty[self.height]

    @staticmethod
    def leaf_hash(value) -> bytes:
        if value is None:
            return EMPTY_LEAF
        return _digest(b"\x01" + repr(value).encode())

    def grow(self, root: MerkleNode) -> MerkleNode:
        """Double the capacity: old tree becomes the left half."""
        empty = self._empty[self.height]
        self.height += 1
        if len(self._empty) <= self.height:
            self._extend_empty()
        self.nodes_created += 1
        return MerkleNode(_digest(root.hash + empty.hash), root, empty)

    def set(self, root: MerkleNode, index: int, value) -> MerkleNode:
        if not 0 <= index < self.capacity:
            raise IndexError(f"index {index} beyond capacity {self.capacity}")
        return self._set(root, self.height, index, value)

    def _set(self, node: MerkleNode, height: int, index: int, value) -> MerkleNode:
        self.nodes_created += 1
        if height == 0:
            return MerkleNode(self.leaf_hash(value), value=value)
        half = 1 << (height - 1)
        if index < half:
            left = self._set(node.left, height - 1, index, value)
            right = node.right
        else:
            left = node.left
            right = self._set(node.right, height - 1, index - half, value)
        return MerkleNode(_digest(left.hash + right.hash), left, right)

    def get(self, root: MerkleNode, index: int):
        if not 0 <= index < self.capacity:
            raise IndexError(index)
        node, height = root, self.height
        while height:
            half = 1 << (height - 1)
            if index < half:
                node = node.left
            else:
                node, index = node.right, index - half
            height -= 1
        return node.value

    def items(self, root: MerkleNode) -> Iterator[Tuple[int, Any]]:
        """Non-empty (index, value) pairs, skipping empty subtrees."""
        stack = [(root, self.height, 0)]
        while stack:
            node, height, offset = stack.pop()
            if node.hash == self._empty[height].hash:
                continue
            if height == 0:
                yield offset, node.value
                continue
            half = 1 << (height - 1)
            stack.append((node.right, height - 1, offset + half))
            stack.append((node.left, height - 1, offset))

    def diff(self, a: MerkleNode, b: MerkleNode) -> Tuple[List[Tuple[int, Any, Any]], int]:
        """([(index, value in a, value in b)], nodes visited). Subtrees
        with equal hashes are skipped. Both roots must have the current
        height (grow older roots first if the array has grown)."""
        out: List[Tuple[int, Any, Any]] = []
        visits = 0
        stack = [(a, b, self.height, 0)]
        while stack:
            x, y, height, offset = stack.pop()
            visits += 1
            if x.hash == y.hash:
                continue
            if height == 0:
                out.append((offset, x.value, y.value))
                continue
            half = 1 << (height - 1)
            stack.append((x.right, y.right, height - 1, offset + half))
            stack.append((x.left, y.left, height - 1, offset))
        out.sort(key=lambda t: t[0])
        return out, visits

    def lift(self, root: MerkleNode, from_height: int) -> MerkleNode:
        """Re-express a root built at a smaller height at the current
        height (as left child of empty-padded ancestors)."""
        h = from_height
        while h < self.height:
            empty = self._empty[h]
            root = MerkleNode(_digest(root.hash + empty.hash), root, empty)
            h += 1
        return root
