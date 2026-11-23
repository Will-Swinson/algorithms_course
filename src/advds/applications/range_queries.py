"""
Range query engine: the right structure for each kind of request,
kept consistent behind one interface.

    Fenwick tree (RangeFenwick)   sums — the cheapest structure for a
                                  stream of updates and sum queries
    lazy segment tree             min and max (which Fenwick cannot do),
                                  and range assign
    persistent segment tree       every update becomes a version, so
                                  "what was the sum of [l, r) after
                                  update 17?" is an O(log n) query

Every write goes to all three, each in O(log n), so the engine costs
about 3× a single structure per update but answers sum, min, max and
time-travel queries each from the structure that is fastest for it.

    engine = RangeQueryEngine(prices)
    engine.update(5, 101.5)           # point set
    engine.add(10, 20, -2.0)          # range add
    engine.sum(0, 100); engine.min(0, 100); engine.max(0, 100)
    engine.tag("close of day 1")
    engine.sum_at("close of day 1", 0, 100)     # time travel
    engine.diff("close of day 1", engine.version)
"""
import math
from typing import Dict, List, Sequence, Tuple, Union

from src.advds.trees.fenwick_tree import RangeFenwick
from src.advds.trees.persistent_tree import PersistentSegmentTree
from src.advds.trees.segment_tree import LazySegmentTree

Version = Union[int, str]


class RangeQueryEngine:

    def __init__(self, data: Sequence[float]):
        data = list(data)
        if not data:
            raise ValueError("need at least one element")
        self.n = len(data)
        self.sums = RangeFenwick(data)
        self.extremes = LazySegmentTree(data)
        self.history = PersistentSegmentTree(data)
        self.version = 0
        self.tags: Dict[str, int] = {"initial": 0}
        self.log: List[Tuple[int, str]] = [(0, "initial")]

    def __len__(self) -> int:
        return self.n

    # ------------------------------------------------------------------
    # writes
    # ------------------------------------------------------------------
    def update(self, i: int, value) -> int:
        """a[i] = value; returns the new version number."""
        if not 0 <= i < self.n:
            raise IndexError(i)
        old = self.extremes[i]
        self.sums.add(i, value - old)
        self.extremes.update(i, value)
        self.version = self.history.set(self.version, i, value)
        self.log.append((self.version, f"a[{i}] = {value}"))
        return self.version

    def add(self, left: int, right: int, delta) -> int:
        """a[left:right] += delta."""
        if not 0 <= left <= right <= self.n:
            raise IndexError(f"range [{left}, {right}) outside [0, {self.n})")
        self.sums.range_add(left, right, delta)
        self.extremes.range_add(left, right, delta)
        self.version = self.history.range_add(self.version, left, right, delta)
        self.log.append((self.version, f"a[{left}:{right}] += {delta}"))
        return self.version

    def tag(self, name: str) -> int:
        """Name the current version (like a Git tag)."""
        self.tags[name] = self.version
        return self.version

    # ------------------------------------------------------------------
    # current-state queries
    # ------------------------------------------------------------------
    def sum(self, left: int, right: int):
        return self.sums.range_sum(left, right)

    def min(self, left: int, right: int):
        return self.extremes.range_min(left, right)

    def max(self, left: int, right: int):
        return self.extremes.range_max(left, right)

    def stats(self, left: int, right: int) -> Dict[str, float]:
        s = self.sum(left, right)
        count = right - left
        return {"sum": s, "min": self.min(left, right), "max": self.max(left, right),
                "mean": s / count if count else math.nan, "count": count}

    def __getitem__(self, i: int):
        return self.extremes[i]

    # ------------------------------------------------------------------
    # time travel
    # ------------------------------------------------------------------
    def _resolve(self, version: Version) -> int:
        if isinstance(version, str):
            if version not in self.tags:
                raise KeyError(f"unknown tag {version!r}")
            return self.tags[version]
        if not 0 <= version <= self.version:
            raise IndexError(f"no version {version}")
        return version

    def sum_at(self, version: Version, left: int, right: int):
        return self.history.range_sum(self._resolve(version), left, right)

    def min_at(self, version: Version, left: int, right: int):
        return self.history.range_min(self._resolve(version), left, right)

    def max_at(self, version: Version, left: int, right: int):
        return self.history.range_max(self._resolve(version), left, right)

    def value_at(self, version: Version, i: int):
        return self.history.get(self._resolve(version), i)

    def snapshot(self, version: Version) -> list:
        return self.history.values(self._resolve(version))

    def diff(self, old: Version, new: Version) -> List[Tuple[int, float, float]]:
        """Positions that changed between two versions."""
        return self.history.diff(self._resolve(old), self._resolve(new))

    def value_history(self, i: int) -> List[Tuple[int, float]]:
        """(version, value) each time a[i] changed."""
        out, last = [], object()
        for v in range(self.version + 1):
            val = self.history.get(v, i)
            if val != last:
                out.append((v, val))
                last = val
        return out
