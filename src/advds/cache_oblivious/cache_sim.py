"""
A simulated cache for counting block transfers (the ideal-cache model).

Cache-oblivious analysis counts memory transfers between a cache of M
bytes and an unbounded memory, moved in blocks of B bytes, with an
optimal (here: LRU, which is within a factor 2 of optimal) replacement
policy and full associativity. Python's interpreter overhead hides real
cache effects, so the benchmarks replay each algorithm's exact address
sequence through this simulator instead — the same model the theory
uses, so measured miss counts can be compared with bounds such as
Θ(n²/B) for transpose or Θ(n³/(B√M)) for multiplication.

    cache = LRUCache(cache_bytes=8192, block_bytes=64)
    for address in trace: cache.access(address)
    cache.misses, cache.hits
"""
from collections import OrderedDict
from typing import Iterable


class LRUCache:
    """Fully associative LRU cache of `cache_bytes`, lines of `block_bytes`."""

    def __init__(self, cache_bytes: int = 8192, block_bytes: int = 64):
        if block_bytes <= 0 or cache_bytes < block_bytes:
            raise ValueError("need cache_bytes >= block_bytes > 0")
        self.block = block_bytes
        self.capacity = cache_bytes // block_bytes
        self.lines: "OrderedDict[int, None]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    def access(self, address: int) -> bool:
        """Touch one byte address; True on a hit."""
        line = address // self.block
        lines = self.lines
        if line in lines:
            lines.move_to_end(line)
            self.hits += 1
            return True
        self.misses += 1
        lines[line] = None
        if len(lines) > self.capacity:
            lines.popitem(last=False)
        return False

    def run(self, addresses: Iterable[int]) -> "LRUCache":
        for a in addresses:
            self.access(a)
        return self

    @property
    def accesses(self) -> int:
        return self.hits + self.misses

    @property
    def miss_rate(self) -> float:
        return self.misses / self.accesses if self.accesses else 0.0

    def reset(self, keep_contents: bool = False) -> None:
        if not keep_contents:
            self.lines.clear()
        self.hits = self.misses = 0


def count_misses(addresses: Iterable[int], cache_bytes: int = 8192,
                 block_bytes: int = 64) -> int:
    return LRUCache(cache_bytes, block_bytes).run(addresses).misses
