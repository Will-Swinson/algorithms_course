"""
Memory layouts for a static binary search tree: BFS (heap), in-order
(sorted array) and van Emde Boas.

A complete binary search tree of height h holds 2^h − 1 keys. How its
nodes are placed in memory decides how many blocks a search touches:

    BFS / heap (Eytzinger)  node i has children 2i and 2i + 1. The top
                            log₂B levels share one block, but below them
                            every step lands in a new block:
                            ≈ log₂n − log₂B transfers per search
    in-order (sorted array) binary search; same ≈ log₂n − log₂B once the
                            probes are farther apart than a block
    van Emde Boas (vEB)     cut the tree at half its height: lay out the
                            top subtree (height ⌈h/2⌉) recursively, then
                            each bottom subtree recursively, one after
                            another. Every subtree of height ≈ ½log₂B fits
                            in a block and a root-to-leaf path crosses
                            only ≈ log₂n / (½log₂B) of them:
                            O(log_B n) transfers, for every B at once —
                            cache-oblivious, like a B-tree that does not
                            know B

veb_order(h) gives the BFS indices in vEB order; StaticSearchTree
stores the same keys in any of the three layouts, searches them, and
records the array positions each search touches so the cache
simulator (or a simple distinct-blocks count) can compare layouts.
"""
from typing import Dict, List, Sequence, Tuple

from src.advds.cache_oblivious.cache_sim import LRUCache

LAYOUTS = ("bfs", "inorder", "veb")


def veb_order(height: int) -> List[int]:
    """BFS indices (root = 1) of a complete tree of `height` levels,
    listed in van Emde Boas order."""
    order: List[int] = []

    def lay(root: int, h: int) -> None:
        if h == 1:
            order.append(root)
            return
        top = (h + 1) // 2                     # ⌈h/2⌉ levels on top
        bottom = h - top
        lay(root, top)
        # roots of the bottom subtrees: descendants `top` levels below root
        first = root << top
        for r in range(first, first + (1 << top)):
            lay(r, bottom)

    if height > 0:
        lay(1, height)
    return order


def inorder_order(height: int) -> List[int]:
    """BFS indices in in-order (= sorted key order)."""
    out: List[int] = []

    def walk(i: int, h: int) -> None:
        if h == 0:
            return
        walk(2 * i, h - 1)
        out.append(i)
        walk(2 * i + 1, h - 1)

    walk(1, height)
    return out


def bfs_order(height: int) -> List[int]:
    return list(range(1, 1 << height))


ORDERS = {"bfs": bfs_order, "inorder": inorder_order, "veb": veb_order}


class StaticSearchTree:
    """
    Keys (sorted, 2^h − 1 of them) in a complete BST stored in one array
    using the chosen layout. position[i] = array slot of BFS node i;
    children are found through BFS arithmetic, so the layout changes only
    *where* nodes live, not the search logic.
    """

    def __init__(self, keys: Sequence, layout: str = "veb"):
        if layout not in ORDERS:
            raise ValueError(f"layout must be one of {LAYOUTS}")
        keys = sorted(keys)
        n = len(keys)
        height = n.bit_length()
        if n != (1 << height) - 1:
            raise ValueError("need exactly 2^h − 1 keys for a complete tree")
        self.layout = layout
        self.height = height
        self.n = n
        bfs_key = [None] * (n + 1)
        for k, i in zip(keys, inorder_order(height)):
            bfs_key[i] = k                     # in-order position ↔ sorted key
        order = ORDERS[layout](height)
        self.position = [0] * (n + 1)
        self.array = [None] * n
        for slot, i in enumerate(order):
            self.position[i] = slot
            self.array[slot] = bfs_key[i]

    def search(self, key) -> Tuple[bool, List[int]]:
        """(found, array slots probed on the root-to-node path)."""
        i, path = 1, []
        while i <= self.n:
            slot = self.position[i]
            path.append(slot)
            k = self.array[slot]
            if key == k:
                return True, path
            i = 2 * i if key < k else 2 * i + 1
        return False, path

    def __contains__(self, key) -> bool:
        return self.search(key)[0]


def blocks_touched(path: Sequence[int], block_elems: int) -> int:
    """Distinct blocks among the probed slots (cold cache)."""
    return len({slot // block_elems for slot in path})


def average_blocks(tree: StaticSearchTree, queries: Sequence, block_elems: int) -> float:
    """Mean blocks touched per search with a cold cache each time."""
    total = 0
    for q in queries:
        total += blocks_touched(tree.search(q)[1], block_elems)
    return total / len(queries)


def simulated_misses(tree: StaticSearchTree, queries: Sequence, cache_bytes: int,
                     block_bytes: int, elem_bytes: int = 8) -> Dict[str, float]:
    """Run all searches through one warm LRU cache."""
    cache = LRUCache(cache_bytes, block_bytes)
    for q in queries:
        for slot in tree.search(q)[1]:
            cache.access(slot * elem_bytes)
    return {"misses": cache.misses, "per_search": cache.misses / len(queries),
            "miss_rate": cache.miss_rate}


def theoretical_blocks(n: int, block_elems: int) -> Dict[str, float]:
    """Rough per-search transfer counts: log₂(n+1) − log₂B + 1 for the
    BFS and sorted layouts, 2·log₂(n+1)/log₂B (= 2 log_B n) for vEB."""
    import math
    lg_n, lg_b = math.log2(n + 1), math.log2(max(block_elems, 2))
    return {"bfs": max(1.0, lg_n - lg_b + 1), "inorder": max(1.0, lg_n - lg_b + 1),
            "veb": max(1.0, 2 * lg_n / lg_b)}
