"""
Wavelet trees: sequences over an alphabet as a hierarchy of bit vectors.

The root splits the alphabet in two halves and stores, for every
position, one bit: 0 if the symbol belongs to the lower half, 1 if to
the upper. The symbols of each half form the child's sequence (order
preserved), recursively, until single symbols remain. With rank/select
on every bit vector, the tree answers — each in O(log σ) rank calls —

    access(i)              the symbol at position i
    rank(c, i)             occurrences of c in [0, i)     (symbol frequency)
    select(c, k)           position of the k-th c
    count(c, l, r)         occurrences of c in [l, r)     (range frequency)
    range_count(l, r, lo, hi)  symbols with lo ≤ value < hi in [l, r)
    quantile(l, r, k)      k-th smallest symbol in [l, r) (range quantile)

and needs n·⌈log₂σ⌉ bits plus the rank directories — 2 bits per base
for DNA instead of 8 for ASCII.

WaveletTree is the balanced, pointer-free (level-wise) layout: level ℓ
is ONE bit vector of length n holding every node of that depth side by
side. The node for symbol range [a, b) occupies positions
[C[a], C[b]) at every level, where C[a] counts symbols smaller than a —
so no node pointers or offsets are stored. Construction is one stable
sort per level (numpy).

HuffmanWaveletTree shapes the tree like a Huffman code instead: each
symbol's path is its Huffman codeword, so the bit vectors hold exactly
the Huffman encoding of the text, n(H₀ + <1) bits in total — a
compressed text representation that still supports access / rank /
select without decompressing.
"""
import heapq
import math
from collections import Counter
from typing import Dict, Hashable, List, Optional, Sequence

import numpy as np

from src.advds.succinct.bit_vector import BitVector
from src.advds.succinct.rank_select import RankSelect


def entropy_h0(sequence: Sequence) -> float:
    """Empirical zero-order entropy in bits per symbol."""
    n = len(sequence)
    if n == 0:
        return 0.0
    counts = Counter(sequence).values()
    return float(-sum(c / n * math.log2(c / n) for c in counts))


class WaveletTree:
    """Balanced level-wise wavelet tree over symbols 0 … σ − 1."""

    def __init__(self, values: Sequence[int], sigma: Optional[int] = None):
        arr = np.asarray(values, dtype=np.int64)
        self.n = len(arr)
        if self.n and arr.min() < 0:
            raise ValueError("symbols must be non-negative integers")
        self.sigma = int(sigma if sigma is not None else (arr.max() + 1 if self.n else 1))
        if self.n and arr.max() >= self.sigma:
            raise ValueError("symbol outside the alphabet")
        self.levels = max(1, math.ceil(math.log2(max(self.sigma, 2))))
        size = 1 << self.levels
        counts = np.bincount(arr, minlength=size) if self.n else np.zeros(size, np.int64)
        self.C = [0] + np.cumsum(counts).tolist()      # C[a] = #symbols < a
        self.bits: List[RankSelect] = []
        for level in range(self.levels):
            shift = self.levels - level
            # level ℓ order: stable sort by the top ℓ bits
            order = np.argsort(arr >> shift, kind="stable") if level else np.arange(self.n)
            level_bits = (arr[order] >> (shift - 1)) & 1
            self.bits.append(RankSelect(BitVector.from_numpy(level_bits)))
        self.alphabet: Optional[List[Hashable]] = None
        self._code: Optional[Dict[Hashable, int]] = None

    @classmethod
    def from_sequence(cls, sequence: Sequence[Hashable],
                      alphabet: Optional[Sequence[Hashable]] = None) -> "WaveletTree":
        """Index any sequence (e.g. a str); symbols are mapped to their
        rank in the sorted alphabet, so integer order = symbol order."""
        alphabet = sorted(set(sequence)) if alphabet is None else list(alphabet)
        code = {s: i for i, s in enumerate(alphabet)}
        if isinstance(sequence, str) and all(len(a) == 1 for a in alphabet):
            lut = np.zeros(max(map(ord, alphabet)) + 1 if alphabet else 1, np.int64)
            for s, i in code.items():
                lut[ord(s)] = i
            values = lut[np.frombuffer(sequence.encode("utf-32-le"), np.uint32)] \
                if sequence else []
        else:
            values = [code[s] for s in sequence]
        wt = cls(values, max(len(alphabet), 1))
        wt.alphabet, wt._code = alphabet, code
        return wt

    def __len__(self) -> int:
        return self.n

    # ------------------------------------------------------------------
    def _sym(self, c) -> int:
        if self._code is not None:
            if c not in self._code:
                return -1
            return self._code[c]
        return c

    def _out(self, v: int):
        return self.alphabet[v] if self.alphabet is not None else v

    def access(self, i: int):
        if not 0 <= i < self.n:
            raise IndexError(i)
        lo, hi = 0, 1 << self.levels                # symbol range of the node
        for rs in self.bits:
            start = self.C[lo]
            mid = (lo + hi) // 2
            if rs.access(start + i):
                i = rs.rank1(start + i) - rs.rank1(start)
                lo = mid
            else:
                i = rs.rank0(start + i) - rs.rank0(start)
                hi = mid
        return self._out(lo)

    def __getitem__(self, i: int):
        return self.access(i)

    def rank(self, c, i: int) -> int:
        """Occurrences of c in positions [0, i)."""
        if not 0 <= i <= self.n:
            raise IndexError(i)
        c = self._sym(c)
        if not 0 <= c < self.sigma:
            return 0
        lo, hi = 0, 1 << self.levels
        for rs in self.bits:
            start = self.C[lo]
            mid = (lo + hi) // 2
            if c >= mid:
                i = rs.rank1(start + i) - rs.rank1(start)
                lo = mid
            else:
                i = rs.rank0(start + i) - rs.rank0(start)
                hi = mid
            if i == 0:
                return 0
        return i

    def count(self, c, left: int, right: int) -> int:
        """Occurrences of c in [left, right)."""
        self._check(left, right)
        return self.rank(c, right) - self.rank(c, left)

    def frequency(self, c) -> int:
        """Occurrences of c in the whole sequence (O(1) from C)."""
        c = self._sym(c)
        return self.C[c + 1] - self.C[c] if 0 <= c < self.sigma else 0

    def select(self, c, k: int) -> int:
        """Position of the k-th occurrence of c (k ≥ 1)."""
        sym = self._sym(c)
        if not 0 <= sym < self.sigma or not 1 <= k <= self.frequency(c):
            raise ValueError(f"select({c!r}, {k}): not enough occurrences")
        # walk down recording node ranges, then map the position upward
        path = []
        lo, hi = 0, 1 << self.levels
        for rs in self.bits:
            mid = (lo + hi) // 2
            path.append((rs, lo, sym >= mid))
            if sym >= mid:
                lo = mid
            else:
                hi = mid
        pos = k                                     # 1-based within the leaf
        for rs, node_lo, went_right in reversed(path):
            start = self.C[node_lo]
            if went_right:
                pos = rs.select1(rs.rank1(start) + pos) - start + 1
            else:
                pos = rs.select0(rs.rank0(start) + pos) - start + 1
        return pos - 1

    def _check(self, left: int, right: int) -> None:
        if not 0 <= left <= right <= self.n:
            raise IndexError(f"range [{left}, {right}) outside [0, {self.n})")

    def quantile(self, left: int, right: int, k: int):
        """k-th smallest symbol (0-based) among positions [left, right)."""
        self._check(left, right)
        if not 0 <= k < right - left:
            raise IndexError(f"k = {k} out of range for a window of {right - left}")
        lo, hi = 0, 1 << self.levels
        for rs in self.bits:
            start = self.C[lo]
            mid = (lo + hi) // 2
            z_left = rs.rank0(start + left) - rs.rank0(start)
            z_right = rs.rank0(start + right) - rs.rank0(start)
            zeros = z_right - z_left
            if k < zeros:
                left, right, hi = z_left, z_right, mid
            else:
                k -= zeros
                left = (left - z_left)
                right = (right - z_right)
                lo = mid
        return self._out(lo)

    def range_count(self, left: int, right: int, lo_value=None, hi_value=None) -> int:
        """Positions in [left, right) whose symbol v has lo ≤ v < hi
        (bounds are symbols or None for open-ended)."""
        self._check(left, right)
        a = 0 if lo_value is None else self._bound(lo_value)
        b = self.sigma if hi_value is None else self._bound(hi_value)
        if a >= b or left == right:
            return 0
        return self._range_count(0, 0, 1 << self.levels, left, right, a, b)

    def _bound(self, v) -> int:
        if self._code is None:
            return int(v)
        # first alphabet index ≥ v
        from bisect import bisect_left
        return bisect_left(self.alphabet, v)

    def _range_count(self, level, lo, hi, left, right, a, b) -> int:
        if left >= right or b <= lo or hi <= a:
            return 0
        if a <= lo and hi <= b:
            return right - left
        rs = self.bits[level]
        start = self.C[lo]
        mid = (lo + hi) // 2
        z_left = rs.rank0(start + left) - rs.rank0(start)
        z_right = rs.rank0(start + right) - rs.rank0(start)
        return (self._range_count(level + 1, lo, mid, z_left, z_right, a, b)
                + self._range_count(level + 1, mid, hi, left - z_left,
                                    right - z_right, a, b))

    def range_frequencies(self, left: int, right: int) -> Dict:
        """{symbol: count} for every symbol present in [left, right)."""
        self._check(left, right)
        out: Dict = {}
        stack = [(0, 0, 1 << self.levels, left, right)]
        while stack:
            level, lo, hi, l, r = stack.pop()
            if l >= r or lo >= self.sigma:
                continue
            if level == self.levels:
                out[self._out(lo)] = r - l
                continue
            rs = self.bits[level]
            start = self.C[lo]
            mid = (lo + hi) // 2
            zl = rs.rank0(start + l) - rs.rank0(start)
            zr = rs.rank0(start + r) - rs.rank0(start)
            stack.append((level + 1, mid, hi, l - zl, r - zr))
            stack.append((level + 1, lo, mid, zl, zr))
        return dict(sorted(out.items(), key=lambda kv: self._sym(kv[0])))

    # ------------------------------------------------------------------
    def bits_total(self) -> int:
        return self.levels * self.n

    def nbytes(self) -> int:
        """Bit vectors + rank/select directories + the C array."""
        return (sum(rs.bv.nbytes() + rs.nbytes() for rs in self.bits)
                + 8 * len(self.C))

    def bits_per_symbol(self) -> float:
        return 8 * self.nbytes() / max(self.n, 1)


# ----------------------------------------------------------------------
# Huffman-shaped wavelet tree
# ----------------------------------------------------------------------
class _HNode:
    __slots__ = ("bits", "children", "symbol")

    def __init__(self):
        self.bits: Optional[RankSelect] = None
        self.children: List[Optional["_HNode"]] = [None, None]
        self.symbol = None


def huffman_codes(freq: Dict[Hashable, int]) -> Dict[Hashable, str]:
    """Huffman codewords ('0'/'1' strings); a single symbol gets '0'."""
    if not freq:
        return {}
    if len(freq) == 1:
        return {next(iter(freq)): "0"}
    heap = [(f, i, {s: ""}) for i, (s, f) in enumerate(sorted(freq.items(), key=repr))]
    heapq.heapify(heap)
    counter = len(heap)
    while len(heap) > 1:
        f1, _, a = heapq.heappop(heap)
        f2, _, b = heapq.heappop(heap)
        merged = {s: "0" + c for s, c in a.items()}
        merged.update({s: "1" + c for s, c in b.items()})
        heapq.heappush(heap, (f1 + f2, counter, merged))
        counter += 1
    return heap[0][2]


class HuffmanWaveletTree:
    """Wavelet tree whose shape is the Huffman code of the sequence."""

    def __init__(self, sequence: Sequence[Hashable]):
        self.n = len(sequence)
        freq = Counter(sequence)
        self.freq = dict(freq)
        self.codes = huffman_codes(self.freq)
        self.root = _HNode()
        if self.n:
            self._build(self.root, list(sequence), 0)

    def _build(self, node: _HNode, seq: list, depth: int) -> None:
        if len({self.codes[s] for s in seq}) == 1 and len(self.codes[seq[0]]) == depth:
            node.symbol = seq[0]
            return
        bits = [1 if self.codes[s][depth] == "1" else 0 for s in seq]
        node.bits = RankSelect(BitVector.from_bits(bits))
        for b in (0, 1):
            part = [s for s, bit in zip(seq, bits) if bit == b]
            if part:
                child = _HNode()
                node.children[b] = child
                self._build(child, part, depth + 1)

    def __len__(self) -> int:
        return self.n

    def access(self, i: int):
        if not 0 <= i < self.n:
            raise IndexError(i)
        node = self.root
        while node.symbol is None:
            rs = node.bits
            b = rs.access(i)
            i = rs.rank(b, i)
            node = node.children[b]
        return node.symbol

    def __getitem__(self, i: int):
        return self.access(i)

    def rank(self, c, i: int) -> int:
        if not 0 <= i <= self.n:
            raise IndexError(i)
        code = self.codes.get(c)
        if code is None:
            return 0
        node = self.root
        for ch in code:
            if node.symbol is not None:
                break
            b = 1 if ch == "1" else 0
            i = node.bits.rank(b, i)
            node = node.children[b]
            if i == 0:
                return 0
        return i

    def count(self, c, left: int, right: int) -> int:
        return self.rank(c, right) - self.rank(c, left)

    def select(self, c, k: int) -> int:
        code = self.codes.get(c)
        if code is None or not 1 <= k <= self.freq.get(c, 0):
            raise ValueError(f"select({c!r}, {k}): not enough occurrences")
        path = []
        node = self.root
        for ch in code:
            if node.symbol is not None:
                break
            b = 1 if ch == "1" else 0
            path.append((node, b))
            node = node.children[b]
        pos = k
        for parent, b in reversed(path):
            pos = parent.bits.select(b, pos) + 1
        return pos - 1

    def decode(self) -> list:
        return [self.access(i) for i in range(self.n)]

    def bits_total(self) -> int:
        """Encoded bits = Σ freq(c)·|code(c)| (the Huffman-coded length)."""
        return sum(self.freq[s] * len(c) for s, c in self.codes.items())

    def nbytes(self) -> int:
        total = 0
        stack = [self.root]
        while stack:
            node = stack.pop()
            if node.bits is not None:
                total += node.bits.bv.nbytes() + node.bits.nbytes()
            stack.extend(ch for ch in node.children if ch is not None)
        return total

    def bits_per_symbol(self) -> float:
        return self.bits_total() / max(self.n, 1)
