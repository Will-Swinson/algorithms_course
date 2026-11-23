"""
Rank and select on a bit vector in constant time with o(n) extra bits.

    rank1(i)    number of 1s in positions [0, i)
    rank0(i)    = i − rank1(i)
    select1(k)  position of the k-th 1 (k = 1, 2, …)
    select0(k)  position of the k-th 0

Rank: a three-level directory (Jacobson's scheme).
    superblocks  every SB = 2048 bits, the absolute number of 1s before
                 it (32-bit counters)
    blocks       every B = 256 bits, the number of 1s since the start of
                 its superblock (16-bit counters — they never exceed 2048)
    in-block     the ≤ 3 whole words before i plus the partial word,
                 popcounted with a 16-bit lookup table (4 table lookups
                 per 64-bit word)
    rank1(i) = super[i // SB] + block[i // B] + popcount(words up to i)
A fixed number of operations, independent of n: O(1). Overhead
32/2048 + 16/256 ≈ 7.8% of n.

Select: sampled positions. Every S = 2048-th 1 has its superblock
recorded, so the k-th 1 lies between two samples; a binary search over
that short run of superblocks (usually 1–2) finds the superblock, a
scan over its ≤ 8 block counters finds the block, then whole words are
skipped by popcount and the final word is resolved byte by byte with a
precomputed table select_in_byte[byte][r]. All steps are bounded by
constants of the layout, so select is O(1) in the same sense as rank
(the textbook o(n)-bit constant-time select adds a further directory
for sparse regions; the samples keep the search here to a few
superblocks for any density). Overhead for select samples ≈ 1.6%.
"""
from array import array
from bisect import bisect_right
from typing import List

from src.advds.succinct.bit_vector import BitVector

SUPERBLOCK = 2048
BLOCK = 256
WORDS_PER_BLOCK = BLOCK // 64
BLOCKS_PER_SUPER = SUPERBLOCK // BLOCK
SELECT_SAMPLE = 2048

# 16-bit popcount table, and in-byte select table
POP16 = bytes(bin(i).count("1") for i in range(1 << 16))
SELECT_IN_BYTE: List[List[int]] = [
    [j for j in range(8) if (b >> j) & 1] for b in range(256)]


def popcount64(w: int) -> int:
    """Popcount by four 16-bit table lookups."""
    return (POP16[w & 0xFFFF] + POP16[(w >> 16) & 0xFFFF]
            + POP16[(w >> 32) & 0xFFFF] + POP16[w >> 48])


def select_in_word(w: int, r: int) -> int:
    """Position (0–63) of the r-th set bit of w (r ≥ 1), byte by byte."""
    for byte_index in range(8):
        byte = (w >> (8 * byte_index)) & 0xFF
        c = POP16[byte]
        if r <= c:
            return 8 * byte_index + SELECT_IN_BYTE[byte][r - 1]
        r -= c
    raise ValueError("word has fewer set bits than requested")


class RankSelect:
    """Rank/select directory over a BitVector (which is not modified)."""

    def __init__(self, bits: BitVector):
        self.bv = bits
        self.n = len(bits)
        words = bits.words
        nwords = len(words)
        nblocks = (nwords + WORDS_PER_BLOCK - 1) // WORDS_PER_BLOCK + 1
        nsuper = (nblocks + BLOCKS_PER_SUPER - 1) // BLOCKS_PER_SUPER + 1
        self.super = array("I", [0]) * nsuper
        self.block = array("H", [0]) * nblocks
        total = 0
        word_counts = [w.bit_count() for w in words]
        for b in range(nblocks):
            if b % BLOCKS_PER_SUPER == 0:
                self.super[b // BLOCKS_PER_SUPER] = total
            self.block[b] = total - self.super[b // BLOCKS_PER_SUPER]
            start = b * WORDS_PER_BLOCK
            total += sum(word_counts[start:start + WORDS_PER_BLOCK])
        for s in range((nblocks - 1) // BLOCKS_PER_SUPER + 1, nsuper):
            self.super[s] = total                # trailing superblocks
        self.ones = total
        self.zeros = self.n - total
        # select samples: for the (j·S + 1)-th one, the last superblock
        # with fewer ones before it (likewise for zeros, whose count
        # before superblock s is s·SB − super[s])
        self.samples = array("I", (bisect_right(self.super, j) - 1
                                   for j in range(0, total, SELECT_SAMPLE)))
        zeros_before = [s * SUPERBLOCK - self.super[s] for s in range(nsuper)]
        self.samples0 = array("I", (bisect_right(zeros_before, j) - 1
                                    for j in range(0, self.zeros, SELECT_SAMPLE)))

    def __len__(self) -> int:
        return self.n

    # ------------------------------------------------------------------
    def rank1(self, i: int) -> int:
        """Number of 1s in bits [0, i)."""
        if not 0 <= i <= self.n:
            raise IndexError(f"rank position {i} out of range [0, {self.n}]")
        b = i // BLOCK
        r = self.super[b // BLOCKS_PER_SUPER] + self.block[b]
        words = self.bv.words
        w = b * WORDS_PER_BLOCK
        last = i >> 6
        while w < last:
            r += popcount64(words[w])
            w += 1
        bit = i & 63
        if bit:
            r += popcount64(words[last] & ((1 << bit) - 1))
        return r

    def rank0(self, i: int) -> int:
        return i - self.rank1(i)

    def rank(self, bit: int, i: int) -> int:
        return self.rank1(i) if bit else self.rank0(i)

    def access(self, i: int) -> int:
        return self.bv[i]

    # ------------------------------------------------------------------
    def select1(self, k: int) -> int:
        """Position of the k-th 1 (1-based k)."""
        if not 1 <= k <= self.ones:
            raise ValueError(f"select1({k}): only {self.ones} ones")
        sup = self.super
        sample = (k - 1) // SELECT_SAMPLE
        lo = self.samples[sample]
        hi = self.samples[sample + 1] + 1 if sample + 1 < len(self.samples) \
            else len(sup)
        # last superblock in [lo, hi) with super[s] < k
        s = bisect_right(sup, k - 1, lo, hi) - 1
        return self._finish(s, k - sup[s], ones=True)

    def select0(self, k: int) -> int:
        """Position of the k-th 0 (1-based k)."""
        if not 1 <= k <= self.zeros:
            raise ValueError(f"select0({k}): only {self.zeros} zeros")
        sample = (k - 1) // SELECT_SAMPLE
        lo = self.samples0[sample]
        hi = self.samples0[sample + 1] + 1 if sample + 1 < len(self.samples0) \
            else len(self.super)
        sup = self.super
        # zeros before superblock s = s·SB − super[s] (monotone in s)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if mid * SUPERBLOCK - sup[mid] < k:
                lo = mid
            else:
                hi = mid
        return self._finish(lo, k - (lo * SUPERBLOCK - sup[lo]), ones=False)

    def _finish(self, s: int, r: int, ones: bool) -> int:
        """Find the r-th one (or zero) inside superblock s."""
        blk = self.block
        b = s * BLOCKS_PER_SUPER
        end = min(b + BLOCKS_PER_SUPER, len(blk))
        # last block in the superblock with fewer than r before it
        while b + 1 < end:
            before = blk[b + 1] if ones else (b + 1 - s * BLOCKS_PER_SUPER) * BLOCK - blk[b + 1]
            if before < r:
                b += 1
            else:
                break
        before = blk[b] if ones else (b - s * BLOCKS_PER_SUPER) * BLOCK - blk[b]
        r -= before
        words = self.bv.words
        w = b * WORDS_PER_BLOCK
        while True:
            word = words[w] if ones else ~words[w] & 0xFFFFFFFFFFFFFFFF
            c = popcount64(word)
            if r <= c:
                return w * 64 + select_in_word(word, r)
            r -= c
            w += 1

    def select(self, bit: int, k: int) -> int:
        return self.select1(k) if bit else self.select0(k)

    # ------------------------------------------------------------------
    def nbytes(self) -> int:
        """Directory bytes (excluding the bit vector itself)."""
        return (self.super.itemsize * len(self.super)
                + self.block.itemsize * len(self.block)
                + self.samples.itemsize * len(self.samples)
                + self.samples0.itemsize * len(self.samples0))

    def overhead(self) -> float:
        """Directory size as a fraction of the bit vector's n bits."""
        return 8 * self.nbytes() / max(self.n, 1)


def naive_rank1(bits: BitVector, i: int) -> int:
    """O(n) reference: scan."""
    return sum(bits[j] for j in range(i))


def naive_select1(bits: BitVector, k: int) -> int:
    seen = 0
    for j in range(len(bits)):
        seen += bits[j]
        if seen == k:
            return j
    raise ValueError("not enough ones")
