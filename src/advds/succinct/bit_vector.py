"""
Fixed-length bit vector packed into 64-bit words.

n bits occupy ⌈n/64⌉ machine words (stored in an array('Q'), 8 bytes
each, so the payload is n/8 bytes — the information-theoretic minimum
for an arbitrary bit string). Bit i lives in word i >> 6 at position
i & 63 (least significant first).

Construction from any iterable of 0/1 values or a string of '0'/'1',
get/set, popcount of the whole vector, and bitwise helpers. The rank /
select index (rank_select.py) is built on top without modifying it.
"""
from array import array
from typing import Iterable, Iterator, List, Union

WORD = 64
MASK = (1 << WORD) - 1


class BitVector:

    def __init__(self, size: int = 0):
        if size < 0:
            raise ValueError("size must be non-negative")
        self.n = size
        self.words = array("Q", bytes(8 * ((size + WORD - 1) // WORD)))

    @classmethod
    def from_bits(cls, bits: Union[str, Iterable[int]]) -> "BitVector":
        if isinstance(bits, str):
            bits = [1 if c == "1" else 0 for c in bits if c in "01"]
        else:
            bits = list(bits)
        bv = cls(len(bits))
        words = bv.words
        for i, b in enumerate(bits):
            if b:
                words[i >> 6] |= 1 << (i & 63)
        return bv

    @classmethod
    def from_positions(cls, size: int, positions: Iterable[int]) -> "BitVector":
        """Bits set exactly at `positions`."""
        bv = cls(size)
        for p in positions:
            bv.set(p, 1)
        return bv

    @classmethod
    def from_numpy(cls, bits) -> "BitVector":
        """Fast construction from a numpy 0/1 array (packbits)."""
        import numpy as np
        b = np.asarray(bits, dtype=np.uint8) & 1
        n = len(b)
        pad = (-n) % WORD
        packed = np.packbits(np.concatenate([b, np.zeros(pad, np.uint8)]),
                             bitorder="little")
        bv = cls(0)
        bv.n = n
        bv.words = array("Q", packed.view("<u8").tobytes() if n else b"")
        return bv

    def __len__(self) -> int:
        return self.n

    def _check(self, i: int) -> None:
        if not 0 <= i < self.n:
            raise IndexError(f"bit {i} out of range for length {self.n}")

    def __getitem__(self, i: int) -> int:
        self._check(i)
        return (self.words[i >> 6] >> (i & 63)) & 1

    def get(self, i: int) -> int:
        return self[i]

    def set(self, i: int, bit: int = 1) -> None:
        self._check(i)
        if bit:
            self.words[i >> 6] |= 1 << (i & 63)
        else:
            self.words[i >> 6] &= MASK ^ (1 << (i & 63))

    def __iter__(self) -> Iterator[int]:
        words = self.words
        for i in range(self.n):
            yield (words[i >> 6] >> (i & 63)) & 1

    def to_list(self) -> List[int]:
        return list(self)

    def __str__(self) -> str:
        return "".join(map(str, self))

    def __eq__(self, other) -> bool:
        return isinstance(other, BitVector) and self.n == other.n and \
            self.words == other.words

    def count(self) -> int:
        """Total number of 1s."""
        return sum(w.bit_count() for w in self.words)

    def nbytes(self) -> int:
        """Payload bytes (the packed words)."""
        return self.words.itemsize * len(self.words)
