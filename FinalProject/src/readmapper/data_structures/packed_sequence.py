"""2-bit packed reference text with an exception list.

A, C, G and T take 2 bits each (four bases per byte). Everything else,
the ``$`` contig separators and runs of ``N``, is rare in assembled
genomes. Those positions are stored as sorted runs ``(start, end, char)``
and patched in when a window is extracted, so the text costs
``n/4 + 9·runs`` bytes instead of ``n``.
"""

from __future__ import annotations

import bisect

import numpy as np

_BASES = np.frombuffer(b"ACGT", dtype=np.uint8)
_TO2 = np.zeros(256, dtype=np.uint8)
for _i, _c in enumerate(b"ACGT"):
    _TO2[_c] = _i
# byte value -> its four bases as ASCII (little-endian 2-bit fields)
_UNPACK = np.stack([_BASES[(np.arange(256) >> (2 * k)) & 3] for k in range(4)], axis=1)


class PackedSequence:
    """Read-only DNA text stored at 2 bits per base.

    Args:
        text: ASCII text. Bytes outside ``ACGT`` are kept as exceptions.
    """

    def __init__(self, text: bytes) -> None:
        raw = np.frombuffer(text, dtype=np.uint8)
        self.n: int = int(raw.size)
        codes = _TO2[raw]
        pad = (-self.n) % 4
        if pad:
            codes = np.concatenate((codes, np.zeros(pad, dtype=np.uint8)))
        quads = codes.reshape(-1, 4).astype(np.uint8)
        self._packed = (
            quads[:, 0] | (quads[:, 1] << 2) | (quads[:, 2] << 4) | (quads[:, 3] << 6)
        ).astype(np.uint8)
        special = ~np.isin(raw, np.frombuffer(b"ACGT", dtype=np.uint8))
        idx = np.flatnonzero(special)
        starts: list[int] = []
        ends: list[int] = []
        chars: list[bytes] = []
        if idx.size:
            # split into runs of consecutive positions with the same byte
            brk = np.flatnonzero((np.diff(idx) != 1) | (raw[idx[1:]] != raw[idx[:-1]])) + 1
            for run in np.split(idx, brk):
                starts.append(int(run[0]))
                ends.append(int(run[-1]) + 1)
                chars.append(bytes([int(raw[run[0]])]))
        self._starts, self._ends, self._chars = starts, ends, chars

    def __len__(self) -> int:
        return self.n

    def extract(self, start: int, end: int) -> str:
        """Return ``text[start:end]`` as a string (clamped to the text).

        Args:
            start: First position (inclusive).
            end: Last position (exclusive).

        Returns:
            The decoded substring.
        """
        start, end = max(0, start), min(self.n, end)
        if end <= start:
            return ""
        b0, b1 = start >> 2, (end + 3) >> 2
        out = bytearray(_UNPACK[self._packed[b0:b1]].tobytes())
        off = b0 << 2
        out = out[start - off : end - off]
        k = bisect.bisect_right(self._ends, start)  # first run ending after start
        while k < len(self._starts) and self._starts[k] < end:
            s, e = max(self._starts[k], start), min(self._ends[k], end)
            out[s - start : e - start] = self._chars[k] * (e - s)
            k += 1
        return out.decode("ascii")

    def nbytes(self) -> int:
        """Bytes used: packed bases plus 9 bytes per exception run."""
        return int(self._packed.nbytes) + 9 * len(self._starts)
