"""DNA alphabet shared by every index.

The FM-index text uses six symbols ordered ``$ < A < C < G < T < N``:
``$`` (code 0) terminates each contig and ``N`` (code 5) stands for any
base that is not A/C/G/T. Patterns containing ``$`` or ``N`` never match.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

SYMBOLS: str = "$ACGTN"
SIGMA: int = len(SYMBOLS)
CODE: dict[str, int] = {c: i for i, c in enumerate(SYMBOLS)}
SENTINEL: int = CODE["$"]
N_CODE: int = CODE["N"]

_LUT = np.full(256, N_CODE, dtype=np.uint8)
for _c, _i in CODE.items():
    _LUT[ord(_c)] = _i
    _LUT[ord(_c.lower())] = _i


def encode(seq: str) -> np.ndarray:
    """Encode a string over ``$ACGTN`` as uint8 codes.

    Args:
        seq: ASCII sequence. Characters outside ``$ACGT`` become ``N``.

    Returns:
        Array of codes in ``0..5``.
    """
    return _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]


def decode(codes: Sequence[int]) -> str:
    """Inverse of :func:`encode`.

    Args:
        codes: Symbol codes in ``0..5``.

    Returns:
        The decoded string.
    """
    return "".join(SYMBOLS[int(c)] for c in codes)
