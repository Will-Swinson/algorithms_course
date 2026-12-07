"""FM-index over one or more reference contigs (Ferragina & Manzini 2000).

Text layout: contigs are concatenated, each followed by ``$``::

    T = contig₁ $ contig₂ $ … contig_m $

From the suffix array SA of T:

* ``BWT[i] = T[SA[i] − 1]``, the symbol before each sorted suffix;
* ``C[c]`` = number of symbols in T smaller than ``c``.

**Backward search** finds the SA interval ``[lo, hi)`` of a pattern by
processing it right to left with ``lo ← C[c] + occ(c, lo)`` and
``hi ← C[c] + occ(c, hi)``: O(|P|) occ calls whatever the genome size.

**Locate** turns a row into a text position without the full SA. Rows
whose position is a multiple of ``sa_sample`` are marked in a
:class:`RankBitVector`, and their positions are stored in row order.
``LF(i) = C[BWT[i]] + occ(BWT[i], i)`` steps one position left in the
text until a marked row is reached (< ``sa_sample`` steps). The rank of
that row in the bit vector indexes the stored position.

Components and their sizes are reported by :meth:`FMIndex.nbytes`:

* ``bwt+occ``: the occurrence backend (see :mod:`occ`);
* ``sa_samples``: 4 bytes per sampled position;
* ``sa_marks``: 1.25 bits per row;
* ``reference_text``: the text for alignment windows, 2-bit packed
  (``reference="packed"``) or one byte per base (``"bytes"``).
"""

from __future__ import annotations

import bisect
import os
import time
from array import array
from typing import Any, Sequence

import numpy as np

from readmapper.data_structures.alphabet import CODE, N_CODE, SENTINEL, SIGMA, encode
from readmapper.data_structures.occ import make_occ
from readmapper.data_structures.packed_sequence import PackedSequence
from readmapper.data_structures.rank_bitvector import RankBitVector
from readmapper.data_structures.suffix_array import suffix_array
from readmapper.utils.io import FastaRecord
from readmapper.utils.logutil import get_logger

log = get_logger(__name__)

References = str | FastaRecord | Sequence[FastaRecord]


def _as_records(references: References) -> list[FastaRecord]:
    if isinstance(references, str):
        return [FastaRecord("ref", references)]
    if isinstance(references, FastaRecord):
        return [references]
    return list(references)


def concatenate(references: References) -> tuple[str, list[str], list[int], list[int]]:
    """Lay contigs out as ``contig₁$contig₂$…$``.

    Args:
        references: One sequence, one record, or several records.

    Returns:
        ``(text, names, offsets, lengths)``.

    Raises:
        ValueError: If there are no references.
    """
    records = _as_records(references)
    if not records:
        raise ValueError("no reference sequences")
    names, offsets, lengths, parts = [], [], [], []
    pos = 0
    for r in records:
        names.append(r.name)
        offsets.append(pos)
        lengths.append(len(r.sequence))
        parts.append(r.sequence + "$")
        pos += len(r.sequence) + 1
    return "".join(parts), names, offsets, lengths


class FMIndex:
    """Compressed full-text index with backward search and locate.

    Construct with :meth:`build` (or :meth:`from_suffix_array` to reuse a
    suffix array across configurations) rather than directly.

    Args:
        bwt: BWT symbol codes.
        sa_rows: Sampled rows, ascending.
        sa_pos: Text position of each sampled row.
        text: Concatenated reference text (ASCII bytes).
        names: Contig names.
        offsets: Text offset of each contig.
        lengths: Contig lengths.
        sa_sample: Text-position sampling rate.
        occ: Occurrence backend name.
        occ_rate: Checkpoint spacing for the ``checkpoint`` backend.
        reference: ``"packed"`` (2 bits/base) or ``"bytes"``.
    """

    def __init__(
        self,
        bwt: np.ndarray,
        sa_rows: np.ndarray,
        sa_pos: np.ndarray,
        text: bytes,
        names: list[str],
        offsets: list[int],
        lengths: list[int],
        sa_sample: int = 32,
        occ: str = "checkpoint",
        occ_rate: int = 64,
        reference: str = "packed",
    ) -> None:
        if reference not in ("packed", "bytes"):
            raise ValueError("reference must be 'packed' or 'bytes'")
        self.bwt_codes = np.asarray(bwt, dtype=np.uint8)
        self.n: int = int(self.bwt_codes.size)
        self.occ_backend, self.occ_rate = occ, occ_rate
        self.sa_sample, self.reference_mode = sa_sample, reference
        self._occ = make_occ(self.bwt_codes, SIGMA, occ, occ_rate)
        self.occ = self._occ.occ
        self._lf_parts = self._occ.lf_parts
        counts = np.bincount(self.bwt_codes, minlength=SIGMA)
        self.C: list[int] = [0] * SIGMA
        for c in range(1, SIGMA):
            self.C[c] = self.C[c - 1] + int(counts[c - 1])
        rows = np.asarray(sa_rows, dtype=np.int64)
        marks = np.zeros(self.n, dtype=bool)
        marks[rows] = True
        self._marks = RankBitVector(marks)
        self._mark_words = self._marks._words
        self._sa_rows = rows
        self._sa_pos = array("I", np.asarray(sa_pos, dtype=np.uint32).tobytes())
        self._ref: PackedSequence | bytes = PackedSequence(text) if reference == "packed" else text
        self.names, self.offsets, self.lengths = list(names), list(offsets), list(lengths)
        self.timings: dict[str, float] | None = None  # set by a mapper to time locate

    # ------------------------------------------------------------------
    # construction and persistence
    # ------------------------------------------------------------------
    @classmethod
    def build(
        cls,
        references: References,
        sa_sample: int = 32,
        occ: str = "checkpoint",
        occ_rate: int = 64,
        reference: str = "packed",
    ) -> FMIndex:
        """Build the index from reference sequences.

        Args:
            references: One sequence, one record, or several records.
            sa_sample: Keep the SA entry of every ``sa_sample``-th text position.
            occ: Occurrence backend (``checkpoint``, ``dense`` or ``wavelet``).
            occ_rate: Checkpoint spacing for ``checkpoint``.
            reference: ``"packed"`` or ``"bytes"`` reference storage.

        Returns:
            The built index.
        """
        text, names, offsets, lengths = concatenate(references)
        codes = encode(text)
        log.info("building suffix array for %d symbols (%d contigs)", len(codes), len(names))
        sa = suffix_array(codes)
        return cls.from_suffix_array(
            text, sa, names, offsets, lengths, sa_sample, occ, occ_rate, reference
        )

    @classmethod
    def from_suffix_array(
        cls,
        text: str,
        sa: np.ndarray,
        names: list[str],
        offsets: list[int],
        lengths: list[int],
        sa_sample: int = 32,
        occ: str = "checkpoint",
        occ_rate: int = 64,
        reference: str = "packed",
    ) -> FMIndex:
        """Build from a precomputed suffix array (experiments reuse one SA).

        Args:
            text: Concatenated text from :func:`concatenate`.
            sa: Its suffix array.
            names: Contig names.
            offsets: Contig offsets.
            lengths: Contig lengths.
            sa_sample: Text-position sampling rate.
            occ: Occurrence backend.
            occ_rate: Checkpoint spacing.
            reference: Reference storage mode.

        Returns:
            The built index.
        """
        if sa_sample < 1:
            raise ValueError("sa_sample must be >= 1")
        codes = encode(text)
        bwt = codes[sa - 1]  # sa − 1 = −1 wraps to the final '$'
        sampled = np.flatnonzero(sa % sa_sample == 0)
        return cls(
            bwt,
            sampled,
            sa[sampled],
            text.encode("ascii"),
            names,
            offsets,
            lengths,
            sa_sample,
            occ,
            occ_rate,
            reference,
        )

    def _state(self) -> dict[str, Any]:
        return {
            "bwt": self.bwt_codes,
            "sa_rows": self._sa_rows,
            "sa_pos": np.frombuffer(self._sa_pos, dtype=np.uint32),
            "text": np.frombuffer(self.reference(0, self.n).encode("ascii"), dtype=np.uint8),
            "names": np.array(self.names),
            "offsets": np.array(self.offsets, dtype=np.int64),
            "lengths": np.array(self.lengths, dtype=np.int64),
            "params": np.array([self.sa_sample, self.occ_rate], dtype=np.int64),
            "occ": np.array([self.occ_backend]),
            "reference": np.array([self.reference_mode]),
        }

    @classmethod
    def _from_state(cls, z: Any) -> FMIndex:
        sa_sample, occ_rate = (int(x) for x in z["params"])
        reference = str(z["reference"][0]) if "reference" in z else "packed"
        return cls(
            z["bwt"],
            z["sa_rows"],
            z["sa_pos"],
            np.asarray(z["text"], dtype=np.uint8).tobytes(),
            [str(x) for x in z["names"]],
            [int(x) for x in z["offsets"]],
            [int(x) for x in z["lengths"]],
            sa_sample,
            str(z["occ"][0]),
            occ_rate,
            reference,
        )

    def save(self, path: str) -> None:
        """Write the index to one compressed ``.npz`` file."""
        np.savez_compressed(path, **self._state())

    @classmethod
    def load(cls, path: str) -> FMIndex:
        """Load an index written by :meth:`save`.

        Args:
            path: File path (``.npz`` is appended if missing).

        Returns:
            The index, with derived structures rebuilt.
        """
        if not os.path.exists(path) and os.path.exists(path + ".npz"):
            path += ".npz"
        with np.load(path, allow_pickle=False) as z:
            return cls._from_state({k: z[k] for k in z.files})

    def __reduce__(self) -> tuple[Any, ...]:
        # pickle the compact arrays only; workers rebuild occ and ranks
        return (FMIndex._from_state, (self._state(),))

    # ------------------------------------------------------------------
    # search
    # ------------------------------------------------------------------
    def extend(self, lo: int, hi: int, c: int) -> tuple[int, int]:
        """One backward-search step: prepend symbol code ``c``.

        Args:
            lo: Interval start.
            hi: Interval end.
            c: Symbol code to prepend.

        Returns:
            The new interval (empty when ``lo >= hi``).
        """
        c = int(c)  # numpy uint8 codes would overflow the count arithmetic
        Cc = self.C[c]
        return Cc + self.occ(c, lo), Cc + self.occ(c, hi)

    def sa_range(self, pattern: str) -> tuple[int, int]:
        """SA interval ``[lo, hi)`` of rows whose suffix starts with ``pattern``.

        Args:
            pattern: Query string; ``$`` or non-ACGT characters never match.

        Returns:
            ``(lo, hi)``; ``(0, 0)`` when absent.
        """
        lo, hi = 0, self.n
        C, occ = self.C, self.occ
        for ch in reversed(pattern):
            c = CODE.get(ch, N_CODE)
            if c == SENTINEL or c == N_CODE:
                return 0, 0
            Cc = C[c]
            lo = Cc + occ(c, lo)
            hi = Cc + occ(c, hi)
            if lo >= hi:
                return 0, 0
        return lo, hi

    def count(self, pattern: str) -> int:
        """Number of occurrences of ``pattern``."""
        lo, hi = self.sa_range(pattern)
        return hi - lo

    def lf(self, row: int) -> int:
        """LF-mapping: the row of the suffix one position to the left."""
        c, r = self._lf_parts(row)
        return self.C[c] + r

    def locate_row(self, row: int) -> int:
        """Text position of ``SA[row]`` by LF-walking to a sampled row.

        Args:
            row: Suffix-array row.

        Returns:
            Text position.
        """
        steps = 0
        words, C, parts = self._mark_words, self.C, self._lf_parts
        while not (words[row >> 6] >> (row & 63)) & 1:
            c, r = parts(row)
            row = C[c] + r
            steps += 1
        return (self._sa_pos[self._marks.rank1(row)] + steps) % self.n

    def locate(self, lo: int, hi: int, limit: int | None = None) -> list[int]:
        """Text positions for rows ``lo..hi`` (at most ``limit``)."""
        end = hi if limit is None else min(hi, lo + limit)
        if self.timings is None:
            return [self.locate_row(r) for r in range(lo, end)]
        t0 = time.perf_counter()
        out = [self.locate_row(r) for r in range(lo, end)]
        self.timings["locate"] = self.timings.get("locate", 0.0) + time.perf_counter() - t0
        return out

    def find(self, pattern: str, limit: int | None = None) -> list[int]:
        """Sorted text positions of ``pattern`` (convenience for tests)."""
        lo, hi = self.sa_range(pattern)
        return sorted(self.locate(lo, hi, limit))

    def seed_positions(self, kmer: str, max_occ: int) -> list[int] | None:
        """Seeder protocol: positions of ``kmer``, or None if it is repetitive.

        Args:
            kmer: Seed string.
            max_occ: Repeat threshold.

        Returns:
            Positions, or ``None`` when there are more than ``max_occ``.
        """
        lo, hi = self.sa_range(kmer)
        if hi - lo > max_occ:
            return None
        return self.locate(lo, hi)

    # ------------------------------------------------------------------
    # coordinates and reference access
    # ------------------------------------------------------------------
    def contig_of(self, text_pos: int) -> int:
        """Index of the contig containing ``text_pos`` (clamped to 0)."""
        return max(0, bisect.bisect_right(self.offsets, text_pos) - 1)

    def to_contig(self, text_pos: int) -> tuple[str, int]:
        """Convert a text position to ``(contig name, 0-based offset)``."""
        k = self.contig_of(text_pos)
        return self.names[k], text_pos - self.offsets[k]

    def contig_bounds(self, k: int) -> tuple[int, int]:
        """Text interval ``[start, end)`` of contig ``k`` (separator excluded)."""
        return self.offsets[k], self.offsets[k] + self.lengths[k]

    def reference(self, start: int, end: int) -> str:
        """Reference text ``T[start:end]``."""
        if isinstance(self._ref, PackedSequence):
            return self._ref.extract(start, end)
        return self._ref[max(0, start) : end].decode("ascii")

    # ------------------------------------------------------------------
    def nbytes(self) -> dict[str, int]:
        """Index memory by component, in bytes."""
        ref = self._ref.nbytes() if isinstance(self._ref, PackedSequence) else len(self._ref)
        parts = {
            "bwt+occ": self._occ.nbytes(),
            "sa_samples": self._sa_pos.itemsize * len(self._sa_pos),
            "sa_marks": self._marks.nbytes(),
            "reference_text": ref,
        }
        parts["total"] = sum(parts.values())
        return parts

    def bytes_per_base(self) -> float:
        """Total index bytes divided by reference length."""
        return self.nbytes()["total"] / max(1, sum(self.lengths))
