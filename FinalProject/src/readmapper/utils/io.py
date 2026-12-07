"""Sequence ingestion: FASTA (references) and FASTQ (reads).

Both parsers accept a path or the file contents as a string. They
upper-case bases and map anything outside A/C/G/T to N (IUPAC
ambiguity codes, soft-masking, stray characters), so later stages see a
5-letter alphabet.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Iterator

_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")
_VALID = frozenset("ACGT")

PathOrText = str | os.PathLike


@dataclass
class FastaRecord:
    """A named reference sequence."""

    name: str
    sequence: str

    def __len__(self) -> int:
        return len(self.sequence)


@dataclass
class FastqRecord:
    """A sequencing read with per-base quality characters."""

    name: str
    sequence: str
    quality: str

    def __len__(self) -> int:
        return len(self.sequence)


def normalize(seq: str) -> str:
    """Upper-case a sequence and replace every non-ACGT character by N.

    Args:
        seq: Raw sequence.

    Returns:
        Sequence over ``ACGTN``.
    """
    seq = seq.upper()
    if set(seq) <= _VALID:
        return seq
    return "".join(c if c in _VALID else "N" for c in seq)


def reverse_complement(seq: str) -> str:
    """Reverse complement over ``ACGTN`` (N stays N)."""
    return seq.translate(_COMPLEMENT)[::-1]


def _lines(source: PathOrText) -> Iterator[str]:
    text_like = isinstance(source, str) and ("\n" in source or source.startswith((">", "@")))
    if text_like:
        yield from source.splitlines()
        return
    with open(source) as fh:
        for line in fh:
            yield line.rstrip("\n\r")


def read_fasta(source: PathOrText) -> list[FastaRecord]:
    """Parse FASTA from a path or a string.

    Args:
        source: File path, or text starting with ``>``.

    Returns:
        Records in file order; the name is the first header word.

    Raises:
        ValueError: If sequence lines precede the first header.
    """
    records: list[FastaRecord] = []
    name: str | None = None
    chunks: list[str] = []
    for line in _lines(source):
        if line.startswith(">"):
            if name is not None:
                records.append(FastaRecord(name, normalize("".join(chunks))))
            name, chunks = (line[1:].split()[0] if line[1:].strip() else "unnamed"), []
        elif line.strip():
            if name is None:
                raise ValueError("FASTA sequence before the first '>' header")
            chunks.append(line.strip())
    if name is not None:
        records.append(FastaRecord(name, normalize("".join(chunks))))
    return records


def write_fasta(records: Iterable[FastaRecord], path: str, width: int = 70) -> None:
    """Write FASTA with lines of ``width`` bases."""
    with open(path, "w") as fh:
        for r in records:
            fh.write(f">{r.name}\n")
            for i in range(0, len(r.sequence), width):
                fh.write(r.sequence[i : i + width] + "\n")


def read_fastq(source: PathOrText) -> list[FastqRecord]:
    """Parse four-line FASTQ from a path or a string.

    Args:
        source: File path, or text starting with ``@``.

    Returns:
        Reads in file order.

    Raises:
        ValueError: On truncated or malformed records.
    """
    lines = [ln for ln in _lines(source) if ln.strip()]
    if len(lines) % 4:
        raise ValueError(f"FASTQ has {len(lines)} non-empty lines, not a multiple of 4")
    out = []
    for i in range(0, len(lines), 4):
        head, seq, plus, qual = lines[i : i + 4]
        if not head.startswith("@") or not plus.startswith("+"):
            raise ValueError(f"malformed FASTQ record at line {i + 1}")
        if len(seq) != len(qual):
            raise ValueError(f"sequence/quality length mismatch in {head}")
        out.append(FastqRecord(head[1:].split()[0], normalize(seq), qual))
    return out


def write_fastq(records: Iterable[FastqRecord], path: str) -> None:
    """Write four-line FASTQ."""
    with open(path, "w") as fh:
        for r in records:
            fh.write(f"@{r.name}\n{r.sequence}\n+\n{r.quality}\n")
