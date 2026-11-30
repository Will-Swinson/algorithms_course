"""
Sequence ingestion: FASTA (references) and FASTQ (reads).

Both parsers accept a path or the file contents as a string, normalise
bases to upper case, and map anything outside A/C/G/T to N (IUPAC
ambiguity codes, soft-masking, stray characters) so every later stage
sees a 5-letter alphabet.
"""
import os
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Union

_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")
_VALID = set("ACGT")


@dataclass
class FastaRecord:
    name: str
    sequence: str

    def __len__(self) -> int:
        return len(self.sequence)


@dataclass
class FastqRecord:
    name: str
    sequence: str
    quality: str

    def __len__(self) -> int:
        return len(self.sequence)


def normalize(seq: str) -> str:
    """Upper-case; every non-ACGT character becomes N."""
    seq = seq.upper()
    if set(seq) <= _VALID:
        return seq
    return "".join(c if c in _VALID else "N" for c in seq)


def reverse_complement(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def _lines(source: Union[str, os.PathLike]) -> Iterator[str]:
    text_like = isinstance(source, str) and ("\n" in source or source.startswith((">", "@")))
    if text_like:
        yield from source.splitlines()
        return
    with open(source) as fh:
        for line in fh:
            yield line.rstrip("\n\r")


def read_fasta(source: Union[str, os.PathLike]) -> List[FastaRecord]:
    records: List[FastaRecord] = []
    name, chunks = None, []
    for line in _lines(source):
        if line.startswith(">"):
            if name is not None:
                records.append(FastaRecord(name, normalize("".join(chunks))))
            name, chunks = line[1:].split()[0] if line[1:].strip() else "unnamed", []
        elif line.strip():
            if name is None:
                raise ValueError("FASTA sequence before the first '>' header")
            chunks.append(line.strip())
    if name is not None:
        records.append(FastaRecord(name, normalize("".join(chunks))))
    return records


def write_fasta(records: Iterable[FastaRecord], path: str, width: int = 70) -> None:
    with open(path, "w") as fh:
        for r in records:
            fh.write(f">{r.name}\n")
            for i in range(0, len(r.sequence), width):
                fh.write(r.sequence[i:i + width] + "\n")


def read_fastq(source: Union[str, os.PathLike]) -> List[FastqRecord]:
    """Four-line FASTQ records (the format every modern sequencer emits)."""
    lines = [ln for ln in _lines(source) if ln.strip()]
    if len(lines) % 4:
        raise ValueError(f"FASTQ has {len(lines)} non-empty lines, not a multiple of 4")
    out = []
    for i in range(0, len(lines), 4):
        head, seq, plus, qual = lines[i:i + 4]
        if not head.startswith("@") or not plus.startswith("+"):
            raise ValueError(f"malformed FASTQ record at line {i + 1}")
        if len(seq) != len(qual):
            raise ValueError(f"sequence/quality length mismatch in {head}")
        out.append(FastqRecord(head[1:].split()[0], normalize(seq), qual))
    return out


def write_fastq(records: Iterable[FastqRecord], path: str) -> None:
    with open(path, "w") as fh:
        for r in records:
            fh.write(f"@{r.name}\n{r.sequence}\n+\n{r.quality}\n")
