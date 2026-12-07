"""Simulated references and reads with ground truth.

Real reads carry no labels, so accuracy is measured on simulated reads,
the approach of wgsim, ART and Mason used throughout the mapper
literature. Each read is sampled from a known position, corrupted with
substitutions, insertions and deletions at chosen rates, and
reverse-complemented half the time. The truth goes into the read name::

    r000042|lambda|12345|-        (id | contig | 0-based leftmost pos | strand)

so evaluation needs only the mapper's output. :func:`random_genome`
builds references with controlled GC content and planted repeat
families, which is what makes mapping hard and MAPQ meaningful.

Every generator is seeded: the same seed always yields the same output.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from readmapper.utils.io import FastaRecord, FastqRecord, reverse_complement

BASES = "ACGT"


def random_genome(
    length: int,
    gc: float = 0.5,
    repeat_fraction: float = 0.0,
    repeat_length: int = 300,
    repeat_divergence: float = 0.0,
    seed: int = 0,
    name: str = "synthetic",
) -> FastaRecord:
    """Random genome with optional planted repeat families.

    Bases are i.i.d. with the given GC content. Then ``repeat_fraction``
    of the genome is overwritten by copies of a few repeat units, each
    copy mutated at ``repeat_divergence`` per base: a crude model of
    transposons and rRNA operons.

    Args:
        length: Genome length in bases.
        gc: GC fraction.
        repeat_fraction: Fraction of the genome covered by repeat copies.
        repeat_length: Length of each repeat unit.
        repeat_divergence: Per-base mutation rate of each copy.
        seed: RNG seed.
        name: Record name.

    Returns:
        The genome as a :class:`FastaRecord`.
    """
    rng = np.random.default_rng(seed)
    at, cg = (1 - gc) / 2, gc / 2
    codes = rng.choice(4, size=length, p=[at, cg, cg, at]).astype(np.uint8)
    copies = int(length * repeat_fraction) // max(repeat_length, 1)
    if copies and length > repeat_length:
        families = rng.integers(0, 4, size=(max(1, copies // 8), repeat_length), dtype=np.uint8)
        for _ in range(copies):
            unit = families[rng.integers(len(families))].copy()
            mut = rng.random(repeat_length) < repeat_divergence
            unit[mut] = (unit[mut] + rng.integers(1, 4, size=int(mut.sum()))) % 4
            start = int(rng.integers(0, length - repeat_length))
            codes[start : start + repeat_length] = unit
    seq = np.frombuffer(b"ACGT", dtype=np.uint8)[codes].tobytes().decode("ascii")
    return FastaRecord(name, seq)


@dataclass
class SimulatedRead:
    """A simulated read and where it came from."""

    record: FastqRecord
    contig: str
    position: int  # 0-based leftmost reference position
    strand: str  # "+" or "-"
    edits: int  # substitutions + inserted + deleted bases


def truth_name(index: int, contig: str, pos: int, strand: str) -> str:
    """Encode the truth into a read name."""
    return f"r{index:06d}|{contig}|{pos}|{strand}"


def parse_truth(name: str) -> tuple[str, int, str] | None:
    """Decode ``(contig, pos, strand)`` from a simulated read name, else None."""
    parts = name.split("|")
    if len(parts) != 4 or parts[3] not in ("+", "-"):
        return None
    try:
        return parts[1], int(parts[2]), parts[3]
    except ValueError:
        return None


class ReadSimulator:
    """Fixed-length single-end reads with substitution and indel errors.

    Each read base is produced by walking the reference. With probability
    ``ins_rate`` a random base is inserted and the reference does not
    advance. With ``del_rate`` a reference base is skipped. Otherwise the
    reference base is copied and substituted with probability
    ``sub_rate``. Substituted bases get a low quality character.

    Args:
        references: Source genomes (contigs shorter than 2·L are ignored).
        read_length: Read length L.
        sub_rate: Substitution probability per base.
        ins_rate: Insertion probability per base.
        del_rate: Deletion probability per base.
        seed: RNG seed.
    """

    def __init__(
        self,
        references: Sequence[FastaRecord],
        read_length: int = 100,
        sub_rate: float = 0.01,
        ins_rate: float = 0.0,
        del_rate: float = 0.0,
        seed: int = 0,
    ) -> None:
        if read_length < 1:
            raise ValueError("read_length must be positive")
        if min(sub_rate, ins_rate, del_rate) < 0 or ins_rate + del_rate >= 1:
            raise ValueError("error rates must be non-negative and ins + del < 1")
        self.references = [r for r in references if len(r) >= read_length * 2]
        if not self.references:
            raise ValueError("no reference long enough for this read length")
        self.read_length = read_length
        self.sub_rate, self.ins_rate, self.del_rate = sub_rate, ins_rate, del_rate
        self.rng = random.Random(seed)
        self._weights = [len(r) for r in self.references]
        self._count = 0

    def _one(self) -> SimulatedRead:
        rng = self.rng
        ref = rng.choices(self.references, weights=self._weights)[0]
        L = self.read_length
        span = 2 * L
        while True:
            pos = rng.randrange(0, len(ref) - span)
            if "N" not in ref.sequence[pos : pos + span]:
                break
        bases: list[str] = []
        quals: list[str] = []
        edits, j = 0, pos
        while len(bases) < L:
            r = rng.random()
            if r < self.ins_rate:
                bases.append(rng.choice(BASES))
                quals.append("#")
                edits += 1
                continue
            if r < self.ins_rate + self.del_rate and bases:
                j += 1
                edits += 1
                continue
            b = ref.sequence[j]
            if rng.random() < self.sub_rate:
                b = rng.choice(BASES.replace(b, ""))
                quals.append("+")
                edits += 1
            else:
                quals.append("I")
            bases.append(b)
            j += 1
        seq, qual = "".join(bases), "".join(quals)
        strand = "+" if rng.random() < 0.5 else "-"
        if strand == "-":
            seq, qual = reverse_complement(seq), qual[::-1]
        name = truth_name(self._count, ref.name, pos, strand)
        self._count += 1
        return SimulatedRead(FastqRecord(name, seq, qual), ref.name, pos, strand, edits)

    def simulate(self, count: int) -> list[SimulatedRead]:
        """Generate ``count`` reads."""
        return [self._one() for _ in range(count)]


def error_profile(rate: float, indel_share: float = 0.1) -> tuple[float, float, float]:
    """Split a total error rate into ``(sub, ins, del)`` rates.

    Args:
        rate: Total per-base error rate.
        indel_share: Fraction of errors that are indels, split evenly
            between insertions and deletions.

    Returns:
        ``(sub_rate, ins_rate, del_rate)``.
    """
    indel = rate * indel_share
    return rate - indel, indel / 2, indel / 2
