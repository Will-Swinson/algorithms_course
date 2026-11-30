"""
Simulated references and reads with ground truth.

Real reads have no labels, so accuracy is measured on simulated reads
(the approach of wgsim / ART / Mason used by every mapper paper):
a read is sampled from a known position, corrupted with substitutions,
insertions and deletions at chosen rates, and reverse-complemented
half the time. The truth is written into the read name

    r000042|lambda|12345|-        (id | contig | 0-based leftmost pos | strand)

so evaluation needs only the mapper's output. random_genome() builds
references with controlled GC content and planted repeat families,
which is what makes mapping hard (and MAPQ meaningful).
"""
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from readmapper.io import FastaRecord, FastqRecord, reverse_complement

BASES = "ACGT"


def random_genome(length: int, gc: float = 0.5, repeat_fraction: float = 0.0,
                  repeat_length: int = 300, repeat_divergence: float = 0.0,
                  seed: int = 0, name: str = "synthetic") -> FastaRecord:
    """
    i.i.d. bases with the given GC content, then `repeat_fraction` of
    the genome overwritten by copies of a few repeat units (each copy
    mutated at `repeat_divergence` per base) — a crude model of
    transposons / rRNA operons.
    """
    rng = random.Random(seed)
    at, cg = (1 - gc) / 2, gc / 2
    seq = rng.choices(BASES, weights=[at, cg, cg, at], k=length)
    copies = int(length * repeat_fraction) // max(repeat_length, 1)
    if copies:
        families = [rng.choices(BASES, k=repeat_length) for _ in range(max(1, copies // 8))]
        for _ in range(copies):
            unit = list(rng.choice(families))
            for j in range(repeat_length):
                if rng.random() < repeat_divergence:
                    unit[j] = rng.choice(BASES.replace(unit[j], ""))
            start = rng.randrange(0, max(1, length - repeat_length))
            seq[start:start + repeat_length] = unit
    return FastaRecord(name, "".join(seq))


@dataclass
class SimulatedRead:
    record: FastqRecord
    contig: str
    position: int          # 0-based leftmost reference position
    strand: str            # "+" or "-"
    edits: int             # substitutions + inserted + deleted bases


def truth_name(index: int, contig: str, pos: int, strand: str) -> str:
    return f"r{index:06d}|{contig}|{pos}|{strand}"


def parse_truth(name: str) -> Optional[Tuple[str, int, str]]:
    """(contig, pos, strand) from a simulated read name, else None."""
    parts = name.split("|")
    if len(parts) != 4 or parts[3] not in "+-":
        return None
    try:
        return parts[1], int(parts[2]), parts[3]
    except ValueError:
        return None


class ReadSimulator:
    """
    Single-end reads of fixed length. Each read base is produced by
    walking the reference: with probability `ins_rate` a random base is
    inserted (the reference does not advance), with `del_rate` a
    reference base is skipped, otherwise the reference base is copied
    and substituted with probability `sub_rate`. Substituted bases get
    a low quality character, others a high one.
    """

    def __init__(self, references: Sequence[FastaRecord], read_length: int = 100,
                 sub_rate: float = 0.01, ins_rate: float = 0.0, del_rate: float = 0.0,
                 seed: int = 0):
        if read_length < 1:
            raise ValueError("read_length must be positive")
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
        while True:
            pos = rng.randrange(0, len(ref) - 2 * L)
            if "N" not in ref.sequence[pos:pos + 2 * L]:
                break
        bases, quals, edits, j = [], [], 0, pos
        while len(bases) < L:
            r = rng.random()
            if r < self.ins_rate:
                bases.append(rng.choice(BASES))
                quals.append("#")
                edits += 1
                continue
            if r < self.ins_rate + self.del_rate and len(bases) > 0:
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

    def simulate(self, count: int) -> List[SimulatedRead]:
        return [self._one() for _ in range(count)]
