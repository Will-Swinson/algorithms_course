"""
SAM output (Li et al. 2009), the interchange format every downstream
tool (samtools, IGV, variant callers) reads.

Only the fields a single-end mapper fills are written: FLAG 4
(unmapped) / 16 (reverse strand), 1-based POS, MAPQ, CIGAR, the read
in reference orientation, and the NM (edit distance) and AS
(alignment score) tags. parse_sam() reads the same subset back.
"""
from typing import Iterable, List, TextIO

from readmapper.io import reverse_complement
from readmapper.mapper import Mapping

FLAG_UNMAPPED = 4
FLAG_REVERSE = 16


def header(names: Iterable[str], lengths: Iterable[int], command: str = "") -> str:
    lines = ["@HD\tVN:1.6\tSO:unsorted"]
    lines += [f"@SQ\tSN:{n}\tLN:{ln}" for n, ln in zip(names, lengths)]
    lines.append("@PG\tID:readmapper\tPN:readmapper\tVN:0.1.0"
                 + (f"\tCL:{command}" if command else ""))
    return "\n".join(lines) + "\n"


def record(m: Mapping) -> str:
    if not m.mapped:
        return "\t".join([m.name, str(FLAG_UNMAPPED), "*", "0", "0", "*", "*", "0", "0",
                          m.sequence, m.quality]) + "\n"
    seq, qual = (m.sequence, m.quality) if m.strand == "+" else \
        (reverse_complement(m.sequence), m.quality[::-1])
    flag = FLAG_REVERSE if m.strand == "-" else 0
    return "\t".join([m.name, str(flag), m.contig, str(m.pos + 1), str(m.mapq), m.cigar,
                      "*", "0", "0", seq, qual, f"NM:i:{m.nm}", f"AS:i:{m.score}"]) + "\n"


def write_sam(mappings: Iterable[Mapping], out: TextIO, names, lengths, command: str = "") -> int:
    out.write(header(names, lengths, command))
    n = 0
    for m in mappings:
        out.write(record(m))
        n += 1
    return n


def parse_sam(lines: Iterable[str]) -> List[Mapping]:
    out: List[Mapping] = []
    for line in lines:
        if not line.strip() or line.startswith("@"):
            continue
        f = line.rstrip("\n").split("\t")
        flag = int(f[1])
        tags = {t.split(":")[0]: t.split(":")[2] for t in f[11:]}
        mapped = not flag & FLAG_UNMAPPED
        strand = "-" if flag & FLAG_REVERSE else "+"
        seq, qual = f[9], f[10]
        if strand == "-":
            seq, qual = reverse_complement(seq), qual[::-1]
        out.append(Mapping(f[0], seq, qual, mapped, f[2], int(f[3]) - 1, strand, f[5],
                           int(tags.get("AS", 0)), int(f[4]), int(tags.get("NM", 0))))
    return out
