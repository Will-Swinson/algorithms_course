"""SAM output (Li et al. 2009), the format samtools, IGV and variant callers read.

Only the fields a single-end mapper fills are written: FLAG 4 (unmapped)
and 16 (reverse strand), 1-based POS, MAPQ, CIGAR, and the read in
reference orientation. Tags:

* ``NM:i``: edit distance;
* ``AS:i``: alignment score;
* ``XS:i``: score of the best distinct rival locus (BWA convention);
* ``XR:i``: number of repetitive seeds skipped.

The ``XS`` and ``XR`` tags make MAPQ recalibration possible from SAM
files alone. :func:`parse_sam` reads the same subset back.
"""

from __future__ import annotations

from typing import Iterable, TextIO

from readmapper.algorithms.mapper import Mapping
from readmapper.utils.io import reverse_complement

FLAG_UNMAPPED = 4
FLAG_REVERSE = 16
VERSION = "1.0.0"


def header(names: Iterable[str], lengths: Iterable[int], command: str = "") -> str:
    """SAM header with one ``@SQ`` line per contig.

    Args:
        names: Contig names.
        lengths: Contig lengths.
        command: Command line for the ``@PG`` record.

    Returns:
        Header text ending in a newline.
    """
    lines = ["@HD\tVN:1.6\tSO:unsorted"]
    lines += [f"@SQ\tSN:{n}\tLN:{ln}" for n, ln in zip(names, lengths)]
    lines.append(
        f"@PG\tID:readmapper\tPN:readmapper\tVN:{VERSION}" + (f"\tCL:{command}" if command else "")
    )
    return "\n".join(lines) + "\n"


def record(m: Mapping) -> str:
    """One SAM line for a mapping."""
    if not m.mapped:
        fields = [m.name, str(FLAG_UNMAPPED), "*", "0", "0", "*", "*", "0", "0"]
        return "\t".join(fields + [m.sequence, m.quality]) + "\n"
    if m.strand == "+":
        seq, qual = m.sequence, m.quality
    else:
        seq, qual = reverse_complement(m.sequence), m.quality[::-1]
    flag = FLAG_REVERSE if m.strand == "-" else 0
    tags = [f"NM:i:{m.nm}", f"AS:i:{m.score}"]
    if m.alt_score is not None:
        tags.append(f"XS:i:{m.alt_score}")
    tags.append(f"XR:i:{m.repetitive}")
    fields = [m.name, str(flag), m.contig, str(m.pos + 1), str(m.mapq), m.cigar, "*", "0", "0"]
    return "\t".join(fields + [seq, qual] + tags) + "\n"


def write_sam(
    mappings: Iterable[Mapping],
    out: TextIO,
    names: Iterable[str],
    lengths: Iterable[int],
    command: str = "",
) -> int:
    """Write header and records.

    Returns:
        Number of records written.
    """
    out.write(header(names, lengths, command))
    n = 0
    for m in mappings:
        out.write(record(m))
        n += 1
    return n


def parse_sam(lines: Iterable[str]) -> list[Mapping]:
    """Parse records written by :func:`write_sam` (headers skipped)."""
    out: list[Mapping] = []
    for line in lines:
        if not line.strip() or line.startswith("@"):
            continue
        f = line.rstrip("\n").split("\t")
        flag = int(f[1])
        tags = {t.split(":")[0]: t.split(":", 2)[2] for t in f[11:]}
        mapped = not flag & FLAG_UNMAPPED
        strand = "-" if flag & FLAG_REVERSE else "+"
        seq, qual = f[9], f[10]
        if strand == "-":
            seq, qual = reverse_complement(seq), qual[::-1]
        out.append(
            Mapping(
                name=f[0],
                sequence=seq,
                quality=qual,
                mapped=mapped,
                contig=f[2],
                pos=int(f[3]) - 1,
                strand=strand,
                cigar=f[5],
                score=int(tags.get("AS", 0)),
                mapq=int(f[4]),
                nm=int(tags.get("NM", 0)),
                alt_score=int(tags["XS"]) if "XS" in tags else None,
                repetitive=int(tags.get("XR", 0)),
            )
        )
    return out
