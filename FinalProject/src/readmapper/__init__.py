"""readmapper: a short-read DNA mapper built from course algorithms.

A sequencer returns millions of short reads (~100–250 bases) with
errors, and mapping finds where each read came from in a reference
genome. The pipeline is seed-and-extend, as in BWA and Bowtie 2.

Packages:

* :mod:`readmapper.data_structures`: suffix array, rank/select bit
  vector, wavelet matrix, occurrence tables, 2-bit packed text,
  FM-index, k-mer hash index, minimizer index.
* :mod:`readmapper.algorithms`: seeding (k-mer, MEM, SMEM), diagonal
  clustering, affine-gap banded DP, MAPQ, the mapper, parallel mapping,
  the long-read pre-filter, and the brute-force baseline.
* :mod:`readmapper.utils`: I/O, simulation, SAM, evaluation, datasets,
  YAML config, profiling, plotting, logging.
* :mod:`readmapper.experiments`: experiments X1–X6 and the summary.

Entry points: ``python src/main.py …`` or ``python -m readmapper …``.
"""

from readmapper.algorithms.align import Alignment, Scoring, banded_align, semiglobal_align
from readmapper.algorithms.mapper import MapperConfig, Mapping, ReadMapper
from readmapper.algorithms.mapq import MapqModel
from readmapper.data_structures.fm_index import FMIndex
from readmapper.data_structures.hash_index import HashKmerIndex
from readmapper.data_structures.minimizer_index import MinimizerIndex
from readmapper.utils.io import (
    FastaRecord,
    FastqRecord,
    read_fasta,
    read_fastq,
    reverse_complement,
)

__all__ = [
    "Alignment",
    "FMIndex",
    "FastaRecord",
    "FastqRecord",
    "HashKmerIndex",
    "MapperConfig",
    "MapqModel",
    "Mapping",
    "MinimizerIndex",
    "ReadMapper",
    "Scoring",
    "banded_align",
    "read_fasta",
    "read_fastq",
    "reverse_complement",
    "semiglobal_align",
]
__version__ = "1.0.0"
