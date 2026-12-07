"""Mapping algorithms.

* :mod:`seeding`: k-mer, greedy-MEM and SMEM seeds; diagonal clustering.
* :mod:`align`: affine-gap semi-global DP (full and banded), ungapped
  fast path, and a pure-Python oracle.
* :mod:`mapq`: MAPQ model and its calibration.
* :mod:`mapper`: the end-to-end :class:`ReadMapper`.
* :mod:`parallel`: multiprocess mapping over read batches.
* :mod:`prefilter`: minimizer candidates and MinHash screening (long reads).
* :mod:`baseline`: brute-force Hamming mapper (correctness oracle).
"""

from readmapper.algorithms.align import Alignment, Scoring, banded_align, semiglobal_align
from readmapper.algorithms.mapper import MapperConfig, Mapping, ReadMapper
from readmapper.algorithms.mapq import MapqModel

__all__ = [
    "Alignment",
    "MapperConfig",
    "MapqModel",
    "Mapping",
    "ReadMapper",
    "Scoring",
    "banded_align",
    "semiglobal_align",
]
