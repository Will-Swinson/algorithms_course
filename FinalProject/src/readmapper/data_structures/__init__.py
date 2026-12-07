"""Index data structures.

* :mod:`alphabet`: the ``$ACGTN`` alphabet and its encoding.
* :mod:`suffix_array`: prefix-doubling construction and a naive oracle.
* :mod:`rank_bitvector`: rank/select bit vector (1.25 bits per bit).
* :mod:`wavelet_matrix`: rank/access over small alphabets.
* :mod:`occ`: occurrence-table backends (dense, checkpoint, wavelet).
* :mod:`packed_sequence`: 2-bit reference text with N/``$`` exceptions.
* :mod:`fm_index`: the FM-index (backward search, LF, sampled locate).
* :mod:`hash_index`: k-mer hash baseline seeder.
* :mod:`minimizer_index`: (w, k)-minimizer index for long reads.
"""

from readmapper.data_structures.fm_index import FMIndex
from readmapper.data_structures.hash_index import HashKmerIndex
from readmapper.data_structures.minimizer_index import MinimizerIndex
from readmapper.data_structures.packed_sequence import PackedSequence
from readmapper.data_structures.rank_bitvector import RankBitVector
from readmapper.data_structures.suffix_array import suffix_array, suffix_array_naive
from readmapper.data_structures.wavelet_matrix import WaveletMatrix

__all__ = [
    "FMIndex",
    "HashKmerIndex",
    "MinimizerIndex",
    "PackedSequence",
    "RankBitVector",
    "WaveletMatrix",
    "suffix_array",
    "suffix_array_naive",
]
