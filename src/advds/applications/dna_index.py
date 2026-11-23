"""
Compact genomic indexing with wavelet trees and bit vectors.

Two indexes over one sequence of A/C/G/T (other IUPAC letters such as
N are mapped to their own symbol):

1. Positional index — a WaveletTree over the sequence itself
   (2 bits per base + rank directories):
     count(base, l, r)       how many A's in [l, r)?   O(log σ)
     kth_smallest(l, r, k)   k-th smallest nucleotide in the window
                             (A < C < G < T), e.g. the median base
     composition(l, r)       counts of every base in the window
     gc_content(l, r)        (G + C) / length

2. FM-index — the Burrows–Wheeler transform of seq + "$" stored in a
   WaveletTree, plus the array C[c] (number of symbols smaller than c):
     count_pattern(P)        backward search: for i = m−1 … 0
                               sp = C[P_i] + rank(P_i, sp)
                               ep = C[P_i] + rank(P_i, ep)
                             occurrences = ep − sp, in O(m log σ) time
                             regardless of the genome length
     locate(P)               positions, from a suffix array sampled every
                             `sa_sample` rows: walk LF-mapping steps back
                             to a sampled row (a bit vector with
                             rank/select marks sampled rows)
   The BWT is built from our Week 11 suffix array.

memory_report() compares the index size with the plain string and an
uncompressed suffix array.
"""
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from src.advds.succinct.bit_vector import BitVector
from src.advds.succinct.rank_select import RankSelect
from src.advds.succinct.wavelet_tree import WaveletTree
from src.strings.core.suffix_array import suffix_array_doubling

NUCLEOTIDES = "ACGT"
TERMINATOR = "$"


def read_genome(source: Union[str, Sequence]) -> str:
    """Sequence from a FASTA path/string (records concatenated) or a
    plain A/C/G/T string."""
    if isinstance(source, str) and source.lstrip().startswith(">") or \
            isinstance(source, str) and source.endswith((".fa", ".fasta", ".fna")):
        from src.strings.applications.dna_search import read_fasta
        return "".join(r.sequence for r in read_fasta(source))
    return str(source).upper()


class DNAIndex:

    def __init__(self, sequence: str, sa_sample: int = 32, fm_index: bool = True):
        seq = sequence.upper()
        if TERMINATOR in seq:
            raise ValueError("sequence may not contain '$'")
        self.seq_len = len(seq)
        letters = sorted(set(seq) | set(NUCLEOTIDES))
        self.alphabet = letters                      # A < C < G < … < T
        self.positional = WaveletTree.from_sequence(seq, letters)
        self.sa_sample = sa_sample
        self.fm: Optional[WaveletTree] = None
        if fm_index:
            self._build_fm(seq)

    # ------------------------------------------------------------------
    # positional queries
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.seq_len

    def base(self, i: int) -> str:
        return self.positional.access(i)

    def count(self, base: str, left: int, right: int) -> int:
        return self.positional.count(base.upper(), left, right)

    def composition(self, left: int, right: int) -> Dict[str, int]:
        freq = self.positional.range_frequencies(left, right)
        return {b: freq.get(b, 0) for b in self.alphabet if b in NUCLEOTIDES or freq.get(b)}

    def kth_smallest(self, left: int, right: int, k: int) -> str:
        """k-th smallest base (0-based) in [left, right), order A<C<G<T."""
        return self.positional.quantile(left, right, k)

    def median_base(self, left: int, right: int) -> str:
        return self.kth_smallest(left, right, (right - left - 1) // 2)

    def gc_content(self, left: int, right: int) -> float:
        if right <= left:
            return 0.0
        return (self.count("G", left, right) + self.count("C", left, right)) / (right - left)

    # ------------------------------------------------------------------
    # FM-index
    # ------------------------------------------------------------------
    def _build_fm(self, seq: str) -> None:
        text = seq + TERMINATOR                       # '$' sorts before A
        sa, _ = suffix_array_doubling(text)
        n = len(text)
        bwt = "".join(text[i - 1] for i in sa.tolist())   # text[-1] = '$'
        fm_alphabet = [TERMINATOR] + self.alphabet
        self.fm = WaveletTree.from_sequence(bwt, fm_alphabet)
        counts = {c: 0 for c in fm_alphabet}
        for c in text:
            counts[c] += 1
        self.C: Dict[str, int] = {}
        total = 0
        for c in fm_alphabet:
            self.C[c] = total
            total += counts[c]
        self.fm_n = n
        # sampled suffix array: rows whose text position is a multiple of s
        s = self.sa_sample
        sampled_rows = np.nonzero(sa % s == 0)[0]
        marks = np.zeros(n, dtype=np.uint8)
        marks[sampled_rows] = 1
        self.sampled = RankSelect(BitVector.from_numpy(marks))
        self.sa_samples = np.asarray(sa[sampled_rows], dtype=np.int64)

    def _require_fm(self) -> WaveletTree:
        if self.fm is None:
            raise RuntimeError("index built with fm_index=False")
        return self.fm

    def _range(self, pattern: str) -> Tuple[int, int]:
        fm = self._require_fm()
        sp, ep = 0, self.fm_n
        for ch in reversed(pattern.upper()):
            if ch not in self.C or ch == TERMINATOR:
                return 0, 0
            c0 = self.C[ch]
            sp = c0 + fm.rank(ch, sp)
            ep = c0 + fm.rank(ch, ep)
            if sp >= ep:
                return 0, 0
        return sp, ep

    def count_pattern(self, pattern: str) -> int:
        """Occurrences of pattern (overlapping) via backward search."""
        if not pattern:
            return self.seq_len + 1
        sp, ep = self._range(pattern)
        return ep - sp

    def _lf(self, row: int) -> Tuple[int, str]:
        fm = self.fm
        ch = fm.access(row)
        return self.C[ch] + fm.rank(ch, row), ch

    def locate(self, pattern: str, limit: Optional[int] = None) -> List[int]:
        """Sorted start positions (up to `limit` occurrences)."""
        sp, ep = self._range(pattern) if pattern else (0, 0)
        out = []
        for row in range(sp, ep if limit is None else min(ep, sp + limit)):
            steps = 0
            while not self.sampled.access(row):
                row, ch = self._lf(row)
                steps += 1
            sample = self.sa_samples[self.sampled.rank1(row)]
            out.append(int(sample + steps) % self.fm_n)
        return sorted(out)

    def pattern_frequencies(self, patterns: Sequence[str]) -> Dict[str, int]:
        return {p: self.count_pattern(p) for p in patterns}

    def kmer_spectrum(self, k: int) -> Dict[str, int]:
        """Counts of all 4^k k-mers over ACGT (backward search each)."""
        from itertools import product
        return {"".join(p): self.count_pattern("".join(p))
                for p in product(NUCLEOTIDES, repeat=k)}

    # ------------------------------------------------------------------
    def memory_report(self) -> Dict[str, float]:
        n = self.seq_len
        report = {"bases": n,
                  "plain_string_bytes": n,                 # 1 byte per base (ASCII)
                  "two_bit_packed_bytes": (2 * n + 7) // 8,
                  "positional_wavelet_bytes": self.positional.nbytes(),
                  "suffix_array_bytes": 8 * (n + 1)}       # int64 suffix array
        if self.fm is not None:
            report["fm_index_bytes"] = (self.fm.nbytes() + self.sampled.bv.nbytes()
                                        + self.sampled.nbytes()
                                        + self.sa_samples.nbytes)
        report["positional_bits_per_base"] = 8 * report["positional_wavelet_bytes"] / max(n, 1)
        if "fm_index_bytes" in report:
            report["fm_bits_per_base"] = 8 * report["fm_index_bytes"] / max(n, 1)
        return report
