"""
readmapper — a short-read DNA mapper built from course algorithms.

A sequencing machine returns millions of short reads (~100–250 bases,
with errors); mapping finds where each read came from in a reference
genome. The pipeline is seed-and-extend, as in BWA and Bowtie 2:

    io          FASTA / FASTQ ingestion, reverse complement
    simulate    reference and read simulators with ground truth
    index       suffix array → BWT → FM-index (backward search,
                LF-mapping, sampled suffix array); k-mer hash baseline
    seeding     exact k-mer seeds located through the index, clustered
                by diagonal into candidate loci
    align       banded semi-global DP (numpy-vectorized rows) with
                CIGAR traceback; ungapped fast path
    mapper      the end-to-end ReadMapper (both strands, MAPQ)
    sam         SAM output
    evaluate    accuracy against simulated truth, MAPQ calibration
    baseline    brute-force Hamming mapper (correctness oracle)
    benchmark   early benchmark and sanity checks
    cli         `python -m readmapper {fetch,simulate,index,map,evaluate,bench}`
"""
from readmapper.align import Alignment, Scoring, semiglobal_align
from readmapper.index.fm_index import FMIndex
from readmapper.index.hash_index import HashKmerIndex
from readmapper.io import FastaRecord, FastqRecord, read_fasta, read_fastq, reverse_complement
from readmapper.mapper import Mapping, MapperConfig, ReadMapper

__all__ = ["Alignment", "FMIndex", "FastaRecord", "FastqRecord", "HashKmerIndex",
           "Mapping", "MapperConfig", "ReadMapper", "Scoring", "read_fasta", "read_fastq",
           "reverse_complement", "semiglobal_align"]
__version__ = "0.1.0"
