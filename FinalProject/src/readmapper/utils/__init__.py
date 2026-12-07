"""Supporting utilities.

* :mod:`io`: FASTA/FASTQ parsing and writing, reverse complement.
* :mod:`simulate`: seeded genome and read simulators with ground truth.
* :mod:`sam`: SAM writer and parser.
* :mod:`evaluate`: precision, recall and MAPQ curves.
* :mod:`datasets`: named genomes (NCBI download) and config-driven loading.
* :mod:`config`: YAML configuration and hardware detection.
* :mod:`profiling`: timing and tracemalloc peak memory.
* :mod:`plotting`: shared chart style.
* :mod:`logutil`: logging setup and stage timers.

This package deliberately imports nothing at package level, to avoid
import cycles with :mod:`readmapper.algorithms`.
"""
