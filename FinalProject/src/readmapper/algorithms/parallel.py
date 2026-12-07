"""Parallel mapping over read batches.

Reads are independent, so mapping parallelizes across processes (the
GIL rules out threads for this pure-Python inner loop). Each worker
receives the index once, through the pool initializer. The FM-index
pickles to its compact arrays and the worker rebuilds the occurrence
table and rank directories. Batches of ``chunk`` reads are then mapped
and returned in input order, so output is identical to serial mapping.
The ``spawn`` start method is used because it is the safe default on
macOS and works everywhere.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Sequence

from readmapper.algorithms.mapper import MapperConfig, Mapping, ReadMapper
from readmapper.data_structures.fm_index import FMIndex
from readmapper.utils.io import FastqRecord
from readmapper.utils.logutil import get_logger

log = get_logger(__name__)

_WORKER: ReadMapper | None = None


def _init_worker(index: FMIndex, config: MapperConfig) -> None:
    global _WORKER
    _WORKER = ReadMapper(index, config)


def _map_batch(batch: list[tuple[str, str, str]]) -> tuple[list[Mapping], dict[str, float]]:
    assert _WORKER is not None
    _WORKER.stats.clear()
    _WORKER.timings.clear()
    out = [_WORKER.map_read(n, s, q) for n, s, q in batch]
    stats = dict(_WORKER.stats)
    stats.update({f"time_{k}_s": v for k, v in _WORKER.timings.items()})
    return out, stats


def map_reads_parallel(
    index: FMIndex,
    reads: Sequence[FastqRecord],
    config: MapperConfig | None = None,
    workers: int = 2,
    chunk: int = 1000,
) -> tuple[list[Mapping], dict[str, float]]:
    """Map reads with a process pool.

    Args:
        index: FM-index (pickled once per worker).
        reads: Reads to map.
        config: Mapper parameters.
        workers: Number of processes (1 maps in this process).
        chunk: Reads per task.

    Returns:
        ``(mappings in input order, merged stats)``. The stats include
        ``startup_s`` (pool creation and index transfer) and ``wall_s``.
    """
    config = config or MapperConfig()
    start = time.perf_counter()
    if workers <= 1:
        mapper = ReadMapper(index, config)
        out = mapper.map_reads(reads, progress_every=0)
        stats = mapper.summary()
        stats.update({"startup_s": 0.0, "wall_s": time.perf_counter() - start})
        return out, stats
    batches = [
        [(r.name, r.sequence, r.quality) for r in reads[i : i + chunk]]
        for i in range(0, len(reads), chunk)
    ]
    merged: dict[str, float] = {}
    results: list[Mapping] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(workers, ctx, _init_worker, (index, config)) as pool:
        # force every worker to start (and unpickle the index) before timing maps
        list(pool.map(_noop, range(workers)))
        startup = time.perf_counter() - start
        for maps, stats in pool.map(_map_batch, batches):
            results.extend(maps)
            for k, v in stats.items():
                merged[k] = merged.get(k, 0.0) + v
    wall = time.perf_counter() - start
    merged.update({"startup_s": startup, "wall_s": wall, "workers": workers})
    merged["reads_per_s"] = len(reads) / max(1e-9, wall - startup)
    log.info("mapped %d reads with %d workers in %.2f s", len(reads), workers, wall)
    return results, merged


def _noop(_: int) -> int:
    time.sleep(0.05)  # keep tasks spread over all workers
    return 0
