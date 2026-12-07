"""Runtime and memory measurement helpers used by experiments and tests."""

from __future__ import annotations

import gc
import statistics
import time
import tracemalloc
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

T = TypeVar("T")


@dataclass
class Timing:
    """Repeated wall-clock measurements of one callable."""

    times: list[float]

    @property
    def best(self) -> float:
        """Minimum time: the least noisy estimate of the cost."""
        return min(self.times)

    @property
    def mean(self) -> float:
        """Mean time."""
        return statistics.fmean(self.times)

    @property
    def stdev(self) -> float:
        """Sample standard deviation (0 for one run)."""
        return statistics.stdev(self.times) if len(self.times) > 1 else 0.0


def time_call(fn: Callable[[], Any], repeat: int = 3) -> Timing:
    """Time ``fn()`` ``repeat`` times with garbage collection paused.

    Args:
        fn: Zero-argument callable.
        repeat: Number of runs.

    Returns:
        The :class:`Timing`.
    """
    times = []
    for _ in range(max(1, repeat)):
        gc.collect()
        gc.disable()
        try:
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        finally:
            gc.enable()
    return Timing(times)


def peak_memory(fn: Callable[[], T]) -> tuple[T, int]:
    """Run ``fn()`` under tracemalloc and report its peak allocation.

    numpy reports its buffers to tracemalloc, so this captures array
    temporaries as well as Python objects.

    Args:
        fn: Zero-argument callable.

    Returns:
        ``(result, peak bytes allocated during the call)``.
    """
    gc.collect()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    base, _ = tracemalloc.get_traced_memory()
    try:
        result = fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    return result, max(0, peak - base)
