"""Logging setup shared by the CLI, experiments and notebook.

Modules call :func:`get_logger` with ``__name__``. An entry point (CLI or
experiment runner) calls :func:`configure_logging` once to choose the
verbosity and an optional log file. Library code never prints.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Iterator

ROOT = "readmapper"
FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Logger under the ``readmapper`` namespace."""
    if not name.startswith(ROOT):
        name = f"{ROOT}.{name}"
    return logging.getLogger(name)


def configure_logging(verbosity: int = 0, log_file: str | None = None) -> logging.Logger:
    """Configure the package logger.

    Args:
        verbosity: 0 = WARNING, 1 = INFO, 2+ = DEBUG.
        log_file: Also write the log to this file (overwritten).

    Returns:
        The package root logger.
    """
    if verbosity <= 0:
        level = logging.WARNING
    elif verbosity == 1:
        level = logging.INFO
    else:
        level = logging.DEBUG
    logger = logging.getLogger(ROOT)
    logger.setLevel(level)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    handler: logging.Handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(FORMAT, "%H:%M:%S"))
    logger.addHandler(handler)
    if log_file:
        fh = logging.FileHandler(log_file, mode="w")
        fh.setFormatter(logging.Formatter(FORMAT))
        logger.addHandler(fh)
    logger.propagate = False
    return logger


@contextmanager
def stage_timer(timings: dict[str, float], stage: str) -> Iterator[None]:
    """Add the wall time of the ``with`` block to ``timings[stage]``."""
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = timings.get(stage, 0.0) + time.perf_counter() - start
