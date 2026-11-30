"""Logging setup shared by the CLI, benchmark and notebook.

Modules call get_logger(__name__); configure_logging() is called once
by an entry point (CLI or benchmark) to choose verbosity and an
optional log file. Library code never prints.
"""
import logging
import time
from contextlib import contextmanager
from typing import Dict, Iterator, Optional

ROOT = "readmapper"
FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def get_logger(name: str) -> logging.Logger:
    if not name.startswith(ROOT):
        name = f"{ROOT}.{name}"
    return logging.getLogger(name)


def configure_logging(verbosity: int = 0, log_file: Optional[str] = None) -> logging.Logger:
    """verbosity 0 = WARNING, 1 = INFO, 2+ = DEBUG."""
    level = logging.WARNING if verbosity <= 0 else logging.INFO if verbosity == 1 \
        else logging.DEBUG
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
def stage_timer(timings: Dict[str, float], stage: str) -> Iterator[None]:
    """Accumulate wall time of a pipeline stage into timings[stage]."""
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = timings.get(stage, 0.0) + time.perf_counter() - start
