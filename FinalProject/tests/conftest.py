"""Shared fixtures; puts ``FinalProject/src`` on the import path.

Markers:

* ``performance``: runtime, memory and scalability checks (seconds);
* ``stress``: large inputs, worst-case patterns and randomized sweeps;
* ``ecoli``: needs the downloaded E. coli genome (skipped otherwise).

Run everything with ``pytest -v``, or deselect, e.g. ``pytest -m "not stress"``.
"""

from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from readmapper.data_structures.fm_index import FMIndex  # noqa: E402
from readmapper.utils.datasets import path_for  # noqa: E402
from readmapper.utils.io import FastaRecord, read_fasta  # noqa: E402
from readmapper.utils.simulate import random_genome  # noqa: E402


def pytest_configure(config: pytest.Config) -> None:
    for name, doc in (
        ("performance", "runtime / memory / scalability checks"),
        ("stress", "large, worst-case or randomized inputs"),
        ("ecoli", "needs data/ecoli_k12_mg1655.fasta"),
    ):
        config.addinivalue_line("markers", f"{name}: {doc}")


@pytest.fixture(scope="session")
def lambda_refs() -> list[FastaRecord]:
    """Phage lambda (48,502 bp), committed in data/."""
    return read_fasta(path_for("lambda"))


@pytest.fixture(scope="session")
def lambda_index(lambda_refs: list[FastaRecord]) -> FMIndex:
    """Default FM-index of lambda."""
    return FMIndex.build(lambda_refs)


@pytest.fixture(scope="session")
def small_genome() -> FastaRecord:
    """20 kb random genome."""
    return random_genome(20_000, gc=0.45, seed=3, name="small")


@pytest.fixture(scope="session")
def ecoli_refs() -> list[FastaRecord]:
    """E. coli K-12, if downloaded (``python src/main.py fetch ecoli``)."""
    path = path_for("ecoli")
    if not os.path.exists(path):
        pytest.skip("E. coli genome not downloaded")
    return read_fasta(path)
