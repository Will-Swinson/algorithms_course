"""Make FinalProject/src importable and share small fixtures."""
import os
import sys

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from readmapper.datasets import path_for  # noqa: E402
from readmapper.io import read_fasta  # noqa: E402
from readmapper.simulate import random_genome  # noqa: E402


@pytest.fixture(scope="session")
def lambda_refs():
    return read_fasta(path_for("lambda"))


@pytest.fixture(scope="session")
def lambda_index(lambda_refs):
    from readmapper.index.fm_index import FMIndex
    return FMIndex.build(lambda_refs)


@pytest.fixture(scope="session")
def small_genome():
    return random_genome(20_000, gc=0.45, seed=3, name="small")
