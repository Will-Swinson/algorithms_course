"""Reference datasets.

Named datasets:

* ``lambda``: Enterobacteria phage lambda, NC_001416.1, 48,502 bp.
  Committed in ``data/``; the standard small test genome.
* ``ecoli``: *Escherichia coli* K-12 MG1655, NC_000913.3, 4,641,652 bp.
  Downloaded on demand from NCBI and not committed.

Experiment configs can also ask for seeded synthetic genomes (see
:func:`load_reference`). :func:`fetch` downloads a nucleotide record as
FASTA from NCBI E-utilities.
"""

from __future__ import annotations

import os
import urllib.request
from typing import Any

from readmapper.utils.io import FastaRecord, read_fasta
from readmapper.utils.logutil import get_logger
from readmapper.utils.simulate import random_genome

log = get_logger(__name__)

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

DATASETS: dict[str, dict[str, str]] = {
    "lambda": {
        "accession": "NC_001416.1",
        "file": "lambda_phage.fasta",
        "description": "Enterobacteria phage lambda, complete genome (48,502 bp)",
    },
    "ecoli": {
        "accession": "NC_000913.3",
        "file": "ecoli_k12_mg1655.fasta",
        "description": "E. coli K-12 MG1655 complete genome (4,641,652 bp)",
    },
}
EFETCH = (
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    "?db=nuccore&id={acc}&rettype=fasta&retmode=text"
)


def path_for(name: str) -> str:
    """Local path of a named dataset (it may not exist yet)."""
    return os.path.join(DATA_DIR, DATASETS[name]["file"])


def fetch(name: str, force: bool = False, timeout: float = 120.0) -> str:
    """Download a named dataset into ``data/``.

    Args:
        name: Key of :data:`DATASETS`.
        force: Download even if the file exists.
        timeout: Network timeout in seconds.

    Returns:
        Path to the FASTA file.

    Raises:
        KeyError: Unknown dataset.
        RuntimeError: If NCBI does not return FASTA.
    """
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    path = path_for(name)
    if os.path.exists(path) and not force:
        return path
    url = EFETCH.format(acc=DATASETS[name]["accession"])
    log.info("downloading %s from NCBI", DATASETS[name]["accession"])
    req = urllib.request.Request(url, headers={"User-Agent": "readmapper/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read().decode("ascii")
    if not data.startswith(">"):
        raise RuntimeError("NCBI did not return FASTA")
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(path, "w") as fh:
        fh.write(data)
    return path


def load_reference(spec: dict[str, Any], download: bool = True) -> list[FastaRecord]:
    """Load the reference described by a config entry.

    Args:
        spec: Either ``{"fasta": path}`` (relative to the project root), or
            ``{"dataset": name}`` for a named download, or
            ``{"synthetic": {length, seed, gc, repeat_fraction, ...}}``.
        download: Fetch named datasets that are missing.

    Returns:
        Reference records.

    Raises:
        FileNotFoundError: Missing FASTA and downloads disabled.
        ValueError: Unrecognised spec.
    """
    if "synthetic" in spec:
        params = dict(spec["synthetic"])
        params.setdefault("name", spec.get("name", "synthetic"))
        return [random_genome(**params)]
    if "dataset" in spec:
        path = path_for(spec["dataset"])
        if not os.path.exists(path):
            if not download:
                raise FileNotFoundError(path)
            path = fetch(spec["dataset"])
        return read_fasta(path)
    if "fasta" in spec:
        path = spec["fasta"]
        if not os.path.isabs(path):
            path = os.path.join(PROJECT_ROOT, path)
        return read_fasta(path)
    raise ValueError(f"unrecognised reference spec: {spec}")
