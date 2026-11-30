"""
Reference datasets.

    lambda   Enterobacteria phage lambda, NC_001416.1, 48,502 bp —
             committed in data/ (the standard small test genome)
    ecoli    Escherichia coli K-12 MG1655, NC_000913.3, 4,641,652 bp —
             downloaded on demand from NCBI (not committed)

fetch() downloads a nucleotide record as FASTA from NCBI E-utilities.
"""
import os
import urllib.request
from typing import Dict

from readmapper.logutil import get_logger

log = get_logger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

DATASETS: Dict[str, Dict[str, str]] = {
    "lambda": {"accession": "NC_001416.1", "file": "lambda_phage.fasta",
               "description": "Enterobacteria phage lambda, complete genome (48,502 bp)"},
    "ecoli": {"accession": "NC_000913.3", "file": "ecoli_k12_mg1655.fasta",
              "description": "E. coli K-12 MG1655 complete genome (4,641,652 bp)"},
}
EFETCH = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
          "?db=nuccore&id={acc}&rettype=fasta&retmode=text")


def path_for(name: str) -> str:
    return os.path.join(DATA_DIR, DATASETS[name]["file"])


def fetch(name: str, force: bool = False, timeout: float = 120.0) -> str:
    """Download dataset `name` into data/ (no-op if present)."""
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    path = path_for(name)
    if os.path.exists(path) and not force:
        return path
    url = EFETCH.format(acc=DATASETS[name]["accession"])
    log.info("downloading %s from NCBI", DATASETS[name]["accession"])
    req = urllib.request.Request(url, headers={"User-Agent": "readmapper/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read().decode("ascii")
    if not data.startswith(">"):
        raise RuntimeError("NCBI did not return FASTA")
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(path, "w") as fh:
        fh.write(data)
    return path
