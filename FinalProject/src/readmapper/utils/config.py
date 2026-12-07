"""YAML configuration for the mapper and the experiments.

Two kinds of file live in ``configs/``:

* ``mapper.yaml``: a ``mapper:`` section with :class:`MapperConfig`
  fields, plus optional ``index:`` options. It is used by
  ``main.py map --config``.
* ``experiments.yaml``: everything an experiment run needs to be
  reproduced: dataset paths, parameter grids, number of trials, RNG
  seeds, and the hardware the published numbers came from.

:func:`detect_hardware` records the machine actually used next to each
run's results, so declared and measured hardware can be compared.
"""

from __future__ import annotations

import os
import platform
import subprocess
from typing import Any

import yaml

from readmapper.algorithms.mapper import MapperConfig
from readmapper.utils.datasets import PROJECT_ROOT

CONFIG_DIR = os.path.join(PROJECT_ROOT, "configs")
DEFAULT_EXPERIMENTS = os.path.join(CONFIG_DIR, "experiments.yaml")
DEFAULT_MAPPER = os.path.join(CONFIG_DIR, "mapper.yaml")

REQUIRED_EXPERIMENT_KEYS = ("seeds", "trials", "hardware", "datasets", "experiments")


def load_yaml(path: str) -> dict[str, Any]:
    """Read a YAML mapping.

    Raises:
        ValueError: If the file does not contain a mapping.
    """
    with open(path) as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return data


def mapper_config(source: str | dict[str, Any] | None = None, **overrides: Any) -> MapperConfig:
    """Build a :class:`MapperConfig` from a YAML file or dict plus overrides.

    Args:
        source: Path to a YAML file (its ``mapper:`` section, or the whole
            file), a dict, or None for defaults.
        **overrides: Field values that take precedence (None values ignored).

    Returns:
        The mapper configuration.
    """
    if source is None:
        base: dict[str, Any] = {}
    elif isinstance(source, str):
        data = load_yaml(source)
        base = data.get("mapper", data)
    else:
        base = dict(source.get("mapper", source))
    base = {**base, **{k: v for k, v in overrides.items() if v is not None}}
    return MapperConfig.from_dict(base)


def load_experiment_config(path: str = DEFAULT_EXPERIMENTS) -> dict[str, Any]:
    """Load and validate ``experiments.yaml``.

    Raises:
        ValueError: If a required top-level key is missing.
    """
    cfg = load_yaml(path)
    missing = [k for k in REQUIRED_EXPERIMENT_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"{path}: missing keys {missing}")
    if not cfg["seeds"] or int(cfg["trials"]) < 1:
        raise ValueError("need at least one seed and one trial")
    cfg["_path"] = os.path.abspath(path)
    return cfg


def _sysctl(name: str) -> str:
    try:
        return subprocess.run(
            ["sysctl", "-n", name], capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def detect_hardware() -> dict[str, Any]:
    """Describe the machine and software stack running the experiments."""
    import numpy

    cpu = _sysctl("machdep.cpu.brand_string") or platform.processor() or platform.machine()
    mem = _sysctl("hw.memsize")
    if not mem and hasattr(os, "sysconf"):
        try:
            mem = str(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except (ValueError, OSError):
            mem = ""
    return {
        "cpu": cpu,
        "cores": os.cpu_count(),
        "memory_gb": round(int(mem) / 2**30, 1) if mem else None,
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "numpy": numpy.__version__,
    }
