"""Entry point: ``python src/main.py <command> [options]``.

Puts ``src/`` on the import path, so no install or PYTHONPATH is needed,
and hands over to :func:`readmapper.cli.main`. Run
``python src/main.py --help`` for the commands.
"""

from __future__ import annotations

import os
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from readmapper.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
