#!/usr/bin/env python3
"""Run cv-data-tools from the repository without installing the package."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cv_data_tools.cli import cli


if __name__ == "__main__":
    cli()
