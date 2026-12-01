"""Internals of the Ultralytics blueprint editor."""

import sys
from pathlib import Path

# Repo-relative paths: tools/model-blueprint/bplib -> repo root, then ./ultralytics.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ULTRA_SOURCE = PROJECT_ROOT / "ultralytics"
if (ULTRA_SOURCE / "ultralytics" / "__init__.py").is_file() and str(ULTRA_SOURCE) not in sys.path:
    sys.path.insert(0, str(ULTRA_SOURCE))

YAML_SUFFIXES = {".yaml", ".yml"}
MAX_BODY = 4 << 20
SKIP_DIRS = {".git", ".idea", "__pycache__", "provenance"}
