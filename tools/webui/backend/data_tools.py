"""Load tools/data-tools/server.py as a module (operations registry + job runner).

data-tools/server.py imports `enhance` and `utils.*` relative to its own
directory, so that directory must be on sys.path before exec.
"""

import importlib.util
import sys
from pathlib import Path

DT_ROOT = Path(__file__).resolve().parents[2] / "data-tools"


def _load():
    if str(DT_ROOT) not in sys.path:
        sys.path.insert(0, str(DT_ROOT))
    path = DT_ROOT / "server.py"
    spec = importlib.util.spec_from_file_location("data_tools_server", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


server = _load()
