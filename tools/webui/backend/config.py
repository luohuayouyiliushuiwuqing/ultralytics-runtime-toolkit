"""Runtime configuration for the webui backend."""

from dataclasses import dataclass, field
from pathlib import Path
import os
import sys


@dataclass
class Settings:
    roots: list[Path] = field(default_factory=lambda: [Path.cwd().resolve()])
    python: str = sys.executable
    host: str = "127.0.0.1"
    port: int = 8780
    frontend_dist: Path = Path(__file__).resolve().parent.parent / "frontend" / "dist"

    @classmethod
    def from_env(cls):
        roots = [Path(item).expanduser().resolve() for item in os.environ.get("WEBUI_ROOTS", "").split(",") if item]
        return cls(
            roots=roots or [Path.cwd().resolve()],
            python=os.environ.get("WEBUI_PYTHON", sys.executable),
            host=os.environ.get("WEBUI_HOST", "127.0.0.1"),
            port=int(os.environ.get("WEBUI_PORT", "8780")),
        )
