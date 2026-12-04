"""Shared FastAPI dependencies."""

from fastapi import Request

from .config import Settings


def get_settings(request: Request) -> Settings:
    return request.app.state.settings

from pathlib import Path

from fastapi import HTTPException

from . import scanner


def select_roots(settings: Settings, root: str | None = None) -> list[Path]:
    if not root:
        return settings.roots
    target = Path(root).expanduser().resolve()
    if not target.is_dir() or not scanner.val_server.inside(target, settings.roots):
        raise HTTPException(status_code=400, detail="root 不在允许范围")
    return [target]
