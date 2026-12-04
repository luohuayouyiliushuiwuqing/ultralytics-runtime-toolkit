from fastapi import APIRouter, Depends, Query

from .. import scanner
from ..scanner import val_server
from ..deps import get_settings, select_roots
from ..config import Settings

router = APIRouter(tags=["export"])


@router.get("/api/exports")
def exports(
    root: str | None = Query(None),
    settings: Settings = Depends(get_settings),
):
    return {"exports": scanner.scan_exports(select_roots(settings, root))}

from pathlib import Path

from fastapi import HTTPException


@router.get("/api/export/detail")
def export_detail(meta: str, settings: Settings = Depends(get_settings)):
    target = Path(meta).expanduser().resolve()
    if not target.is_file() or not val_server.inside(target, settings.roots):
        raise HTTPException(status_code=404, detail="导出 JSON 不存在")
    return val_server.read_json(target) or {}
