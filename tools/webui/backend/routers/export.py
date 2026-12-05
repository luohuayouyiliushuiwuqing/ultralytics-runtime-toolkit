from fastapi import APIRouter, Depends, Query

from .. import scanner
from ..scanner import val_server
from ..deps import get_current_user, get_settings, select_roots
from ..config import Settings
from ..security import User, inside

router = APIRouter(tags=["export"])


@router.get("/api/exports")
def exports(
    root: str | None = Query(None),
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
):
    return {"exports": scanner.scan_exports(select_roots(settings, user, root))}

from pathlib import Path

from fastapi import HTTPException


@router.get("/api/export/detail")
def export_detail(meta: str, settings: Settings = Depends(get_settings), user: User = Depends(get_current_user)):
    target = Path(meta).expanduser().resolve()
    if not target.is_file() or not val_server.inside(target, [user.root]):
        raise HTTPException(status_code=404, detail="导出 JSON 不存在")
    return val_server.read_json(target) or {}
