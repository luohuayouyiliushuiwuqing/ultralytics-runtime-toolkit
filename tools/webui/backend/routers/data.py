from fastapi import APIRouter, Depends, Query

from .. import scanner
from ..scanner import val_server
from ..deps import get_current_user, get_settings, select_roots
from ..config import Settings
from ..security import User, inside

router = APIRouter(tags=["data"])


@router.get("/api/data")
def data(
    root: str | None = Query(None),
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
):
    return {"items": scanner.scan_data(select_roots(settings, user, root))}

from pathlib import Path

from fastapi import HTTPException

from ..scanner import val_server


@router.get("/api/data/detail")
def data_detail(path: str, settings: Settings = Depends(get_settings), user: User = Depends(get_current_user)):
    target = Path(path).expanduser().resolve()
    if not target.is_dir() or not val_server.inside(target, [user.root]):
        raise HTTPException(status_code=404, detail="目录不存在")
    files = []
    for file in sorted(target.rglob("*")):
        if file.is_file() and file.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".yaml", ".yml", ".txt"}:
            files.append(val_server.file_entry(file))
    return {"path": str(target), "files": files}
