from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse

from .. import scanner
from ..deps import get_current_user, get_settings
from ..config import Settings
from ..security import User, inside

router = APIRouter(tags=["files"])


@router.get("/files")
def files(
    path: str = Query(...),
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
):
    target = Path(path).expanduser().resolve()
    if not target.is_file() or not scanner.val_server.inside(target, [user.root]):
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(target)
