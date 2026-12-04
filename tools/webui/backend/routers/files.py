from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse

from .. import scanner
from ..deps import get_settings
from ..config import Settings

router = APIRouter(tags=["files"])


@router.get("/files")
def files(
    path: str = Query(...),
    settings: Settings = Depends(get_settings),
):
    target = Path(path).expanduser().resolve()
    if not target.is_file() or not scanner.val_server.inside(target, settings.roots):
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(target)
