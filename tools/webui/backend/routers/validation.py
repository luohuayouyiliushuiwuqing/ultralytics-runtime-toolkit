from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query

from .. import scanner
from ..deps import get_settings, select_roots
from ..config import Settings

router = APIRouter(tags=["validation"])


@router.get("/api/validation")
def validation(
    out: str | None = Query(None),
    root: str | None = Query(None),
    settings: Settings = Depends(get_settings),
):
    if out:
        data = scanner.load_results(Path(out).expanduser())
    else:
        data = scanner.latest_results(select_roots(settings, root))
    if data is None:
        raise HTTPException(status_code=404, detail="没有找到 summary.json")
    return data
