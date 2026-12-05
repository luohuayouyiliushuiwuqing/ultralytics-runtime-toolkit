from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query

from .. import scanner
from ..deps import get_current_user, get_settings, select_roots
from ..config import Settings
from ..security import User, inside

router = APIRouter(tags=["validation"])


@router.get("/api/validation")
def validation(
    out: str | None = Query(None),
    root: str | None = Query(None),
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
):
    if out:
        target = Path(out).expanduser().resolve()
        if not inside(target, [user.root]):
            raise HTTPException(status_code=404, detail="summary.json 不在当前用户目录内")
        data = scanner.load_results(target)
    else:
        data = scanner.latest_results(select_roots(settings, user, root))
    if data is None:
        raise HTTPException(status_code=404, detail="没有找到 summary.json")
    return data
