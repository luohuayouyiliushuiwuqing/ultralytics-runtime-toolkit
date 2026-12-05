from fastapi import APIRouter, Depends, Query

from .. import scanner
from ..scanner import val_server
from ..deps import get_current_user, get_settings, select_roots
from ..config import Settings
from ..security import User

router = APIRouter(tags=["training"])


@router.get("/api/training")
def training(
    root: str | None = Query(None),
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
):
    runs = scanner.scan_runs(select_roots(settings, user, root))
    return {"runs": runs, "groups": scanner.build_groups(runs)}

from pathlib import Path

from fastapi import HTTPException

from ..scanner import val_server


@router.get("/api/training/run")
def run_detail(path: str, settings: Settings = Depends(get_settings), user: User = Depends(get_current_user)):
    target = Path(path).expanduser().resolve()
    if not target.is_dir() or not val_server.inside(target, [user.root]):
        raise HTTPException(status_code=404, detail="run not found")
    runs = scanner.scan_runs([target])
    if not runs:
        raise HTTPException(status_code=404, detail="没有训练 manifest")
    run = runs[0]
    files = []
    for root in (target, target / "val"):
        if not root.is_dir():
            continue
        for file in sorted(root.rglob("*")):
            if file.is_file() and file.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                files.append(val_server.file_entry(file))
    return {"run": run, "files": files}
