from fastapi import APIRouter, Depends, Query

from .. import scanner
from ..deps import get_current_user, get_settings, select_roots
from ..config import Settings
from ..security import User

router = APIRouter(tags=["overview"])


@router.get("/api/overview")
def overview(
    root: str | None = Query(None),
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
):
    roots = select_roots(settings, user, root)
    runs = scanner.scan_runs(roots)
    return {
        "runs": len(runs),
        "groups": len(scanner.build_groups(runs)),
        "models": len(scanner.scan_models(roots)),
        "exports": len(scanner.scan_exports(roots)),
        "val_results": len([p for r in roots for p in r.rglob("summary.json")]),
        "data": len(scanner.scan_data(roots)),
    }
