from fastapi import APIRouter, Depends

from ..deps import get_current_user, get_settings
from ..config import Settings
from ..security import User

router = APIRouter(tags=["config"])


@router.get("/api/config")
def config(settings: Settings = Depends(get_settings), user: User = Depends(get_current_user)):
    return {
        "roots": [str(user.root)],
        "root": str(user.root),
        "python": settings.python,
        "user": user.public(),
    }
