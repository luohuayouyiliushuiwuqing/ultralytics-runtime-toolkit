from fastapi import APIRouter, Depends

from ..deps import get_settings
from ..config import Settings

router = APIRouter(tags=["config"])


@router.get("/api/config")
def config(settings: Settings = Depends(get_settings)):
    return {"roots": [str(root) for root in settings.roots], "python": settings.python}
