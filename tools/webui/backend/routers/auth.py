"""Login, logout, session identity and admin user management."""

from fastapi import APIRouter, Body, Depends, HTTPException, Request, Response

from ..config import Settings
from ..deps import get_admin, get_current_user, get_security, get_settings
from ..security import SESSION_COOKIE, Security, User

router = APIRouter(tags=["auth"], prefix="/api/auth")


def _ip(request: Request) -> str:
    return request.client.host if request.client else ""


def _secure_cookie(settings: Settings, request: Request) -> bool:
    if not settings.cookie_secure:
        return False
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return request.url.scheme == "https" or proto == "https"


@router.post("/login")
def login(
    request: Request,
    response: Response,
    payload: dict = Body(...),
    settings: Settings = Depends(get_settings),
    security: Security = Depends(get_security),
):
    username = str(payload.get("username") or "").strip()
    password = str(payload.get("password") or "")
    user = security.authenticate(username, password, _ip(request))
    if user is None:
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    token, max_age = security.create_session(user, request)
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=max_age,
        httponly=True,
        secure=_secure_cookie(settings, request),
        samesite="lax",
        path="/",
    )
    return {"user": user.public()}


@router.post("/logout")
def logout(
    request: Request,
    response: Response,
    security: Security = Depends(get_security),
):
    security.delete_session(request.cookies.get(SESSION_COOKIE))
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"ok": True}


@router.get("/me")
def me(user: User = Depends(get_current_user)):
    return {"user": user.public()}


@router.get("/users")
def users(admin: User = Depends(get_admin), security: Security = Depends(get_security)):
    return {"users": security.list_users()}


@router.post("/users")
def create_user(
    request: Request,
    payload: dict = Body(...),
    admin: User = Depends(get_admin),
    security: Security = Depends(get_security),
):
    username = str(payload.get("username") or "").strip()
    password = str(payload.get("password") or "")
    role = str(payload.get("role") or "user")
    try:
        user = security.create_user(username, password, role)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    security.audit(admin.username, "user.create", username, _ip(request))
    return {"user": user.public()}


@router.post("/users/{username}/password")
def reset_password(
    request: Request,
    username: str,
    payload: dict = Body(...),
    admin: User = Depends(get_admin),
    security: Security = Depends(get_security),
):
    try:
        security.set_password(username, str(payload.get("password") or ""))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    security.audit(admin.username, "user.password", username, _ip(request))
    return {"ok": True}


@router.post("/users/{username}/disabled")
def set_disabled(
    request: Request,
    username: str,
    payload: dict = Body(...),
    admin: User = Depends(get_admin),
    security: Security = Depends(get_security),
):
    if username == admin.username:
        raise HTTPException(status_code=400, detail="不能禁用当前管理员")
    try:
        security.set_disabled(username, bool(payload.get("disabled")))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    security.audit(admin.username, "user.disabled", username, _ip(request))
    return {"ok": True}


@router.get("/slots")
def slots(admin: User = Depends(get_admin), security: Security = Depends(get_security)):
    return {"slots": security.active_slots()}


@router.get("/audit")
def audit(
    limit: int = 100,
    admin: User = Depends(get_admin),
    security: Security = Depends(get_security),
):
    return {"events": security.audit_events(max(1, min(500, limit)))}
