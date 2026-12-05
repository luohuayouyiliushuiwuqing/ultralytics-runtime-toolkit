"""Shared FastAPI dependencies: settings, auth user, and isolated roots."""

from pathlib import Path

from fastapi import Depends, HTTPException, Request

from .config import Settings
from .security import SESSION_COOKIE, Security, User, inside


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_security(request: Request) -> Security:
    return request.app.state.security


def get_current_user(request: Request) -> User:
    settings = get_settings(request)
    if not settings.auth_required:
        root = settings.roots[0] if settings.roots else settings.users_root / "local"
        root.mkdir(parents=True, exist_ok=True)
        return User(username="local", role="admin", root=root)
    user = request.app.state.security.session_user(request.cookies.get(SESSION_COOKIE))
    if user is None:
        raise HTTPException(status_code=401, detail="请先登录")
    return user


def get_admin(user: User = Depends(get_current_user)) -> User:
    if not user.is_admin:
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return user


def select_roots(settings: Settings, user: User, root: str | None = None) -> list[Path]:
    if not root:
        return [user.root]
    target = Path(root).expanduser().resolve()
    if not target.is_dir() or not inside(target, [user.root]):
        raise HTTPException(status_code=400, detail="root 不在当前用户目录内")
    return [target]
