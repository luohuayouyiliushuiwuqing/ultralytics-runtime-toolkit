"""Upload a dataset archive into the logged-in user's data directory."""

import re
import shutil
import tempfile
import zipfile
import tarfile
from pathlib import Path

from fastapi import APIRouter, Depends, Header, HTTPException, Request

from ..config import Settings
from ..deps import get_current_user, get_security, get_settings
from ..security import Security, User, inside

router = APIRouter(tags=["data"])

MAX_UPLOAD = 256 << 20
MAX_EXTRACT = 2 << 30
MAX_MEMBERS = 200000
GIB = 1024**3
NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_name(name: str) -> str:
    stem = NAME_RE.sub("_", Path(name).name).strip(" .")
    return (stem[:80] or "dataset")


def _dir_size(path: Path) -> int:
    total = 0
    try:
        for item in path.rglob("*"):
            if item.is_file():
                try:
                    total += item.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _check_member(name: str) -> Path:
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts:
        raise HTTPException(status_code=400, detail=f"压缩包包含非法路径: {name}")
    return rel


def _extract_zip(archive: Path, target: Path):
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        if len(infos) > MAX_MEMBERS:
            raise HTTPException(status_code=413, detail="压缩包文件数量过多")
        total = sum(max(0, int(info.file_size)) for info in infos)
        if total > MAX_EXTRACT:
            raise HTTPException(status_code=413, detail="解压后体积超过限制")
        for info in infos:
            rel = _check_member(info.filename)
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise HTTPException(status_code=400, detail="压缩包包含符号链接")
            dest = (target / rel).resolve()
            if not inside(dest, [target]):
                raise HTTPException(status_code=400, detail="压缩包路径越界")
        zf.extractall(target)


def _extract_tar(archive: Path, target: Path):
    with tarfile.open(archive) as tf:
        members = tf.getmembers()
        if len(members) > MAX_MEMBERS:
            raise HTTPException(status_code=413, detail="压缩包文件数量过多")
        total = sum(max(0, int(member.size)) for member in members)
        if total > MAX_EXTRACT:
            raise HTTPException(status_code=413, detail="解压后体积超过限制")
        for member in members:
            rel = _check_member(member.name)
            if member.issym() or member.islnk() or member.isdev():
                raise HTTPException(status_code=400, detail="压缩包包含链接或设备文件")
            dest = (target / rel).resolve()
            if not inside(dest, [target]):
                raise HTTPException(status_code=400, detail="压缩包路径越界")
        tf.extractall(target, filter="data")


@router.post("/api/data/upload")
async def data_upload(
    request: Request,
    x_filename: str = Header(...),
    user: User = Depends(get_current_user),
    security: Security = Depends(get_security),
    settings: Settings = Depends(get_settings),
):
    name = Path(x_filename or "").name
    lower = name.lower()
    if not (lower.endswith(".zip") or lower.endswith(".tar") or lower.endswith(".tar.gz") or lower.endswith(".tgz")):
        raise HTTPException(status_code=400, detail="仅支持 .zip / .tar / .tar.gz / .tgz")
    try:
        declared = int(request.headers.get("content-length") or 0)
    except ValueError:
        declared = 0
    if declared > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="压缩包超过 256 MB")
    quota = settings.max_user_data_gib * GIB
    if _dir_size(user.root) >= quota:
        raise HTTPException(status_code=413, detail="用户数据目录已达到配额上限")
    if security.disk_free_gib() < settings.min_disk_free_gib:
        raise HTTPException(status_code=507, detail="磁盘剩余空间不足，已拒绝上传")

    uploads = user.root / "data" / ".uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, dir=uploads, suffix=Path(name).suffix) as tmp:
        archive_path = Path(tmp.name)
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > MAX_UPLOAD:
                archive_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="压缩包超过 256 MB")
            tmp.write(chunk)
    if total == 0:
        archive_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="压缩包为空")

    base = user.root / "data" / _safe_name(name)
    target = base
    index = 1
    while target.exists():
        target = base.with_name(base.name + "-" + str(index))
        index += 1
    target.mkdir(parents=True)
    try:
        if lower.endswith(".zip"):
            _extract_zip(archive_path, target)
        else:
            _extract_tar(archive_path, target)
    except HTTPException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(target, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"解压失败: {exc}")
    finally:
        archive_path.unlink(missing_ok=True)

    if _dir_size(user.root) > quota:
        shutil.rmtree(target, ignore_errors=True)
        raise HTTPException(status_code=413, detail="解压后用户数据目录超过配额")

    security.audit(user.username, "data.upload", str(target), request.client.host if request.client else "")
    return {"ok": True, "path": str(target), "name": target.name}
