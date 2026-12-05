import json
import shutil
import subprocess
from pathlib import Path

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Query, Request

from .. import model_blueprint, scanner
from ..config import Settings
from ..deps import get_current_user, get_settings
from ..security import User, inside

router = APIRouter(tags=["models"])
MAX_UPLOAD = 256 << 20
GIB = 1024**3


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


def _safe_target(settings: Settings, user: User, filename: str) -> Path:
    path = Path(filename).expanduser()
    if not path.is_absolute():
        path = user.root / path
    target = path.resolve()
    if not inside(target, [user.root]):
        raise HTTPException(status_code=400, detail="只能保存到当前用户目录内")
    return target


@router.get("/api/models")
def models(
    root: str | None = Query(None),
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
):
    if root:
        target = Path(root).expanduser().resolve()
        if not target.is_dir() or not inside(target, [user.root]):
            raise HTTPException(status_code=400, detail="root 不在当前用户目录内")
        roots = [target]
    else:
        roots = [user.root]
    return {"models": scanner.scan_models(roots)}


@router.get("/api/model/info")
def model_info(
    path: str = Query(...),
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
):
    target = Path(path).expanduser().resolve()
    if not target.is_file() or not inside(target, [user.root]):
        raise HTTPException(status_code=404, detail="model file not found")
    proc = subprocess.run(
        [settings.python, str(scanner.BLUEPRINT_PY), "check", str(target), "--imgsz", "640"],
        capture_output=True, text=True, timeout=300,
    )
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        data = None
    return {"ok": proc.returncode == 0, "code": proc.returncode, "data": data, "stderr": proc.stderr[-4000:]}


@router.get("/api/model/collect")
def model_collect(
    path: str = Query(...),
    imgsz: int = Query(640),
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
):
    target = Path(path).expanduser().resolve()
    if not target.is_file() or not inside(target, [user.root]):
        raise HTTPException(status_code=404, detail="model file not found")
    try:
        data = model_blueprint.collect_path(target, imgsz)
        return {"ok": True, **data}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


@router.post("/api/model/recompute")
def model_recompute(payload: dict = Body(...), user: User = Depends(get_current_user)):
    text = str(payload.get("yaml") or "")
    name = Path(str(payload.get("name") or "model.yaml")).name
    imgsz = int(payload.get("imgsz") or 640)
    if not text.strip():
        raise HTTPException(status_code=400, detail="YAML 为空")
    try:
        result = model_blueprint.recompute(text, name, imgsz)
        return {"ok": True, "imgsz": imgsz, **result}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


@router.post("/api/model/expand")
def model_expand(payload: dict = Body(...), user: User = Depends(get_current_user)):
    text = str(payload.get("yaml") or "")
    name = Path(str(payload.get("name") or "model.yaml")).name
    imgsz = int(payload.get("imgsz") or 640)
    index = int(payload.get("index") or 0)
    depth = max(1, min(4, int(payload.get("depth") or 3)))
    if not text.strip():
        raise HTTPException(status_code=400, detail="YAML 为空")
    try:
        result = model_blueprint.expand(text, name, imgsz, index, depth)
        return {"ok": True, **result}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


@router.post("/api/model/save")
def model_save(
    payload: dict = Body(...),
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
):
    text = str(payload.get("yaml") or "")
    filename = str(payload.get("filename") or "").strip()
    overwrite = bool(payload.get("overwrite"))
    if not text.strip() or not filename:
        raise HTTPException(status_code=400, detail="YAML 或文件名缺失")
    target = _safe_target(settings, user, filename)
    if target.suffix.lower() not in {".yaml", ".yml"}:
        raise HTTPException(status_code=400, detail="只允许保存 .yaml/.yml")
    if not target.parent.is_dir():
        raise HTTPException(status_code=400, detail="目录不存在")
    if target.exists() and not overwrite:
        return {"ok": False, "exists": True, "path": str(target)}
    backup = None
    if target.exists():
        bak = target.with_name(target.name + ".bak")
        shutil.copy2(target, bak)
        backup = str(bak)
    target.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    return {"ok": True, "path": str(target), "backup": backup}


@router.post("/api/model/upload")
async def model_upload(
    request: Request,
    x_filename: str = Header(...),
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
):
    name = Path(x_filename or "model.yaml").name
    if Path(name).suffix.lower() not in {".yaml", ".yml", ".onnx"}:
        raise HTTPException(status_code=400, detail="仅支持 .yaml/.yml/.onnx")
    root = user.root / ".bp-uploads"
    root.mkdir(parents=True, exist_ok=True)
    target = root / name
    stem, suffix = target.stem, target.suffix
    index = 1
    while target.exists():
        target = target.with_name(f"{stem}-{index}{suffix}")
        index += 1
    try:
        length = int(request.headers.get("content-length") or 0)
    except ValueError:
        length = 0
    if length > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="模型文件超过 256 MB")
    data = await request.body()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="模型文件超过 256 MB")
    if _dir_size(user.root) + len(data) > settings.max_user_data_gib * GIB:
        raise HTTPException(status_code=413, detail="用户数据目录超过配额")
    if shutil.disk_usage(user.root).free < settings.min_disk_free_gib * GIB:
        raise HTTPException(status_code=507, detail="磁盘剩余空间不足")
    target.write_bytes(data)
    try:
        model_blueprint.collect_path(target, 640)
    except Exception as exc:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"解析失败: {exc}")
    return {"ok": True, "path": str(target), "name": target.name}
