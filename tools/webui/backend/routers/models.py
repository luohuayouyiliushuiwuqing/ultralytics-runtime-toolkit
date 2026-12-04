import json
import shutil
import subprocess
from pathlib import Path

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Query, Request

from .. import model_blueprint, scanner
from ..config import Settings
from ..deps import get_settings, select_roots

router = APIRouter(tags=["models"])


def _safe_target(settings: Settings, filename: str) -> Path:
    path = Path(filename).expanduser()
    if not path.is_absolute():
        path = settings.roots[0] / path
    target = path.resolve()
    if not scanner.val_server.inside(target, settings.roots):
        raise HTTPException(status_code=400, detail="只能保存到 --root 内的路径")
    return target


@router.get("/api/models")
def models(root: str | None = Query(None), settings: Settings = Depends(get_settings)):
    return {"models": scanner.scan_models(select_roots(settings, root))}


@router.get("/api/model/info")
def model_info(path: str = Query(...), settings: Settings = Depends(get_settings)):
    target = Path(path).expanduser().resolve()
    if not target.is_file() or not scanner.val_server.inside(target, settings.roots):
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
):
    target = Path(path).expanduser().resolve()
    if not target.is_file() or not scanner.val_server.inside(target, settings.roots):
        raise HTTPException(status_code=404, detail="model file not found")
    try:
        data = model_blueprint.collect_path(target, imgsz)
        return {"ok": True, **data}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


@router.post("/api/model/recompute")
def model_recompute(payload: dict = Body(...)):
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
def model_expand(payload: dict = Body(...)):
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
def model_save(payload: dict = Body(...), settings: Settings = Depends(get_settings)):
    text = str(payload.get("yaml") or "")
    filename = str(payload.get("filename") or "").strip()
    overwrite = bool(payload.get("overwrite"))
    if not text.strip() or not filename:
        raise HTTPException(status_code=400, detail="YAML 或文件名缺失")
    target = _safe_target(settings, filename)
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
):
    name = Path(x_filename or "model.yaml").name
    if Path(name).suffix.lower() not in {".yaml", ".yml", ".onnx"}:
        raise HTTPException(status_code=400, detail="仅支持 .yaml/.yml/.onnx")
    root = settings.roots[0] / ".bp-uploads"
    root.mkdir(parents=True, exist_ok=True)
    target = root / name
    stem, suffix = target.stem, target.suffix
    index = 1
    while target.exists():
        target = target.with_name(f"{stem}-{index}{suffix}")
        index += 1
    data = await request.body()
    target.write_bytes(data)
    try:
        model_blueprint.collect_path(target, 640)
    except Exception as exc:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"解析失败: {exc}")
    return {"ok": True, "path": str(target), "name": target.name}
