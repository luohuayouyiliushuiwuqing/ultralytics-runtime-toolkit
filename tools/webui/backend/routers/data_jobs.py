"""Data-tools jobs: catalog, runs, polling, browsing and artifact serving."""

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse

from .. import data_tools
from ..config import Settings
from ..deps import get_current_user, get_security, get_settings
from ..security import Security, User, inside

router = APIRouter(tags=["data-jobs"])

GPU_OPS = {"get_fg", "pipeline", "background_mask", "download_model"}
PATH_KEYS = {
    "images", "labels", "out", "output", "output_images", "output_labels",
    "input", "base", "annotations", "data", "list_out", "sam_model_path",
    "foregrounds", "backgrounds", "model_path",
}


def _path_value(user: User, value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = user.root / path
    target = path.resolve()
    if not inside(target, [user.root]):
        raise HTTPException(status_code=400, detail=f"路径不在当前用户目录内: {value}")
    return target


def _restrict_args(user: User, args: dict) -> dict:
    clean = dict(args)
    for key in PATH_KEYS:
        value = clean.get(key)
        if isinstance(value, str) and value.strip():
            clean[key] = str(_path_value(user, value))
    return clean


def _owned(job, user: User) -> bool:
    return job.get("owner") == user.username


@router.get("/api/data/operations")
def data_operations(user: User = Depends(get_current_user)):
    return {"operations": data_tools.server._public_operations()}


@router.post("/api/data/run")
def data_run(
    payload: dict,
    request: Request,
    settings: Settings = Depends(get_settings),
    security: Security = Depends(get_security),
    user: User = Depends(get_current_user),
):
    op_id = str(payload.get("op") or "")
    args = payload.get("args") or {}
    if not isinstance(args, dict):
        raise HTTPException(status_code=400, detail="args 必须是对象")
    defaults = {
        "download_model": {"output": user.root / "models" / "segformer-b0"},
        "get_fg": {"output": user.root / "data" / "uav_fg"},
        "pipeline": {"model_path": user.root / "models" / "segformer-b0"},
        "background_mask": {"model_path": user.root / "models" / "segformer-b0"},
    }
    for key, value in defaults.get(op_id, {}).items():
        args.setdefault(key, str(value))
    args = _restrict_args(user, args)
    if security.disk_free_gib() < settings.min_disk_free_gib:
        raise HTTPException(status_code=507, detail="磁盘剩余空间不足，已拒绝启动任务")
    kind = "gpu" if op_id in GPU_OPS else "cpu"
    if kind == "gpu":
        if settings.require_gpu_idle and security.gpu_compute_apps():
            raise HTTPException(status_code=429, detail="GPU 正在被其他任务占用，请稍后再试")
    slot = security.acquire_slot(user.username, kind)
    if slot is None:
        raise HTTPException(status_code=429, detail="任务队列已满，请稍后再试")
    try:
        job = data_tools.server._start_job(
            op_id,
            args,
            owner=user.username,
            on_finish=(lambda: security.release_slot(slot)) if slot else None,
        )
    except ValueError as exc:
        if slot:
            security.release_slot(slot)
        raise HTTPException(status_code=400, detail=str(exc))
    security.audit(user.username, "data.start", op_id, request.client.host if request.client else "")
    return {"job": data_tools.server._public_job(job)}


@router.get("/api/data/jobs")
def data_jobs(user: User = Depends(get_current_user)):
    with data_tools.server.JOBS_LOCK:
        jobs = [
            data_tools.server._public_job(job, include_log=False)
            for job in data_tools.server.JOBS.values()
            if _owned(job, user)
        ]
    return {"jobs": jobs[:40]}


@router.get("/api/data/jobs/{job_id}")
def data_job(job_id: str, user: User = Depends(get_current_user)):
    with data_tools.server.JOBS_LOCK:
        job = data_tools.server.JOBS.get(job_id)
    if job is None or not _owned(job, user):
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"job": data_tools.server._public_job(job)}


@router.get("/api/data/browse")
def data_browse(path: str = Query(""), user: User = Depends(get_current_user)):
    target = _path_value(user, path) if path else user.root
    try:
        return data_tools.server.browse(str(target))
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))


@router.get("/api/file")
def data_file(path: str = Query(...), user: User = Depends(get_current_user)):
    target = _path_value(user, path)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(target)
