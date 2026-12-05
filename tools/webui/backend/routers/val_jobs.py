"""Val job management: preflight, start, poll, cancel with per-user ownership."""

from contextlib import contextmanager

from fastapi import APIRouter, Depends, HTTPException, Request

from .. import scanner
from ..config import Settings
from ..deps import get_current_user, get_security, get_settings
from ..security import Security, User

router = APIRouter(tags=["val-jobs"])


@contextmanager
def _configured(settings: Settings, user: User):
    with scanner.VAL_LOCK:
        scanner.configure([user.root], settings.python)
        yield scanner.val_server


def _private(job, user: User) -> bool:
    return job.get("owner") == user.username


@router.post("/api/val/preflight")
def val_preflight(
    payload: dict,
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
):
    try:
        with _configured(settings, user) as server:
            return server.run_preflight(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


@router.post("/api/val/jobs")
def val_start(
    payload: dict,
    request: Request,
    settings: Settings = Depends(get_settings),
    security: Security = Depends(get_security),
    user: User = Depends(get_current_user),
):
    if security.disk_free_gib() < settings.min_disk_free_gib:
        raise HTTPException(status_code=507, detail="磁盘剩余空间不足，已拒绝启动任务")
    slot = security.acquire_slot(user.username, "gpu")
    if slot is None:
        raise HTTPException(status_code=429, detail="GPU 任务队列已满，请稍后再试")
    val = payload.get("val") or {}
    device = str(val.get("device", payload.get("device", "0"))).lower()
    if settings.require_gpu_idle and device not in {"cpu", "mps"} and security.gpu_compute_apps():
        security.release_slot(slot)
        raise HTTPException(status_code=429, detail="GPU 正在被其他任务占用，请稍后再试")
    try:
        with _configured(settings, user) as server:
            job = server.start_job(
                payload,
                owner=user.username,
                on_finish=lambda: security.release_slot(slot),
            )
    except ValueError as exc:
        security.release_slot(slot)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        security.release_slot(slot)
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")
    security.audit(user.username, "val.start", str(job.get("id")), request.client.host if request.client else "")
    return job


@router.get("/api/val/jobs")
def val_jobs(user: User = Depends(get_current_user)):
    server = scanner.val_server
    with server.JOBS_LOCK:
        jobs = [
            server.public_job(job, include_log=False)
            for job in server.JOBS.values()
            if _private(job, user)
        ]
    return {"jobs": sorted(jobs, key=lambda item: item.get("created") or "", reverse=True)}


@router.get("/api/val/jobs/{job_id}")
def val_job(job_id: str, user: User = Depends(get_current_user)):
    server = scanner.val_server
    with server.JOBS_LOCK:
        job = server.JOBS.get(job_id)
    if job is None or not _private(job, user):
        raise HTTPException(status_code=404, detail="job 不存在")
    return server.public_job(job)


@router.post("/api/val/jobs/{job_id}/cancel")
def val_cancel(
    job_id: str,
    request: Request,
    security: Security = Depends(get_security),
    user: User = Depends(get_current_user),
):
    server = scanner.val_server
    with server.JOBS_LOCK:
        job = server.JOBS.get(job_id)
    if job is None or not _private(job, user):
        raise HTTPException(status_code=404, detail="job 不存在")
    result = server.cancel_job(job_id)
    security.audit(user.username, "val.cancel", job_id, request.client.host if request.client else "")
    return result
