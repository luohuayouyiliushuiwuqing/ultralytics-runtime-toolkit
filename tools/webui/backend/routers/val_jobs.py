"""Val job management endpoints: preflight, start, poll, cancel.

Reuses tools/val/server.py as a library (already loaded by scanner), so run
scanning, grouping and job execution stay in one implementation.
"""

from fastapi import APIRouter, Depends, HTTPException

from .. import scanner
from ..config import Settings
from ..deps import get_settings

router = APIRouter(tags=["val-jobs"])


def _val_server(settings: Settings):
    # point the shared module at this app's roots/python before every job call
    scanner.configure(settings.roots, settings.python)
    return scanner.val_server


@router.post("/api/val/preflight")
def val_preflight(payload: dict, settings: Settings = Depends(get_settings)):
    server = _val_server(settings)
    try:
        return server.run_preflight(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


@router.post("/api/val/jobs")
def val_start(payload: dict, settings: Settings = Depends(get_settings)):
    server = _val_server(settings)
    try:
        return server.start_job(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


@router.get("/api/val/jobs")
def val_jobs():
    server = scanner.val_server
    with server.JOBS_LOCK:
        jobs = [server.public_job(job, include_log=False) for job in server.JOBS.values()]
    return {"jobs": sorted(jobs, key=lambda item: item.get("created") or "", reverse=True)}


@router.get("/api/val/jobs/{job_id}")
def val_job(job_id: str):
    server = scanner.val_server
    with server.JOBS_LOCK:
        job = server.JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job 不存在")
    return server.public_job(job)


@router.post("/api/val/jobs/{job_id}/cancel")
def val_cancel(job_id: str):
    job = scanner.val_server.cancel_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job 不存在")
    return job
