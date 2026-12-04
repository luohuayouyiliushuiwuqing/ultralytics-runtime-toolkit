"""Data-tools job endpoints: operations catalog, run, poll, browse.

Reuses tools/data-tools/server.py as a library (loaded by data_tools), so the
operations registry and job execution stay in one implementation.
"""

from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from .. import data_tools

router = APIRouter(tags=["data-jobs"])


@router.get("/api/data/operations")
def data_operations():
    return {"operations": data_tools.server._public_operations()}


@router.post("/api/data/run")
def data_run(payload: dict):
    op_id = str(payload.get("op") or "")
    args = payload.get("args") or {}
    if not isinstance(args, dict):
        raise HTTPException(status_code=400, detail="args 必须是对象")
    try:
        job = data_tools.server._start_job(op_id, args)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"job": data_tools.server._public_job(job)}


@router.get("/api/data/jobs")
def data_jobs():
    with data_tools.server.JOBS_LOCK:
        jobs = [
            data_tools.server._public_job(job, include_log=False)
            for job in data_tools.server.JOBS.values()
        ]
    return {"jobs": jobs[:40]}


@router.get("/api/data/jobs/{job_id}")
def data_job(job_id: str):
    with data_tools.server.JOBS_LOCK:
        job = data_tools.server.JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"job": data_tools.server._public_job(job)}


@router.get("/api/data/browse")
def data_browse(path: str = Query("")):
    try:
        return data_tools.server.browse(path)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))


@router.get("/api/file")
def data_file(path: str = Query(...)):
    """Serve a job-output file.

    data-tools embeds /api/file?path= URLs in scan results and job outputs;
    these paths live outside run roots, so they are not root-restricted here
    (same behavior as the standalone data-tools server, localhost-only tool).
    """
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(target)
