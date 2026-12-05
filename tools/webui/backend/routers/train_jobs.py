"""Training job endpoints: config preflight, start, poll, cancel (schema train/v1).

Composes a train/v1 config from the form payload, writes it under
<project>/_ui/jobs/<id>.yaml, then runs `tools/training/train.py run` as a
subprocess. train.py owns all spec validation (model/nc/dataset rules); this
router only enforces web-facing constraints (absolute paths, root whitelist,
hyperparameter allow-list) and manages job lifecycle.
"""

import os
import re
import signal
import subprocess
import threading
import uuid
from datetime import datetime
from pathlib import Path

import yaml
from fastapi import APIRouter, Depends, HTTPException, Request

from .. import scanner
from ..config import Settings
from ..deps import get_current_user, get_security, get_settings
from ..security import Security, User, inside

router = APIRouter(tags=["train-jobs"])

TRAIN_PY = Path(__file__).resolve().parents[3] / "training" / "train.py"
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
TASKS = {"detect", "segment", "classify", "pose", "obb"}

# keys owned by the tool or rejected by train.py (SPEC: model/data/pretrained are
# top-level; train.name must equal id so the UI never sets it; project lives in
# train and is popped by train.py — validated separately against --root)
FORBIDDEN_TRAIN_KEYS = {
    "model", "data", "pretrained", "name", "task", "split",
    "save_dir", "exist_ok", "resume",
}

# hyperparameters accepted from the UI (ultralytics train args); anything else
# is rejected early with a clear message instead of a yolo CLI failure
ALLOWED_TRAIN_KEYS = {
    "project", "epochs", "batch", "imgsz", "device", "workers", "seed", "deterministic",
    "amp", "patience", "optimizer", "lr0", "lrf", "momentum", "weight_decay",
    "warmup_epochs", "warmup_momentum", "warmup_bias_lr", "cos_lr",
    "close_mosaic", "mosaic", "mixup", "cutmix", "copy_paste", "fliplr",
    "flipud", "scale", "translate", "degrees", "shear", "perspective",
    "hsv_h", "hsv_s", "hsv_v", "cache", "rect", "multi_scale", "dropout",
    "freeze", "val", "plots", "single_cls", "verbose",
}

INT_KEYS = {
    "epochs", "batch", "workers", "seed", "patience", "warmup_epochs",
    "close_mosaic", "freeze",
}
FLOAT_KEYS = {
    "lr0", "lrf", "momentum", "weight_decay", "warmup_momentum",
    "warmup_bias_lr", "mosaic", "mixup", "cutmix", "fliplr", "flipud",
    "scale", "translate", "degrees", "shear", "hsv_h", "hsv_s", "hsv_v",
}
BOOL_KEYS = {"deterministic", "amp", "cos_lr", "rect", "multi_scale", "val", "plots", "single_cls"}

JOBS: dict = {}
JOBS_LOCK = threading.Lock()
MAX_LOG_LINES = 8000
MAX_JOBS = 40
TAIL_INTERVAL = 1.0


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def append_log(job, line):
    if not line:
        return
    with JOBS_LOCK:
        job.setdefault("log", []).append(str(line).rstrip())
        if len(job["log"]) > MAX_LOG_LINES:
            del job["log"][: len(job["log"]) - MAX_LOG_LINES]


def public_job(job, include_log=True):
    data = {
        key: job.get(key)
        for key in (
            "id", "status", "created", "started", "finished",
            "config", "run_dir", "error", "returncode",
        )
        if key in job
    }
    if include_log:
        data["log"] = list(job.get("log", []))[-2000:]
    return data


def parse_imgsz(value):
    """'640' -> 640; '480,640' -> [480, 640]; number passes through."""
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value or "").strip()
    if not text:
        return 640
    if "," in text:
        parts = [int(p) for p in text.split(",") if p.strip()]
        if not parts:
            raise ValueError("imgsz 格式错误")
        return parts
    return int(text)


def build_config(payload: dict, settings: Settings, user: User) -> dict:
    """Validate the web payload and return a train/v1 config dict."""
    conf: dict = {}

    run_id = str(payload.get("id") or "").strip()
    if not ID_RE.match(run_id):
        raise ValueError("id 必填且只能含 [A-Za-z0-9][A-Za-z0-9._-]*")
    conf["id"] = run_id

    task = str(payload.get("task") or "detect").lower()
    if task not in TASKS:
        raise ValueError(f"task 必须是 {sorted(TASKS)} 之一")
    conf["task"] = task

    for key in ("model", "data"):
        value = str(payload.get(key) or "").strip()
        if not value:
            raise ValueError(f"{key} 必填")
        path = Path(value).expanduser()
        if not path.is_absolute():
            raise ValueError(f"{key} 必须是绝对路径: {value}")
        if not path.is_file():
            raise ValueError(f"{key} 文件不存在: {path}")
        if not inside(path, [user.root]):
            raise ValueError(f"{key} 不在当前用户目录内: {path}")
        conf[key] = str(path)

    pretrained = str(payload.get("pretrained") or "").strip()
    if pretrained:
        path = Path(pretrained).expanduser()
        if not path.is_absolute():
            raise ValueError("pretrained 必须是绝对路径")
        if not path.is_file():
            raise ValueError(f"pretrained 不存在: {path}")
        if not inside(path, [user.root]):
            raise ValueError(f"pretrained 不在当前用户目录内: {path}")
        source = str(payload.get("pretrained_source") or "").strip()
        if not source:
            raise ValueError("填写 pretrained 时必须提供 pretrained_source（来源/是否改过/是否再训练）")
        conf["pretrained"] = str(path)
        conf["pretrained_source"] = source

    conf["allow_nc_remap"] = bool(payload.get("allow_nc_remap"))
    conf["notes"] = str(payload.get("notes") or "")

    train = payload.get("train") or {}
    if not isinstance(train, dict):
        raise ValueError("train 必须是对象")
    forbidden = sorted(set(train) & FORBIDDEN_TRAIN_KEYS)
    if forbidden:
        raise ValueError(f"train 段不允许出现: {', '.join(forbidden)}（由工具接管）")
    unknown = sorted(set(train) - ALLOWED_TRAIN_KEYS)
    if unknown:
        raise ValueError(
            f"未知训练超参: {', '.join(unknown)}；允许: {', '.join(sorted(ALLOWED_TRAIN_KEYS))}"
        )

    project_value = str(train.get("project") or "").strip()
    if not project_value:
        raise ValueError("train.project 必填（run 根目录）")
    project = Path(project_value).expanduser()
    if not project.is_absolute():
        raise ValueError("train.project 必须是绝对路径")
    if not inside(project, [user.root]):
        raise ValueError(f"train.project 不在当前用户目录内: {project}")

    clean: dict = {}
    imgsz_raw = train.get("imgsz", 640)
    clean["imgsz"] = parse_imgsz(imgsz_raw)
    for key, value in train.items():
        if key in {"project", "imgsz"}:
            continue
        if key in INT_KEYS:
            clean[key] = int(value)
        elif key in FLOAT_KEYS:
            clean[key] = float(value)
        elif key in BOOL_KEYS:
            if not isinstance(value, bool):
                raise ValueError(f"{key} 必须是布尔值")
            clean[key] = value
        else:
            clean[key] = value
    clean["project"] = str(project)
    conf["train"] = clean
    return conf


def write_config(conf: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(conf, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def _tail_console(job, console_path: Path, stop: threading.Event):
    """Append new lines from the run's console.log (train.py redirects yolo output there)."""
    pos = 0
    while not stop.is_set():
        try:
            if console_path.is_file():
                with console_path.open("rb") as handle:
                    handle.seek(pos)
                    data = handle.read()
                    pos = handle.tell()
                if data:
                    for line in data.decode("utf-8", errors="replace").splitlines():
                        append_log(job, line)
        except OSError:
            pass
        stop.wait(TAIL_INTERVAL)
    # final flush after stop
    try:
        if console_path.is_file():
            with console_path.open("rb") as handle:
                handle.seek(pos)
                data = handle.read()
            if data:
                for line in data.decode("utf-8", errors="replace").splitlines():
                    append_log(job, line)
    except OSError:
        pass


def _run_job(job, config_path: Path, run_dir: Path, python: str):
    job["status"] = "running"
    job["started"] = now()
    argv = [python, str(TRAIN_PY), "run", str(config_path)]
    append_log(job, "$ " + " ".join(argv))
    stop = threading.Event()
    tail = threading.Thread(target=_tail_console, args=(job, run_dir / "console.log", stop), daemon=True)
    tail.start()
    try:
        proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,  # own process group so cancel can reap yolo too
        )
        job["process"] = proc
        if proc.stdout:
            for line in proc.stdout:
                append_log(job, line.rstrip("\n"))
        code = proc.wait()
        job["returncode"] = code
        job["finished"] = now()
        if job.get("cancel_requested"):
            job["status"] = "cancelled"
        elif code == 0:
            job["status"] = "completed"
        else:
            job["status"] = "failed"
            job["error"] = f"train.py exited {code}"
    except Exception as exc:  # noqa: BLE001 - surface any spawn failure in the log
        job["status"] = "failed"
        job["finished"] = now()
        job["error"] = f"{type(exc).__name__}: {exc}"
        append_log(job, job["error"])
    finally:
        stop.set()
        tail.join(timeout=3)
        job.pop("process", None)
        callback = job.get("on_finish")
        if callable(callback):
            try:
                callback()
            except Exception:
                pass


@router.post("/api/train/preflight")
def train_preflight(
    payload: dict,
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
):
    try:
        conf = build_config(payload, settings, user)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", prefix="train-ui-", delete=False) as tmp:
        yaml.safe_dump(conf, tmp, sort_keys=False, allow_unicode=True)
        config_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            [settings.python, str(TRAIN_PY), "run", str(config_path), "--dry-run"],
            capture_output=True,
            text=True,
            timeout=600,
        )
        return {
            "ok": proc.returncode == 0,
            "code": proc.returncode,
            "config": conf,
            "stdout": proc.stdout[-20000:],
            "stderr": proc.stderr[-8000:],
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "code": -1, "config": conf, "error": "预检超时"}
    finally:
        config_path.unlink(missing_ok=True)


@router.post("/api/train/jobs")
def train_start(
    payload: dict,
    request: Request,
    settings: Settings = Depends(get_settings),
    security: Security = Depends(get_security),
    user: User = Depends(get_current_user),
):
    try:
        conf = build_config(payload, settings, user)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    job_id = uuid.uuid4().hex[:12]
    project = Path(conf["train"]["project"])
    run_dir = project / conf["id"]
    if any((run_dir / p).exists() for p in ("results.csv", "args.yaml", "weights")):
        raise HTTPException(status_code=409, detail=f"run 目录已存在训练产物，拒绝覆盖: {run_dir}")

    if security.disk_free_gib() < settings.min_disk_free_gib:
        raise HTTPException(status_code=507, detail="磁盘剩余空间不足，已拒绝启动任务")
    slot = security.acquire_slot(user.username, "gpu")
    if slot is None:
        raise HTTPException(status_code=429, detail="GPU 任务队列已满，请稍后再试")
    device = str((conf.get("train") or {}).get("device", "0")).lower()
    if settings.require_gpu_idle and device not in {"cpu", "mps"} and security.gpu_compute_apps():
        security.release_slot(slot)
        raise HTTPException(status_code=429, detail="GPU 正在被其他任务占用，请稍后再试")
    try:
        config_path = write_config(conf, project / "_ui" / "jobs" / f"{job_id}.yaml")
    except Exception:
        security.release_slot(slot)
        raise
    job = {
        "id": job_id,
        "status": "queued",
        "created": now(),
        "started": None,
        "finished": None,
        "config": str(config_path),
        "run_dir": str(run_dir),
        "log": [],
        "owner": user.username,
        "on_finish": lambda: security.release_slot(slot),
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
        if len(JOBS) > MAX_JOBS:
            for old_id in list(JOBS)[: len(JOBS) - MAX_JOBS]:
                JOBS.pop(old_id, None)
    thread = threading.Thread(
        target=_run_job, args=(job, config_path, run_dir, settings.python), daemon=True
    )
    thread.start()
    security.audit(user.username, "train.start", job_id, request.client.host if request.client else "")
    return public_job(job)


@router.get("/api/train/jobs")
def train_jobs(user: User = Depends(get_current_user)):
    with JOBS_LOCK:
        jobs = [public_job(job, include_log=False) for job in JOBS.values() if job.get("owner") == user.username]
    return {"jobs": sorted(jobs, key=lambda item: item.get("created") or "", reverse=True)}


@router.get("/api/train/jobs/{job_id}")
def train_job(job_id: str, user: User = Depends(get_current_user)):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None or job.get("owner") != user.username:
        raise HTTPException(status_code=404, detail="job 不存在")
    return public_job(job)


@router.post("/api/train/jobs/{job_id}/cancel")
def train_cancel(
    job_id: str,
    request: Request,
    security: Security = Depends(get_security),
    user: User = Depends(get_current_user),
):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None or job.get("owner") != user.username:
        raise HTTPException(status_code=404, detail="job 不存在")
    proc = job.get("process")
    if proc and proc.poll() is None:
        job["cancel_requested"] = True
        try:
            # signal the whole group: train.py spawns yolo, terminate() alone orphans it
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            proc.terminate()
        append_log(job, "cancel requested")
    security.audit(user.username, "train.cancel", job_id, request.client.host if request.client else "")
    return public_job(job)
