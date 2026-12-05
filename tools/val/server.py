#!/usr/bin/env python3
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Local web UI for val/v2 run discovery, validation jobs, and result viewing."""

import argparse
import hashlib
import json
import mimetypes
import os
import signal
import subprocess
import sys
import tempfile
import threading
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import yaml

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
VAL_PY = ROOT / "val.py"
JOBS = {}
JOBS_LOCK = threading.Lock()
MAX_LOG_LINES = 2000
RUN_ROOTS = []
PYTHON = sys.executable


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def inside(path, roots):
    try:
        target = Path(path).expanduser().resolve()
    except OSError:
        return False
    for root in roots:
        try:
            if target == root or root in target.parents:
                return True
        except OSError:
            continue
    return False


def relpath(path):
    try:
        return Path(path).resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(Path(path).resolve())


def group_id(dataset_root, fingerprints):
    digest = hashlib.sha256(json.dumps([dataset_root, sorted(fingerprints)], sort_keys=True).encode()).hexdigest()
    return f"{Path(dataset_root).name or 'dataset'}__{digest[:8]}"


def scan_run(manifest_path):
    run_dir = manifest_path.parent.parent
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict) or not str(manifest.get("schema", "")).startswith("train/"):
        return None
    dataset = manifest.get("dataset") or {}
    data_yaml = dataset.get("data_yaml")
    root = dataset.get("root")
    if not root and data_yaml:
        root = str(Path(str(data_yaml)).expanduser().parent)
    model = manifest.get("model") or {}
    checkpoints = manifest.get("checkpoints") or {}
    best = checkpoints.get("best") or {}
    tags = read_json(run_dir / "tags.json") or {}
    val_dir = run_dir / "val"
    export_dir = run_dir / "export"
    val_profiles = sorted(p.name for p in val_dir.iterdir() if p.is_dir()) if val_dir.is_dir() else []
    export_files = sorted(p.name for p in export_dir.iterdir() if p.is_file()) if export_dir.is_dir() else []
    train_metrics = (manifest.get("result") or {}).get("metrics") or {}
    return {
        "id": str(manifest.get("id") or run_dir.name),
        "path": str(run_dir.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "rel": relpath(run_dir),
        "task": manifest.get("task") or "detect",
        "status": manifest.get("status"),
        "started_at": manifest.get("started_at"),
        "finished_at": manifest.get("finished_at"),
        "duration_seconds": manifest.get("duration_seconds"),
        "dataset_root": str(Path(str(root)).expanduser().resolve()) if root else None,
        "dataset_yaml": str(data_yaml) if data_yaml else None,
        "dataset_sha": dataset.get("data_yaml_sha256"),
        "split_fingerprint": dataset.get("split_fingerprint"),
        "classes": dataset.get("classes") or {},
        "splits": dataset.get("splits") or {},
        "params": best.get("params", model.get("params")),
        "act": best.get("conv_act_counts") or model.get("conv_act_counts") or {},
        "best_sha256": best.get("sha256"),
        "has_weights": (run_dir / "weights/best.pt").is_file(),
        "weights_path": str((run_dir / "weights/best.pt").resolve()),
        "git": (manifest.get("git") or {}).get("project"),
        "packages": (manifest.get("environment") or {}).get("packages") or {},
        "train_metrics": train_metrics,
        "tags": tags,
        "val_profiles": val_profiles,
        "export_files": export_files,
    }


def scan_runs(roots):
    seen = {}
    for root in roots:
        for manifest in sorted(root.rglob("provenance/manifest.json")):
            run = scan_run(manifest)
            if run:
                seen[run["path"]] = run
    return sorted(seen.values(), key=lambda item: item["path"])


def build_groups(runs):
    grouped = {}
    for run in runs:
        key = run.get("dataset_root") or run["path"]
        grouped.setdefault(key, []).append(run)
    groups = []
    for key, items in grouped.items():
        fps = {item.get("split_fingerprint") for item in items if item.get("split_fingerprint")}
        classes = {json.dumps(item.get("classes") or {}, sort_keys=True) for item in items}
        tasks = {item.get("task") for item in items}
        issues = []
        if len(fps) > 1:
            issues.append("split fingerprint 不一致")
        if len(classes) > 1:
            issues.append("类别表不一致")
        if len(tasks) > 1:
            issues.append("task 不一致")
        groups.append(
            {
                "id": group_id(key, fps),
                "dataset_root": key,
                "dataset_sha": next(iter({item.get("dataset_sha") for item in items if item.get("dataset_sha")}), None),
                "split_fingerprint": next(iter(fps), None),
                "classes": items[0].get("classes") or {},
                "task": items[0].get("task"),
                "compatible": not issues,
                "issues": issues,
                "runs": items,
            }
        )
    return sorted(groups, key=lambda group: group["id"])


def file_entry(path):
    path = Path(path).resolve()
    return {
        "name": path.name,
        "path": str(path),
        "url": "/files?path=" + quote(str(path)),
        "is_image": path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"},
    }


def load_results(out):
    out = Path(out).expanduser().resolve()
    summary_path = out / "summary.json"
    summary = read_json(summary_path)
    if not isinstance(summary, dict):
        return None
    for group in summary.get("groups") or []:
        comparison = group.get("comparison") or {}
        group["comparison_files"] = [file_entry(path) for path in comparison.values() if path and Path(path).is_file()]
        for row in group.get("models") or []:
            save_dir = row.get("save_dir")
            files = []
            if save_dir and Path(save_dir).is_dir():
                for path in sorted(Path(save_dir).iterdir()):
                    if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".json", ".csv"}:
                        files.append(file_entry(path))
            row["files"] = files
    summary["out"] = str(out)
    summary["summary_path"] = str(summary_path)
    return summary


def latest_results(roots):
    candidates = []
    for root in roots:
        for path in root.rglob("summary.json"):
            if "_prepared" in path.parts or "_ui" in path.parts:
                continue
            data = read_json(path)
            if isinstance(data, dict) and "groups" in data:
                candidates.append((path.stat().st_mtime, path))
    if not candidates:
        return None
    return load_results(max(candidates, key=lambda item: item[0])[1].parent)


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
        for key in ("id", "status", "created", "started", "finished", "config", "out", "error", "result")
        if key in job
    }
    if include_log:
        data["log"] = list(job.get("log", []))[-800:]
    return data


def build_config(payload):
    runs = [str(Path(str(item)).expanduser().resolve()) for item in payload.get("runs") or []]
    if not runs:
        raise ValueError("至少选择一个 run")
    for run in runs:
        if not inside(run, RUN_ROOTS):
            raise ValueError(f"run 不在允许的根目录内: {run}")
        if not Path(run).is_dir():
            raise ValueError(f"run 不存在: {run}")
    out = Path(str(payload.get("out") or "")).expanduser().resolve()
    if not str(payload.get("out") or "").strip():
        raise ValueError("out 不能为空")
    if not inside(out, RUN_ROOTS):
        raise ValueError(f"out 不在允许的根目录内: {out}")
    mode = str(payload.get("mode") or "dataset").lower()
    if mode not in {"dataset", "custom"}:
        raise ValueError("mode 必须是 dataset 或 custom")
    config = {
        "id": str(payload.get("id") or f"ui-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"),
        "runs": runs,
        "mode": mode,
        "split": str(payload.get("split") or "val"),
        "out": str(out),
        "val": dict(payload.get("val") or {}),
    }
    if mode == "custom":
        val_data = str(payload.get("val_data") or "").strip()
        if not val_data:
            raise ValueError("custom 模式需要 val_data")
        config["val_data"] = str(Path(val_data).expanduser().resolve())
    profile = str(payload.get("profile") or "").strip()
    if profile:
        config["profile"] = profile
    return config


def write_config(config, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def run_preflight(payload):
    config = build_config(payload)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", prefix="val-ui-", delete=False) as tmp:
        yaml.safe_dump(config, tmp, sort_keys=False, allow_unicode=True)
        config_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            [PYTHON, str(VAL_PY), "run", str(config_path), "--dry-run"],
            capture_output=True,
            text=True,
            timeout=300,
        )
        return {
            "ok": proc.returncode == 0,
            "code": proc.returncode,
            "config": config,
            "stdout": proc.stdout[-12000:],
            "stderr": proc.stderr[-12000:],
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "code": -1, "config": config, "error": "预检超时"}
    finally:
        config_path.unlink(missing_ok=True)


def start_job(payload, owner=None, on_finish=None):
    config = build_config(payload)
    out = Path(config["out"])
    job_id = uuid.uuid4().hex[:12]
    config_path = write_config(config, out / "_ui" / "jobs" / f"{job_id}.yaml")
    job = {
        "id": job_id,
        "status": "queued",
        "created": now(),
        "started": None,
        "finished": None,
        "config": str(config_path),
        "out": str(out),
        "log": [],
        "owner": owner,
        "on_finish": on_finish,
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
    thread = threading.Thread(target=_run_job, args=(job, config_path), daemon=True)
    thread.start()
    return public_job(job)


def _run_job(job, config_path):
    job["status"] = "running"
    job["started"] = now()
    append_log(job, f"$ {PYTHON} {VAL_PY} run {config_path}")
    try:
        proc = subprocess.Popen(
            [PYTHON, str(VAL_PY), "run", str(config_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,  # own process group so cancel reaps the whole tree
        )
        job["process"] = proc
        if proc.stdout:
            for line in proc.stdout:
                append_log(job, line.rstrip())
        code = proc.wait()
        job["returncode"] = code
        job["finished"] = now()
        job["status"] = "completed" if code == 0 else "failed"
        if code != 0:
            job["error"] = f"val.py exited {code}"
        summary = Path(job["out"]) / "summary.json"
        if summary.is_file():
            job["result"] = str(summary)
    except Exception as exc:
        job["status"] = "failed"
        job["finished"] = now()
        job["error"] = f"{type(exc).__name__}: {exc}"
        append_log(job, job["error"])
    finally:
        job.pop("process", None)
        callback = job.get("on_finish")
        if callable(callback):
            try:
                callback()
            except Exception:
                pass


def cancel_job(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        return None
    proc = job.get("process")
    if proc and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            proc.terminate()
        append_log(job, "cancel requested")
    return public_job(job)


class Handler(BaseHTTPRequestHandler):
    server_version = "ValUI/1.0"

    def log_message(self, fmt, *args):
        print(f"[val-ui] {self.address_string()} {fmt % args}")

    def send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_text(self, text, status=200, content_type="text/plain; charset=utf-8"):
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path):
        path = Path(path)
        if not path.is_file() or not inside(path, RUN_ROOTS):
            self.send_error(404)
            return
        content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def query(self):
        return parse_qs(urlparse(self.path).query)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = self.query()
        try:
            if path in {"/", "/index.html"}:
                self.send_text(
                    (WEB_DIR / "index.html").read_text(encoding="utf-8"),
                    content_type="text/html; charset=utf-8",
                )
                return
            if path.startswith("/static/"):
                target = WEB_DIR / "static" / path.removeprefix("/static/")
                if not inside(target, [WEB_DIR]) or not target.is_file():
                    self.send_error(404)
                    return
                content_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
                self.send_text(target.read_text(encoding="utf-8"), content_type=content_type + "; charset=utf-8")
                return
            if path == "/api/config":
                self.send_json({"roots": [str(root) for root in RUN_ROOTS], "python": PYTHON, "val_py": str(VAL_PY)})
                return
            if path == "/api/runs":
                roots = RUN_ROOTS
                requested = query.get("root", [""])[0]
                if requested:
                    target = Path(requested).expanduser().resolve()
                    if not inside(target, RUN_ROOTS) or not target.is_dir():
                        self.send_json({"error": "root 不在允许范围"}, 400)
                        return
                    roots = [target]
                runs = scan_runs(roots)
                self.send_json({"runs": runs, "groups": build_groups(runs)})
                return
            if path == "/api/results":
                requested = query.get("out", [""])[0]
                if requested:
                    target = Path(requested).expanduser()
                    if not inside(target, RUN_ROOTS):
                        self.send_json({"error": "out 不在允许范围"}, 400)
                        return
                    data = load_results(target)
                else:
                    data = latest_results(RUN_ROOTS)
                if data is None:
                    self.send_json({"error": "没有找到 summary.json"}, 404)
                else:
                    self.send_json(data)
                return
            if path == "/api/val/jobs":
                with JOBS_LOCK:
                    jobs = [public_job(job, include_log=False) for job in JOBS.values()]
                self.send_json({"jobs": sorted(jobs, key=lambda item: item.get("created") or "", reverse=True)})
                return
            if path.startswith("/api/val/jobs/"):
                job_id = path.rsplit("/", 1)[-1]
                with JOBS_LOCK:
                    job = JOBS.get(job_id)
                if not job:
                    self.send_json({"error": "job 不存在"}, 404)
                else:
                    self.send_json(public_job(job))
                return
            if path == "/files":
                requested = query.get("path", [""])[0]
                self.send_file(requested)
                return
            if path == "/api/preflight" or path == "/api/val/preflight":
                self.send_json({"error": "请使用 POST /api/val/preflight"}, 405)
                return
            self.send_error(404)
        except Exception as exc:
            self.send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}") if length else {}
            if not isinstance(payload, dict):
                raise ValueError("JSON body 必须是对象")
            if path == "/api/val/preflight":
                self.send_json(run_preflight(payload))
                return
            if path == "/api/val/jobs":
                self.send_json(start_job(payload))
                return
            if path.startswith("/api/val/jobs/") and path.endswith("/cancel"):
                job_id = path.split("/")[-2]
                job = cancel_job(job_id)
                if job is None:
                    self.send_json({"error": "job 不存在"}, 404)
                else:
                    self.send_json(job)
                return
            self.send_json({"error": "not found"}, 404)
        except ValueError as exc:
            self.send_json({"error": str(exc)}, 400)
        except Exception as exc:
            self.send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)


def main():
    global RUN_ROOTS, PYTHON
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", default=[], help="扫描 run/结果的根目录，可重复")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--python", default=sys.executable, help="运行 val.py 的 Python")
    args = parser.parse_args()
    roots = [Path(item).expanduser().resolve() for item in args.root] or [Path.cwd().resolve()]
    for root in roots:
        if not root.is_dir():
            parser.error(f"root 不存在: {root}")
    RUN_ROOTS = roots
    PYTHON = args.python
    if not (WEB_DIR / "index.html").is_file():
        parser.error(f"缺少页面文件: {WEB_DIR / 'index.html'}")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Val UI: http://{args.host}:{args.port}/")
    print("roots:")
    for root in RUN_ROOTS:
        print(f"  {root}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
