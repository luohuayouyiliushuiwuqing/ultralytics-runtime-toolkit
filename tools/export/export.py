#!/usr/bin/env python3
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Export models from training run directories into each run's export/ directory.

Subcommands:
  run CONFIG.yaml [--dry-run]   export configured formats for every run
  _one JOB.json                 internal one-model one-format export worker

Export outputs are flat: <run>/export/<run>.<ext> for the model and
<run>/export/<run>_<format>.json for its parameters, hashes, and status.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from provenance import (
    _fmt,
    artifact_fingerprint,
    environment_fingerprint,
    load_yaml,
    now,
    resolve_path,
    sha256_file,
    write_json,
)

TASKS = {"detect", "segment", "classify", "pose", "obb"}
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
EXPORT_SCHEMA = "export/v2"
EXPORT_CONTROL_KEYS = {"model", "format", "task", "run", "project", "exist_ok", "save_dir"}


def _safe_name(value):
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._-")
    return name or "run"


def _normalize_formats(value):
    if isinstance(value, dict):
        raw = [(str(name), args) for name, args in value.items()]
    elif isinstance(value, list):
        raw = []
        for item in value:
            if isinstance(item, str):
                raw.append((item, {}))
            elif isinstance(item, dict):
                fmt = item.get("format")
                if not fmt:
                    sys.exit("ERROR: every `formats` entry needs a `format`")
                raw.append((fmt, {key: val for key, val in item.items() if key != "format"}))
            else:
                sys.exit("ERROR: `formats` entries must be a string or a mapping with `format`")
    else:
        sys.exit("ERROR: `formats` must be a list or a mapping")
    if not raw:
        sys.exit("ERROR: `formats` is empty")

    normalized, seen = [], set()
    for fmt, overrides in raw:
        fmt = str(fmt).lower()
        if not ID_RE.match(fmt):
            sys.exit(f"ERROR: invalid format `{fmt}`; use [A-Za-z0-9][A-Za-z0-9._-]*")
        if fmt in seen:
            sys.exit(f"ERROR: duplicate format `{fmt}`")
        if overrides is None:
            overrides = {}
        if not isinstance(overrides, dict):
            sys.exit(f"ERROR: `formats.{fmt}` must be a mapping or null")
        seen.add(fmt)
        normalized.append({"format": fmt, "args": dict(overrides)})
    return normalized


def _check_control_keys(mapping, where):
    for key in EXPORT_CONTROL_KEYS:
        if key in mapping:
            sys.exit(f"ERROR: `{where}.{key}` is controlled by the tool and must be omitted")


def _merged_args(shared, overrides, where):
    if not isinstance(shared, dict):
        sys.exit("ERROR: `export` must be a YAML mapping")
    if not isinstance(overrides, dict):
        sys.exit(f"ERROR: `{where}` must be a mapping or null")
    _check_control_keys(shared, "export")
    _check_control_keys(overrides, where)
    return {**shared, **overrides}


def _load_manifest(run_dir):
    for name in ("provenance/manifest.json", "manifest.json"):
        path = run_dir / name
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                sys.exit(f"ERROR: invalid manifest {path}: {exc}")
    sys.exit(f"ERROR: training manifest not found under {run_dir}")


def _load_run(path, weights_name):
    run_dir = Path(path).expanduser().resolve()
    if not run_dir.is_dir():
        sys.exit(f"ERROR: run directory not found: {run_dir}")
    manifest = _load_manifest(run_dir)
    model_path = run_dir / "weights" / f"{weights_name}.pt"
    if not model_path.is_file():
        sys.exit(f"ERROR: run has no weights/{weights_name}.pt: {run_dir}")
    task = str(manifest.get("task") or "detect").lower()
    if task not in TASKS:
        sys.exit(f"ERROR: unsupported task `{task}` in {run_dir}")
    name = _safe_name(manifest.get("id") or run_dir.name)
    return {
        "run_dir": run_dir,
        "manifest": manifest,
        "name": name,
        "task": task,
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path),
    }


def _existing_export_outputs(base):
    base = Path(base)
    found = [base]
    found.extend(base.parent.glob(f"{base.name}.*"))
    return [path for path in found if path.exists()]


def build_plan(conf, conf_path):
    conf_path = Path(conf_path).resolve()
    base = conf_path.parent
    runs_value = conf.get("runs")
    if isinstance(runs_value, str):
        runs_value = [runs_value]
    if not isinstance(runs_value, list) or not runs_value:
        sys.exit("ERROR: `runs` must be a non-empty list of training run directories")

    weights_name = str(conf.get("weights") or "best").lower()
    if weights_name not in {"best", "last"}:
        sys.exit("ERROR: `weights` must be `best` or `last`")
    runs = [_load_run(resolve_path(base, value), weights_name) for value in runs_value]

    shared = conf.get("export") or {}
    if not isinstance(shared, dict):
        sys.exit("ERROR: `export` must be a YAML mapping")
    formats = []
    for spec in _normalize_formats(conf["formats"]):
        args = _merged_args(shared, spec["args"], f"formats.{spec['format']}")
        formats.append({"format": spec["format"], "args": args})

    jobs = []
    seen_jobs = set()
    for run in runs:
        export_dir = run["run_dir"] / "export"
        for fmt in formats:
            key = (str(run["run_dir"]), fmt["format"])
            if key in seen_jobs:
                sys.exit(f"ERROR: duplicate run/format pair: {key}")
            seen_jobs.add(key)
            artifact_base = export_dir / run["name"]
            meta_base = export_dir / f"{run['name']}_{fmt['format']}"
            jobs.append(
                {
                    "run": str(run["run_dir"]),
                    "run_name": run["name"],
                    "model": run["model_path"],
                    "model_sha256": run["model_sha256"],
                    "task": run["task"],
                    "format": fmt["format"],
                    "args": dict(fmt["args"]),
                    "export_dir": str(export_dir),
                    "artifact_base": str(artifact_base),
                    "meta_base": str(meta_base),
                    "meta": str(meta_base) + ".json",
                }
            )
    return {
        "schema": EXPORT_SCHEMA,
        "weights": weights_name,
        "formats": formats,
        "runs": runs,
        "jobs": jobs,
        "export_args": dict(shared),
        "notes": conf.get("notes") or "",
        "created_at": now(),
    }


def _summary(plan):
    return {
        "schema": plan["schema"],
        "weights": plan["weights"],
        "export_args": plan["export_args"],
        "formats": plan["formats"],
        "jobs": [
            {
                "run": job["run"],
                "model": job["model"],
                "format": job["format"],
                "artifact": f"{job['artifact_base']}.<ext>",
                "meta": job["meta"],
                "args": job["args"],
            }
            for job in plan["jobs"]
        ],
    }


def cmd_export(args):
    conf_path = Path(args.conf).expanduser().resolve()
    if not conf_path.is_file():
        sys.exit(f"ERROR: config not found: {conf_path}")
    conf = load_yaml(conf_path)
    if not isinstance(conf, dict):
        sys.exit(f"ERROR: config must be a YAML mapping: {conf_path}")
    plan = build_plan(conf, conf_path)

    conflicts = []
    for job in plan["jobs"]:
        if Path(job["meta"]).exists():
            conflicts.append(job["meta"])
        if Path(job["meta_base"]).exists():
            conflicts.append(job["meta_base"])
        conflicts.extend(str(path) for path in _existing_export_outputs(job["artifact_base"]))
    if conflicts:
        sys.exit(
            "ERROR: export output already exists, refusing to overwrite:\n  "
            + "\n  ".join(sorted(set(conflicts)))
        )
    if args.dry_run:
        print(json.dumps(_summary(plan), indent=2, ensure_ascii=False))
        return

    results = []
    for job in plan["jobs"]:
        export_dir = Path(job["export_dir"])
        export_dir.mkdir(parents=True, exist_ok=True)
        meta_path = Path(job["meta"])
        with tempfile.NamedTemporaryFile("w", suffix=".job.json", prefix=".tmp-", dir=export_dir, delete=False) as tmp:
            job_path = Path(tmp.name)
            json.dump(job, tmp, ensure_ascii=False)
            tmp.write("\n")
        command = [sys.executable, str(Path(__file__).resolve()), "_one", str(job_path)]
        try:
            proc = subprocess.run(command, check=False)
            code = proc.returncode
        except OSError as exc:
            write_json(
                meta_path,
                {
                    "schema": EXPORT_SCHEMA,
                    "status": "failed",
                    "run": job["run"],
                    "model": job["model"],
                    "format": job["format"],
                    "args": job["args"],
                    "error": f"OSError: {exc}",
                },
            )
            code = 127
        finally:
            try:
                job_path.unlink()
            except FileNotFoundError:
                pass
        meta = None
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = None
        if meta is None:
            results.append(
                {
                    "run": job["run"],
                    "format": job["format"],
                    "status": "failed",
                    "error": f"worker exited {code} without a valid metadata file",
                }
            )
        else:
            meta["status"] = "ok" if code == 0 and meta.get("status") == "ok" else "failed"
            if meta["status"] != "ok" and not meta.get("error"):
                meta["error"] = f"worker exited {code}"
            results.append(meta)

    ok = sum(1 for item in results if item.get("status") == "ok")
    print_markdown = [
        {
            "run": Path(item.get("run", "")).name,
            "format": item.get("format", ""),
            "status": item.get("status", ""),
            "artifact": Path(item["artifact"]).name if item.get("artifact") else "-",
            "kind": item.get("kind", "-"),
            "size_mb": f"{item['size'] / 1e6:.2f}" if isinstance(item.get("size"), (int, float)) else "-",
            "sha256": (item.get("sha256") or "")[:8],
            "error": (item.get("error") or "")[:120],
        }
        for item in results
    ]
    headers = ["run", "format", "status", "artifact", "kind", "size_mb", "sha256", "error"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in print_markdown:
        lines.append("| " + " | ".join(str(row[key]).replace("|", "\\|") for key in headers) + " |")
    print("\n".join(lines))
    status = "completed" if ok == len(results) else "partial" if ok else "failed"
    print(json.dumps({"status": status, "jobs": len(results), "ok": ok}, indent=2))
    sys.exit(0 if ok == len(results) else 1)


def cmd_export_worker(args):
    job_path = Path(args.job).resolve()
    job = json.loads(job_path.read_text(encoding="utf-8"))
    export_dir = Path(job["export_dir"])
    export_dir.mkdir(parents=True, exist_ok=True)
    meta_path = Path(job["meta"])
    workdir = Path(tempfile.mkdtemp(prefix=".tmp-export-", dir=export_dir))
    started = time.monotonic()
    try:
        from ultralytics import YOLO

        source = Path(job["model"])
        local_model = workdir / source.name
        shutil.copy2(source, local_model)
        exported = Path(YOLO(str(local_model), task=job["task"]).export(format=job["format"], **job["args"]))
        duration_s = time.monotonic() - started
        if not exported.exists():
            raise RuntimeError(f"export did not produce an artifact: {exported}")
        artifact_base = Path(job["artifact_base"])
        if exported.is_dir():
            target = Path(job["meta_base"])
        else:
            target = Path(f"{artifact_base}{exported.suffix}")
        if target.exists():
            raise RuntimeError(f"artifact already exists: {target}")
        shutil.move(str(exported), str(target))
        info = artifact_fingerprint(target)
        payload = {
            "schema": EXPORT_SCHEMA,
            "status": "ok",
            "run": job["run"],
            "model": job["model"],
            "model_sha256": job["model_sha256"],
            "format": job["format"],
            "args": job["args"],
            "artifact": str(target),
            "duration_s": round(duration_s, 3),
            "created_at": now(),
            "environment": environment_fingerprint(),
            **info,
        }
    except Exception as exc:
        payload = {
            "schema": EXPORT_SCHEMA,
            "status": "failed",
            "run": job.get("run"),
            "model": job.get("model"),
            "model_sha256": job.get("model_sha256"),
            "format": job.get("format"),
            "args": job.get("args"),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-4000:],
            "created_at": now(),
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    write_json(meta_path, payload)
    sys.exit(0 if payload["status"] == "ok" else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="export every configured run and format")
    p.add_argument("conf")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("_one", help="internal one-model one-format export worker")
    p.add_argument("job")
    p.set_defaults(func=cmd_export_worker)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
