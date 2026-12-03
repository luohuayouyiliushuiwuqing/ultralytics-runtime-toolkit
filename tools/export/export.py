#!/usr/bin/env python3
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Export Ultralytics checkpoints to deployment formats (schema export/v1).

Subcommands:
  run CONFIG.yaml [--dry-run]   export every model to every configured format
  report ROOT [ROOT ...]        markdown table of recorded export runs

This tool only exports existing .pt weights. Training lives under tools/training and
validation under tools/val; neither is imported here.

Examples:
  python tools/export/export.py run tools/export/configs/xxx-export.yaml --dry-run
  python tools/export/export.py report /data/export-runs -o export-report.md --csv export-report.csv
"""

import argparse
import csv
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
    ckpt_fingerprint,
    environment_fingerprint,
    load_yaml,
    now,
    resolve_path,
    sha256_file,
    write_json,
    yolo_bin,
)

TASKS = {"detect", "segment", "classify", "pose", "obb"}
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
EXPORT_SCHEMA = "export/v1"
EXPORT_CONTROL_KEYS = {"model", "format", "task", "project", "name", "exist_ok", "save_dir"}


def _default_model_name(path):
    path = Path(path)
    if path.parent.name == "weights" and path.parent.parent.name:
        return path.parent.parent.name
    return path.stem


def _normalize_models(value, base):
    """Accept a list of {name, path} entries or a {name: path} mapping."""
    if isinstance(value, dict):
        items = [{"name": str(name), "path": path} for name, path in value.items()]
    elif isinstance(value, list):
        items = []
        for item in value:
            if isinstance(item, str):
                items.append({"path": item})
            elif isinstance(item, dict):
                items.append(dict(item))
            else:
                sys.exit("ERROR: `models` entries must be a path string or a mapping with name/path")
    else:
        sys.exit("ERROR: `models` must be a list or a mapping")
    if not items:
        sys.exit("ERROR: `models` is empty")

    normalized, seen = [], set()
    for item in items:
        if not item.get("path"):
            sys.exit("ERROR: every `models` entry needs a `path`")
        path = resolve_path(base, item["path"])
        if path.suffix.lower() != ".pt":
            sys.exit(f"ERROR: export only supports .pt checkpoints, got {path}")
        if not path.is_file():
            sys.exit(f"ERROR: model checkpoint not found: {path}")
        name = str(item.get("name") or _default_model_name(path))
        if not ID_RE.match(name):
            sys.exit(f"ERROR: invalid model name `{name}`; use [A-Za-z0-9][A-Za-z0-9._-]*")
        if name in seen:
            sys.exit(f"ERROR: duplicate model name `{name}`")
        seen.add(name)
        normalized.append({"name": name, "path": str(path), "notes": item.get("notes") or ""})
    return normalized


def _normalize_formats(value):
    """Accept [onnx, ...], [{format: onnx, ...}, ...] or {onnx: {args}}."""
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


def build_export_manifest(conf, conf_path):
    """Validate an export/v1 config and fingerprint every checkpoint."""
    conf_path = Path(conf_path).resolve()
    for key in ("id", "models", "formats"):
        if not conf.get(key):
            sys.exit(f"ERROR: {conf_path} missing required key `{key}`")
    run_id = str(conf["id"])
    if not ID_RE.match(run_id):
        sys.exit(f"ERROR: invalid id `{run_id}`; use [A-Za-z0-9][A-Za-z0-9._-]*")
    task = str(conf.get("task") or "detect").lower()
    if task not in TASKS:
        sys.exit(f"ERROR: unsupported task `{task}`; expected one of {sorted(TASKS)}")

    base = conf_path.parent
    project = resolve_path(base, conf.get("project") or "/data/export-runs")
    models = _normalize_models(conf["models"], base)
    model_entries = []
    for model in models:
        fp = ckpt_fingerprint(Path(model["path"]))
        model_entries.append(
            {
                "name": model["name"],
                "path": model["path"],
                "notes": model["notes"],
                "sha256": fp["sha256"],
                "params": fp["params"],
                "conv_act_counts": fp["conv_act_counts"],
                "embedded_nc": fp.get("embedded_nc"),
            }
        )

    shared = conf.get("export") or {}
    if not isinstance(shared, dict):
        sys.exit("ERROR: `export` must be a YAML mapping")
    formats = []
    for spec in _normalize_formats(conf["formats"]):
        args = _merged_args(shared, spec["args"], f"formats.{spec['format']}")
        formats.append({"format": spec["format"], "args": args})

    return {
        "schema": EXPORT_SCHEMA,
        "id": run_id,
        "task": task,
        "status": "running",
        "created_at": now(),
        "finished_at": None,
        "project": str(project),
        "config": str(conf_path),
        "config_sha256": sha256_file(conf_path),
        "environment": environment_fingerprint(),
        "models": model_entries,
        "export_args": dict(shared),
        "formats": formats,
        "exports": [],
        "checks": {},
        "comparison": None,
        "warnings": [],
        "notes": conf.get("notes") or "",
    }


def copy_export_provenance(manifest, run_dir, conf_path):
    """Freeze the export config beside the manifest."""
    run_dir = Path(run_dir)
    prov = run_dir / "provenance"
    prov.mkdir(parents=True, exist_ok=True)
    conf_src = Path(conf_path).resolve()
    conf_dst = prov / "export.yaml"
    if conf_src != conf_dst.resolve():
        shutil.copy2(conf_src, conf_dst)
    write_json(prov / "manifest.json", manifest)


def _build_exports(manifest):
    exports = []
    for model in manifest["models"]:
        for fmt in manifest["formats"]:
            exports.append(
                {
                    "model": model["name"],
                    "format": fmt["format"],
                    "source_path": model["path"],
                    "source_sha256": model["sha256"],
                    "args": dict(fmt["args"]),
                    "status": "pending",
                    "artifact": None,
                    "artifact_kind": None,
                    "artifact_size": None,
                    "artifact_sha256": None,
                    "artifact_files": None,
                    "duration_s": None,
                    "log": None,
                    "command": None,
                    "ultralytics_command": None,
                    "error": None,
                    "traceback": None,
                }
            )
    manifest["exports"] = exports
    return exports


def _ultralytics_command(manifest, entry):
    argv = [
        yolo_bin(),
        manifest["task"],
        "export",
        f"model={entry['source_path']}",
        f"format={entry['format']}",
    ]
    argv += [f"{key}={_fmt(value)}" for key, value in entry["args"].items()]
    return argv


def _summary(manifest, run_dir):
    return {
        "id": manifest["id"],
        "run_dir": str(run_dir),
        "task": manifest["task"],
        "project": manifest["project"],
        "export_args": manifest["export_args"],
        "formats": manifest["formats"],
        "models": [
            {
                "name": model["name"],
                "path": model["path"],
                "sha256": model["sha256"][:12],
                "params": model["params"],
                "conv_act_counts": model["conv_act_counts"],
            }
            for model in manifest["models"]
        ],
        "exports": [
            {
                "model": entry["model"],
                "format": entry["format"],
                "args": entry["args"],
                "ultralytics_command": " ".join(entry["ultralytics_command"]),
            }
            for entry in manifest["exports"]
        ],
        "warnings": manifest.get("warnings") or [],
    }


def _size_mb(value):
    return f"{value / 1e6:.2f}" if isinstance(value, (int, float)) else "-"


def _export_table_rows(manifest, include_run=False):
    rows = []
    models = {model["name"]: model for model in manifest.get("models") or []}
    for entry in manifest.get("exports") or []:
        model = models.get(entry.get("model"), {})
        row = {
            "model": entry.get("model", "?"),
            "format": entry.get("format", "?"),
            "status": entry.get("status", "?"),
            "params": model.get("params", ""),
            "act": "/".join(f"{k}:{v}" for k, v in (model.get("conv_act_counts") or {}).items()),
            "source_sha256": (entry.get("source_sha256") or "")[:8],
            "artifact": Path(entry["artifact"]).name if entry.get("artifact") else "-",
            "kind": entry.get("artifact_kind") or "-",
            "size_mb": _size_mb(entry.get("artifact_size")),
            "artifact_sha256": (entry.get("artifact_sha256") or "")[:8],
            "time_s": f"{entry['duration_s']:.2f}" if isinstance(entry.get("duration_s"), (int, float)) else "-",
            "error": (entry.get("error") or "")[:120],
        }
        if include_run:
            row = {"run": manifest.get("id", "?"), **row}
        rows.append(row)
    return rows


def _cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def _export_markdown(rows, include_run=False):
    headers = (["run"] if include_run else []) + [
        "model",
        "format",
        "status",
        "params",
        "act",
        "source_sha256",
        "artifact",
        "kind",
        "size_mb",
        "artifact_sha256",
        "time_s",
        "error",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(row[key]) for key in headers) + " |")
    return "\n".join(lines)


def _write_comparison(manifest, run_dir):
    run_dir = Path(run_dir)
    rows = _export_table_rows(manifest)
    md_path = run_dir / "comparison.md"
    csv_path = run_dir / "comparison.csv"
    md_path.write_text(_export_markdown(rows) + "\n", encoding="utf-8")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    return {"markdown": str(md_path), "csv": str(csv_path)}


def cmd_export(args):
    conf_path = Path(args.conf).expanduser().resolve()
    if not conf_path.is_file():
        sys.exit(f"ERROR: config not found: {conf_path}")
    conf = load_yaml(conf_path)
    if not isinstance(conf, dict):
        sys.exit(f"ERROR: config must be a YAML mapping: {conf_path}")
    manifest = build_export_manifest(conf, conf_path)
    run_dir = Path(manifest["project"]) / manifest["id"]
    exports = _build_exports(manifest)
    for entry in exports:
        entry["ultralytics_command"] = _ultralytics_command(manifest, entry)

    if any((run_dir / name).exists() for name in ("provenance", "artifacts", "logs", "comparison.md")):
        sys.exit(f"ERROR: export dir already holds a run, refusing to overwrite: {run_dir}")
    if args.dry_run:
        print(json.dumps(_summary(manifest, run_dir), indent=2, ensure_ascii=False))
        return

    (run_dir / "provenance" / "workers").mkdir(parents=True, exist_ok=True)
    (run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "provenance" / "manifest.json"
    copy_export_provenance(manifest, run_dir, conf_path)

    for entry in exports:
        stem = f"{entry['model']}__{entry['format']}"
        job_path = run_dir / "provenance" / "workers" / f"{stem}.job.json"
        result_path = run_dir / "provenance" / "workers" / f"{stem}.result.json"
        log_path = run_dir / "logs" / f"{stem}.log"
        artifact_dir = run_dir / "artifacts" / entry["model"] / entry["format"]
        job = {
            "model": entry["source_path"],
            "task": manifest["task"],
            "format": entry["format"],
            "args": entry["args"],
            "out": str(result_path),
            "artifact_dir": str(artifact_dir),
        }
        write_json(job_path, job)

        entry["status"] = "running"
        entry["log"] = str(log_path)
        entry["command"] = [sys.executable, str(Path(__file__).resolve()), "_one", str(job_path)]
        write_json(manifest_path, manifest)

        with open(log_path, "ab") as log:
            log.write(("$ " + " ".join(entry["command"]) + "\n").encode())
            log.flush()
            try:
                proc = subprocess.run(entry["command"], check=False, stdout=log, stderr=subprocess.STDOUT)
                code = proc.returncode
            except OSError as exc:
                log.write(f"ERROR: {exc}\n".encode())
                code = 127

        payload = None
        if result_path.is_file():
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                payload = None
        if payload is None:
            entry["status"] = "failed"
            entry["error"] = f"worker exited {code} without a valid result"
        elif code == 0 and payload.get("status") == "ok":
            entry["status"] = "ok"
            entry["artifact"] = payload.get("artifact")
            entry["artifact_kind"] = payload.get("kind")
            entry["artifact_size"] = payload.get("size")
            entry["artifact_sha256"] = payload.get("sha256")
            entry["artifact_files"] = payload.get("files")
            entry["duration_s"] = payload.get("duration_s")
            entry["error"] = None
        else:
            entry["status"] = "failed"
            entry["error"] = payload.get("error") or f"worker exited {code}"
            if payload.get("traceback"):
                entry["traceback"] = payload["traceback"]
        write_json(manifest_path, manifest)

    ok = sum(1 for entry in exports if entry["status"] == "ok")
    failed = len(exports) - ok
    manifest["status"] = "completed" if failed == 0 else ("partial" if ok else "failed")
    manifest["finished_at"] = now()
    manifest["checks"] = {
        "models": len(manifest["models"]),
        "formats": len(manifest["formats"]),
        "artifacts_total": len(exports),
        "artifacts_ok": ok,
        "artifacts_failed": failed,
    }
    manifest["comparison"] = _write_comparison(manifest, run_dir)
    write_json(manifest_path, manifest)

    print(_export_markdown(_export_table_rows(manifest)))
    print(
        json.dumps(
            {
                "id": manifest["id"],
                "run_dir": str(run_dir),
                "status": manifest["status"],
                "checks": manifest["checks"],
                "manifest": str(manifest_path),
                "comparison": manifest["comparison"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    sys.exit(0 if manifest["status"] == "completed" else 1)


def cmd_export_worker(args):
    """One isolated export process; writes artifact metadata JSON for the orchestrator."""
    job_path = Path(args.job).resolve()
    job = json.loads(job_path.read_text(encoding="utf-8"))
    out = Path(job["out"])
    artifact_dir = Path(job["artifact_dir"])
    artifact_dir.parent.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix=f".export-{job['format']}-", dir=artifact_dir.parent))
    try:
        from ultralytics import YOLO

        source = Path(job["model"])
        local_model = workdir / source.name
        shutil.copy2(source, local_model)
        started = time.monotonic()
        exported = Path(YOLO(str(local_model), task=job["task"]).export(format=job["format"], **job["args"]))
        duration_s = time.monotonic() - started
        if not exported.exists():
            raise RuntimeError(f"export did not produce an artifact: {exported}")

        artifact_dir.mkdir(parents=True, exist_ok=True)
        target = artifact_dir / exported.name
        if target.exists():
            raise RuntimeError(f"artifact already exists: {target}")
        shutil.move(str(exported), str(target))
        info = artifact_fingerprint(target)
        payload = {"status": "ok", "artifact": str(target), **info, "duration_s": round(duration_s, 3)}
    except Exception as exc:
        payload = {
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-4000:],
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    write_json(out, payload)
    sys.exit(0 if payload["status"] == "ok" else 1)


def cmd_export_report(args):
    manifests = []
    for root in args.roots:
        for path in sorted(Path(root).expanduser().resolve().rglob("provenance/manifest.json")):
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if manifest.get("schema") == EXPORT_SCHEMA:
                manifests.append(manifest)
    if not manifests:
        sys.exit(f"no {EXPORT_SCHEMA} manifest found under: {', '.join(args.roots)}")

    rows = []
    for manifest in sorted(manifests, key=lambda x: (x.get("created_at") or "", x.get("id") or "")):
        rows += _export_table_rows(manifest, include_run=True)
    out = _export_markdown(rows, include_run=True)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out + "\n", encoding="utf-8")
    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
            writer.writeheader()
            writer.writerows(rows)
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="export multiple checkpoints to multiple formats")
    p.add_argument("conf")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("report", help="markdown table of recorded export runs")
    p.add_argument("roots", nargs="+")
    p.add_argument("-o", "--out")
    p.add_argument("--csv")
    p.set_defaults(func=cmd_export_report)

    p = sub.add_parser("_one", help="internal one-model one-format export worker")
    p.add_argument("job")
    p.set_defaults(func=cmd_export_worker)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
