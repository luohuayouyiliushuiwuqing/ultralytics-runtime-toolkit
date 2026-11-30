#!/usr/bin/env python3
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Validate multiple Ultralytics checkpoints on one split (schema val/v1).

Subcommands:
  run CONFIG.yaml [--dry-run]   validate every checkpoint on the shared data/split/args
  report ROOT [ROOT ...]        markdown table of recorded multi-model validation runs

This tool only validates existing .pt weights. Training is separate under tools/training
and is not imported here.

Examples:
  python tools/val/val.py run tools/val/configs/xxx-val.yaml --dry-run
  python tools/val/val.py report /data/val-runs -o val-report.md --csv val-report.csv
"""

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

from provenance import (
    _fmt,
    _fmt_metric,
    ckpt_fingerprint,
    dataset_fingerprint,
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

VAL_SCHEMA = "val/v1"
VAL_CONTROL_KEYS = {"model", "data", "project", "name", "split", "task", "exist_ok", "save_dir"}
MAP95_KEYS = (
    "metrics/mAP50-95(B)",
    "metrics/mAP50-95(M)",
    "metrics/mAP50-95(P)",
)
MAP50_KEYS = (
    "metrics/mAP50(B)",
    "metrics/mAP50(M)",
    "metrics/mAP50(P)",
)
PRECISION_KEYS = (
    "metrics/precision(B)",
    "metrics/precision(M)",
    "metrics/precision(P)",
)
RECALL_KEYS = (
    "metrics/recall(B)",
    "metrics/recall(M)",
    "metrics/recall(P)",
)
TASK_METRIC_SUFFIX = {"detect": "B", "segment": "M", "pose": "P", "obb": "B"}


def _first_value(mapping, keys):
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return value
    return None


def _task_metric_keys(task, keys):
    """Prefer the metric suffix that matches the task, then fall back to the rest."""
    suffix = TASK_METRIC_SUFFIX.get(str(task or "").lower())
    if suffix:
        preferred = tuple(key for key in keys if key.endswith(f"({suffix})"))
        if preferred:
            return preferred + tuple(key for key in keys if key not in preferred)
    return keys


def _numeric_dict(values):
    """Convert metric/speed values to finite floats."""
    out = {}
    for key, value in dict(values or {}).items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            out[str(key)] = round(number, 6)
    return out


def _default_val_model_name(path):
    path = Path(path)
    if path.parent.name == "weights" and path.parent.parent.name:
        return path.parent.parent.name
    return path.stem


def _normalize_val_models(value, base):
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
            sys.exit(f"ERROR: validation only supports .pt checkpoints, got {path}")
        if not path.is_file():
            sys.exit(f"ERROR: model checkpoint not found: {path}")
        name = str(item.get("name") or _default_val_model_name(path))
        if not ID_RE.match(name):
            sys.exit(f"ERROR: invalid model name `{name}`; use [A-Za-z0-9][A-Za-z0-9._-]*")
        if name in seen:
            sys.exit(f"ERROR: duplicate model name `{name}`")
        seen.add(name)
        normalized.append({"name": name, "path": str(path), "notes": item.get("notes") or ""})
    return normalized


def build_val_manifest(conf, conf_path):
    """Validate a val/v1 config and fingerprint the shared data plus every checkpoint."""
    conf_path = Path(conf_path).resolve()
    for key in ("id", "data", "models"):
        if not conf.get(key):
            sys.exit(f"ERROR: {conf_path} missing required key `{key}`")
    run_id = str(conf["id"])
    if not ID_RE.match(run_id):
        sys.exit(f"ERROR: invalid id `{run_id}`; use [A-Za-z0-9][A-Za-z0-9._-]*")
    task = str(conf.get("task") or "detect").lower()
    if task not in TASKS:
        sys.exit(f"ERROR: unsupported task `{task}`; expected one of {sorted(TASKS)}")
    split = str(conf.get("split") or "val").lower()
    if split not in {"train", "val", "test"}:
        sys.exit(f"ERROR: unsupported split `{split}`; expected train/val/test")

    base = conf_path.parent
    data_path = resolve_path(base, conf["data"])
    if not data_path.is_file():
        sys.exit(f"ERROR: data.yaml not found: {data_path}")
    dataset = dataset_fingerprint(data_path, task=task)
    if split not in dataset["splits"]:
        sys.exit(f"ERROR: split `{split}` has no resolvable images in {data_path}")

    val_args = conf.get("val") or {}
    if not isinstance(val_args, dict):
        sys.exit("ERROR: `val` must be a YAML mapping")
    for key in VAL_CONTROL_KEYS:
        if key in val_args:
            sys.exit(f"ERROR: `val.{key}` is controlled by the tool and must be omitted")

    project = resolve_path(base, conf.get("project") or "/data/val-runs")
    models = _normalize_val_models(conf["models"], base)
    entries = []
    for model in models:
        fp = ckpt_fingerprint(Path(model["path"]))
        entries.append(
            {
                "name": model["name"],
                "path": model["path"],
                "notes": model["notes"],
                "sha256": fp["sha256"],
                "params": fp["params"],
                "conv_act_counts": fp["conv_act_counts"],
                "embedded_nc": fp.get("embedded_nc"),
                "status": "pending",
                "metrics": None,
                "speed": None,
                "save_dir": None,
                "command": None,
                "ultralytics_command": None,
                "log": None,
                "error": None,
            }
        )
    return {
        "schema": VAL_SCHEMA,
        "id": run_id,
        "task": task,
        "status": "running",
        "created_at": now(),
        "finished_at": None,
        "split": split,
        "project": str(project),
        "config": str(conf_path),
        "config_sha256": sha256_file(conf_path),
        "dataset": dataset,
        "val_args": dict(val_args),
        "environment": environment_fingerprint(),
        "models": entries,
        "checks": {},
        "comparison": None,
        "warnings": [],
        "notes": conf.get("notes") or "",
    }


def copy_val_provenance(manifest, run_dir, conf_path):
    """Freeze the val config and data definition beside the manifest."""
    run_dir = Path(run_dir)
    prov = run_dir / "provenance"
    prov.mkdir(parents=True, exist_ok=True)
    data_src = Path(manifest["dataset"]["data_yaml"])
    data_dst = prov / "data.yaml"
    conf_src = Path(conf_path).resolve()
    conf_dst = prov / "val.yaml"
    if data_src.resolve() != data_dst.resolve():
        shutil.copy2(data_src, data_dst)
    if conf_src != conf_dst.resolve():
        shutil.copy2(conf_src, conf_dst)
    write_json(prov / "manifest.json", manifest)


def _val_model_command(manifest, entry, project):
    argv = [
        yolo_bin(),
        manifest["task"],
        "val",
        f"model={entry['path']}",
        f"data={manifest['dataset']['data_yaml']}",
        f"split={manifest['split']}",
        f"project={project}",
        f"name={entry['name']}",
    ]
    argv += [f"{key}={_fmt(value)}" for key, value in manifest["val_args"].items()]
    return argv


def _val_summary(manifest, run_dir):
    return {
        "id": manifest["id"],
        "run_dir": str(run_dir),
        "task": manifest["task"],
        "split": manifest["split"],
        "dataset": {
            "data_yaml_sha256": manifest["dataset"]["data_yaml_sha256"][:12],
            "split_fingerprint": manifest["dataset"]["split_fingerprint"][:12],
            "splits": manifest["dataset"]["splits"],
        },
        "val": manifest["val_args"],
        "models": [
            {
                "name": entry["name"],
                "path": entry["path"],
                "sha256": entry["sha256"][:12],
                "params": entry["params"],
                "conv_act_counts": entry["conv_act_counts"],
                "ultralytics_command": " ".join(entry["ultralytics_command"]),
            }
            for entry in manifest["models"]
        ],
        "warnings": manifest.get("warnings") or [],
    }


def _val_table_rows(manifest, include_run=False):
    rows = []
    task = manifest.get("task")
    for entry in manifest.get("models") or []:
        metrics = entry.get("metrics") or {}
        speed = entry.get("speed") or {}
        row = {
            "model": entry.get("name", "?"),
            "status": entry.get("status", "?"),
            "sha256": (entry.get("sha256") or "")[:8],
            "params": entry.get("params", ""),
            "act": "/".join(f"{k}:{v}" for k, v in (entry.get("conv_act_counts") or {}).items()),
            "mAP50-95": _fmt_metric(_first_value(metrics, _task_metric_keys(task, MAP95_KEYS))),
            "mAP50": _fmt_metric(_first_value(metrics, _task_metric_keys(task, MAP50_KEYS))),
            "precision": _fmt_metric(_first_value(metrics, _task_metric_keys(task, PRECISION_KEYS))),
            "recall": _fmt_metric(_first_value(metrics, _task_metric_keys(task, RECALL_KEYS))),
            "top1": _fmt_metric(metrics.get("metrics/accuracy_top1")),
            "infer_ms": _fmt_metric(speed.get("inference")),
            "error": (entry.get("error") or "")[:120],
        }
        if include_run:
            row = {"run": manifest.get("id", "?"), **row}
        rows.append(row)
    return rows


def _cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def _val_markdown(rows, include_run=False):
    headers = (["run"] if include_run else []) + [
        "model",
        "status",
        "sha256",
        "params",
        "act",
        "mAP50-95",
        "mAP50",
        "precision",
        "recall",
        "top1",
        "infer_ms",
        "error",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(row[key]) for key in headers) + " |")
    return "\n".join(lines)


def _write_val_comparison(manifest, run_dir):
    run_dir = Path(run_dir)
    rows = _val_table_rows(manifest)
    md_path = run_dir / "comparison.md"
    csv_path = run_dir / "comparison.csv"
    md_path.write_text(_val_markdown(rows) + "\n", encoding="utf-8")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    return {"markdown": str(md_path), "csv": str(csv_path)}


def cmd_val(args):
    conf_path = Path(args.conf).expanduser().resolve()
    if not conf_path.is_file():
        sys.exit(f"ERROR: config not found: {conf_path}")
    conf = load_yaml(conf_path)
    if not isinstance(conf, dict):
        sys.exit(f"ERROR: config must be a YAML mapping: {conf_path}")
    manifest = build_val_manifest(conf, conf_path)
    run_dir = Path(manifest["project"]) / manifest["id"]
    for entry in manifest["models"]:
        entry["ultralytics_command"] = _val_model_command(manifest, entry, run_dir / "models")

    if any((run_dir / p).exists() for p in ("provenance", "models", "logs", "comparison.md")):
        sys.exit(f"ERROR: val dir already holds a run, refusing to overwrite: {run_dir}")
    if args.dry_run:
        print(json.dumps(_val_summary(manifest, run_dir), indent=2, ensure_ascii=False))
        return

    (run_dir / "provenance" / "workers").mkdir(parents=True, exist_ok=True)
    (run_dir / "models").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "provenance" / "manifest.json"
    copy_val_provenance(manifest, run_dir, conf_path)

    for entry in manifest["models"]:
        name = entry["name"]
        job_path = run_dir / "provenance" / "workers" / f"{name}.job.json"
        result_path = run_dir / "provenance" / "workers" / f"{name}.result.json"
        log_path = run_dir / "logs" / f"{name}.log"
        save_dir = run_dir / "models" / name
        val_args = {
            **manifest["val_args"],
            "split": manifest["split"],
            "project": str(run_dir / "models"),
            "name": name,
            "exist_ok": True,
        }
        job = {
            "model": entry["path"],
            "task": manifest["task"],
            "data": manifest["dataset"]["data_yaml"],
            "val": val_args,
            "out": str(result_path),
            "save_dir": str(save_dir),
        }
        write_json(job_path, job)

        entry["status"] = "running"
        entry["log"] = str(log_path)
        entry["save_dir"] = str(save_dir)
        entry["command"] = [sys.executable, str(Path(__file__).resolve()), "_val-one", str(job_path)]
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
            entry["metrics"] = payload.get("metrics") or {}
            entry["speed"] = payload.get("speed") or {}
            entry["save_dir"] = payload.get("save_dir") or entry["save_dir"]
            entry["error"] = None
        else:
            entry["status"] = "failed"
            entry["error"] = payload.get("error") or f"worker exited {code}"
            if payload.get("traceback"):
                entry["traceback"] = payload["traceback"]
        write_json(manifest_path, manifest)

    ok = sum(1 for entry in manifest["models"] if entry["status"] == "ok")
    failed = len(manifest["models"]) - ok
    manifest["status"] = "completed" if failed == 0 else ("partial" if ok else "failed")
    manifest["finished_at"] = now()
    prov_data = run_dir / "provenance" / "data.yaml"
    manifest["checks"] = {
        "data_matches": sha256_file(prov_data) == manifest["dataset"]["data_yaml_sha256"]
        if prov_data.is_file()
        else False,
        "model_count": len(manifest["models"]),
        "models_ok": ok,
        "models_failed": failed,
    }
    manifest["comparison"] = _write_val_comparison(manifest, run_dir)
    write_json(manifest_path, manifest)

    print(_val_markdown(_val_table_rows(manifest)))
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


def cmd_val_worker(args):
    """One isolated validation process; writes metrics JSON for the orchestrator."""
    job_path = Path(args.job).resolve()
    job = json.loads(job_path.read_text(encoding="utf-8"))
    out = Path(job["out"])
    try:
        from ultralytics import YOLO

        model = YOLO(job["model"], task=job["task"])
        metrics = model.val(**job["val"])
        values = _numeric_dict(getattr(metrics, "results_dict", {}))
        if not values:
            raise RuntimeError("validation returned no metrics")
        payload = {
            "status": "ok",
            "metrics": values,
            "speed": _numeric_dict(getattr(metrics, "speed", {}) or {}),
            "save_dir": job.get("save_dir"),
        }
    except Exception as exc:
        payload = {
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-4000:],
        }
    write_json(out, payload)
    sys.exit(0 if payload["status"] == "ok" else 1)


def cmd_val_report(args):
    manifests = []
    for root in args.roots:
        for path in sorted(Path(root).expanduser().resolve().rglob("provenance/manifest.json")):
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if manifest.get("schema") == VAL_SCHEMA:
                manifests.append(manifest)
    if not manifests:
        sys.exit(f"no {VAL_SCHEMA} manifest found under: {', '.join(args.roots)}")

    rows = []
    for manifest in sorted(manifests, key=lambda x: (x.get("created_at") or "", x.get("id") or "")):
        rows += _val_table_rows(manifest, include_run=True)
    out = _val_markdown(rows, include_run=True)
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

    p = sub.add_parser("run", help="validate multiple checkpoints on one dataset split")
    p.add_argument("conf")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_val)

    p = sub.add_parser("report", help="markdown table of recorded multi-model validation runs")
    p.add_argument("roots", nargs="+")
    p.add_argument("-o", "--out")
    p.add_argument("--csv")
    p.set_defaults(func=cmd_val_report)

    p = sub.add_parser("_one", help="internal one-model validation worker")
    p.add_argument("job")
    p.set_defaults(func=cmd_val_worker)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
