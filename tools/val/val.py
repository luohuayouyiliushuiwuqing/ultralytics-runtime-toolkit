#!/usr/bin/env python3
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Validate models from training run directories and write results back into each run.

Subcommands:
  run CONFIG.yaml [--dry-run]   group runs by dataset and validate each model
  _one JOB.json                 internal one-model validation worker

Validation results go to <run>/val/<profile>/<model>/. Cross-model comparison is
written to the configured `out` directory. Dataset images and labels are never copied.
"""

import argparse
import csv
import json
import math
import re
import subprocess
import sys
import traceback
from pathlib import Path

from provenance import (
    _fmt_metric,
    ckpt_fingerprint,
    environment_fingerprint,
    load_yaml,
    now,
    resolve_path,
    save_yaml,
    sha256_file,
    sha256_json,
    write_json,
)

TASKS = {"detect", "segment", "classify", "pose", "obb"}
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
VAL_SCHEMA = "val/v2"
VAL_CONTROL_KEYS = {"model", "data", "project", "name", "split", "task", "exist_ok", "save_dir", "plots"}
MAP95_KEYS = ("metrics/mAP50-95(B)", "metrics/mAP50-95(M)", "metrics/mAP50-95(P)")
MAP50_KEYS = ("metrics/mAP50(B)", "metrics/mAP50(M)", "metrics/mAP50(P)")
PRECISION_KEYS = ("metrics/precision(B)", "metrics/precision(M)", "metrics/precision(P)")
RECALL_KEYS = ("metrics/recall(B)", "metrics/recall(M)", "metrics/recall(P)")
TASK_METRIC_SUFFIX = {"detect": "B", "segment": "M", "pose": "P", "obb": "B"}


def _safe_name(value):
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._-")
    return name or "run"


def _first_value(mapping, keys):
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return value
    return None


def _task_metric_keys(task, keys):
    suffix = TASK_METRIC_SUFFIX.get(str(task or "").lower())
    if suffix:
        preferred = tuple(key for key in keys if key.endswith(f"({suffix})"))
        if preferred:
            return preferred + tuple(key for key in keys if key not in preferred)
    return keys


def _numeric_dict(values):
    out = {}
    for key, value in dict(values or {}).items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            out[str(key)] = round(number, 6)
    return out


def _names_dict(names):
    if isinstance(names, dict):
        try:
            return {int(key): str(value) for key, value in names.items()}
        except (TypeError, ValueError):
            return {}
    if isinstance(names, list):
        return {index: str(value) for index, value in enumerate(names)}
    return {}


def _load_manifest(run_dir):
    for name in ("provenance/manifest.json", "manifest.json"):
        path = run_dir / name
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8")), path
            except json.JSONDecodeError as exc:
                sys.exit(f"ERROR: invalid manifest {path}: {exc}")
    sys.exit(f"ERROR: training manifest not found under {run_dir}")


def _load_run(path):
    run_dir = Path(path).expanduser().resolve()
    if not run_dir.is_dir():
        sys.exit(f"ERROR: run directory not found: {run_dir}")
    manifest, manifest_path = _load_manifest(run_dir)
    dataset = manifest.get("dataset") or {}
    data_yaml = dataset.get("data_yaml")
    if not data_yaml:
        sys.exit(f"ERROR: run manifest has no dataset.data_yaml: {manifest_path}")
    data_yaml = Path(str(data_yaml)).expanduser()
    if not data_yaml.is_absolute():
        data_yaml = (run_dir / data_yaml).resolve()
    model_path = run_dir / "weights" / "best.pt"
    if not model_path.is_file():
        sys.exit(f"ERROR: run has no weights/best.pt: {run_dir}")
    task = str(manifest.get("task") or "detect").lower()
    if task not in TASKS:
        sys.exit(f"ERROR: unsupported task `{task}` in {manifest_path}")
    name = _safe_name(manifest.get("id") or run_dir.name)
    dataset = dict(dataset)
    dataset["data_yaml"] = str(data_yaml)
    return {
        "run_dir": run_dir,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "name": name,
        "task": task,
        "model_path": str(model_path),
        "dataset": dataset,
        "classes": _names_dict(dataset.get("classes")),
    }


def _group_runs(runs):
    grouped = {}
    for run in runs:
        root = run["dataset"].get("root") or Path(run["dataset"]["data_yaml"]).parent
        key = str(Path(str(root)).expanduser().resolve())
        grouped.setdefault(key, []).append(run)

    groups = []
    for key, items in grouped.items():
        hashes = {run["dataset"].get("data_yaml_sha256") for run in items if run["dataset"].get("data_yaml_sha256")}
        fingerprints = {
            run["dataset"].get("split_fingerprint") for run in items if run["dataset"].get("split_fingerprint")
        }
        if len(fingerprints) > 1:
            sys.exit(f"ERROR: same dataset root has different split fingerprints: {key}")
        tasks = {run["task"] for run in items}
        if len(tasks) > 1:
            sys.exit(f"ERROR: runs in one dataset group have different tasks: {key}")
        classes = next((dict(run["classes"]) for run in items if run["classes"]), {})
        for run in items:
            if run["classes"] and classes and run["classes"] != classes:
                sys.exit(f"ERROR: runs in one dataset group have different classes: {key}")
        names = [run["name"] for run in items]
        if len(names) != len(set(names)):
            sys.exit(f"ERROR: duplicate model names in dataset group `{key}`: {names}")

        digest = sha256_json({"path": key, "data": sorted(hashes), "split": sorted(fingerprints)})
        group_id = _safe_name(f"{Path(key).stem}__{digest[:8]}")
        groups.append(
            {
                "id": group_id,
                "dataset_path": key,
                "data_yaml_sha256": next(iter(hashes), None),
                "split_fingerprint": next(iter(fingerprints), None),
                "classes": classes,
                "task": next(iter(tasks)),
                "runs": items,
            }
        )
    return sorted(groups, key=lambda group: group["id"])


def _runtime_data_config(run, prepared_dir, group_id, write):
    dataset = run["dataset"]
    original = Path(dataset["data_yaml"])
    expected = dataset.get("data_yaml_sha256")
    source = None
    if original.is_file() and (not expected or sha256_file(original) == expected):
        source = original
    else:
        copy = run["run_dir"] / "provenance" / "data.yaml"
        if copy.is_file() and (not expected or sha256_file(copy) == expected):
            source = copy
    if source is None:
        sys.exit(f"ERROR: dataset config and frozen copy are missing or hash-mismatched: {original}")

    cfg = load_yaml(source)
    root = dataset.get("root") or cfg.get("path") or source.parent
    root_path = Path(str(root)).expanduser()
    if not root_path.is_absolute():
        base = original.parent if original.parent.is_dir() else source.parent
        root_path = (base / root_path).resolve()
    else:
        root_path = root_path.resolve()
    cfg["path"] = str(root_path)
    target = Path(prepared_dir) / group_id / "dataset.yaml"
    if write:
        save_yaml(target, cfg)
    return str(target)


def _custom_data_config(val_data, split, group_id, classes, prepared_dir, write):
    val_data = Path(val_data).expanduser().resolve()
    if not val_data.exists():
        sys.exit(f"ERROR: custom validation set not found: {val_data}")
    source_name = val_data.stem if val_data.is_file() else val_data.name
    prepared = Path(prepared_dir) / group_id / f"custom_{_safe_name(source_name)}.yaml"

    if val_data.is_file():
        if val_data.suffix.lower() not in {".yaml", ".yml"}:
            sys.exit(f"ERROR: custom validation config must be .yaml/.yml: {val_data}")
        cfg = load_yaml(val_data)
        if split not in cfg:
            sys.exit(f"ERROR: custom validation config has no `{split}` split: {val_data}")
        if "train" not in cfg:
            cfg["train"] = cfg[split]
        names = _names_dict(cfg.get("names"))
        if not names:
            if not classes:
                sys.exit(f"ERROR: custom validation config has no class names: {val_data}")
            cfg["names"] = classes
        elif classes and names != classes:
            sys.exit(f"ERROR: custom validation classes differ from run dataset classes: {val_data}")
        root = cfg.get("path") or val_data.parent
        root = Path(str(root)).expanduser()
        if not root.is_absolute():
            root = (val_data.parent / root).resolve()
        cfg["path"] = str(root)
        if write:
            save_yaml(prepared, cfg)
        return str(prepared)

    if not val_data.is_dir():
        sys.exit(f"ERROR: custom validation set must be a YAML file or directory: {val_data}")
    images = val_data / "images"
    labels = val_data / "labels"
    if not images.is_dir() or not labels.is_dir():
        sys.exit(f"ERROR: custom validation directory must contain images/ and labels/: {val_data}")
    if not classes:
        sys.exit("ERROR: run dataset has no class names; cannot build custom validation config")
    cfg = {"path": str(val_data), "train": "images", split: "images", "names": classes}
    if write:
        save_yaml(prepared, cfg)
    return str(prepared)


def build_plan(conf, conf_path):
    conf_path = Path(conf_path).resolve()
    base = conf_path.parent
    runs_value = conf.get("runs")
    if isinstance(runs_value, str):
        runs_value = [runs_value]
    if not isinstance(runs_value, list) or not runs_value:
        sys.exit("ERROR: `runs` must be a non-empty list of training run directories")
    runs = [_load_run(resolve_path(base, value)) for value in runs_value]

    mode = str(conf.get("mode") or "dataset").lower()
    if mode not in {"dataset", "custom"}:
        sys.exit("ERROR: `mode` must be `dataset` or `custom`")
    split = str(conf.get("split") or "val").lower()
    if split not in {"train", "val", "test"}:
        sys.exit("ERROR: `split` must be train/val/test")

    out_value = conf.get("out")
    if not out_value:
        sys.exit("ERROR: `out` is required for validation comparison output")
    out = resolve_path(base, out_value)

    val_args = conf.get("val") or {}
    if not isinstance(val_args, dict):
        sys.exit("ERROR: `val` must be a YAML mapping")
    for key in VAL_CONTROL_KEYS:
        if key in val_args:
            sys.exit(f"ERROR: `val.{key}` is controlled by the tool and must be omitted")

    val_data = None
    if mode == "custom":
        if not conf.get("val_data"):
            sys.exit("ERROR: `val_data` is required when mode=custom")
        val_data = resolve_path(base, conf["val_data"])
        default_profile = f"custom-{_safe_name(Path(str(conf['val_data'])).stem or Path(str(conf['val_data'])).name)}"
    else:
        default_profile = f"dataset-{split}"
    profile = str(conf.get("profile") or default_profile)
    if not ID_RE.match(profile):
        sys.exit(f"ERROR: invalid profile `{profile}`; use [A-Za-z0-9][A-Za-z0-9._-]*")

    return {
        "schema": VAL_SCHEMA,
        "id": str(conf.get("id") or profile),
        "mode": mode,
        "split": split,
        "profile": profile,
        "out": str(out),
        "prepared_dir": str(out / "_prepared"),
        "val_data": str(val_data) if val_data else None,
        "val_args": dict(val_args),
        "runs": runs,
        "groups": _group_runs(runs),
        "created_at": now(),
        "notes": conf.get("notes") or "",
    }


def _plan_summary(plan):
    groups = []
    for group in plan["groups"]:
        groups.append(
            {
                "id": group["id"],
                "dataset": group["dataset_path"],
                "data_yaml_sha256": (group["data_yaml_sha256"] or "")[:12],
                "split_fingerprint": (group["split_fingerprint"] or "")[:12],
                "classes": group["classes"],
                "task": group["task"],
                "models": [
                    {
                        "name": run["name"],
                        "run_dir": str(run["run_dir"]),
                        "weights": run["model_path"],
                        "output": str(run["run_dir"] / "val" / plan["profile"] / run["name"]),
                    }
                    for run in group["runs"]
                ],
            }
        )
    return {
        "schema": plan["schema"],
        "id": plan["id"],
        "mode": plan["mode"],
        "split": plan["split"],
        "profile": plan["profile"],
        "out": plan["out"],
        "val_data": plan["val_data"],
        "val_args": plan["val_args"],
        "groups": groups,
    }


def _model_fingerprint(run):
    checkpoints = run["manifest"].get("checkpoints") or {}
    best = checkpoints.get("best") or {}
    model = run["manifest"].get("model") or {}
    return {
        "params": best.get("params", model.get("params")),
        "conv_act_counts": best.get("conv_act_counts") or model.get("conv_act_counts") or {},
        "sha256": best.get("sha256") or model.get("sha256"),
    }


def _table_rows(plan, results, group_id=None):
    rows = []
    for group in plan["groups"]:
        if group_id and group["id"] != group_id:
            continue
        for run in group["runs"]:
            entry = next(
                item for item in results if item["run_dir"] == str(run["run_dir"]) and item["group"] == group["id"]
            )
            metrics = entry.get("metrics") or {}
            speed = entry.get("speed") or {}
            fingerprint = _model_fingerprint(run)
            rows.append(
                {
                    "run": run["run_dir"].name,
                    "model": run["name"],
                    "status": entry["status"],
                    "params": fingerprint["params"] if fingerprint["params"] is not None else "",
                    "act": "/".join(f"{key}:{value}" for key, value in fingerprint["conv_act_counts"].items()),
                    "mAP50-95": _fmt_metric(_first_value(metrics, _task_metric_keys(group["task"], MAP95_KEYS))),
                    "mAP50": _fmt_metric(_first_value(metrics, _task_metric_keys(group["task"], MAP50_KEYS))),
                    "precision": _fmt_metric(_first_value(metrics, _task_metric_keys(group["task"], PRECISION_KEYS))),
                    "recall": _fmt_metric(_first_value(metrics, _task_metric_keys(group["task"], RECALL_KEYS))),
                    "top1": _fmt_metric(metrics.get("metrics/accuracy_top1")),
                    "infer_ms": _fmt_metric(speed.get("inference")),
                    "save_dir": entry.get("save_dir") or "",
                    "error": (entry.get("error") or "")[:120],
                }
            )
    return rows


def _cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def _markdown(rows):
    headers = [
        "run",
        "model",
        "status",
        "params",
        "act",
        "mAP50-95",
        "mAP50",
        "precision",
        "recall",
        "top1",
        "infer_ms",
        "save_dir",
        "error",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(row[key]) for key in headers) + " |")
    return "\n".join(lines)


def _write_comparison(group_out, rows):
    group_out = Path(group_out)
    md_path = group_out / "comparison.md"
    csv_path = group_out / "comparison.csv"
    md_path.write_text(_markdown(rows) + "\n", encoding="utf-8")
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
    plan = build_plan(conf, conf_path)

    prepared_dir = Path(plan["prepared_dir"])
    conflicts = []
    for group in plan["groups"]:
        group_out = Path(plan["out"]) / group["id"]
        if group_out.exists():
            conflicts.append(str(group_out))
        if plan["mode"] == "dataset":
            group["data_config"] = _runtime_data_config(group["runs"][0], prepared_dir, group["id"], write=False)
        else:
            group["data_config"] = _custom_data_config(
                plan["val_data"], plan["split"], group["id"], group["classes"], prepared_dir, write=False
            )
        for run in group["runs"]:
            profile_dir = run["run_dir"] / "val" / plan["profile"]
            if profile_dir.exists():
                conflicts.append(str(profile_dir))
    summary_path = Path(plan["out"]) / "summary.json"
    if summary_path.exists():
        conflicts.append(str(summary_path))
    if conflicts:
        sys.exit("ERROR: validation output already exists, refusing to overwrite:\n  " + "\n  ".join(conflicts))

    if args.dry_run:
        print(json.dumps(_plan_summary(plan), indent=2, ensure_ascii=False))
        return

    Path(plan["out"]).mkdir(parents=True, exist_ok=True)
    for group in plan["groups"]:
        if plan["mode"] == "dataset":
            group["data_config"] = _runtime_data_config(group["runs"][0], prepared_dir, group["id"], write=True)
        else:
            group["data_config"] = _custom_data_config(
                plan["val_data"], plan["split"], group["id"], group["classes"], prepared_dir, write=True
            )

    results = []
    group_summaries = []
    for group in plan["groups"]:
        group_out = Path(plan["out"]) / group["id"]
        group_out.mkdir(parents=True, exist_ok=True)
        write_json(
            group_out / "group.json",
            {
                "schema": plan["schema"],
                "id": group["id"],
                "dataset": group["dataset_path"],
                "data_yaml_sha256": group["data_yaml_sha256"],
                "split_fingerprint": group["split_fingerprint"],
                "classes": group["classes"],
                "task": group["task"],
                "data_config": group["data_config"],
                "split": plan["split"],
                "profile": plan["profile"],
                "val_args": plan["val_args"],
                "runs": [str(run["run_dir"]) for run in group["runs"]],
                "created_at": plan["created_at"],
            },
        )
        for run in group["runs"]:
            profile_dir = run["run_dir"] / "val" / plan["profile"]
            model_dir = profile_dir / run["name"]
            model_dir.mkdir(parents=True, exist_ok=False)
            job_path = model_dir / "job.json"
            result_path = model_dir / "result.json"
            log_path = model_dir / "console.log"
            job = {
                "model": run["model_path"],
                "task": run["task"],
                "data": group["data_config"],
                "split": plan["split"],
                "val": plan["val_args"],
                "out": str(result_path),
                "project": str(profile_dir),
                "name": run["name"],
            }
            write_json(job_path, job)
            command = [sys.executable, str(Path(__file__).resolve()), "_one", str(job_path)]
            entry = {
                "group": group["id"],
                "run_dir": str(run["run_dir"]),
                "model": run["name"],
                "status": "running",
                "metrics": {},
                "speed": {},
                "save_dir": str(model_dir),
                "command": command,
                "error": None,
            }
            with open(log_path, "ab") as log:
                log.write(("$ " + " ".join(command) + "\n").encode())
                log.flush()
                try:
                    proc = subprocess.run(command, check=False, stdout=log, stderr=subprocess.STDOUT)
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
                entry["save_dir"] = payload.get("save_dir") or str(model_dir)
            else:
                entry["status"] = "failed"
                entry["error"] = payload.get("error") or f"worker exited {code}"
                if payload.get("traceback"):
                    write_json(model_dir / "error.json", payload)
            results.append(entry)

        rows = _table_rows(plan, results, group["id"])
        comparison = _write_comparison(group_out, rows)
        write_json(
            group_out / "summary.json",
            {
                "schema": plan["schema"],
                "id": group["id"],
                "dataset": group["dataset_path"],
                "data_config": group["data_config"],
                "profile": plan["profile"],
                "comparison": comparison,
                "models": rows,
            },
        )
        group_summaries.append(
            {
                "id": group["id"],
                "dataset": group["dataset_path"],
                "data_config": group["data_config"],
                "comparison": comparison,
                "models": rows,
            }
        )

    ok = sum(1 for item in results if item["status"] == "ok")
    failed = len(results) - ok
    status = "completed" if failed == 0 else ("partial" if ok else "failed")
    summary = {
        "schema": plan["schema"],
        "id": plan["id"],
        "mode": plan["mode"],
        "split": plan["split"],
        "profile": plan["profile"],
        "out": plan["out"],
        "val_data": plan["val_data"],
        "val_args": plan["val_args"],
        "status": status,
        "models_total": len(results),
        "models_ok": ok,
        "models_failed": failed,
        "groups": group_summaries,
        "created_at": plan["created_at"],
        "finished_at": now(),
    }
    write_json(summary_path, summary)
    print(_markdown(_table_rows(plan, results)))
    print(
        json.dumps(
            {"out": plan["out"], "status": status, "summary": str(summary_path)},
            indent=2,
            ensure_ascii=False,
        )
    )
    sys.exit(0 if status == "completed" else 1)


def cmd_val_worker(args):
    job_path = Path(args.job).resolve()
    job = json.loads(job_path.read_text(encoding="utf-8"))
    out = Path(job["out"])
    project = Path(job["project"])
    save_dir = project / job["name"]
    try:
        from ultralytics import YOLO

        model = YOLO(job["model"], task=job["task"])
        metrics = model.val(
            data=job["data"],
            split=job["split"],
            project=str(project),
            name=job["name"],
            exist_ok=True,
            plots=True,
            **job["val"],
        )
        values = _numeric_dict(getattr(metrics, "results_dict", {}))
        if not values:
            raise RuntimeError("validation returned no metrics")
        speed = _numeric_dict(getattr(metrics, "speed", {}) or {})
        save_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "status": "ok",
            "metrics": values,
            "speed": speed,
            "save_dir": str(save_dir),
            "data": job["data"],
            "split": job["split"],
        }
        write_json(
            save_dir / "metrics.json",
            {
                "schema": VAL_SCHEMA,
                "model": job["model"],
                "data": job["data"],
                "split": job["split"],
                "metrics": values,
                "speed": speed,
                "save_dir": str(save_dir),
            },
        )
        with open(save_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "value"])
            writer.writerows(sorted(values.items()))
            writer.writerows(sorted({f"speed/{key}": value for key, value in speed.items()}.items()))
    except Exception as exc:
        payload = {
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-4000:],
        }
    write_json(out, payload)
    sys.exit(0 if payload["status"] == "ok" else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="group runs by dataset and validate their models")
    p.add_argument("conf")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_val)

    p = sub.add_parser("_one", help="internal one-model validation worker")
    p.add_argument("job")
    p.set_defaults(func=cmd_val_worker)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
