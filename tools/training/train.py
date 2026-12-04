#!/usr/bin/env python3
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Train an Ultralytics model and record reproducible provenance (schema train/v1).

Subcommands:
  run CONFIG.yaml [--dry-run]   validate inputs, train, write provenance
  verify RUN_DIR                re-check saved weights and the frozen data copy
  report ROOT [ROOT ...]        markdown table of recorded training runs
  backfill RUN_DIR              build provenance for an existing run directory

Multi-model validation lives in tools/val/val.py. This tool records single training runs only;
it does not manage experiments or ablations.
"""

import argparse
import contextlib
import csv
import datetime
import hashlib
import io
import json
import math
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from run_tags import (
    build_tags,
    git_fingerprint,
    package_versions,
    project_git_fingerprint,
    ultralytics_git_fingerprint,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".dng"}
TASKS = {"detect", "segment", "classify", "pose", "obb"}
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
CONTROL_KEYS = {"model", "data", "pretrained"}
PRIMARY_METRICS = (
    "metrics/mAP50-95(B)",
    "metrics/mAP50-95(M)",
    "metrics/mAP50-95(P)",
    "metrics/mAP50-95(OBB)",
    "metrics/mAP50(B)",
    "metrics/mAP50(M)",
    "metrics/mAP50(P)",
    "metrics/mAP50(OBB)",
    "metrics/accuracy_top1",
    "fitness",
)
SCHEMA = "train/v1"
COMPARISON_KEYS = ("imgsz", "epochs", "batch", "seed", "optimizer", "lr0", "device", "workers", "fraction")


def sha256_file(path, chunk=1 << 20):
    """Return the sha256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_lines(paths, root):
    """Hash sorted relative paths so a split fingerprint is order-independent."""
    h = hashlib.sha256()
    for p in sorted(_relpath(p, root) for p in paths):
        h.update(p.encode() + b"\n")
    return h.hexdigest()


def sha256_json(obj):
    """Hash a JSON-serialisable object canonically."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _relpath(path, root):
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(path).resolve().as_posix()


def sha256_label_contents(paths, root):
    """Hash label paths plus contents so annotation edits change the split fingerprint."""
    h = hashlib.sha256()
    for path in sorted(paths, key=lambda p: _relpath(p, root)):
        h.update(_relpath(path, root).encode() + b"\0")
        h.update(sha256_file(path).encode() + b"\n")
    return h.hexdigest()


def as_bool(value):
    """Parse YAML bools, including quoted 'false'."""
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def load_yaml(path):
    """Load YAML through ultralytics when available, else PyYAML."""
    path = Path(path)
    try:
        from ultralytics.utils import YAML

        return YAML.load(path) or {}
    except ImportError:
        import yaml

        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}


def save_yaml(path, data):
    """Write YAML through ultralytics when available, else PyYAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from ultralytics.utils import YAML

        YAML.save(path, data)
    except ImportError:
        import yaml

        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


@contextlib.contextmanager
def _silent():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def resolve_path(base, value):
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (Path(base) / path).resolve()


def act_counts(model):
    """Count Conv layers by activation class name."""
    counts = {}
    for module in model.modules():
        if type(module).__name__ == "Conv":
            name = type(module.act).__name__
            counts[name] = counts.get(name, 0) + 1
    return counts


def _ckpt_model(path):
    try:
        import torch
    except ImportError as exc:
        sys.exit(f"ERROR: torch is required to read checkpoints: {exc}")

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = ckpt.get("ema") or ckpt.get("model")
    if model is None:
        raise RuntimeError(f"no model/ema in checkpoint: {path}")
    return model, ckpt


def ckpt_fingerprint(path):
    """Fingerprint a saved checkpoint without rebuilding it."""
    model, _ = _ckpt_model(path)
    model = model.float()
    out = {
        "path": str(path),
        "sha256": sha256_file(path),
        "conv_act_counts": act_counts(model),
        "params": int(sum(p.numel() for p in model.parameters())),
    }
    embedded = getattr(model, "yaml", None)
    if isinstance(embedded, dict):
        out["embedded_yaml_sha256"] = sha256_json(embedded)
        out["embedded_activation"] = embedded.get("activation")
        out["embedded_nc"] = embedded.get("nc")
    return out


def yaml_model_fingerprint(model_yaml, nc):
    """Build the network from YAML (never from a checkpoint) and fingerprint it."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        sys.exit(f"ERROR: ultralytics with torch is required to build the model: {exc}")

    model_yaml = Path(model_yaml).resolve()
    build_path = model_yaml
    if nc is not None:
        cfg = load_yaml(model_yaml)
        cfg["nc"] = int(nc)
        with tempfile.TemporaryDirectory() as tmp:
            build_path = Path(tmp) / model_yaml.name
            save_yaml(build_path, cfg)
            with _silent():
                model = YOLO(str(build_path)).model
    else:
        with _silent():
            model = YOLO(str(model_yaml)).model
    return {
        "yaml": str(model_yaml),
        "yaml_sha256": sha256_file(model_yaml),
        "nc_build": nc,
        "layers": len(model.model),
        "conv_act_counts": act_counts(model),
        "params": int(sum(p.numel() for p in model.parameters())),
    }


def model_fingerprint(model_path, n_classes, allow_nc_remap=False, strict=True):
    """Fingerprint the declared model and return (fingerprint, warnings)."""
    model_path = Path(model_path).expanduser().resolve()
    warnings = []
    suffix = model_path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        cfg = load_yaml(model_path)
        declared_nc = cfg.get("nc")
        if not cfg.get("activation"):
            msg = f"{model_path} has no explicit `activation:` entry"
            if strict:
                sys.exit(f"ERROR: {msg}\n  Add `activation: nn.SiLU()` (or the intended activation) to the YAML.")
            warnings.append(msg)
        if declared_nc is None:
            msg = f"{model_path} has no explicit `nc:`; the default head width is not guaranteed to match the dataset"
            if strict:
                sys.exit(f"ERROR: {msg}\n  Add `nc: {n_classes}` to the YAML.")
            warnings.append(msg)
            build_nc = n_classes
        else:
            declared_nc = int(declared_nc)
            mismatch = declared_nc != n_classes
            if mismatch:
                msg = f"model yaml declares nc={declared_nc} but the dataset has {n_classes} classes"
                if strict and not allow_nc_remap:
                    sys.exit(
                        f"ERROR: {msg}\n"
                        f"  Set `nc: {n_classes}` in the YAML, or `allow_nc_remap: true` to record a variant."
                    )
                warnings.append(msg + (" (recorded as variant)" if strict else " (backfill)"))
            build_nc = declared_nc if (mismatch and (allow_nc_remap or not strict)) else n_classes
        fp = yaml_model_fingerprint(model_path, build_nc)
        return {
            "kind": "yaml",
            "path": str(model_path),
            "nc_declared": declared_nc,
            "nc_matches_dataset": declared_nc == n_classes,
            **fp,
        }, warnings

    if suffix == ".pt":
        fp = ckpt_fingerprint(model_path)
        msg = (
            "model is a .pt checkpoint: training rebuilds the net from its embedded yaml. "
            "For custom activations use model: <yaml> + pretrained: <pt>."
        )
        embedded_nc = fp.get("embedded_nc")
        embedded_nc = int(embedded_nc) if embedded_nc is not None else None
        if embedded_nc is not None and embedded_nc != n_classes:
            warnings.append(f"checkpoint embeds nc={embedded_nc} but the dataset has {n_classes} classes")
        return {
            "kind": "pt-checkpoint",
            "nc_declared": embedded_nc,
            "nc_matches_dataset": (embedded_nc == n_classes) if embedded_nc is not None else None,
            **fp,
        }, warnings

    sys.exit(f"ERROR: unsupported model type `{model_path.suffix}`; expected .yaml/.yml/.pt")


def _resolve_split(root, spec):
    if spec is None:
        return []
    if isinstance(spec, str):
        spec = [spec]
    files = []
    for entry in spec:
        p = Path(entry)
        if not p.is_absolute():
            p = root / p
        if p.is_dir():
            files += [f for f in p.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES]
        elif p.is_file() and p.suffix.lower() == ".txt":
            files += [root / line.strip() for line in p.read_text().splitlines() if line.strip()]
        elif p.is_file():
            files.append(p)
    return sorted({f.resolve() for f in files if f.is_file()})


def _label_files(root, split, images):
    """Find label files from the standard layout and from mirror image paths."""
    candidates = set()
    label_root = root / "labels" / split
    if label_root.is_dir():
        candidates.update(f.resolve() for f in label_root.rglob("*.txt"))
    for img in images:
        parts = list(img.parts)
        for i in range(len(parts) - 1, -1, -1):
            if parts[i] == "images":
                candidate = Path(*parts[:i], "labels", *parts[i + 1 :]).with_suffix(".txt")
                if candidate.is_file():
                    candidates.add(candidate.resolve())
                break
    return sorted(candidates)


def dataset_fingerprint(data_yaml, task="detect"):
    """Fingerprint the dataset definition, classes, and per-split file lists."""
    data_yaml = Path(data_yaml).resolve()
    cfg = load_yaml(data_yaml)
    root = Path(str(cfg["path"])).expanduser() if cfg.get("path") else data_yaml.parent
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    else:
        root = root.resolve()

    names = cfg.get("names") or {}
    if isinstance(names, dict):
        classes = {int(k): str(v) for k, v in names.items()}
    elif isinstance(names, list):
        classes = dict(enumerate(map(str, names)))
    else:
        classes = {}
    if not classes and task == "classify" and (root / "train").is_dir():
        classes = {i: p.name for i, p in enumerate(sorted(p for p in (root / "train").iterdir() if p.is_dir()))}

    info = {
        "data_yaml": str(data_yaml),
        "data_yaml_sha256": sha256_file(data_yaml),
        "root": str(root),
        "classes": classes,
        "splits": {},
    }
    for split in ("train", "val", "test"):
        images = _resolve_split(root, cfg.get(split))
        if not images:
            continue
        labels = _label_files(root, split, images)
        n_boxes = 0
        for label in labels:
            with open(label, encoding="utf-8", errors="ignore") as f:
                n_boxes += sum(1 for line in f if line.strip())
        info["splits"][split] = {
            "n_images": len(images),
            "n_labels": len(labels),
            "n_boxes": n_boxes,
            "has_labels": bool(labels),
            "files_sha256": sha256_lines(images, root),
            "labels_content_sha256": sha256_label_contents(labels, root),
        }
    info["split_fingerprint"] = sha256_json(
        {
            k: {"images": v["files_sha256"], "labels": v["labels_content_sha256"]}
            for k, v in info["splits"].items()
        }
    )
    split_manifest = data_yaml.parent / "split_manifest.csv"
    info["split_manifest"] = (
        {"path": str(split_manifest), "sha256": sha256_file(split_manifest)} if split_manifest.is_file() else None
    )
    return info


def _git_info(path):
    try:
        commit = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(path), "status", "--porcelain"], capture_output=True, text=True, check=True
            ).stdout.strip()
        )
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def environment_fingerprint():
    """Record runtime and repository identity."""
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "packages": package_versions()}
    try:
        import torch

        env.update(
            {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "cuda_available": torch.cuda.is_available(),
                "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                "cudnn": torch.backends.cudnn.version(),
            }
        )
    except ImportError:
        env["torch"] = None
    try:
        import ultralytics

        env["ultralytics"] = getattr(ultralytics, "__version__", None)
        package_file = getattr(ultralytics, "__file__", None)
        if package_file:
            repo = Path(package_file).resolve().parent.parent
            env["ultralytics_repo"] = str(repo)
            env["ultralytics_commit"], env["ultralytics_dirty"] = _git_info(repo)
        else:
            env["ultralytics_repo"] = None
            env["ultralytics_commit"] = None
            env["ultralytics_dirty"] = None
    except ImportError:
        env["ultralytics"] = None

    toolkit = Path(__file__).resolve().parents[2]
    env["toolkit_repo"] = str(toolkit)
    env["toolkit_commit"], env["toolkit_dirty"] = _git_info(toolkit)
    return env


def parse_results(results_csv):
    """Read results.csv and keep the best epoch plus all metric columns."""
    rows = []
    metric_keys = []
    with open(results_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        metric_keys = [k for k in (reader.fieldnames or []) if k.startswith("metrics/") or k == "fitness"]
        for row in reader:
            try:
                record = {"epoch": int(float(row["epoch"]))}
            except (KeyError, TypeError, ValueError):
                continue
            for key in metric_keys:
                try:
                    value = float(row[key])
                except (KeyError, TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    record[key] = value
            rows.append(record)
    if not rows:
        return {}
    primary = next((k for k in PRIMARY_METRICS if k in metric_keys), None)
    best = max(rows, key=lambda r: r.get(primary, float("-inf"))) if primary else rows[-1]
    metrics = {k: round(v, 6) for k, v in best.items() if k != "epoch"}
    return {
        "epochs_completed": len({r["epoch"] for r in rows}),
        "best_epoch": best["epoch"],
        "metric_key": primary,
        "metrics": metrics,
    }


def build_pre_manifest(conf, conf_path, strict=True):
    """Validate the config and assemble everything known before training."""
    conf_path = Path(conf_path).resolve()
    for key in ("id", "model", "data"):
        if not conf.get(key):
            sys.exit(f"ERROR: {conf_path} missing required key `{key}`")
    run_id = str(conf["id"])
    if not ID_RE.match(run_id):
        sys.exit(f"ERROR: invalid id `{run_id}`; use [A-Za-z0-9][A-Za-z0-9._-]*")
    task = str(conf.get("task") or "detect").lower()
    if task not in TASKS:
        sys.exit(f"ERROR: unsupported task `{task}`; expected one of {sorted(TASKS)}")

    base = conf_path.parent
    model_path = resolve_path(base, conf["model"])
    data_path = resolve_path(base, conf["data"])
    if not model_path.is_file():
        sys.exit(f"ERROR: model not found: {model_path}")
    if not data_path.is_file():
        sys.exit(f"ERROR: data.yaml not found: {data_path}")
    pretrained_value = conf.get("pretrained")
    pretrained_path = None
    if pretrained_value and str(pretrained_value).lower() not in {"none", "null", "false"}:
        pretrained_path = resolve_path(base, pretrained_value)
        if not pretrained_path.is_file():
            sys.exit(f"ERROR: pretrained weights not found: {pretrained_path}")

    dataset = dataset_fingerprint(data_path, task=task)
    n_classes = len(dataset["classes"])
    if n_classes == 0 and strict:
        sys.exit(f"ERROR: data.yaml has no class names: {data_path}")
    allow_nc_remap = as_bool(conf.get("allow_nc_remap", False))
    model, warnings = model_fingerprint(model_path, n_classes, allow_nc_remap=allow_nc_remap, strict=strict)
    if n_classes == 0:
        warnings.append("data.yaml has no class names; nc consistency cannot be checked")

    if pretrained_path and model["kind"] == "pt-checkpoint":
        msg = "`model` is already a .pt checkpoint; do not also set `pretrained`"
        if strict:
            sys.exit(f"ERROR: {msg}")
        warnings.append(msg)
    pretrained = None
    if pretrained_path:
        source = conf.get("pretrained_source")
        if strict and not source:
            sys.exit("ERROR: `pretrained_source` is required when `pretrained` is set")
        pretrained = {**ckpt_fingerprint(pretrained_path), "source": source or "UNSPECIFIED"}
    if "train" not in dataset["splits"]:
        msg = "data.yaml has no resolvable train split"
        if strict:
            sys.exit(f"ERROR: {msg}: {data_path}")
        warnings.append(msg)
    if "val" not in dataset["splits"]:
        warnings.append("data.yaml has no resolvable val split; metrics may be missing")

    created_at = now()
    started_at = created_at if strict else None
    config_file = conf_path if conf_path.is_file() else None
    git_info = {
        "project": project_git_fingerprint(conf_path),
        "toolkit": git_fingerprint(Path(__file__).resolve().parents[2]),
        "ultralytics": ultralytics_git_fingerprint(),
    }
    return {
        "schema": SCHEMA,
        "id": run_id,
        "task": task,
        "status": "backfilled" if not strict else "running",
        "config": str(config_file) if config_file else None,
        "config_sha256": sha256_file(config_file) if config_file else None,
        "created_at": created_at,
        "started_at": started_at,
        "finished_at": None,
        "duration_seconds": None,
        "git": git_info,
        "allow_nc_remap": allow_nc_remap,
        "model": model,
        "pretrained": pretrained,
        "dataset": dataset,
        "environment": environment_fingerprint(),
        "hparams_requested": dict(conf.get("train") or {}),
        "hparams_resolved": None,
        "comparison": {},
        "command": None,
        "result": None,
        "checkpoints": {},
        "checks": {},
        "warnings": warnings,
        "notes": conf.get("notes") or "",
    }


def post_manifest(manifest, run_dir):
    """Fill resolved params, results, checkpoints, and consistency checks."""
    run_dir = Path(run_dir)
    if manifest.get("started_at"):
        finished_at = now()
        manifest["finished_at"] = finished_at
        try:
            started = datetime.datetime.fromisoformat(str(manifest["started_at"]))
            finished = datetime.datetime.fromisoformat(finished_at)
            manifest["duration_seconds"] = round((finished - started).total_seconds(), 3)
        except ValueError:
            manifest["duration_seconds"] = None
    else:
        manifest.setdefault("finished_at", None)
        manifest.setdefault("duration_seconds", None)
    args_yaml = run_dir / "args.yaml"
    if args_yaml.is_file():
        manifest["hparams_resolved"] = load_yaml(args_yaml)
    results = run_dir / "results.csv"
    if results.is_file():
        manifest["result"] = parse_results(results)

    checkpoints = {}
    for name in ("best", "last"):
        path = run_dir / "weights" / f"{name}.pt"
        if path.is_file():
            fp = ckpt_fingerprint(path)
            fp.pop("path", None)
            checkpoints[name] = fp
    manifest["checkpoints"] = checkpoints

    result = manifest.get("result") or {}
    resolved = manifest.get("hparams_resolved") or {}
    manifest["comparison"] = {key: resolved.get(key) for key in COMPARISON_KEYS if key in resolved}
    if result:
        result["stopped_early"] = result.get("epochs_completed", 0) < int(float(resolved.get("epochs") or 0))

    declared = manifest["model"].get("conv_act_counts") or {}
    saved = checkpoints.get("best") or checkpoints.get("last") or {}
    saved_act = saved.get("conv_act_counts")
    declared_params = manifest["model"].get("params")
    saved_params = saved.get("params")
    prov_data = run_dir / "provenance" / "data.yaml"
    compare_data = prov_data if prov_data.is_file() else Path(manifest["dataset"]["data_yaml"])
    data_matches = sha256_file(compare_data) == manifest["dataset"]["data_yaml_sha256"]
    checks = {
        "declared_activation": declared,
        "saved_activation": saved_act,
        "activation_matches": (saved_act == declared) if saved_act else None,
        "params_declared": declared_params,
        "params_saved": saved_params,
        "params_matches": (saved_params == declared_params) if saved_params else None,
        "data_matches": data_matches,
    }
    checks["structure_matches"] = (
        (
            checks["activation_matches"] is not False
            and checks["params_matches"] is not False
            and checks["data_matches"] is not False
        )
        if saved
        else None
    )
    if checks["params_matches"] is False:
        checks["params_hint"] = (
            "declared yaml and saved weights have different parameter counts; "
            "check that `nc` equals the dataset class count and that no head remap happened"
        )
    manifest["checks"] = checks
    return manifest


def copy_provenance(manifest, run_dir):
    """Copy the frozen inputs and write the manifest atomically enough for inspection."""
    run_dir = Path(run_dir)
    prov = run_dir / "provenance"
    prov.mkdir(parents=True, exist_ok=True)
    model_src = Path(manifest["model"].get("yaml") or manifest["model"]["path"])
    model_dst = prov / ("model.yaml" if model_src.suffix.lower() in {".yaml", ".yml"} else "model.pt")
    data_src = Path(manifest["dataset"]["data_yaml"])
    data_dst = prov / "data.yaml"
    if model_src.resolve() != model_dst.resolve():
        shutil.copy2(model_src, model_dst)
    if data_src.resolve() != data_dst.resolve():
        shutil.copy2(data_src, data_dst)
    write_json(prov / "pretrained.json", manifest.get("pretrained") or {"info": "trained from scratch"})
    write_json(prov / "manifest.json", manifest)
    write_json(prov / "environment.json", manifest.get("environment") or {})
    write_json(prov / "git.json", manifest.get("git") or {})
    write_json(run_dir / "tags.json", build_tags(manifest))


def yolo_bin():
    candidate = Path(sys.executable).with_name("yolo")
    if candidate.is_file():
        return str(candidate)
    return shutil.which("yolo") or "yolo"


def _fmt(value):
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (list, tuple)):
        return ",".join(_fmt(v) for v in value)
    if isinstance(value, (int, float, str)):
        return str(value)
    sys.exit(f"ERROR: unsupported hyperparameter value: {value!r}")


def _build_command(manifest, project, train):
    argv = [
        yolo_bin(),
        manifest["task"],
        "train",
        f"model={manifest['model']['yaml'] if manifest['model']['kind'] == 'yaml' else manifest['model']['path']}",
        f"data={manifest['dataset']['data_yaml']}",
        f"project={project}",
        f"name={manifest['id']}",
    ]
    if manifest.get("pretrained"):
        argv.append(f"pretrained={manifest['pretrained']['path']}")
    # cmd_run pre-creates <project>/<id> to freeze provenance before training and
    # owns the overwrite guard itself; without exist_ok yolo increments the name
    # to <id>-2 and the post-run artifact check fails.
    argv += [f"{k}={_fmt(v)}" for k, v in train.items() if k != "exist_ok"]
    argv.append("exist_ok=True")
    return argv


def _summary(manifest, run_dir):
    return {
        "id": manifest["id"],
        "run_dir": str(run_dir),
        "config": manifest.get("config"),
        "started_at": manifest.get("started_at"),
        "git_project": (manifest.get("git") or {}).get("project"),
        "packages": (manifest.get("environment") or {}).get("packages"),
        "task": manifest["task"],
        "model": {
            "kind": manifest["model"]["kind"],
            "sha256": (manifest["model"].get("yaml_sha256") or manifest["model"].get("sha256", ""))[:12],
            "nc_declared": manifest["model"].get("nc_declared"),
            "nc_build": manifest["model"].get("nc_build"),
            "conv_act_counts": manifest["model"].get("conv_act_counts"),
            "params": manifest["model"].get("params"),
        },
        "pretrained": None
        if not manifest.get("pretrained")
        else {
            "sha256": manifest["pretrained"]["sha256"][:12],
            "conv_act_counts": manifest["pretrained"].get("conv_act_counts"),
            "params": manifest["pretrained"].get("params"),
        },
        "dataset": {
            "data_yaml_sha256": manifest["dataset"]["data_yaml_sha256"][:12],
            "split_fingerprint": manifest["dataset"]["split_fingerprint"][:12],
            "classes": manifest["dataset"]["classes"],
            "splits": manifest["dataset"]["splits"],
        },
        "warnings": manifest.get("warnings") or [],
        "command": " ".join(manifest["command"]),
    }


def cmd_run(args):
    conf_path = Path(args.conf).expanduser().resolve()
    if not conf_path.is_file():
        sys.exit(f"ERROR: config not found: {conf_path}")
    conf = load_yaml(conf_path)
    if not isinstance(conf, dict):
        sys.exit(f"ERROR: config must be a YAML mapping: {conf_path}")
    base = conf_path.parent
    train = dict(conf.get("train") or {})
    project = resolve_path(base, train.pop("project", "/data/runs"))
    run_id = str(conf.get("id") or "")
    if not ID_RE.match(run_id):
        sys.exit(f"ERROR: invalid id `{run_id}`; use [A-Za-z0-9][A-Za-z0-9._-]*")
    name = train.pop("name", run_id)
    if name != run_id:
        sys.exit(f"ERROR: `train.name` must equal `id` ({run_id}); got {name}")
    for key in CONTROL_KEYS:
        if key in train:
            sys.exit(f"ERROR: `train.{key}` is controlled by the tool and must be top-level or omitted")
    conf = dict(conf)
    conf["train"] = train
    run_dir = project / run_id
    if any((run_dir / p).exists() for p in ("results.csv", "args.yaml", "weights")):
        sys.exit(f"ERROR: run dir already holds a run, refusing to overwrite: {run_dir}")

    manifest = build_pre_manifest(conf, conf_path, strict=True)
    command = _build_command(manifest, project, train)
    manifest["command"] = command
    manifest["run_dir"] = str(run_dir)

    if args.dry_run:
        print(json.dumps(_summary(manifest, run_dir), indent=2, ensure_ascii=False))
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    copy_provenance(manifest, run_dir)
    with open(run_dir / "console.log", "ab") as log:
        log.write(("$ " + " ".join(command) + "\n").encode())
        log.flush()
        try:
            proc = subprocess.run(command, check=False, stdout=log, stderr=subprocess.STDOUT)
            code = proc.returncode
        except OSError as exc:
            log.write(f"ERROR: {exc}\n".encode())
            code = 127
    if code != 0:
        manifest = post_manifest(manifest, run_dir)
        manifest["status"] = "failed"
        manifest["exit_code"] = code
        copy_provenance(manifest, run_dir)
        sys.exit(f"ERROR: training failed (exit {code}); see {run_dir / 'console.log'}")

    required = ("results.csv", "args.yaml", "weights/best.pt", "weights/last.pt")
    missing = [p for p in required if not (run_dir / p).is_file()]
    if missing:
        manifest = post_manifest(manifest, run_dir)
        manifest["status"] = "failed"
        manifest["error"] = f"missing artifacts: {', '.join(missing)}"
        copy_provenance(manifest, run_dir)
        sys.exit(f"ERROR: training exited 0 but is missing {', '.join(missing)}; see {run_dir}")

    manifest = post_manifest(manifest, run_dir)
    manifest["status"] = "completed"
    copy_provenance(manifest, run_dir)
    print(
        json.dumps(
            {
                "id": manifest["id"],
                "run_dir": str(run_dir),
                "result": manifest.get("result"),
                "checks": manifest["checks"],
                "manifest": str(run_dir / "provenance" / "manifest.json"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if manifest["checks"].get("structure_matches") is not True:
        print("WARNING: structure check did not pass; see checks in the manifest", file=sys.stderr)


def cmd_verify(args):
    run_dir = Path(args.run_dir).expanduser().resolve()
    manifest_path = run_dir / "provenance" / "manifest.json"
    if not manifest_path.is_file():
        print(f"ERROR: no provenance/manifest.json in {run_dir}", file=sys.stderr)
        sys.exit(4)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"ERROR: invalid manifest {manifest_path}: {exc}", file=sys.stderr)
        sys.exit(4)
    if "model" not in manifest or "dataset" not in manifest:
        print(f"ERROR: manifest is missing model/dataset fields: {manifest_path}", file=sys.stderr)
        sys.exit(4)
    weights = run_dir / "weights" / "best.pt"
    if not weights.is_file():
        print(f"ERROR: no best.pt in {run_dir}", file=sys.stderr)
        sys.exit(4)

    fp = ckpt_fingerprint(weights)
    expected_act = manifest["model"].get("conv_act_counts") or (manifest.get("checks") or {}).get(
        "declared_activation"
    )
    expected_params = manifest["model"].get("params")
    prov_data = run_dir / "provenance" / "data.yaml"
    data_matches = sha256_file(prov_data) == manifest["dataset"]["data_yaml_sha256"] if prov_data.is_file() else False
    activation_matches = fp["conv_act_counts"] == expected_act if expected_act else None
    params_matches = fp["params"] == expected_params if expected_params else None
    print(
        json.dumps(
            {
                "status": manifest.get("status"),
                "weights": str(weights),
                "conv_act_counts": fp["conv_act_counts"],
                "params": fp["params"],
                "expected_activation": expected_act,
                "expected_params": expected_params,
                "activation_matches": activation_matches,
                "params_matches": params_matches,
                "data_matches": data_matches,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if activation_matches is False:
        sys.exit(1)
    if params_matches is False:
        sys.exit(2)
    if data_matches is False:
        sys.exit(3)


def cmd_backfill(args):
    run_dir = Path(args.run_dir).expanduser().resolve()
    args_yaml = run_dir / "args.yaml"
    if not args_yaml.is_file():
        sys.exit(f"ERROR: no args.yaml in {run_dir}")
    hparams = load_yaml(args_yaml)
    if not isinstance(hparams, dict):
        sys.exit(f"ERROR: args.yaml must be a YAML mapping: {args_yaml}")
    if not hparams.get("model"):
        sys.exit(f"ERROR: args.yaml has no model entry: {args_yaml}")
    if not hparams.get("data"):
        sys.exit(f"ERROR: args.yaml has no data entry: {args_yaml}")

    task = str(args.task or hparams.get("task") or "detect").lower()
    if task not in TASKS:
        sys.exit(f"ERROR: unsupported task `{task}`")

    def _abs(value):
        path = Path(str(value)).expanduser()
        return str(path if path.is_absolute() else (Path.cwd() / path).resolve())

    model_arg = _abs(hparams["model"])
    if isinstance(hparams["data"], (list, tuple)):
        sys.exit("ERROR: multi-dataset runs are not supported by backfill")
    data_arg = _abs(hparams["data"])
    pretrained = hparams.get("pretrained")
    pretrained_unknown = str(pretrained).lower() == "true"
    if isinstance(pretrained, bool) or str(pretrained).lower() in {"true", "false"}:
        pretrained = None
    elif pretrained and str(pretrained).lower() not in {"none", "null"}:
        pretrained = _abs(pretrained)
    source = args.pretrained_source
    if not source:
        existing = run_dir / "provenance" / "pretrained.json"
        if existing.is_file():
            try:
                source = json.loads(existing.read_text(encoding="utf-8")).get("source")
            except json.JSONDecodeError:
                source = None
    conf = {
        "id": args.id or run_dir.name,
        "task": task,
        "model": model_arg,
        "data": data_arg,
        "pretrained": pretrained,
        "pretrained_source": source or "UNSPECIFIED",
        "allow_nc_remap": True,
        "notes": "backfilled from args.yaml; hparams_requested is unavailable",
        "train": {},
    }
    manifest = build_pre_manifest(conf, args_yaml, strict=False)
    manifest["status"] = "backfilled"
    manifest["hparams_requested"] = None
    manifest["hparams_resolved"] = hparams
    manifest["warnings"] = list(manifest.get("warnings") or [])
    manifest["warnings"].append("backfilled: model/data structure is inferred from args.yaml and the current dataset")
    if pretrained_unknown:
        manifest["warnings"].append("args.yaml had pretrained=True; the actual initialization weights were not recorded")
    manifest = post_manifest(manifest, run_dir)
    copy_provenance(manifest, run_dir)
    print(
        json.dumps(
            {
                "id": manifest["id"],
                "manifest": str(run_dir / "provenance" / "manifest.json"),
                "model_act": manifest["model"].get("conv_act_counts"),
                "saved_act": (manifest.get("checkpoints") or {}).get("best", {}).get("conv_act_counts"),
                "checks": manifest.get("checks"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


def _metric(manifest, key):
    return (manifest.get("result") or {}).get("metrics", {}).get(key)


def _fmt_metric(value):
    return f"{value:.4f}" if isinstance(value, (int, float)) else "-"


def _first_metric(manifest, keys):
    for key in keys:
        value = _metric(manifest, key)
        if value is not None:
            return value
    return None


def cmd_report(args):
    manifests = []
    for root in args.roots:
        for path in sorted(Path(root).expanduser().resolve().rglob("provenance/manifest.json")):
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if manifest.get("schema") == SCHEMA:
                manifests.append(manifest)
    if not manifests:
        sys.exit(f"no {SCHEMA} manifest found under: {', '.join(args.roots)}")

    lines = [
        "| id | task | status | struct | model | pretrained | split | best/total | early | mAP50-95 | mAP50 | top1 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in sorted(manifests, key=lambda x: (x.get("created_at") or "", x.get("id") or "")):
        checks = m.get("checks") or {}
        sm = checks.get("structure_matches")
        struct = "ok" if sm is True else ("MISMATCH" if sm is False else "?")
        model = (m.get("model") or {}).get("yaml_sha256") or (m.get("model") or {}).get("sha256") or ""
        pre = (m.get("pretrained") or {}).get("sha256") or "scratch"
        result = m.get("result") or {}
        map95 = _fmt_metric(
            _first_metric(
                m,
                ("metrics/mAP50-95(B)", "metrics/mAP50-95(M)", "metrics/mAP50-95(P)", "metrics/mAP50-95(OBB)"),
            )
        )
        map50 = _fmt_metric(
            _first_metric(m, ("metrics/mAP50(B)", "metrics/mAP50(M)", "metrics/mAP50(P)", "metrics/mAP50(OBB)"))
        )
        early = ("yes" if result["stopped_early"] else "no") if "stopped_early" in result else "?"
        lines.append(
            f"| {m.get('id', '?')} | {m.get('task', '?')} | {m.get('status', '?')} | {struct} | "
            f"{model[:8]} | {pre[:8]} | {(m.get('dataset') or {}).get('split_fingerprint', '')[:8]} | "
            f"{result.get('best_epoch', '?')}/{result.get('epochs_completed', '?')} | {early} | "
            f"{map95} | {map50} | {_fmt_metric(_metric(m, 'metrics/accuracy_top1'))} |"
        )
    out = "\n".join(lines)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out + "\n", encoding="utf-8")
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="validate inputs, train, and write provenance")
    p.add_argument("conf")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("verify", help="re-check best.pt and the frozen data copy")
    p.add_argument("run_dir")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("report", help="markdown table of recorded runs")
    p.add_argument("roots", nargs="+")
    p.add_argument("-o", "--out")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("backfill", help="build provenance for an existing run")
    p.add_argument("run_dir")
    p.add_argument("--id")
    p.add_argument("--task")
    p.add_argument("--pretrained-source")
    p.set_defaults(func=cmd_backfill)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
