#!/usr/bin/env python3
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Provenance helpers shared by the standalone val/v2 tool.

These helpers live under tools/val so validation has no dependency on tools/training.
"""

import datetime
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".dng"}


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
    env = {"python": sys.version.split()[0], "platform": platform.platform()}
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
            env["ultralytics_commit"], env["ultralytics_dirty"] = None, None
    except ImportError:
        env["ultralytics"] = None

    toolkit = Path(__file__).resolve().parents[2]
    env["toolkit_repo"] = str(toolkit)
    env["toolkit_commit"], env["toolkit_dirty"] = _git_info(toolkit)
    return env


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


def _fmt_metric(value):
    return f"{value:.4f}" if isinstance(value, (int, float)) else "-"


def yolo_bin():
    candidate = Path(sys.executable).with_name("yolo")
    if candidate.is_file():
        return str(candidate)
    return shutil.which("yolo") or "yolo"
