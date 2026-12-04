#!/usr/bin/env python3
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Provenance helpers shared by the standalone export/v2 tool.

These helpers live under tools/export so export has no dependency on training or validation.
"""

import datetime
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def sha256_file(path, chunk=1 << 20):
    """Return the sha256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj):
    """Hash a JSON-serialisable object canonically."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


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


def artifact_fingerprint(path):
    """Fingerprint an exported file or directory tree."""
    path = Path(path)
    if path.is_file():
        return {
            "kind": "file",
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
            "files": 1,
        }
    if path.is_dir():
        h = hashlib.sha256()
        total, files = 0, 0
        for file in sorted(p for p in path.rglob("*") if p.is_file()):
            rel = file.relative_to(path).as_posix()
            h.update(rel.encode() + b"\0")
            h.update(sha256_file(file).encode() + b"\n")
            total += file.stat().st_size
            files += 1
        return {"kind": "dir", "size": total, "sha256": h.hexdigest(), "files": files}
    raise FileNotFoundError(f"exported artifact not found: {path}")


def yolo_bin():
    candidate = Path(sys.executable).with_name("yolo")
    if candidate.is_file():
        return str(candidate)
    return shutil.which("yolo") or "yolo"
