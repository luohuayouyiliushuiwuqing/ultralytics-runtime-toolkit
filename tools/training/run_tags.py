#!/usr/bin/env python3
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Traceability tags for training runs: package versions, times, and git identity."""

import importlib
import subprocess
from pathlib import Path

PACKAGE_MODULES = {
    "ultralytics": "ultralytics",
    "torch": "torch",
    "torchvision": "torchvision",
    "numpy": "numpy",
    "opencv": "cv2",
    "pillow": "PIL",
    "pyyaml": "yaml",
    "onnx": "onnx",
    "onnxruntime": "onnxruntime",
}


def package_versions():
    """Record versions of the main training dependencies."""
    versions = {}
    for label, module_name in PACKAGE_MODULES.items():
        try:
            module = importlib.import_module(module_name)
            versions[label] = getattr(module, "__version__", None)
        except Exception:
            versions[label] = None
    return versions


def _git_output(path, args):
    try:
        proc = subprocess.run(
            ["git", "-C", str(path), *args], capture_output=True, text=True, check=True
        )
        return proc.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_fingerprint(path):
    """Return commit/tag details for the git repository containing path."""
    repo = _git_output(path, ["rev-parse", "--show-toplevel"])
    if not repo:
        return None
    repo_path = Path(repo).resolve()
    status = _git_output(repo_path, ["status", "--porcelain"])
    tags = _git_output(repo_path, ["tag", "--points-at", "HEAD"])
    return {
        "repo": str(repo_path),
        "commit": _git_output(repo_path, ["rev-parse", "HEAD"]),
        "short_commit": _git_output(repo_path, ["rev-parse", "--short=12", "HEAD"]),
        "branch": _git_output(repo_path, ["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": None if status is None else bool(status),
        "remote": _git_output(repo_path, ["remote", "get-url", "origin"]),
        "describe": _git_output(repo_path, ["describe", "--tags", "--always", "--dirty"]),
        "tags": sorted(tags.splitlines()) if tags else [],
    }


def project_git_fingerprint(conf_path):
    """Find the git repo for the training config, falling back to cwd."""
    conf_path = Path(conf_path).resolve()
    config_base = conf_path.parent if conf_path.is_file() else conf_path
    for base, source in ((config_base, "config"), (Path.cwd(), "cwd")):
        info = git_fingerprint(base)
        if info:
            info["source"] = source
            return info
    return None


def ultralytics_git_fingerprint():
    try:
        import ultralytics
    except ImportError:
        return None
    package_file = getattr(ultralytics, "__file__", None)
    if not package_file:
        return None
    return git_fingerprint(Path(package_file).resolve().parent.parent)


def build_tags(manifest):
    """Build flat, greppable traceability tags for a run."""
    env = manifest.get("environment") or {}
    packages = env.get("packages") or {}
    git = manifest.get("git") or {}
    project = git.get("project") or {}
    toolkit = git.get("toolkit") or {}
    ultra = git.get("ultralytics") or {}
    dataset = manifest.get("dataset") or {}
    model = manifest.get("model") or {}
    checkpoints = manifest.get("checkpoints") or {}
    best = checkpoints.get("best") or {}
    last = checkpoints.get("last") or {}
    return {
        "schema": manifest.get("schema"),
        "kind": "run-tags",
        "run_id": manifest.get("id"),
        "status": manifest.get("status"),
        "config": manifest.get("config"),
        "config_sha256": manifest.get("config_sha256"),
        "created_at": manifest.get("created_at"),
        "started_at": manifest.get("started_at"),
        "finished_at": manifest.get("finished_at"),
        "duration_seconds": manifest.get("duration_seconds"),
        "git_project_repo": project.get("repo"),
        "git_project_commit": project.get("commit"),
        "git_project_short_commit": project.get("short_commit"),
        "git_project_branch": project.get("branch"),
        "git_project_dirty": project.get("dirty"),
        "git_project_describe": project.get("describe"),
        "git_project_tags": project.get("tags") or [],
        "git_toolkit_commit": toolkit.get("commit"),
        "git_ultralytics_commit": ultra.get("commit"),
        "packages": packages,
        "ultralytics_version": packages.get("ultralytics"),
        "torch_version": packages.get("torch"),
        "torchvision_version": packages.get("torchvision"),
        "numpy_version": packages.get("numpy"),
        "opencv_version": packages.get("opencv"),
        "onnx_version": packages.get("onnx"),
        "onnxruntime_version": packages.get("onnxruntime"),
        "python_version": env.get("python"),
        "cuda_version": env.get("cuda"),
        "cudnn_version": env.get("cudnn"),
        "dataset_data_yaml": dataset.get("data_yaml"),
        "dataset_data_yaml_sha256": dataset.get("data_yaml_sha256"),
        "dataset_split_fingerprint": dataset.get("split_fingerprint"),
        "model_sha256": model.get("sha256") or model.get("yaml_sha256"),
        "best_sha256": best.get("sha256"),
        "last_sha256": last.get("sha256"),
    }
