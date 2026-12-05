"""Filesystem scanning services. The filesystem stays the source of truth."""

import importlib.util
import json
import shutil
from pathlib import Path


def _load_val_server():
    path = Path(__file__).resolve().parents[2] / "val" / "server.py"
    spec = importlib.util.spec_from_file_location("val_server", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


val_server = _load_val_server()
BLUEPRINT_PY = Path(__file__).resolve().parents[2] / "model-blueprint" / "blueprint.py"
DEFAULT_DIR = ".bp-defaults"
DEFAULT_MODEL = "yolov8.yaml"


def configure(roots, python):
    val_server.RUN_ROOTS = roots
    val_server.PYTHON = python


def scan_runs(roots):
    configure(roots, val_server.PYTHON)
    return val_server.scan_runs(roots)


def build_groups(runs):
    return val_server.build_groups(runs)


def load_results(out):
    configure([Path(out).resolve().parent] if Path(out).is_absolute() else [], val_server.PYTHON)
    return val_server.load_results(Path(out))


def latest_results(roots):
    configure(roots, val_server.PYTHON)
    return val_server.latest_results(roots)


def is_model_yaml(path):
    try:
        with path.open("r", encoding="utf-8", errors="replace") as file:
            for line in file:
                key = line.split("#", 1)[0].strip()
                if key in {"backbone:", "head:"}:
                    return True
    except OSError:
        return False
    return False


def default_model_source():
    try:
        import ultralytics
    except ImportError:
        return None
    path = Path(ultralytics.__file__).resolve().parent / "cfg" / "models" / "v8" / DEFAULT_MODEL
    return path if path.is_file() else None


def ensure_default_model(root):
    target = Path(root) / DEFAULT_DIR / DEFAULT_MODEL
    source = default_model_source()
    if source is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            shutil.copy2(source, target)
    return target if target.is_file() else None


def list_upload_models(root):
    upload_dir = Path(root) / ".bp-uploads"
    if not upload_dir.is_dir():
        return []
    suffixes = {".yaml", ".yml", ".onnx", ".pt"}
    models = []
    for path in sorted(upload_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        if path.suffix.lower() in {".yaml", ".yml"} and not is_model_yaml(path):
            continue
        models.append(
            {
                "path": str(path.resolve()),
                "name": path.name,
                "kind": (
                    "onnx" if path.suffix.lower() == ".onnx"
                    else "pt" if path.suffix.lower() == ".pt"
                    else "yaml"
                ),
                "size": path.stat().st_size,
                "source": "upload",
            }
        )
    return models


def scan_models(roots):
    """Only the default yolov8.yaml plus user-imported files; never scan roots."""
    models = []
    seen = set()
    if roots:
        default = ensure_default_model(roots[0])
        if default is not None:
            seen.add(default.resolve())
            models.append(
                {
                    "path": str(default.resolve()),
                    "name": default.name,
                    "kind": "yaml",
                    "size": default.stat().st_size,
                    "source": "default",
                }
            )
    for root in roots:
        for item in list_upload_models(root):
            path = Path(item["path"])
            if path in seen:
                continue
            seen.add(path)
            models.append(item)
    return sorted(models, key=lambda item: (0 if item.get("source") == "default" else 1, item["name"].lower()))


def scan_exports(roots):
    exports = []
    for run in scan_runs(roots):
        export_dir = Path(run["path"]) / "export"
        if not export_dir.is_dir():
            continue
        for meta_path in sorted(export_dir.glob("*.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                meta = {}
            artifact = meta.get("artifact")
            exports.append(
                {
                    "run": run["id"],
                    "run_path": run["path"],
                    "format": meta.get("format"),
                    "status": meta.get("status"),
                    "artifact": artifact,
                    "artifact_name": Path(str(artifact)).name if artifact else None,
                    "kind": meta.get("kind"),
                    "size": meta.get("size"),
                    "sha256": (meta.get("sha256") or "")[:12],
                    "meta_path": str(meta_path.resolve()),
                    "error": meta.get("error"),
                }
            )
    return sorted(exports, key=lambda item: (item["run"], item.get("format") or ""))


def scan_data(roots):
    datasets = []
    seen = set()
    for root in roots:
        for path in sorted(root.rglob("*.yaml")):
            if path.name.startswith(".") or "_prepared" in path.parts:
                continue
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            datasets.append(
                {
                    "path": str(path.resolve()),
                    "name": str(path.relative_to(root)),
                    "kind": "yaml",
                    "size": path.stat().st_size,
                }
            )
        for path in sorted(root.rglob("images")):
            if not path.is_dir() or "_prepared" in path.parts:
                continue
            parent = path.parent.resolve()
            if parent in seen:
                continue
            seen.add(parent)
            datasets.append(
                {
                    "path": str(parent),
                    "name": str(parent.relative_to(root)),
                    "kind": "directory",
                    "size": sum(file.stat().st_size for file in path.rglob("*") if file.is_file()),
                }
            )
    return sorted(datasets, key=lambda item: item["name"].lower())
