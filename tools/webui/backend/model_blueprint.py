"""Thin bridge to the existing bplib model/ONNX build functions."""

import sys
from pathlib import Path

BP_ROOT = Path(__file__).resolve().parents[2] / "model-blueprint"
if str(BP_ROOT) not in sys.path:
    sys.path.insert(0, str(BP_ROOT))

from bplib import model, onnx_model  # noqa: E402


def is_model_yaml(path):
    return model.__name__ and bool(_is_model_yaml(path))


def _is_model_yaml(path):
    try:
        with path.open("r", encoding="utf-8", errors="replace") as file:
            for line in file:
                key = line.split("#", 1)[0].strip()
                if key in {"backbone:", "head:"}:
                    return True
    except OSError:
        return False
    return False


def collect_path(path, imgsz=640):
    path = Path(path).resolve()
    if path.suffix.lower() == ".onnx":
        return onnx_model.collect_onnx(path)
    return model.collect(path, imgsz)


def recompute(text, name, imgsz=640):
    return model.build_from_yaml_text(text, name, imgsz)


def expand(text, name, imgsz, index, depth=3):
    return model.expand_module(text, name, imgsz, index, depth)
