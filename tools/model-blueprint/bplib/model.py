"""Build Ultralytics models and fingerprint their layers."""

import contextlib
import hashlib
import io
import tempfile
from pathlib import Path

from .yaml_format import jsonable, safe_yaml_name, split_yaml, trailer_of


@contextlib.contextmanager
def _silent():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def reset_default_act():
    """Ultralytics mutates Conv.default_act globally; restore SiLU so YAMLs without `activation:` stay faithful."""
    import torch

    from ultralytics.nn.modules import Conv

    Conv.default_act = torch.nn.SiLU()


def _shape(value):
    import torch

    if isinstance(value, torch.Tensor):
        return list(value.shape)
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, torch.Tensor):
                return _shape(item)
        return None
    return None


def _shapes(value):
    """All tensor shapes in a hook argument (Concat/Detect receive several inputs)."""
    import torch

    if isinstance(value, torch.Tensor):
        return [list(value.shape)]
    if isinstance(value, (list, tuple)):
        found = []
        for item in value:
            found.extend(_shapes(item))
        return found
    return []


def inspect_model(model, imgsz):
    """Forward once and fingerprint every layer of model.model (one per YAML entry)."""
    import torch

    model.eval()
    ins, outs = {}, {}

    def record(index):
        def hook(_module, inputs, output):
            ins[index] = _shapes(inputs)
            outs[index] = _shape(output)

        return hook

    handles = [m.register_forward_hook(record(i)) for i, m in enumerate(model.model)]
    with torch.no_grad():
        model(torch.zeros(1, 3, imgsz, imgsz))
    for handle in handles:
        handle.remove()
    layers = [
        {
            "i": i,
            "type": type(built).__name__,
            "inputs": ins.get(i, []),
            "shape": outs.get(i),
            "params": int(sum(p.numel() for p in built.parameters())),
        }
        for i, built in enumerate(model.model)
    ]
    return layers, int(sum(p.numel() for p in model.parameters()))


def act_counts(model):
    counts = {}
    for m in model.modules():
        if type(m).__name__ in {"Conv", "Conv2", "ConvTranspose"} and hasattr(m, "act"):
            name = type(m.act).__name__
            counts[name] = counts.get(name, 0) + 1
    return counts


def collect(model_yaml, imgsz):
    from ultralytics import YOLO
    from ultralytics.utils import YAML

    model_yaml = Path(model_yaml).resolve()
    text = model_yaml.read_text(encoding="utf-8")
    cfg = YAML.load(model_yaml)
    header, leads, comments, _sections, section_lead = split_yaml(text)
    entries = [(s, e) for s in ("backbone", "head") for e in (cfg.get(s) or [])]

    with _silent():
        reset_default_act()
        model = YOLO(str(model_yaml)).model
    layers, params_total = inspect_model(model, imgsz)

    nodes = []
    for i, (section, entry) in enumerate(entries):
        f, repeat, module, args = entry
        froms = f if isinstance(f, list) else [f]
        built = layers[i] if i < len(layers) else {}
        nodes.append(
            {
                "i": i,
                "section": section,
                "from": [int(x) for x in froms],
                "repeat": int(repeat),
                "module": str(module),
                "args": [jsonable(a) for a in (args if isinstance(args, list) else [args])],
                "comment": comments[i] if i < len(comments) else "",
                "lead": leads[i] if i < len(leads) else [],
                "type": built.get("type"),
                "inputs": built.get("inputs", []),
                "shape": built.get("shape"),
                "params": built.get("params"),
            }
        )

    from ultralytics.nn import modules as nnmods

    catalog = sorted(
        name
        for name in getattr(nnmods, "__all__", [])
        if isinstance(getattr(nnmods, name, None), type) and not name.startswith("_")
    )
    return {
        "source": {
            "path": str(model_yaml),
            "name": model_yaml.name,
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
        },
        "meta": {
            "nc": cfg.get("nc"),
            "activation": cfg.get("activation"),
            "scales": cfg.get("scales"),
            "ch": cfg.get("ch", 3),
            "imgsz": imgsz,
        },
        "header": header,
        "section_lead": section_lead,
        "trailer": trailer_of(text),
        "nodes": nodes,
        "modules": catalog,
        "params_total": params_total,
        "activation_counts": act_counts(model),
    }


def model_from_text(text, name):
    from ultralytics import YOLO

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / safe_yaml_name(name)
        path.write_text(text, encoding="utf-8")
        reset_default_act()
        with _silent():
            return YOLO(str(path)).model


def build_from_yaml_text(text, name, imgsz):
    """Build the net from editor YAML. Keep the original filename so the scale is inferred correctly."""
    import yaml

    model = model_from_text(text, name)
    layers, params_total = inspect_model(model, imgsz)
    cfg = yaml.safe_load(text) or {}
    return {
        "layers": layers,
        "params_total": params_total,
        "activation_counts": act_counts(model),
        "nc": cfg.get("nc"),
    }


def expand_module(text, name, imgsz, index, max_depth=3):
    """Return the child-module tree of model.model[index] with per-child params and output shapes."""
    import torch

    model = model_from_text(text, name)
    if not 0 <= index < len(model.model):
        raise IndexError(f"layer index {index} out of range (0..{len(model.model) - 1})")
    parent = model.model[index]
    model.eval()
    outs = {}
    handles = []
    for sub_name, sub in parent.named_modules():
        if not sub_name or sub_name.split(".")[-1] == "act":
            continue  # ultralytics shares one activation module across all Conv layers
        handles.append(
            sub.register_forward_hook(lambda mod, inp, out, key=sub_name: outs.__setitem__(key, _shape(out)))
        )
    try:
        with torch.no_grad():
            model(torch.zeros(1, 3, imgsz, imgsz))
    finally:
        for handle in handles:
            handle.remove()
    rows = []

    def walk(module, prefix, depth, parent_shape):
        if depth > max_depth:
            return
        for child_name, child in module.named_children():
            path = f"{prefix}.{child_name}" if prefix else child_name
            n_params = int(sum(p.numel() for p in child.parameters()))
            is_act = child_name == "act" and n_params == 0
            act = getattr(child, "act", None)
            shape = parent_shape if is_act else outs.get(path)
            rows.append(
                {
                    "depth": depth,
                    "name": path,
                    "type": type(child).__name__,
                    "act": type(act).__name__ if act is not None else None,
                    "params": n_params,
                    "shape": shape,
                }
            )
            walk(child, path, depth + 1, shape)

    walk(parent, "", 0, None)
    return {
        "index": index,
        "type": type(parent).__name__,
        "params": int(sum(p.numel() for p in parent.parameters())),
        "rows": rows[:200],
        "truncated": len(rows) > 200,
    }


def clamp_imgsz(value, default=640):
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = default
    return max(32, min(2048, int(round(value / 32)) * 32))


def check_model(path, imgsz):
    import torch

    from ultralytics import YOLO

    with _silent():
        reset_default_act()
        model = YOLO(str(path)).model
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, imgsz, imgsz))
    return {
        "yaml": str(path),
        "layers": len(model.model),
        "params": int(sum(p.numel() for p in model.parameters())),
        "activation_counts": act_counts(model),
        "nc": getattr(model, "nc", None),
    }
