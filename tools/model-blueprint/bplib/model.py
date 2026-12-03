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
    from torch import nn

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

    containers = (nn.ModuleList, nn.Sequential, nn.ModuleDict)

    def iter_tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from iter_tensors(item)

    skip_types = (nn.SiLU, nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.GELU, nn.Sigmoid, nn.Tanh, nn.Hardswish, nn.Identity)
    targets = []

    def collect(mod, prefix, depth, nested):
        for cname, child in mod.named_children():
            path = f"{prefix}.{cname}" if prefix else cname
            if cname == "act" or isinstance(child, skip_types):
                continue
            if isinstance(child, containers):
                collect(child, path, depth + 1, True)
            elif depth == 0 or nested:
                targets.append((path, child))

    collect(parent, "", 0, False)

    pending, calls, records = {}, {}, []
    parent_in, parent_out, seen_store = [], {}, {}
    alive = []

    def note(tensor):
        alive.append(tensor)
        tid = id(tensor)
        try:
            seen_store[tid] = tensor.untyped_storage().data_ptr()
        except Exception:
            seen_store[tid] = None
        return tid

    def pre(mod, args):
        pending.setdefault(id(mod), []).append([note(tensor) for arg in args for tensor in iter_tensors(arg)])

    def post(mod, args, out, path):
        stack = pending.get(id(mod)) or []
        ins = stack.pop() if stack else []
        calls[id(mod)] = calls.get(id(mod), 0) + 1
        act = getattr(mod, "act", None)
        parts = [part for part in path.split(".") if not part.isdigit()]
        records.append(
            {
                "path": path,
                "name": parts[-1] if parts else path,
                "call": calls[id(mod)],
                "type": type(mod).__name__,
                "act": type(act).__name__ if act is not None else None,
                "params": int(sum(p.numel() for p in mod.parameters())),
                "ins": ins,
                "out": out if isinstance(out, torch.Tensor) else None,
                "shape": _shape(out),
            }
        )

    for path, mod in targets:
        handles.append(mod.register_forward_pre_hook(pre))
        handles.append(mod.register_forward_hook(lambda m, a, o, p=path: post(m, a, o, p)))

    def parent_pre(mod, args):
        for tensor in (t for arg in args for t in iter_tensors(arg)):
            parent_in.append(note(tensor))

    def parent_post(mod, args, out):
        parent_out["t"] = out if isinstance(out, torch.Tensor) else None
        parent_out["shape"] = _shape(out)

    handles.append(parent.register_forward_pre_hook(parent_pre))
    handles.append(parent.register_forward_hook(parent_post))

    cat_map = {}
    orig_cat = torch.cat

    def cat_rec(tensors, *args, **kwargs):
        result = orig_cat(tensors, *args, **kwargs)
        if isinstance(result, torch.Tensor):
            alive.append(result)
            cat_map[id(result)] = [note(t) for t in tensors if isinstance(t, torch.Tensor)]
        return result

    torch.cat = cat_rec
    parent.export = True  # CPU SPPF takes a functional pooling shortcut; force the module path for tracing
    try:
        with torch.no_grad():
            model(torch.zeros(1, 3, imgsz, imgsz))
    finally:
        torch.cat = orig_cat
        for handle in handles:
            handle.remove()

    input_tids = set(parent_in)
    input_store = {seen_store[key] for key in parent_in if seen_store.get(key) is not None}
    prod, store_prod = {}, {}
    keep = records[:32]
    truncated_graph = len(records) > 32

    def resolve(tid, depth=0):
        if depth > 8:
            return []
        if tid in input_tids:
            return [-1]
        if tid in prod:
            return [prod[tid]]
        if tid in cat_map:
            found = []
            for src in cat_map[tid]:
                found.extend(resolve(src, depth + 1))
            return found
        key = seen_store.get(tid)
        if key is not None and key in store_prod:
            return [store_prod[key]]
        if key is not None and key in input_store:
            return [-1]
        return []

    graph = []
    for idx, rec in enumerate(keep):
        src = []
        for tid in rec["ins"]:
            src.extend(resolve(tid))
        graph.append(
            {
                "i": idx,
                "name": rec["name"],
                "path": rec["path"],
                "call": rec["call"],
                "type": rec["type"],
                "act": rec["act"],
                "params": rec["params"],
                "shape": rec["shape"],
                "from": sorted({x for x in src if x != idx and -1 <= x < len(keep)}),
            }
        )
        if rec["out"] is not None:
            prod[id(rec["out"])] = idx
            try:
                store_prod[rec["out"].untyped_storage().data_ptr()] = idx
            except Exception:
                pass

    out_tensor = parent_out.get("t")
    output = [x for x in (resolve(id(out_tensor)) if out_tensor is not None else []) if 0 <= x < len(keep)]
    if not output and keep:
        output = [len(keep) - 1]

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
        "graph": {"nodes": graph, "output": output, "truncated": truncated_graph, "total": len(records)},
        "out_shape": parent_out.get("shape"),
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
