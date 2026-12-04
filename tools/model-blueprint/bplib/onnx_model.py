"""Read-only ONNX graph collection, grouped by ultralytics layer scope (`/model.N/...`)."""

import re
from collections import Counter, OrderedDict
from pathlib import Path

SCOPE_RE = re.compile(r"(?:^|/)(model\.\d+)(?:/|$)")


def _dims(value_info):
    shape = []
    for dim in value_info.type.tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            shape.append(int(dim.dim_value))
        else:
            shape.append("?")
    return shape


def _numel(shape):
    total = 1
    for dim in shape:
        total *= int(dim)
    return total


def _probe_shapes(model, shapes, input_names):
    """Run the graph once with onnxruntime (all intermediate tensors as outputs) for exact shapes."""
    try:
        import numpy as np
        import onnxruntime as ort
    except Exception:
        return shapes
    try:
        probe = onnx_model_copy(model)
        existing = {out.name for out in probe.graph.output}
        skip = {init.name for init in probe.graph.initializer} | {item.name for item in probe.graph.input}
        wanted = []
        for value in probe.graph.value_info:
            if value.name not in existing and value.name not in skip:
                probe.graph.output.append(value)
                existing.add(value.name)
                wanted.append(value.name)
        session = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
        feed = {}
        for item in session.get_inputs():
            dims = [dim if isinstance(dim, int) and dim > 0 else 1 for dim in item.shape]
            dtype = np.float32
            if "int64" in item.type:
                dtype = np.int64
            elif "int32" in item.type:
                dtype = np.int32
            elif "bool" in item.type:
                dtype = np.bool_
            feed[item.name] = np.zeros(dims, dtype=dtype)
        outputs = session.run(wanted, feed)
        for name, array in zip(wanted, outputs):
            shapes[name] = list(array.shape)
        for name in input_names:
            if name in feed:
                shapes[name] = list(feed[name].shape)
    except Exception:
        return shapes
    return shapes


def onnx_model_copy(model):
    import onnx

    copy = onnx.ModelProto()
    copy.CopyFrom(model)
    return copy


def collect_onnx(path):
    """Group ONNX nodes by `/model.N` scope and return a blueprint-like payload."""
    import onnx
    from onnx import shape_inference

    model = onnx.load(str(path), load_external_data=False)
    model = shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
    graph = model.graph

    shapes = {}
    for value in list(graph.input) + list(graph.output) + list(graph.value_info):
        shapes[value.name] = _dims(value)

    inits = {}
    for init in graph.initializer:
        inits[init.name] = _numel(init.dims)

    graph_inputs = [name for name in (value.name for value in graph.input) if name not in inits]
    input_set = set(graph_inputs)
    shapes = _probe_shapes(model, shapes, graph_inputs)

    producers = {}
    aliases = {}
    groups = OrderedDict()
    group_of = {}
    group_ops = {}
    group_from = {}
    group_params = {}
    group_inputs = {}
    group_shapes = {}

    def resolve(name):
        for _ in range(50):
            if name not in aliases:
                break
            name = aliases[name]
        return name

    for node in graph.node:
        if node.op_type == "Identity":
            if node.input:
                for out in node.output:
                    aliases[out] = resolve(node.input[0])
            continue
        if node.op_type == "Constant":
            for out in node.output:
                producers[out] = -1
            continue

        found = SCOPE_RE.search(node.name)
        scope = found.group(1) if found else (node.name.split("/")[0] if node.name else "graph")
        if scope not in groups:
            group_of[scope] = len(groups)
            groups[scope] = {"name": scope, "from": set()}
            group_ops[scope] = []
            group_params[scope] = set()
            group_inputs[scope] = []
            group_shapes[scope] = None
        gid = group_of[scope]

        params = set()
        for tensor in node.input:
            tensor = resolve(tensor)
            if not tensor:
                continue
            if tensor in inits:
                params.add(tensor)
                continue
            if tensor in input_set:
                groups[scope]["from"].add(-1)
                if tensor in shapes:
                    group_inputs[scope].append(shapes[tensor])
                continue
            producer = producers.get(tensor)
            if producer is None:
                continue
            if producer == gid:
                continue
            if producer >= 0:
                groups[scope]["from"].add(producer)
            if tensor in shapes:
                group_inputs[scope].append(shapes[tensor])

        group_params[scope].update(params)
        out_shape = shapes.get(node.output[0]) if node.output else None
        group_ops[scope].append(
            {
                "type": node.op_type,
                "name": node.name,
                "shape": out_shape,
                "params": sum(inits[name] for name in params),
            }
        )
        for out in node.output:
            producers[out] = gid
        if out_shape:
            group_shapes[scope] = out_shape

    nodes = []
    for scope, meta in groups.items():
        ops = group_ops[scope]
        types = Counter(op["type"] for op in ops)
        kind = types.most_common(1)[0][0] if types else "ONNX"
        summary = " · ".join(f"{name}×{count}" if count > 1 else name for name, count in types.most_common(2))
        seen_inputs = []
        for shape in group_inputs[scope]:
            if shape and shape not in seen_inputs:
                seen_inputs.append(shape)
        nodes.append(
            {
                "i": group_of[scope],
                "module": scope,
                "type": "ONNX",
                "op_kind": kind,
                "summary": summary,
                "from": sorted(meta["from"]),
                "repeat": 1,
                "args": [summary],
                "comment": "",
                "section": "onnx",
                "shape": group_shapes[scope],
                "inputs": seen_inputs[:4],
                "params": sum(inits[name] for name in group_params[scope]),
                "ops": ops,
                "op_count": len(ops),
            }
        )

    return {
        "kind": "onnx",
        "nodes": nodes,
        "modules": [],
        "params_total": sum(node["params"] for node in nodes),
        "meta": {"nc": None, "imgsz": 0, "activation": ""},
        "graph_meta": {
            "inputs": [{"name": name, "shape": shapes.get(name)} for name in graph_inputs],
            "outputs": [{"name": value.name, "shape": shapes.get(value.name)} for value in graph.output],
            "op_count": len(graph.node),
        },
        "source": {"name": Path(path).name},
    }
