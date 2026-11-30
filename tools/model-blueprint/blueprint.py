#!/usr/bin/env python3
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Render an Ultralytics model YAML as an interactive blueprint.

blueprint.py render MODEL.yaml [-o out.html] [--imgsz 640]   static single-file HTML
blueprint.py check MODEL.yaml        # build with ultralytics, print params/activations
blueprint.py serve [--host 127.0.0.1] [--port 8765] [--root DIR] [--imgsz 640]
"""

import argparse
import contextlib
import hashlib
import html
import io
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import urllib.parse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TEMPLATE = Path(__file__).with_name("blueprint_template.html")
ENTRY_RE = re.compile(r"^\s*-\s*\[")
YAML_SUFFIXES = {".yaml", ".yml"}
DEFAULT_ROOT = Path(__file__).resolve().parents[2]
SKIP_DIRS = {".git", ".idea", "__pycache__", "provenance"}
MAX_BODY = 4 << 20


@contextlib.contextmanager
def _silent():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def split_yaml(text):
    """Header (verbatim) + per-entry raw comments + trailer."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.split("#")[0].strip() in {"backbone:", "head:"})
    header = "\n".join(lines[:start]) + "\n"
    leads, comments, section_of_line = [], [], {}
    section_lead = {}
    current = None
    pending = []
    last_entry = start - 1
    for i in range(start, len(lines)):
        raw = lines[i]
        text_only = raw.strip()
        if not text_only:
            if current is not None:
                pending = pending + [""]
            continue
        if text_only.startswith("#"):
            pending = pending + [raw.rstrip()] if pending else [raw.rstrip()]
            continue
        stripped = raw.split("#")[0].strip()
        if stripped in {"backbone:", "head:"}:
            current = stripped[:-1]
            section_lead[current] = pending
            pending = []
            continue
        if ENTRY_RE.match(raw):
            comment = raw.split("#", 1)[1].strip() if "#" in raw else ""
            leads.append(pending)
            comments.append(comment)
            section_of_line[len(comments) - 1] = current
            pending = []
            last_entry = i
            continue
    trailer = "\n".join(lines[last_entry + 1 :]).strip("\n")
    if trailer:
        trailer += "\n"
    return header, leads, comments, section_of_line, section_lead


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


def inspect_model(model, imgsz):
    """Forward once and fingerprint every layer of model.model (one per YAML entry)."""
    import torch

    model.eval()
    outs = {}
    handles = [
        m.register_forward_hook(lambda mod, inp, out, idx=i: outs.__setitem__(idx, _shape(out)))
        for i, m in enumerate(model.model)
    ]
    with torch.no_grad():
        model(torch.zeros(1, 3, imgsz, imgsz))
    for handle in handles:
        handle.remove()
    layers = [
        {
            "i": i,
            "type": type(built).__name__,
            "shape": outs.get(i),
            "params": int(sum(p.numel() for p in built.parameters())),
        }
        for i, built in enumerate(model.model)
    ]
    return layers, int(sum(p.numel() for p in model.parameters()))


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
                "args": [_jsonable(a) for a in (args if isinstance(args, list) else [args])],
                "comment": comments[i] if i < len(comments) else "",
                "lead": leads[i] if i < len(leads) else [],
                "type": built.get("type"),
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


def _safe_yaml_name(name):
    safe = Path(str(name or "model.yaml")).name
    if Path(safe).suffix.lower() not in YAML_SUFFIXES:
        safe = "model.yaml"
    return safe


def reset_default_act():
    """Ultralytics mutates Conv.default_act globally; restore SiLU so YAMLs without `activation:` stay faithful."""
    import torch

    from ultralytics.nn.modules import Conv

    Conv.default_act = torch.nn.SiLU()


def model_from_text(text, name):
    from ultralytics import YOLO

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / _safe_yaml_name(name)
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


def trailer_of(text):
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.split("#")[0].strip() in {"backbone:", "head:"})
    last = max((i for i in range(start, len(lines)) if ENTRY_RE.match(lines[i])), default=start)
    tail = "\n".join(lines[last + 1 :]).strip("\n")
    return tail + "\n" if tail else ""


def _jsonable(value):
    if isinstance(value, (int, float, bool, str)) or value is None:
        return value
    return str(value)


def act_counts(model):
    counts = {}
    for m in model.modules():
        if type(m).__name__ in {"Conv", "Conv2", "ConvTranspose"} and hasattr(m, "act"):
            name = type(m.act).__name__
            counts[name] = counts.get(name, 0) + 1
    return counts


def clamp_imgsz(value, default=640):
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = default
    return max(32, min(2048, int(round(value / 32)) * 32))


def resolve_under_root(root, rel, must_exist=True):
    if not rel:
        return None
    path = Path(str(rel)).expanduser()
    try:
        path = path.resolve() if path.is_absolute() else (root / path).resolve()
    except OSError:
        return None
    try:
        if os.path.commonpath([str(root), str(path)]) != str(root):
            return None
    except ValueError:
        return None
    if must_exist and not path.is_file():
        return None
    return path


def list_models(root):
    models = []
    for path in root.rglob("*"):
        if path.suffix.lower() not in YAML_SUFFIXES or not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part.startswith(".") or part in SKIP_DIRS for part in rel.parts[:-1]):
            continue
        st = path.stat()
        models.append(
            {
                "rel": rel.as_posix(),
                "size": st.st_size,
                "mtime": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
            }
        )
    models.sort(key=lambda m: m["rel"].lower())
    return models


def model_index_html(root, imgsz):
    models = list_models(root)
    rows = "\n".join(
        '<li><a href="/edit?path={}">{}</a><span>{} KB · {}</span></li>'.format(
            urllib.parse.quote(m["rel"]),
            html.escape(m["rel"]),
            max(1, round(m["size"] / 1024)),
            m["mtime"],
        )
        for m in models
    ) or '<li class="empty">root 下没有找到 .yaml / .yml</li>'
    head = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>YOLO 蓝图 · 模型列表</title>
<style>
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 28px; font: 14px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; background: #fff; color: #16181d; }
h1 { font-size: 16px; margin: 0 0 4px; }
p.sub { margin: 0 0 14px; color: #6b7280; font-size: 12px; }
code { background: #f3f4f6; padding: 1px 5px; border-radius: 4px; }
input { width: 100%; max-width: 420px; margin: 0 0 12px; padding: 6px 9px; font: inherit; font-size: 13px; border: 1px solid #d5d9e0; border-radius: 7px; background: transparent; color: inherit; }
input:focus { outline: 1px solid #2563eb; border-color: #2563eb; }
.card { border: 1px solid #e5e7eb; border-radius: 10px; overflow: hidden; }
ul { list-style: none; margin: 0; padding: 0; max-height: calc(100vh - 230px); overflow: auto; }
li { display: flex; justify-content: space-between; gap: 16px; padding: 9px 14px; border-bottom: 1px solid #eef0f3; }
li:last-child { border-bottom: 0; }
li:nth-child(odd) { background: #fafbfc; }
li span { color: #6b7280; font-size: 12px; white-space: nowrap; }
li.empty { justify-content: center; color: #6b7280; }
a { color: #2563eb; text-decoration: none; }
a:hover { text-decoration: underline; }
@media (prefers-color-scheme: dark) {
  body { background: #0f1115; color: #e5e7eb; }
  code { background: #1b1f2a; }
  .card { border-color: #2a2f3a; }
  li { border-color: #232936; }
  li:nth-child(odd) { background: #12151d; }
  li span { color: #9ca3af; }
  a { color: #7aa2ff; }
}
</style></head><body>
<h1>YOLO 结构蓝图</h1>
"""
    sub = (
        '<p class="sub">root <code>{}</code> · {} 个 YAML · 形状按 imgsz={} 计算 · <a href="/">刷新</a></p>\n'
        '<input id="q" placeholder="过滤路径…">\n<div class="card"><ul id="list">\n{}\n</ul></div>'
    ).format(html.escape(str(root)), len(models), imgsz, rows)
    tail = """
<script>
const q = document.getElementById('q');
const items = [...document.querySelectorAll('#list li')];
q.addEventListener('input', () => {
  const s = q.value.trim().toLowerCase();
  for (const li of items) li.style.display = !s || li.textContent.toLowerCase().includes(s) ? '' : 'none';
});
</script>
</body></html>
"""
    return head + sub + tail


class BlueprintHandler(BaseHTTPRequestHandler):
    server_version = "YoloBlueprint/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("[serve] %s %s\n" % (self.address_string(), fmt % args))

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False))

    def _body(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ValueError("bad Content-Length")
        if length <= 0 or length > MAX_BODY:
            raise ValueError("missing or oversized request body")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        parts = urllib.parse.urlsplit(self.path)
        if parts.path == "/":
            page = model_index_html(self.server.root, self.server.imgsz)
            self._send(200, page, "text/html; charset=utf-8")
        elif parts.path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        elif parts.path == "/edit":
            rel = (urllib.parse.parse_qs(parts.query).get("path") or [""])[0]
            path = resolve_under_root(self.server.root, rel)
            if path is None:
                self._send(404, "模型不存在或不在 --root 内", "text/plain; charset=utf-8")
                return
            try:
                with self.server.build_lock:
                    data = collect(path, self.server.imgsz)
            except Exception as exc:  # surface the build error instead of a blank page
                self._send(500, "构建失败：%s: %s" % (type(exc).__name__, exc), "text/plain; charset=utf-8")
                return
            data["online"] = True
            data["source"]["rel"] = path.relative_to(self.server.root).as_posix()
            data["meta"]["imgsz"] = self.server.imgsz
            payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
            page = TEMPLATE.read_text(encoding="utf-8").replace("__MODEL_JSON__", payload)
            self._send(200, page, "text/html; charset=utf-8")
        else:
            self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self):
        parts = urllib.parse.urlsplit(self.path)
        try:
            payload = self._body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"ok": False, "error": "请求体无效：%s" % exc})
            return
        if parts.path == "/api/recompute":
            self._recompute(payload)
        elif parts.path == "/api/expand":
            self._expand(payload)
        elif parts.path == "/api/save":
            self._save(payload)
        else:
            self._json(404, {"ok": False, "error": "not found"})

    def _recompute(self, payload):
        text = str(payload.get("yaml") or "")
        if not text.strip():
            self._json(400, {"ok": False, "error": "YAML 为空"})
            return
        name = Path(str(payload.get("name") or "model.yaml")).name
        imgsz = clamp_imgsz(payload.get("imgsz"), self.server.imgsz)
        try:
            with self.server.build_lock:
                fp = build_from_yaml_text(text, name, imgsz)
        except Exception as exc:  # report build errors back to the editor
            self._json(200, {"ok": False, "error": ("%s: %s" % (type(exc).__name__, exc))[-2000:]})
            return
        self._json(200, {"ok": True, "imgsz": imgsz, **fp})

    def _expand(self, payload):
        text = str(payload.get("yaml") or "")
        if not text.strip():
            self._json(400, {"ok": False, "error": "YAML 为空"})
            return
        name = Path(str(payload.get("name") or "model.yaml")).name
        imgsz = clamp_imgsz(payload.get("imgsz"), self.server.imgsz)
        try:
            index = int(payload.get("index"))
            depth = max(1, min(4, int(payload.get("depth") or 3)))
        except (TypeError, ValueError):
            self._json(400, {"ok": False, "error": "index/depth 必须是整数"})
            return
        try:
            with self.server.build_lock:
                info = expand_module(text, name, imgsz, index, depth)
        except Exception as exc:  # report build errors back to the editor
            self._json(200, {"ok": False, "error": ("%s: %s" % (type(exc).__name__, exc))[-2000:]})
            return
        self._json(200, {"ok": True, **info})

    def _save(self, payload):
        text = str(payload.get("yaml") or "")
        filename = str(payload.get("filename") or "").strip()
        overwrite = bool(payload.get("overwrite"))
        if not text.strip() or not filename:
            self._json(400, {"ok": False, "error": "YAML 或文件名缺失"})
            return
        target = resolve_under_root(self.server.root, filename, must_exist=False)
        if target is None:
            self._json(400, {"ok": False, "error": "只能保存到 --root 内的路径"})
            return
        if target.suffix.lower() not in YAML_SUFFIXES:
            self._json(400, {"ok": False, "error": "只允许保存 .yaml / .yml"})
            return
        if not target.parent.is_dir():
            self._json(400, {"ok": False, "error": "目录不存在：%s" % target.parent})
            return
        rel = target.relative_to(self.server.root).as_posix()
        if target.exists() and not overwrite:
            self._json(409, {"ok": False, "exists": True, "path": rel})
            return
        backup = None
        if target.exists():
            bak = target.with_name(target.name + ".bak")
            shutil.copy2(target, bak)
            backup = bak.relative_to(self.server.root).as_posix()
        target.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
        self._json(200, {"ok": True, "path": rel, "backup": backup})


def cmd_render(args):
    data = collect(args.model, args.imgsz)
    html_text = TEMPLATE.read_text(encoding="utf-8").replace("__MODEL_JSON__", json.dumps(data, ensure_ascii=False))
    out = Path(args.out or Path(data["source"]["name"]).with_suffix(".blueprint.html")).resolve()
    out.write_text(html_text, encoding="utf-8")
    print(f"{out}\n  {len(data['nodes'])} layers, {data['params_total']:,} params, {data['activation_counts']}")


def cmd_check(args):
    import torch

    from ultralytics import YOLO

    path = Path(args.model).resolve()
    with _silent():
        reset_default_act()
        model = YOLO(str(path)).model
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, args.imgsz, args.imgsz))
    print(
        json.dumps(
            {
                "yaml": str(path),
                "layers": len(model.model),
                "params": int(sum(p.numel() for p in model.parameters())),
                "activation_counts": act_counts(model),
                "nc": getattr(model, "nc", None),
            },
            indent=2,
        )
    )


def cmd_serve(args):
    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        sys.exit(f"ERROR: --root is not a directory: {root}")
    try:
        server = ThreadingHTTPServer((args.host, args.port), BlueprintHandler)
    except OSError as exc:
        sys.exit(f"ERROR: cannot bind {args.host}:{args.port}: {exc}")
    server.root = root
    server.imgsz = clamp_imgsz(args.imgsz)
    server.build_lock = threading.Lock()
    url = f"http://{args.host}:{server.server_address[1]}/"
    print(f"YOLO blueprint editor: {url}\n  root={root}  imgsz={server.imgsz}  Ctrl+C to stop", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped", flush=True)
    finally:
        server.server_close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("render")
    p.add_argument("model")
    p.add_argument("-o", "--out")
    p.add_argument("--imgsz", type=int, default=640)
    p.set_defaults(func=cmd_render)
    p = sub.add_parser("check")
    p.add_argument("model")
    p.add_argument("--imgsz", type=int, default=640)
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("serve")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--imgsz", type=int, default=640)
    p.set_defaults(func=cmd_serve)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
