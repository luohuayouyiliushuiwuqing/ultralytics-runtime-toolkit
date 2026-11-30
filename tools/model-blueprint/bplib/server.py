"""HTTP server: model index, editor page, and rebuild/save APIs."""

import html
import json
import os
import shutil
import sys
import threading
import urllib.parse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import MAX_BODY, SKIP_DIRS, YAML_SUFFIXES
from .model import build_from_yaml_text, clamp_imgsz, collect, expand_module
from .page import render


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


def is_model_yaml(path):
    """A model YAML declares a top-level `backbone:` or `head:`; dataset/tracker configs do not."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                key = line.split("#", 1)[0].strip()
                if key == "backbone:" or key == "head:":
                    return True
    except OSError:
        return False
    return False


def list_models(root):
    models = []
    for path in root.rglob("*"):
        if path.suffix.lower() not in YAML_SUFFIXES or not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part.startswith(".") or part in SKIP_DIRS for part in rel.parts[:-1]):
            continue
        if not is_model_yaml(path):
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
    ) or '<li class="empty">root 下没有找到模型 YAML（需含 backbone: 或 head:）</li>'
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
        '<p class="sub">root <code>{}</code> · {} 个模型 YAML · 形状按 imgsz={} 计算 · <a href="/">刷新</a></p>\n'
        '<input id="q" placeholder="过滤路径…">\n<div class="card"><ul id="list">\n{}\n</ul></div>'
    ).format(html.escape(str(root)), len(models), imgsz, rows)
    script = """
<script>
const q = document.getElementById('q');
const items = [...document.querySelectorAll('#list li')];
q.addEventListener('input', () => {
  const v = q.value.trim().toLowerCase();
  items.forEach((li) => { li.style.display = !v || li.textContent.toLowerCase().includes(v) ? '' : 'none'; });
});
</script>
</body></html>"""
    return head + sub + script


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
            self._send(200, render(data), "text/html; charset=utf-8")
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


def serve(host, port, root, imgsz):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        sys.exit(f"ERROR: --root is not a directory: {root}")
    try:
        server = ThreadingHTTPServer((host, port), BlueprintHandler)
    except OSError as exc:
        sys.exit(f"ERROR: cannot bind {host}:{port}: {exc}")
    server.root = root
    server.imgsz = clamp_imgsz(imgsz)
    server.build_lock = threading.Lock()
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"YOLO blueprint editor: {url}\n  root={root}  imgsz={server.imgsz}  Ctrl+C to stop", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped", flush=True)
    finally:
        server.server_close()
