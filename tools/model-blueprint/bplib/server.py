"""HTTP server: model index, editor page, and rebuild/save APIs."""

import html
import json
import os
import re
import shutil
import sys
import threading
import urllib.parse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import MAX_BODY, SKIP_DIRS, YAML_SUFFIXES
from .model import build_from_yaml_text, clamp_imgsz, collect, expand_module
from .onnx_model import collect_onnx
from .page import render

UPLOAD_DIR = ".bp-uploads"
DEFAULT_DIR = ".bp-defaults"
DEFAULT_MODEL = "yolov8.yaml"
ONNX_SUFFIXES = {".onnx"}
MODEL_SUFFIXES = YAML_SUFFIXES | ONNX_SUFFIXES
MAX_UPLOAD = 256 << 20


def upload_dir(root):
    path = root / UPLOAD_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_upload_name(raw):
    name = Path(urllib.parse.unquote(raw or "")).name
    name = re.sub(r"[^\w.\- ]+", "_", name, flags=re.UNICODE).strip(" .")
    return name[:120]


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


def default_model_source():
    """Return the bundled Ultralytics yolov8.yaml, if the package is importable."""
    try:
        import ultralytics
    except ImportError:
        return None
    path = Path(ultralytics.__file__).resolve().parent / "cfg" / "models" / "v8" / DEFAULT_MODEL
    return path if path.is_file() else None


def ensure_default_model(root):
    """Copy the bundled yolov8.yaml into .bp-defaults once; never scan user roots."""
    target = root / DEFAULT_DIR / DEFAULT_MODEL
    source = default_model_source()
    if source is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            shutil.copy2(source, target)
    return target if target.is_file() else None


def list_models(root):
    """Only the default yolov8.yaml; user files are listed separately from .bp-uploads."""
    path = ensure_default_model(root)
    if path is None:
        return []
    st = path.stat()
    return [
        {
            "rel": path.relative_to(root).as_posix(),
            "size": st.st_size,
            "mtime": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
            "kind": "yaml",
            "source": "default",
        }
    ]


def list_uploads(root):
    path = root / UPLOAD_DIR
    if not path.is_dir():
        return []
    models = []
    for item in path.glob("*"):
        if item.suffix.lower() not in MODEL_SUFFIXES or not item.is_file():
            continue
        if item.suffix.lower() in YAML_SUFFIXES and not is_model_yaml(item):
            continue
        st = item.stat()
        models.append(
            {
                "rel": f"{UPLOAD_DIR}/{item.name}",
                "size": st.st_size,
                "mtime": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
                "kind": "onnx" if item.suffix.lower() in ONNX_SUFFIXES else "yaml",
                "source": "upload",
            }
        )
    models.sort(key=lambda m: m["mtime"], reverse=True)
    return models


def model_rows(models, empty):
    return "\n".join(
        '<li><a href="/edit?path={}">{}{}</a><span>{} KB · {}</span></li>'.format(
            urllib.parse.quote(m["rel"]),
            '<i class="tag">默认</i>'
            if m.get("source") == "default"
            else '<i class="tag">ONNX</i>'
            if m.get("kind") == "onnx"
            else '<i class="tag">导入</i>',
            html.escape(m["rel"]),
            max(1, round(m["size"] / 1024)),
            m["mtime"],
        )
        for m in models
    ) or f'<li class="empty">{empty}</li>'


def model_index_html(root, imgsz):
    models = list_models(root)
    uploads = list_uploads(root)
    upload_rows = (
        f'<h2>已导入</h2><div class="card"><ul class="model-list">{model_rows(uploads, "")}</ul></div>\n'
        if uploads
        else ""
    )
    default_rows = f'<h2>默认模型</h2><div class="card"><ul class="model-list">{model_rows(models, "默认 yolov8.yaml 不可用（请检查 ultralytics 安装）")}</ul></div>\n'
    head = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>YOLO 蓝图 · 模型列表</title>
<style>
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 28px; font: 14px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; background: #fff; color: #16181d; }
h1 { font-size: 16px; margin: 0 0 4px; }
h2 { font-size: 13px; margin: 18px 0 8px; color: #374151; }
p.sub { margin: 0 0 14px; color: #6b7280; font-size: 12px; }
code { background: #f3f4f6; padding: 1px 5px; border-radius: 4px; }
input.filter { width: 100%; max-width: 420px; margin: 0 0 12px; padding: 6px 9px; font: inherit; font-size: 13px; border: 1px solid #d5d9e0; border-radius: 7px; background: transparent; color: inherit; }
input.filter:focus { outline: 1px solid #2563eb; border-color: #2563eb; }
.card { border: 1px solid #e5e7eb; border-radius: 10px; overflow: hidden; }
ul { list-style: none; margin: 0; padding: 0; max-height: calc(100vh - 230px); overflow: auto; }
li { display: flex; justify-content: space-between; gap: 16px; padding: 9px 14px; border-bottom: 1px solid #eef0f3; }
li:last-child { border-bottom: 0; }
li:nth-child(odd) { background: #fafbfc; }
li span { color: #6b7280; font-size: 12px; white-space: nowrap; }
li.empty { justify-content: center; color: #6b7280; }
a { color: #2563eb; text-decoration: none; }
a:hover { text-decoration: underline; }
.tag { font-style: normal; font-size: 10px; border: 1px solid #cbd5e1; border-radius: 4px; padding: 0 4px; margin-right: 5px; color: #6b7280; }
.drop { border: 2px dashed #cbd5e1; border-radius: 12px; padding: 24px; text-align: center; cursor: pointer; margin: 0 0 10px; background: #fafbfc; }
.drop.over { border-color: #2563eb; background: #eff6ff; }
.drop b { display: block; font-size: 14px; font-weight: 600; }
.drop span { color: #6b7280; font-size: 12px; }
#msg { min-height: 18px; margin: 0 0 10px; color: #6b7280; font-size: 12px; }
#msg.err { color: #dc2626; }
@media (prefers-color-scheme: dark) {
  body { background: #0f1115; color: #e5e7eb; }
  code { background: #1b1f2a; }
  .card { border-color: #2a2f3a; }
  li { border-color: #232936; }
  li:nth-child(odd) { background: #12151d; }
  li span { color: #9ca3af; }
  a { color: #7aa2ff; }
  .drop { border-color: #3b4352; background: #12151d; }
  .drop.over { border-color: #7aa2ff; background: #172033; }
  .drop span { color: #9ca3af; }
  h2 { color: #cbd5e1; }
}
</style></head><body>
<h1>YOLO 结构蓝图</h1>
"""
    sub = """
<div class="drop" id="drop"><b>把模型文件拖到这里，或点击选择文件</b>
<span>支持 .yaml / .yml / .onnx；浏览器不会提供本地绝对路径，导入后保存为 root/.bp-uploads/ 下的副本（上限 256 MB）</span></div>
<input id="file" type="file" accept=".yaml,.yml,.onnx" style="display:none">
<div id="msg"></div>
<p class="sub">root <code>{root}</code> · 默认 yolov8.yaml + 已导入 {upload_count} 个 · 不自动扫描目录 · YAML 形状按 imgsz={imgsz} 计算 · <a href="/">刷新</a></p>
{uploads}{defaults}
<input class="filter" id="q" placeholder="过滤路径…">
""".format(
        root=html.escape(str(root)),
        upload_count=len(uploads),
        imgsz=imgsz,
        uploads=upload_rows,
        defaults=default_rows,
    )
    script = """
<script>
const drop = document.getElementById('drop');
const file = document.getElementById('file');
const msg = document.getElementById('msg');
const hasFiles = (e) => Array.from((e.dataTransfer && e.dataTransfer.types) || []).includes('Files');
let depth = 0;
drop.addEventListener('click', () => file.click());
file.addEventListener('change', () => { if (file.files[0]) send(file.files[0]); file.value = ''; });
window.addEventListener('dragenter', (e) => { if (!hasFiles(e)) return; e.preventDefault(); depth++; drop.classList.add('over'); });
window.addEventListener('dragover', (e) => { if (!hasFiles(e)) return; e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; });
window.addEventListener('dragleave', (e) => { if (!hasFiles(e)) return; depth = Math.max(0, depth - 1); if (!depth) drop.classList.remove('over'); });
window.addEventListener('drop', (e) => {
  e.preventDefault(); depth = 0; drop.classList.remove('over');
  const f = e.dataTransfer.files[0]; if (f) send(f);
});
async function send(f) {
  msg.className = '';
  const name = f.name.toLowerCase();
  const ok = name.endsWith('.yaml') || name.endsWith('.yml') || name.endsWith('.onnx');
  if (!ok) { msg.textContent = '目前仅支持 .yaml / .yml / .onnx 文件'; msg.className = 'err'; return; }
  if (f.size > 256 * 1024 * 1024) { msg.textContent = '文件超过 256 MB'; msg.className = 'err'; return; }
  msg.textContent = '正在导入 ' + f.name + ' …';
  try {
    const res = await fetch('/api/upload', { method: 'POST', headers: { 'X-Filename': encodeURIComponent(f.name) }, body: f });
    const j = await res.json();
    if (!j.ok) { msg.textContent = '导入失败：' + (j.error || res.status); msg.className = 'err'; return; }
    location.href = '/edit?path=' + encodeURIComponent(j.path);
  } catch (err) { msg.textContent = '导入失败：' + err; msg.className = 'err'; }
}
const q = document.getElementById('q');
const items = [...document.querySelectorAll('.model-list li')];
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
                    if path.suffix.lower() in ONNX_SUFFIXES:
                        data = collect_onnx(path)
                    else:
                        data = collect(path, self.server.imgsz)
            except Exception as exc:  # surface the build error instead of a blank page
                self._send(500, "构建失败：%s: %s" % (type(exc).__name__, exc), "text/plain; charset=utf-8")
                return
            data["online"] = True
            data["source"]["rel"] = path.relative_to(self.server.root).as_posix()
            if path.suffix.lower() not in ONNX_SUFFIXES:
                data["meta"]["imgsz"] = self.server.imgsz
            self._send(200, render(data), "text/html; charset=utf-8")
        else:
            self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self):
        parts = urllib.parse.urlsplit(self.path)
        if parts.path == "/api/upload":
            self._upload()
            return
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

    def _upload(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_UPLOAD:
            self._json(400, {"ok": False, "error": "文件为空或超过 256 MB"})
            return
        name = safe_upload_name(self.headers.get("X-Filename"))
        suffix = Path(name).suffix.lower() if name else ""
        if not name or suffix not in MODEL_SUFFIXES:
            self._json(400, {"ok": False, "error": "目前仅支持 .yaml / .yml / .onnx 文件"})
            return
        if length > MAX_UPLOAD:
            self._json(400, {"ok": False, "error": "文件超过 256 MB"})
            return
        data = self.rfile.read(length)
        target = upload_dir(self.server.root) / name
        stem, suffix = target.stem, target.suffix
        index = 1
        while target.exists():
            target = target.with_name(f"{stem}-{index}{suffix}")
            index += 1
        target.write_bytes(data)
        try:
            if target.suffix.lower() in ONNX_SUFFIXES:
                with self.server.build_lock:
                    collect_onnx(target)
            else:
                if not is_model_yaml(target):
                    raise ValueError("不是模型 YAML（需含顶层 backbone: 或 head:）")
                with self.server.build_lock:
                    collect(target, self.server.imgsz)
        except Exception as exc:
            target.unlink(missing_ok=True)
            self._json(400, {"ok": False, "error": ("解析失败：%s: %s" % (type(exc).__name__, exc))[-2000:]})
            return
        rel = target.relative_to(self.server.root).as_posix()
        self._json(200, {"ok": True, "path": rel, "name": target.name, "kind": "onnx" if suffix.lower() in ONNX_SUFFIXES else "yaml"})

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
