"""Compose the single-file editor page from the template and static assets."""

import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
TEMPLATE = BASE / "blueprint_template.html"
STATIC = BASE / "static"
JS_FILES = [STATIC / "js" / name for name in ("core.js", "draw.js", "editor.js", "menu.js", "app.js")]


def render(data):
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("__BP_CSS__", (STATIC / "blueprint.css").read_text(encoding="utf-8"))
    js = "\n".join(path.read_text(encoding="utf-8") for path in JS_FILES)
    html = html.replace("__BP_JS__", js)
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return html.replace("__MODEL_JSON__", payload)
