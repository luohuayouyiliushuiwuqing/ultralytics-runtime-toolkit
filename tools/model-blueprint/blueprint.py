#!/usr/bin/env python3
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Render an Ultralytics model YAML as an interactive blueprint.

blueprint.py render MODEL.yaml [-o out.html] [--imgsz 640]   static single-file HTML
blueprint.py check MODEL.yaml        # build with ultralytics, print params/activations
blueprint.py serve [--host 127.0.0.1] [--port 8765] [--root DIR] [--imgsz 640]
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

from bplib import model, page, server

DEFAULT_ROOT = Path(__file__).resolve().parents[2]


def check_runtime():
    missing = []
    for mod in ("torch", "cv2", "yaml"):
        try:
            importlib.import_module(mod)
        except Exception as exc:
            missing.append(f"{mod}（{type(exc).__name__}）")
    if not missing:
        try:
            from ultralytics import YOLO  # noqa: F401
        except Exception as exc:
            missing.append(f"ultralytics（{type(exc).__name__}: {exc}）")
    if missing:
        sys.exit(
            "ERROR: 当前 Python 缺少运行依赖：" + "、".join(missing) + "\n"
            "请改用已安装 torch/opencv/pyyaml 的 Python 运行，例如：\n"
            "  ./.venv/bin/python tools/model-blueprint/blueprint.py serve --port 8765"
        )


def cmd_render(args):
    data = model.collect(args.model, args.imgsz)
    out = Path(args.out or Path(data["source"]["name"]).with_suffix(".blueprint.html")).resolve()
    out.write_text(page.render(data), encoding="utf-8")
    print(f"{out}\n  {len(data['nodes'])} layers, {data['params_total']:,} params, {data['activation_counts']}")


def cmd_check(args):
    print(json.dumps(model.check_model(Path(args.model).resolve(), args.imgsz), indent=2))


def cmd_serve(args):
    server.serve(args.host, args.port, args.root, args.imgsz)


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
    check_runtime()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
