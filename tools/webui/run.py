#!/usr/bin/env python3
"""Run the FastAPI toolkit UI."""

import argparse
import sys
from pathlib import Path

import uvicorn

from backend.config import Settings
from backend.main import create_app

parser = argparse.ArgumentParser(description="Ultralytics Toolkit UI (FastAPI)")
parser.add_argument("--root", action="append", default=[], help="扫描根目录，可重复")
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=8780)
parser.add_argument("--python", default=sys.executable, help="运行子任务的 Python")
parser.add_argument("--reload", action="store_true")
args = parser.parse_args()

roots = [Path(item).expanduser().resolve() for item in args.root] or [Path.cwd().resolve()]
settings = Settings(roots=roots, python=args.python, host=args.host, port=args.port)
app = create_app(settings)
print(f"Toolkit UI: http://{args.host}:{args.port}/")
print(f"API docs:   http://{args.host}:{args.port}/docs")
for root in roots:
    print(f"  {root}")
uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)
