#!/usr/bin/env python3
"""Run the FastAPI toolkit UI."""

import argparse
import sys
from dataclasses import replace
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
parser.add_argument("--data-root", help="WebUI 数据根目录（用户目录与数据库）")
parser.add_argument("--users-root", help="用户目录根")
parser.add_argument("--db", help="SQLite 数据库路径")
parser.add_argument("--no-auth", action="store_true", help="仅本地开发：关闭登录隔离")
parser.add_argument("--allowed-host", action="append", default=[], help="允许的 Host，可重复")
args = parser.parse_args()

roots = [Path(item).expanduser().resolve() for item in args.root] or [Path.cwd().resolve()]
base = Settings.from_env()
updates = {"roots": roots, "python": args.python, "host": args.host, "port": args.port}
if args.data_root:
    updates["data_root"] = Path(args.data_root)
    if not args.users_root:
        updates["users_root"] = None
    if not args.db:
        updates["db_path"] = None
if args.users_root:
    updates["users_root"] = Path(args.users_root)
if args.db:
    updates["db_path"] = Path(args.db)
if args.no_auth:
    updates["auth_required"] = False
if args.allowed_host:
    updates["allowed_hosts"] = args.allowed_host
settings = replace(base, **updates)
app = create_app(settings)
print(f"Toolkit UI: http://{args.host}:{args.port}/")
print(f"  auth={'off' if not settings.auth_required else 'on'}  users={settings.users_root}")
for root in roots:
    print(f"  {root}")
uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)
