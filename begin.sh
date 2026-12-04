#!/usr/bin/env bash
# 构建前端并启动统一 Web 工作台（tools/webui）
#
# 用法：
#   ./begin.sh                                    # 构建 + 启动（默认 127.0.0.1:8780，扫描当前目录）
#   ./begin.sh --root /data/runs --port 8780      # 参数原样传给 tools/webui/run.py
#   SKIP_BUILD=1 ./begin.sh                       # 跳过前端构建，直接启动
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python
FRONTEND=tools/webui/frontend

if [ ! -x "$PY" ]; then
  echo "错误：找不到项目虚拟环境 $PY" >&2
  exit 1
fi

if [ "${SKIP_BUILD:-0}" != "1" ]; then
  if ! command -v npm >/dev/null 2>&1; then
    echo "错误：找不到 npm，无法构建前端（或用 SKIP_BUILD=1 跳过）" >&2
    exit 1
  fi
  if [ ! -d "$FRONTEND/node_modules" ]; then
    echo "==> 首次构建，安装前端依赖 ..."
    (cd "$FRONTEND" && npm install)
  fi
  echo "==> 构建前端 ..."
  (cd "$FRONTEND" && npm run build)
else
  echo "==> 跳过前端构建（SKIP_BUILD=1）"
fi

echo "==> 启动 Web 工作台 ..."
exec "$PY" tools/webui/run.py "$@"
