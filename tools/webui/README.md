# Ultralytics Toolkit UI

统一管理模型、训练、验证、导出、数据处理的 Web 工作台（唯一的 Web 服务入口）。

架构：

- 后端：FastAPI + Pydantic + uvicorn
- 前端：Vue 3 + TypeScript + Vite + Naive UI + ECharts

新增能力：

- **训练启动**（原仅 CLI `train.py`）：表单组装 train/v1 配置、`--dry-run` 预检、
  后台任务执行、console.log 实时日志、取消（进程组终止，连 yolo 子进程一起回收）

已合并的独立 UI（后端逻辑仍以模块方式复用，不再单独起服务）：

- **Val UI**（原 `tools/val/server.py`）：run 分组选择、预检、验证任务提交/轮询/取消、结果查看
- **Data Tools UI**（原 `tools/data-tools/server.py`）：数据集扫描、24 种处理操作、任务日志、目录浏览
- **Blueprint 编辑器**（原 `blueprint.py serve`）：SVG 蓝图画布、节点编辑/插入/删除、撤销重做、
  激活/nc/imgsz 控制、形状重算、内部结构展开、YAML 保存/导出

模型页默认只打开并列出内置 `yolov8.yaml`；其他模型通过页面上传导入，不自动扫描 root。

## 启动

```bash
# 后端（开发）
.venv/bin/python tools/webui/run.py --root /data/runs --root /data/val-comparisons --port 8780

# 前端（开发）
cd tools/webui/frontend
npm install
npm run dev
```

前端构建：

```bash
cd tools/webui/frontend
npm run build
```

构建后 FastAPI 会自动服务 `frontend/dist`。

## API

- `GET /api/overview`
- `GET /api/models`
- `GET /api/model/collect|info`、`POST /api/model/recompute|expand|save|upload`
- `GET /api/training`
- `POST /api/train/preflight`、`POST /api/train/jobs`、`GET /api/train/jobs[/{id}]`、`POST /api/train/jobs/{id}/cancel`
- `GET /api/validation?out=...`
- `POST /api/val/preflight`、`POST /api/val/jobs`、`GET /api/val/jobs[/{id}]`、`POST /api/val/jobs/{id}/cancel`
- `GET /api/exports`
- `GET /api/data`、`GET /api/data/detail`
- `GET /api/data/operations`、`POST /api/data/run`、`GET /api/data/jobs[/{id}]`、`GET /api/data/browse`
- `GET /api/file?path=...`（data-tools 产物预览）
- `GET /files?path=...`（run 内文件，限制在 --root 内）

API 文档：`http://127.0.0.1:8780/docs`
