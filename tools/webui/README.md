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

## 多用户与隔离

WebUI 默认关闭匿名访问，使用 SQLite 中的账户和会话：

- 数据库：WEBUI_DB，默认 /data/webui/webui.db
- 用户目录：WEBUI_USERS_ROOT，默认 /data/webui/users/<用户名>
- 每个用户目录预建 models、runs、val、exports、data、.bp-uploads、.bp-defaults
- 所有训练、验证、导出、蓝图、数据工具和文件下载 API 都只能访问当前用户目录
- 模型页默认只打开该用户目录下的 yolov8.yaml，其他模型由用户上传

管理员账户通过命令行管理：

    .venv/bin/python tools/webui/manage_users.py add alice --role user
    .venv/bin/python tools/webui/manage_users.py passwd alice
    .venv/bin/python tools/webui/manage_users.py disable alice
    .venv/bin/python tools/webui/manage_users.py list

安全与资源防御：

- 登录失败按 IP + 用户名限流；nginx 登录入口另有 6r/m 限速
- 会话 Cookie 为 HttpOnly、SameSite=Lax，HTTPS 下为 Secure
- 训练/验证和 GPU 数据任务有全局与每用户并发槽位；默认全局 1 个 GPU 任务
- GPU 忙时拒绝启动真实训练/验证，可用 WEBUI_REQUIRE_GPU_IDLE=0 关闭
- CPU 数据任务也限制全局/每用户并发，避免单用户占满服务器
- 所有任务记录 owner，列表/详情/取消只能操作自己的任务
- 登录、训练/验证启动、取消等写入 audit 表；管理员可查看
- Host 限制、Origin 校验、安全响应头、上传大小限制；/docs 在生产模式关闭
- 数据根、用户目录、数据库权限收紧到 0700/0600

注意：这是应用层隔离。所有子进程仍以同一个系统用户运行；如果要防住
代码执行级漏洞，需要进一步用独立系统用户、容器或 cgroup 做 OS 级隔离。

服务环境变量示例：

    WEBUI_DATA_ROOT=/data/webui
    WEBUI_USERS_ROOT=/data/webui/users
    WEBUI_DB=/data/webui/webui.db
    WEBUI_ALLOWED_HOSTS=cli.xingrendoufu.online,localhost,127.0.0.1
    WEBUI_COOKIE_SECURE=1
    WEBUI_REQUIRE_GPU_IDLE=1
    WEBUI_MAX_GPU_JOBS=1
    WEBUI_MAX_USER_GPU_JOBS=1

仅本机开发时可加 --no-auth 关闭登录；生产环境不要使用。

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

生产模式已关闭 /docs 和 OpenAPI。
