# Ultralytics 多模型导出规范 (export/v1)

目标：在同一任务定义下，把多个 `.pt` 批量导出为一种或多种部署格式，
记录每个产物的哈希、大小和导出参数，并输出可比较的 `manifest.json` 与对比表。
每个“模型 × 格式”在独立进程中导出，单次失败不会中断整批。

> 本规范只负责**导出**，入口是独立的 [`export.py`](export.py)。
> 训练见 [`../training/SPEC.md`](../training/SPEC.md)，验证见 [`../val/VAL.md`](../val/VAL.md)。
> 导出不会重新训练或修改源权重。

## 1. 硬性规则

1. **同一批共用任务和公共导出参数。**
   - 所有模型共用 `task`、`export` 段和 `formats` 列表。
   - 每个格式可用 `formats.<format>` 覆盖公共参数；不同模型之间不允许单独覆盖。
2. **模型必须是 `.pt`。**
   - manifest 为每个源模型记录 `sha256`、参数量、Conv 激活构成和内嵌 `nc`（若有）。
3. **模型名和格式名必须唯一且可用于目录名。**
   - 规则：`[A-Za-z0-9][A-Za-z0-9._-]*`。
4. **禁止覆盖已有导出目录。**
   - `project/id` 已存在 `provenance/`、`artifacts/`、`logs/` 或 `comparison.md` 时直接报错。
5. **失败不静默。**
   - 单个“模型 × 格式”失败时记为 `status: failed`，保存日志和 traceback，其余继续。
   - 全部成功 `completed`；部分成功 `partial`；全部失败 `failed`。后两者退出码为 `1`。
6. **必须留下完整 provenance。**
   - `provenance/manifest.json`、`provenance/export.yaml`，以及每个任务的 worker 输入/结果。
7. **不污染源权重目录。**
   - worker 先把 `.pt` 复制到临时目录，再调用 Ultralytics 导出；
     成功后把产物移动到 `artifacts/`。
8. **产物以 Ultralytics 返回路径为准。**
   - 单文件格式记录文件 sha256 和大小；目录格式（如 OpenVINO）对目录树做确定性哈希。
9. **跨批次比较前确认条件一致。**
   - 至少确认 `task`、`export_args`、`formats` 和源模型 `sha256` 一致。

## 2. 配置格式

完整示例见 [`configs/export.example.yaml`](configs/export.example.yaml)。

```yaml
id: uavqc__export__20261203-1200
task: detect                       # detect | segment | classify | pose | obb
project: /data/export-runs         # 导出根目录；相对路径按配置文件目录解析

models:
  - name: yolov8n_relu
    path: /data/runs/g01__yolov8n__relu__uavqc__base/weights/best.pt
  - name: yolov8n_silu
    path: /data/runs/g01__yolov8n__silu__uavqc__base/weights/best.pt

formats:
  onnx:
    opset: 17
    simplify: true
  engine:
    half: true
    workspace: 4

export:                            # 所有格式共用的导出参数
  imgsz: 640
  batch: 1
  device: 0
```

`formats` 也支持列表写法：

```yaml
formats: [onnx, torchscript]
```

或带格式参数的列表写法：

```yaml
formats:
  - format: onnx
    opset: 17
  - format: engine
    half: true
```

| 字段 | 必填 | 说明 |
|---|---|---|
| `id` | 是 | 导出批次名，同时是目录名 |
| `task` | 否 | 默认 `detect` |
| `project` | 否 | 输出根目录，默认 `/data/export-runs` |
| `models` | 是 | 模型列表或 `name: path` 映射；每个 `path` 必须是 `.pt` |
| `formats` | 是 | 格式列表或 `format: overrides` 映射；不能为空 |
| `export` | 否 | 原样传给 `model.export()` 的公共参数 |
| `notes` | 否 | 人工说明 |

`export` 和格式覆盖中不允许出现 `model/format/task/project/name/exist_ok/save_dir`，
这些由工具接管。INT8 校准需要 `data` 时，请使用绝对路径，便于复现。

## 3. 输出目录

```
<project>/<id>/
├── provenance/
│   ├── manifest.json                  # 唯一权威记录（export/v1）
│   ├── export.yaml                    # 本次配置副本
│   └── workers/
│       ├── <model>__<format>.job.json
│       └── <model>__<format>.result.json
├── artifacts/<model>/<format>/        # 导出产物（文件或目录）
├── logs/<model>__<format>.log         # 单任务控制台日志
├── comparison.md
└── comparison.csv
```

## 4. manifest.json

顶层字段：

| 字段 | 内容 |
|---|---|
| `schema` | 固定 `export/v1` |
| `id` / `task` / `status` | 批次身份与结果 |
| `project` / `config` / `config_sha256` | 输出目录、配置路径与 sha256 |
| `environment` | ultralytics/torch/CUDA/Python/GPU、仓库 commit 与 dirty 状态 |
| `models` | 源模型指纹 |
| `export_args` | 公共导出参数 |
| `formats` | 每个格式的最终参数（公共参数 + 格式覆盖） |
| `exports` | 每个“模型 × 格式”的状态和产物信息 |
| `checks` | 模型数、格式数、产物总数/成功数/失败数 |
| `comparison` | `comparison.md` / `comparison.csv` 路径 |

`exports[]` 中每个条目包含：

- `model` / `format` / `source_path` / `source_sha256` / `args`
- `status`：`pending` / `running` / `ok` / `failed`
- `artifact` / `artifact_kind` / `artifact_size` / `artifact_sha256` / `artifact_files`
- `duration_s` / `log` / `command` / `ultralytics_command`
- `error` / `traceback`（仅失败时）

## 5. 对比表

`comparison.md` 和 `comparison.csv` 的列：

```
model, format, status, params, act, source_sha256, artifact, kind,
size_mb, artifact_sha256, time_s, error
```

- `artifact` 是产物文件名或目录名；完整路径以 manifest 为准。
- 目录格式的 `artifact_sha256` 是对目录内相对路径和文件内容计算的树哈希。
- 失败任务保留在表中，`error` 给出原因。
- `export.py report` 可汇总多个导出批次，额外带 `run` 列。

## 6. 流程

```bash
PY=/path/to/venv/bin/python

# 1) 预检：校验配置、源模型指纹和格式参数，打印导出命令，不创建目录
$PY tools/export/export.py run tools/export/configs/xxx-export.yaml --dry-run

# 2) 批量导出；每个“模型 × 格式”一个独立进程
$PY tools/export/export.py run tools/export/configs/xxx-export.yaml

# 3) 查看单个批次的对比表
cat /data/export-runs/<id>/comparison.md

# 4) 汇总多个导出批次
$PY tools/export/export.py report /data/export-runs -o export-report.md --csv export-report.csv
```

## 7. 验收

- [ ] `manifest.status == "completed"`
- [ ] `checks.artifacts_failed == 0`
- [ ] 每个 `exports[]` 都有存在的 `artifact`
- [ ] 每个产物都有 `artifact_sha256` 和 `artifact_size`
- [ ] 源模型 `sha256` 与导出前一致
- [ ] 跨批次比较前确认 `task`、`export_args`、`formats` 和源模型一致
- [ ] INT8 校准数据路径已记录且可访问

## 8. 与训练、验证的关系

`export/v1` 只消费已有 `.pt`，不产生新权重，也不修改训练或验证 manifest。
训练使用 [`../training/SPEC.md`](../training/SPEC.md) 的 `train/v1`，
验证使用 [`../val/VAL.md`](../val/VAL.md) 的 `val/v1`。
