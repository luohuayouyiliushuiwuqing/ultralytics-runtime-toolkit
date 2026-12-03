# Ultralytics 多模型验证规范 (val/v1)

目标：在同一数据版本、同一 split、同一组验证参数下批量验证多个 `.pt`，
输出可比较的 `manifest.json` 和对比表。每个模型独立进程运行，单模型失败不会中断整批。

> 本规范只负责**验证**，入口是独立的 [`val.py`](val.py)。
> 训练规范见 [`../training/SPEC.md`](../training/SPEC.md) 与 `../training/train.py`；
> 验证不会重新训练或修改权重。

## 1. 硬性规则

1. **同一批只允许一套数据与验证参数。**
   - 所有模型共用 `data`、`split`、`imgsz`、`batch`、`conf`、`iou`、`device` 等 `val` 参数。
   - 不允许在单个模型上覆盖这些参数；需要不同参数时，建新的 `id`。
2. **模型必须是 `.pt`。**
   - manifest 为每个模型记录 `sha256`、参数量、Conv 激活构成和 checkpoint 内嵌 `nc`（若有）。
3. **模型名必须唯一且可用于目录名。**
   - 规则同训练 `id`：`[A-Za-z0-9][A-Za-z0-9._-]*`。
4. **禁止覆盖已有 val 目录。**
   `project/id` 已存在 `provenance/`、`models/`、`logs/` 或 `comparison.md` 时直接报错。
5. **失败不静默。**
   - 单个模型异常时记为 `status: failed` 并保存日志/traceback，其余模型继续。
   - 全部成功 `status: completed`；部分成功 `partial`；全部失败 `failed`。后两者退出码为 `1`。
6. **必须留下完整 provenance。**
   - `provenance/manifest.json`、`provenance/data.yaml`、`provenance/val.yaml`，
     以及每个模型的 worker 结果。
7. **对比表只用于同条件比较。**
   - 同一 `id` 内的模型天然共用数据与参数；跨 `id` 比较前，先确认 `dataset.data_yaml_sha256`、
     `dataset.split_fingerprint`、`split` 和 `val_args` 一致。
8. **速度指标要单独看。**
   `infer_ms` 受设备、batch、精度影响，只在同设备同 batch 下横向比较。

## 2. 配置格式

完整示例见 [`configs/val.example.yaml`](configs/val.example.yaml)。

```yaml
id: uavqc__val__20261130-1600
task: detect                       # detect | segment | classify | pose | obb
data: /data/datasets/uavqc/data.yaml
split: val                         # train | val | test
project: /data/val-runs            # val 根目录；相对路径按配置文件目录解析

models:
  - name: yolov8n_relu
    path: /data/runs/g01__yolov8n__relu__uavqc__base/weights/best.pt
  - name: yolov8n_silu
    path: /data/runs/g01__yolov8n__silu__uavqc__base/weights/best.pt

val:
  imgsz: 640
  batch: 16
  device: 0
  workers: 8
  conf: 0.001
  iou: 0.7
  plots: true
  save_json: false
```

`models` 也支持映射写法：

```yaml
models:
  yolov8n_relu: /data/runs/.../weights/best.pt
  yolov8n_silu: /data/runs/.../weights/best.pt
```

| 字段 | 必填 | 说明 |
|---|---|---|
| `id` | 是 | val 批次名，同时是目录名 |
| `task` | 否 | 默认 `detect` |
| `data` | 是 | 所有模型共用的 `data.yaml` |
| `split` | 否 | 默认 `val`；必须是 `train/val/test` 且有可解析图片 |
| `project` | 否 | 输出根目录，默认 `/data/val-runs` |
| `models` | 是 | 模型列表或 `name: path` 映射；每个 `path` 必须是 `.pt` |
| `val` | 否 | 原样传给 `model.val()` 的参数 |
| `notes` | 否 | 人工说明 |

`val` 段中不允许出现 `model/data/project/name/split/task/exist_ok/save_dir`，这些由工具接管。
模型条目支持可选的 `notes`。

## 3. 输出目录

```
<project>/<id>/
├── provenance/
│   ├── manifest.json          # 唯一权威记录（val/v1）
│   ├── data.yaml              # 数据定义副本
│   ├── val.yaml               # 本次配置副本
│   └── workers/
│       ├── <name>.job.json    # worker 输入
│       └── <name>.result.json # worker 指标/错误
├── models/<name>/             # ultralytics val 输出（混淆矩阵、曲线等）
├── logs/<name>.log            # 单模型控制台日志
├── comparison.md
└── comparison.csv
```

## 4. manifest.json

顶层字段：

| 字段 | 内容 |
|---|---|
| `schema` | 固定 `val/v1` |
| `id` / `task` / `split` / `status` | 批次身份与结果 |
| `project` / `config` / `config_sha256` | 输出目录、配置路径与 sha256 |
| `dataset` | `data_yaml_sha256`、`classes`、`splits`、`split_fingerprint` |
| `val_args` | 所有模型共用的验证参数 |
| `environment` | ultralytics/torch/CUDA/Python/GPU、仓库 commit 与 dirty 状态 |
| `models` | 每个模型的指纹、metrics、speed、状态与日志 |
| `checks` | `data_matches`、模型总数/成功数/失败数 |
| `comparison` | `comparison.md` / `comparison.csv` 路径 |

`models[]` 中每个条目包含：

- `name` / `path` / `sha256` / `params` / `conv_act_counts` / `embedded_nc`
- `status`：`pending` / `running` / `ok` / `failed`
- `metrics`：Ultralytics `results_dict` 的有限浮点值
- `speed`：`preprocess` / `inference` / `loss` / `postprocess`
- `save_dir` / `log` / `command` / `ultralytics_command`
- `error` / `traceback`（仅失败时）

## 5. 对比表

`comparison.md` 和 `comparison.csv` 的列：

```
model, status, sha256, params, act, mAP50-95, mAP50, precision, recall, top1, infer_ms, error
```

- 检测/OBB 使用 `(B)`，分割使用 `(M)`，姿态使用 `(P)`；这是 Ultralytics 的指标键约定。
- 分类使用 `top1`，mAP 列为 `-`。
- 失败模型保留在表中，`error` 给出原因。

`val.py report` 可把多个 val 批次汇总成一张表，额外带 `run` 列。

## 6. 流程

```bash
PY=/path/to/venv/bin/python

# 1) 预检：校验配置、数据 split、每个 checkpoint 指纹，打印命令，不创建目录
$PY tools/val/val.py run tools/val/configs/xxx-val.yaml --dry-run

# 2) 批量验证；每个模型一个独立进程
$PY tools/val/val.py run tools/val/configs/xxx-val.yaml

# 3) 查看单个批次的对比表
cat /data/val-runs/<id>/comparison.md

# 4) 汇总多个 val 批次
$PY tools/val/val.py report /data/val-runs -o val-report.md --csv val-report.csv
```

## 7. 验收

- [ ] `manifest.status == "completed"`
- [ ] `checks.data_matches == true`
- [ ] `checks.models_failed == 0`
- [ ] 每个模型都有 `metrics` 和 `speed`
- [ ] 对比表与 manifest 使用同一 `id`
- [ ] 跨批次比较前确认数据和 `val_args` 一致
- [ ] 引用速度指标时注明设备和 batch

## 8. 与训练规范的关系

`val/v1` 只验证已有权重，不产生新权重，也不改变训练 manifest。
训练使用 [`../training/SPEC.md`](../training/SPEC.md) 的 `train/v1`；训练后的多模型验证使用本规范。
部署导出使用 [`../export/EXPORT.md`](../export/EXPORT.md) 的 `export/v1`。
