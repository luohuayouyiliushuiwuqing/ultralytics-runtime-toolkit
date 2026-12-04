# Ultralytics 多模型验证规范 (val/v2)

目标：给定多个训练 run 目录，按**原始数据集**分组，在同一数据条件下验证同组模型，
把每个模型的结果写回各自 run，并输出组内对比表。
数据集只使用配置文件，不复制图片和标签。

> 入口：[`val.py`](val.py)。训练见 [`../training/SPEC.md`](../training/SPEC.md)，
> 导出见 [`../export/EXPORT.md`](../export/EXPORT.md)。

## 1. Run 约定

验证工具直接读取训练 run，不再手工列模型路径：

- 模型：`<run>/weights/best.pt`
- 训练 manifest：`<run>/provenance/manifest.json`，兼容 `<run>/manifest.json`
- 数据集配置：优先使用 manifest 中的原始 `data.yaml`；原文件缺失时使用
  `<run>/provenance/data.yaml` 加 manifest 中的绝对 `dataset.root`
- 不复制图片、标签或数据集目录

## 2. 分组规则

1. 以 manifest 中 `dataset.root`（缺省为 `data.yaml` 父目录）的绝对路径作为数据集主键。
2. 同一 root 下，`split_fingerprint` 或类别表不一致时直接报错，不混合比较；
   `data_yaml` 路径和 sha256 作为溯源信息保留。
3. 同一组内模型名必须唯一；不同数据集分别输出对比结果。
4. 只有同一组内的模型才允许横向比较。

## 3. 配置格式

完整示例见 [`configs/val.example.yaml`](configs/val.example.yaml)。

### 3.1 使用数据集自带验证集

```yaml
runs:
  - /data/runs/run_yolov8n_relu
  - /data/runs/run_yolov8n_silu

mode: dataset
split: val
profile: dataset-val
out: /data/val-comparisons/uavqc

val:
  imgsz: 640
  batch: 16
  device: 0
  workers: 8
  conf: 0.001
  iou: 0.7
```

### 3.2 用户提供验证集

`val_data` 支持两种形式：

```yaml
mode: custom
val_data: /data/datasets/uavqc_custom/data.yaml
```

或：

```yaml
mode: custom
val_data: /data/datasets/uavqc_custom
```

工具会把配置中的相对 `path` 转为绝对路径，并在缺少 `train` 键时补成验证 split
（Ultralytics 要求）。第二种目录必须包含：

```text
uavqc_custom/
├── images/
└── labels/
```

工具会生成临时验证配置，`path` 指向该目录，`train`/`val` 都指向 `images`，
类别名取原数据集；不复制图片和标签。

| 字段 | 必填 | 说明 |
|---|---|---|
| `runs` | 是 | 训练 run 目录列表 |
| `mode` | 否 | `dataset`（默认）或 `custom` |
| `split` | 否 | 默认 `val`；`train/val/test` |
| `profile` | 否 | 输出子目录名；默认 `dataset-<split>` 或 `custom-<name>` |
| `out` | 是 | 组内对比结果根目录 |
| `val_data` | custom 时必填 | `data.yaml` 或包含 `images/`、`labels/` 的父目录 |
| `val` | 否 | 传给 `model.val()` 的参数 |
| `notes` | 否 | 人工说明 |

`val` 中不允许出现 `model/data/project/name/split/task/exist_ok/save_dir/plots`，
这些由工具接管；`plots` 固定为 `true`，用于生成默认验证图像和指标图。

## 4. 输出目录

每个模型的结果写回各自 run：

```text
<run>/val/<profile>/<model>/
├── metrics.json
├── metrics.csv
├── result.json
├── job.json
├── console.log
├── confusion_matrix.png
├── PR_curve.png
├── F1_curve.png
├── val_batch0_labels.jpg
└── val_batch0_pred.jpg
```

组内对比写到 `out`：

```text
<out>/
├── summary.json
├── _prepared/<group>/...          # 运行时 data.yaml（绝对路径），不复制数据
└── <group>/
    ├── group.json
    ├── summary.json
    ├── comparison.md
    └── comparison.csv
```

默认验证图由 Ultralytics `plots=True` 生成。
额外的全量预测图留给后续 UI 生成，不在本工具默认输出。

## 5. 对比表

`comparison.md` / `comparison.csv` 列：

```text
run, model, status, params, act, mAP50-95, mAP50, precision, recall,
top1, infer_ms, save_dir, error
```

- 检测/OBB 使用 `(B)`，分割 `(M)`，姿态 `(P)`。
- 分类使用 `top1`，mAP 列为 `-`。
- 失败模型保留在表中，`error` 给出原因。
- `infer_ms` 只用于同设备、同 batch 的横向比较。

## 6. 失败与覆盖

- 单个模型失败记为 `failed`，其余模型继续。
- 全部成功 `completed`；部分成功 `partial`；全部失败 `failed`。后两者退出码为 `1`。
- 目标 `<run>/val/<profile>` 或 `<out>/<group>` 已存在时直接报错，不覆盖。

## 7. 流程

```bash
PY=/path/to/venv/bin/python

# 预检：检查 run、数据分组、验证集、输出冲突，不创建目录
$PY tools/val/val.py run tools/val/configs/xxx-val.yaml --dry-run

# 验证：结果写回各 run 的 val/，组内对比写到 out
$PY tools/val/val.py run tools/val/configs/xxx-val.yaml
```

## 8. 验收

- [ ] 同一组内所有 run 的数据路径、`data_yaml_sha256`、`split_fingerprint` 一致
- [ ] 每个模型目录都有 `metrics.json`、`metrics.csv` 和默认验证图
- [ ] `summary.status == "completed"`
- [ ] `comparison.md/csv` 与 run 内结果一致
- [ ] 未复制数据集图片或标签

## 9. Web UI

本地管理页面：

```bash
$PY tools/val/server.py --root /data/runs --root /data/val-comparisons --port 8765
```

打开 `http://127.0.0.1:8765/`。页面提供：

- Runs：按数据集分组查看 run、模型参数、git/版本、已有 val/export。
- New Val：勾选同数据集 run，选择 `dataset` / `custom` 模式，预检并启动验证。
- Job：查看 `val.py` 实时日志和任务状态。
- Results：查看组内对比表、mAP 柱状图、confusion matrix、PR/F1 曲线和验证批次图。

UI 只调用固定 `val.py run` 命令，不执行任意 shell；`--root` 同时作为文件服务白名单。
