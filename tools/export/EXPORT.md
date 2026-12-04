# Ultralytics 多模型导出规范 (export/v2)

目标：从多个训练 run 目录读取 `weights/best.pt`，按配置导出部署格式，
产物直接写入各 run 的 `export/`。所有导出文件平铺，不再创建格式二级目录。

> 入口：[`export.py`](export.py)。训练见 [`../training/SPEC.md`](../training/SPEC.md)，
> 验证见 [`../val/VAL.md`](../val/VAL.md)。

## 1. Run 约定

- 模型：`<run>/weights/best.pt`，可选 `weights/last.pt`（配置 `weights: last`）
- 训练 manifest：`<run>/provenance/manifest.json`，兼容 `<run>/manifest.json`
- 导出目录：`<run>/export/`
- 导出参数和结果写入 `<run>_<format>.json`
- 不移动、不覆盖 `weights/`

## 2. 命名规则

假设 run 名为 `runA`，导出 ONNX：

```text
<runA>/export/
├── runA.onnx           # 导出模型
└── runA_onnx.json      # 本次导出参数、源模型哈希、产物哈希、状态
```

其他格式同理：

```text
runA.engine + runA_engine.json
runA.torchscript + runA_torchscript.json
```

目录型格式（如 OpenVINO）保持一层平铺：

```text
runA_openvino/ + runA_openvino.json
```

模型文件使用 run 名 + 格式后缀；JSON 使用 `<run>_<format>.json`。
不允许再创建 `<format>/` 之类的二级子目录。

## 3. 配置格式

完整示例见 [`configs/export.example.yaml`](configs/export.example.yaml)。

```yaml
runs:
  - /data/runs/run_yolov8n_relu
  - /data/runs/run_yolov8n_silu

weights: best                       # best | last

formats:
  onnx:
    imgsz: [480, 640]
    opset: 17
    simplify: false
    dynamic: false
  engine:
    half: true
    workspace: 4

export:                             # 所有格式共用
  batch: 1
  device: 0
  nms: false
```

`formats` 也支持列表：

```yaml
formats: [onnx, torchscript]
```

或：

```yaml
formats:
  - format: onnx
    opset: 17
  - format: engine
    half: true
```

| 字段 | 必填 | 说明 |
|---|---|---|
| `runs` | 是 | 训练 run 目录列表 |
| `weights` | 否 | 默认 `best`；可选 `last` |
| `formats` | 是 | 格式列表或 `format: overrides` 映射 |
| `export` | 否 | 传给 `model.export()` 的公共参数 |
| `notes` | 否 | 人工说明 |

`export` 和格式覆盖中不允许出现 `model/format/task/run/project/exist_ok/save_dir`，
这些由工具接管。INT8 校准需要 `data` 时使用绝对路径。

## 4. 导出 JSON

每个产物对应一个 JSON，至少包含：

| 字段 | 内容 |
|---|---|
| `schema` | 固定 `export/v2` |
| `status` | `ok` / `failed` |
| `run` / `model` / `model_sha256` | 来源 run 与源权重 |
| `format` / `args` | 格式和最终导出参数 |
| `artifact` | 产物路径 |
| `kind` / `size` / `sha256` / `files` | 文件或目录树指纹 |
| `duration_s` / `created_at` | 导出耗时与时间 |
| `environment` | ultralytics/torch/CUDA/Python/GPU 等 |
| `error` / `traceback` | 仅失败时 |

导出失败也会写 JSON，避免静默失败；同一路径已存在时拒绝覆盖。

## 5. 流程

```bash
PY=/path/to/venv/bin/python

# 预检：检查 run、权重、格式参数和输出冲突，不创建文件
$PY tools/export/export.py run tools/export/configs/xxx-export.yaml --dry-run

# 导出：每个 run 的产物写入各自 export/
$PY tools/export/export.py run tools/export/configs/xxx-export.yaml
```

## 6. 验收

- [ ] `<run>/export/<run>.<ext>` 存在（目录格式为 `<run>_<format>/`）
- [ ] `<run>_<format>.json` 的 `status == "ok"`
- [ ] JSON 中的 `sha256` 与产物一致
- [ ] 源权重 `weights/<best|last>.pt` 未被修改
- [ ] `export/` 下没有额外二级格式目录
