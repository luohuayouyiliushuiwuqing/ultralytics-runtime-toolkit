# Ultralytics 模型训练规范 (train/v1)

目标：任何一个 run 目录，**只看目录本身**就能回答——模型结构是什么、数据是哪一版、参数是什么、跑在什么环境、结果是多少。
所有指纹由 `tools/training/train.py` 自动采集并写入 `provenance/manifest.json`，不靠人工填表。

> 本规范约束**单次训练**本身。消融/对照实验的设计、变量控制和汇总报告不在本规范范围内；
> 消融配置可以复用本规范，但本工具不负责判断“两次训练是否构成有效消融”。
>
> 训练参数的自动探测与压力测试设计见 [AUTOTUNE.md](AUTOTUNE.md)（设计稿，尚未实现）。

## 1. 适用范围

- 任务：`detect`（默认）、`segment`、`classify`、`pose`、`obb`，统一用 `task:` 声明。
- 训练入口：`yolo <task> train`。`train.py` 只负责生成命令、冻结输入、落盘溯源和训练后校验。
- 一个 run = 一次训练。断点续训沿用同一个 run，必须在 `notes` 写明续训起点。

## 2. 硬性规则

1. **模型来源必须可复现。**
   - 自定义结构一律 `model: <yaml>`，YAML 必须显式写 `activation:` 和 `nc:`。
   - 从权重初始化时，`.pt` 只能放在 `pretrained:`，`model:` 保持 YAML。
   - YAML 的 `activation:` 不是默认 `nn.SiLU()` 时，**禁止** `model: <pt>`：
     `model=*.pt` 会用 checkpoint 内嵌的 YAML 重建网络，内嵌 YAML 没有 `activation:` 时激活函数会被静默换回 SiLU。
   - 只使用官方权重、且不关心自定义结构时，允许 `model: <pt>`；manifest 会记录为 `kind: pt-checkpoint` 并保留警告。
2. **`nc` 必须与数据集类别数一致。**
   - YAML 不写 `nc:`、或 `nc` 与 `data.yaml` 的类别数不一致，直接拒绝训练。
   - 确需保留旧 head（例如历史异常结构）时，配置写 `allow_nc_remap: true`；该 run 会被标记为 variant，不能与标准结构直接比较。
3. **数据版本必须固定，但不在 run 内复制数据集。**
   - run 期间不得修改 `data.yaml`。
   - manifest 记录原始 `data.yaml` 路径、sha256、类别表、每个 split 的图片/标签/框数和 split 指纹
     （split 指纹 = 排序后的图片相对路径 + 标签文件内容）。
   - `provenance/data.yaml` 只保存数据配置文件，不复制图片、标签或数据目录。
   - 训练后 `verify` 会比对 `provenance/data.yaml`；不一致的 run 不得用于结论。
4. **禁止覆盖已有 run。** `project/id` 已存在且含 `results.csv`、`args.yaml` 或 `weights/` 时直接报错，换 `id`。
5. **参数以解析后为准。** manifest 同时保存 `hparams_requested`（配置写的）和 `hparams_resolved`（训练后从 `args.yaml` 读回的）。
6. **环境、时间和代码版本必须留痕。**
   - 记录主要包版本：ultralytics、torch、torchvision、numpy、opencv、
     pillow、pyyaml、onnx、onnxruntime。
   - 记录 `started_at`、`finished_at`、`duration_seconds`。
   - 记录训练配置所在项目、工具仓库、ultralytics 仓库的 commit、branch、dirty、describe 和 tag。
   - 同时写出 `tags.json`、`provenance/environment.json`、`provenance/git.json`，便于直接追溯。
7. **训练参数只用于对比。**
   - `args.yaml` 保留 Ultralytics 解析后的完整参数。
   - manifest 的 `comparison` 只保留验证对比需要的字段，不把完整参数当作核心产物。

8. **产物必须齐全。**

   ```
   <project>/<id>/
   ├── tags.json              # 平铺追溯标签：版本、时间、git、数据/模型哈希
   ├── provenance/
   │   ├── manifest.json      # run 索引与溯源记录
   │   ├── model.yaml         # YAML 训练时的模型定义副本；pt-checkpoint run 为 model.pt
   │   ├── data.yaml          # 只保存数据配置，不复制图片/标签
   │   ├── pretrained.json    # 预训练权重指纹与来源
   │   ├── environment.json   # 包版本、CUDA/Python/GPU 等
   │   └── git.json           # project/toolkit/ultralytics 的 git 详情
   ├── args.yaml              # ultralytics 原生完整参数，用于验证前对比
   ├── results.csv
   ├── console.log
   ├── *.png / *.jpg          # 训练时原生验证图与指标曲线
   ├── weights/{best,last}.pt # 模型固定位置，不改变
   ├── val/                   # 可选：val.py 写回本 run 的验证结果
   └── export/                # 可选：export.py 平铺写入导出模型和参数 JSON
   ```

   `val/` 和 `export/` 由对应工具按需创建；训练工具不会移动或重写 `weights/`。

9. **验收必须通过。** `checks.structure_matches == true`；否则必须在 `notes` 写明例外，并按 variant 处理，不得当作标准结果。
10. **可比性判据。** 只有 `dataset.data_yaml_sha256`、`dataset.split_fingerprint`、`pretrained.sha256`、
   `seed`、`imgsz`、`epochs`、`batch` 都一致的 run 才可直接比较。报告指标时必须同时给 `best_epoch` 与 `stopped_early`。
11. **可复现声明要诚实。** `deterministic: true` 只表示已开启确定性开关；GPU 上仍可能因 cuDNN、驱动、硬件差异产生非逐位一致。

## 3. 配置格式

训练配置是普通 YAML，路径相对配置文件所在目录解析。完整示例见
[`configs/train.example.yaml`](configs/train.example.yaml)。

```yaml
id: yolov8n_relu__uavqc__baseline
task: detect                      # detect | segment | classify | pose | obb
model: ../../model-blueprint/models/yolov8n_relu.yaml
data: /data/datasets/uavqc/data.yaml
pretrained: /data/models/yolov8n_relu.pt
pretrained_source: "官方 COCO yolov8n，57 个 SiLU 换 ReLU，未再训练"
allow_nc_remap: false
notes: ""

train:                            # 原样传给 yolo <task> train
  epochs: 300
  imgsz: 640
  batch: 16
  device: 0
  workers: 8
  seed: 0
  deterministic: true
  amp: true
  patience: 50
  project: /data/runs             # run 根目录；相对路径按配置文件目录解析
```

| 字段 | 必填 | 说明 |
|---|---|---|
| `id` | 是 | run 名，同时是目录名；`[A-Za-z0-9][A-Za-z0-9._-]*`，不含 `/` 和空格 |
| `task` | 否 | 默认 `detect` |
| `model` | 是 | `.yaml` 或 `.pt`；`.pt` 仅用于纯官方权重起步 |
| `data` | 是 | `data.yaml` 路径 |
| `pretrained` | 否 | 预训练权重；与 `model: <pt>` 互斥 |
| `pretrained_source` | 有 `pretrained` 时必填 | 权重来源、是否改过、是否再训练 |
| `allow_nc_remap` | 否 | 默认 `false`；为 `true` 时允许 `nc` 与数据集不一致，并标记 variant |
| `notes` | 否 | 续训、异常、已知限制等人工说明 |
| `train` | 是 | 传给 ultralytics 的超参；`model/data/pretrained` 不可写在 `train`，`project/name` 由工具处理 |

`train.name` 若出现必须等于 `id`；工具始终用 `id` 作为 run 目录名。

## 4. run 命名

推荐：

```
<模型>__<数据集>__<变量或用途>__<YYYYMMDD-HHMM>
```

示例：

```
yolov8n_relu__uavqc__baseline__20261130-1400
yolov8n_relu__uavqc__imgsz512__20261130-1530
yolo26x_relu__uavqc__prod__20261201-0900
```

双下划线分隔，可 grep、可排序。名字里看不出差异的变量必须写进 `notes`。

## 5. manifest.json

顶层结构：

```json
{
  "schema": "train/v1",
  "id": "yolov8n_relu__uavqc__baseline",
  "task": "detect",
  "status": "completed",
  "config": "/path/to/train.yaml",
  "config_sha256": "…",
  "created_at": "2026-11-30T14:00:00+08:00",
  "started_at": "2026-11-30T14:00:00+08:00",
  "finished_at": "2026-11-30T16:30:00+08:00",
  "duration_seconds": 9000.0,
  "git": {},
  "command": ["yolo", "detect", "train", "..."],
  "model": {},
  "pretrained": {},
  "dataset": {},
  "environment": {},
  "hparams_requested": {},
  "hparams_resolved": {},
  "comparison": {},
  "result": {},
  "checkpoints": {},
  "checks": {},
  "warnings": [],
  "notes": ""
}
```

| 字段 | 内容 |
|---|---|
| `config` / `config_sha256` | 训练配置路径与 sha256 |
| `started_at` / `finished_at` / `duration_seconds` | 训练开始、结束与耗时 |
| `git` | `project`、`toolkit`、`ultralytics` 三个仓库的 commit/branch/dirty/describe/tags |
| `model` | `kind`、`yaml_sha256`（YAML 训练）或权重 `sha256`（pt 训练）、`nc_declared`、`nc_build`、`conv_act_counts`、`params` |
| `pretrained` | `path`、`sha256`、`conv_act_counts`、`params`、`source`；从头训练为 `null` |
| `dataset` | `data_yaml_sha256`、`classes`、`splits`、`split_fingerprint`（图片路径 + 标签内容） |
| `environment` | Python/平台/GPU/CUDA、主要包版本（`packages`）及兼容字段 |
| `hparams_requested` | 配置里的 `train` 段 |
| `hparams_resolved` | 训练后从 `args.yaml` 读回的全部生效参数 |
| `comparison` | 只给验证对比使用的参数子集，如 `imgsz/epochs/batch/seed/optimizer/lr0` |
| `result` | `best_epoch`、`epochs_completed`、`stopped_early`、`metrics` |
| `checkpoints` | `best`/`last` 的 sha256、参数量、Conv 激活构成 |
| `checks` | 声明结构与保存权重的一致性结论 |

`created_at` 是 manifest 创建时间；`started_at` 是训练开始时间；
`finished_at` / `duration_seconds` 在训练结束或失败后写入。
`status` 为 `running`、`completed`、`failed` 或 `backfilled`。
训练失败也会留下 manifest、`tags.json` 与 `console.log`，便于定位。

### 可追溯标签 `tags.json`

`tags.json` 是给人和脚本直接读取的平铺标签，包含：

- `run_id` / `status` / `config` / `config_sha256`
- `started_at` / `finished_at` / `duration_seconds`
- `git_project_commit` / `git_project_short_commit` / `git_project_branch` / `git_project_dirty`
- `git_project_describe` / `git_project_tags` / `git_toolkit_commit` / `git_ultralytics_commit`
- `packages` 及各主要包版本
- `dataset_data_yaml` / `dataset_data_yaml_sha256` / `dataset_split_fingerprint`
- `model_sha256` / `best_sha256` / `last_sha256`

## 6. 一致性判据

`train.py verify RUN_DIR` 的退出码：

| 退出码 | 含义 |
|---|---|
| `0` | 激活、参数量、数据副本都一致 |
| `1` | `conv_act_counts` 与声明不符（典型：激活泄漏） |
| `2` | 参数量与声明不符（典型：`nc` 不一致或 head remap） |
| `3` | `provenance/data.yaml` 与 manifest 记录的 sha256 不符，或副本缺失 |
| `4` | `provenance/manifest.json` 或 `weights/best.pt` 缺失 |

核心字段：

- `checks.activation_matches`：声明结构与 `best.pt` 的 Conv 激活构成必须完全相等。
- `checks.params_matches`：声明结构与 `best.pt` 的参数量必须相等。
- `checks.data_matches`：`provenance/data.yaml` 的 sha256 必须等于 manifest 记录值。
- `checks.structure_matches`：以上三项没有 `false`。

## 7. 流程

以下命令中的 `PY` 指装有 `ultralytics` 与 `torch` 的 Python 解释器。

```bash
PY=/path/to/venv/bin/python

# 1) 预检：构建模型、算数据指纹、打印最终命令，不创建 run 目录
$PY tools/training/train.py run tools/training/configs/xxx.yaml --dry-run

# 2) 训练；结束后自动写 provenance/ 并做结构校验
$PY tools/training/train.py run tools/training/configs/xxx.yaml

# 3) 独立复核权重与数据副本
$PY tools/training/train.py verify /data/runs/<id>

# 4) 汇总已有 run
$PY tools/training/train.py report /data/runs -o report.md

# 历史 run：只读 args.yaml + 权重补 manifest，不改训练产物
$PY tools/training/train.py backfill /data/runs/<id> --pretrained-source "..."
```

`backfill` 用于规范上线前已经存在的 run。它不会修改权重、`results.csv` 或 `args.yaml`，
只补 `provenance/`；`hparams_requested` 为 `null`，`notes` 会标注为 backfilled。
`args.yaml` 里的相对路径按执行 backfill 时的当前目录解析，历史 run 建议使用绝对路径。

## 8. 训练前检查

- [ ] `model` 是 YAML，或明确接受官方 `.pt` 起步
- [ ] YAML 显式写了 `activation:` 和 `nc:`
- [ ] `nc` 等于 `data.yaml` 类别数，或已决定 `allow_nc_remap: true`
- [ ] `pretrained` 与 `pretrained_source` 已填，且与 `model` 不冲突
- [ ] `id` 未被占用
- [ ] `seed`、`imgsz`、`epochs`、`batch`、`device` 已明确
- [ ] 已跑过 `--dry-run`，确认模型激活构成、参数量、数据 split 指纹

## 9. 训练后检查

- [ ] `verify` 退出码为 `0`
- [ ] `manifest.status == "completed"`
- [ ] `checks.structure_matches == true`
- [ ] `result.best_epoch` 与 `stopped_early` 已记录
- [ ] `weights/best.pt` 与 `weights/last.pt` 存在
- [ ] `tags.json`、`provenance/environment.json`、`provenance/git.json` 存在
- [ ] `started_at`、`finished_at`、`duration_seconds` 与项目 git commit 已记录
- [ ] 结论引用的是 `best.pt`，不是训练中途的其他权重

## 10. 常见失败

| 现象 | 原因 | 处理 |
|---|---|---|
| 激活构成出现 SiLU | `model` 指向 `.pt`，内嵌 YAML 无 `activation` | 改成 `model: <yaml>` + `pretrained: <pt>` |
| 参数量比预期大 | YAML 的 `nc` 与数据集类别数不一致，分类头保留旧宽度 | 改 `nc`；确需保留则 `allow_nc_remap: true` 并标 variant |
| split 指纹变化 | 数据集增删图片、改标注或重排 | 固定数据版本后重训，旧 run 不参与对比 |
| `data_matches == false` | `provenance/data.yaml` 被改动 | 该 run 作废，重新训练 |
| `stopped_early == true` | 早停触发 | 报告时注明实际训练轮数，不与满预算 run 直接比较 |

## 11. 与实验管理的关系

本规范只保证**单次训练**可追溯、可复核。消融、超参搜索、跨模型对比等实验管理需要额外约定：
一次只改一个变量、基线 id、可比性判据、汇总表格式。这些不属于 `train/v1`，不要写进本工具的 manifest，
也不要用本工具的 `report` 代替实验结论。

训练后的多模型验证使用 `val/v2`，入口为 `tools/val/val.py`，见 [`../val/VAL.md`](../val/VAL.md)。
部署导出使用 `export/v2`，入口为 `tools/export/export.py`，
见 [`../export/EXPORT.md`](../export/EXPORT.md)。
