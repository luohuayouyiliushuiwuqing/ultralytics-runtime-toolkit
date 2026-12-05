# 通用 YOLO 训练参数自动压力测试方案

> 状态：设计稿 + MVP 已实现，入口见 [autotune.py](autotune.py)。
>
> 当前 MVP 支持 Ultralytics 或自定义命令模板、candidates 模式的 batch/workers/cache/amp
> 探针、GPU/主机监控、判定、summary/decision、断点续跑和并发锁。
> 尚未实现：batch auto 二分、多卡 DDP 感知、Web UI 页面。
> 真实 run 默认会检查 GPU 是否被其他进程占用；忙时拒绝启动，除非 device=cpu/mps
> 或显式传 --allow-busy-gpu。
>
> 相关规范：[SPEC.md](SPEC.md)（单次训练，train/v1）。

目标：不绑定具体模型、数据集和硬件，输入一份配置即可自动完成 batch、workers、cache、AMP 等参数的探测、判定和记录。

## 0. 快速开始

    # 只打印计划，不训练
    python tools/training/autotune.py plan tools/training/configs/autotune.example.yaml

    # 预检并打印将执行的探针，不创建 run 目录
    python tools/training/autotune.py run tools/training/configs/autotune.example.yaml --dry-run

    # 真正运行探针（会启动短训练，请确认 GPU 空闲）
    python tools/training/autotune.py run tools/training/configs/autotune.example.yaml

    # 查看已有结果
    python tools/training/autotune.py report /data/autotune/uavqc_autotune

输出目录包含 run_manifest.json、state.json、probes.jsonl、decision.json、summary.md
和 probes/<stage>/<probe_id>/。每个探针目录保留命令、日志、results.csv 以及
GPU/host 采样 CSV。

探针实际使用的数据配置是 run_dir/probe_data.yaml：path 已归一化为绝对路径，
避免 Ultralytics 按当前工作目录解析相对 path。原始 data.yaml 仍记录在
run_manifest.json 的 dataset 指纹中。

## 1. 设计原则

- **真实短轮训练优先**：不依赖 AutoBatch 或纯合成前向；最终判定必须来自真实训练探针。
- **配置化**：模型、数据、命令、候选值、阈值、监控项都写在配置里，脚本不写死。
- **适配器化**：训练框架、数据集、硬件通过接口接入，核心调度不关心具体实现。
- **可审计**：每次探针都有配置、原始日志、时间序列和判定理由。
- **可恢复**：进程中断后能从 `state.json` 继续，不重复已完成探针。
- **安全优先**：超时、主机内存不足、温度过高、OOM 都要能自动终止并记录。

## 2. 配置输入（示例结构）

```yaml
run:
  name: my_autotune
  output_dir: /path/to/autotune
  resume: true
  lock: true

trainer:
  kind: ultralytics          # ultralytics | torchrun | custom
  command: "python -m yolo detect train ..."
  data: /path/to/data.yaml
  model: /path/to/model.yaml
  imgsz: 640
  task: detect
  probe_epochs: 2
  confirm_epochs: 10
  base_args:
    amp: true
    optimizer: auto
    cos_lr: true
    close_mosaic: 20
    seed: 0

search:
  batch:
    mode: candidates         # candidates | auto
    candidates: [64, 96, 128, 160, 192, 256, 320, 384, 448, 512, 640]
    granularity: 8
    mem_limit_ratio: 0.92
    throughput_plateau_ratio: 0.03
  workers:
    mode: candidates
    candidates: [4, 8, 12, 16]
    throughput_ratio: 0.98
    gpu_util_target: 0.95
    cpu_limit_pct: 85
  cache:
    modes: [false, disk]     # ram 仅在显式允许时加入
    gain_threshold: 0.10
    min_free_disk_gib: 30
  amp:
    candidates: [true]       # 需要时可加 false

monitor:
  gpu_interval_s: 1
  host_interval_s: 1
  gpu_temp_limit_c: 85
  host_ram_reserve_gib: 8
  probe_timeout_s: 1800

decision:
  require_no_oom: true
  require_exit_zero: true
  prefer_smaller_on_tie: true

record:
  keep_probe_weights: false
  write_summary_md: true
  write_summary_png: true
```

## 3. 抽象层

### TrainerAdapter

负责把配置翻译成实际训练命令，并解析结果。

```text
build_command(config) -> list[str]
parse_epochs(log_path, results_csv) -> list[EpochMetrics]
detect_oom(log_text, exit_code) -> bool
get_weights_dir(run_dir) -> Path
```

实现可以是 Ultralytics、MMDetection、Detectron2 或自定义训练循环。

### DatasetAdapter

```text
get_train_count(data_cfg) -> int
get_val_count(data_cfg) -> int
estimate_cache_size(data_cfg, imgsz) -> GiB
validate(data_cfg) -> list[Warning]
```

### HardwareAdapter

```text
get_gpu_info() -> list[GpuInfo]      # 显存、型号、驱动
get_cpu_count() -> int
get_ram() -> RamInfo
get_disk_free(output_dir) -> GiB
```

### ProbeRunner / Monitor / DecisionEngine / Reporter

- `ProbeRunner`：启动子进程、超时 kill、捕获退出码。
- `Monitor`：采样 GPU/CPU/RAM/温度，写 CSV。
- `LogParser`：识别 epoch 边界、OOM、验证阶段。
- `DecisionEngine`：按规则选参数并生成理由。
- `Reporter`：生成 `summary.md`、`decision.json`、图表。

## 4. 探针协议

每个探针是一个独立的短训练：

- `probe_epochs=2`（至少 2，推荐 3）
- `val=False`
- `save=False`（只保留日志和指标）
- `plots=False`
- 固定 `seed`、`imgsz`、数据、优化器和增强参数
- 第 1 个 epoch 视为预热，稳态取第 2 个 epoch（或第 2–3 的中位数）
- 探针目录独立，结束后可删除权重

探针唯一变量由阶段决定：batch 阶段只变 batch；workers 阶段只变 workers；cache 阶段只变 cache。

## 5. 搜索算法

### 5.1 Batch 搜索

两种模式：

**candidates 模式**：按配置列表从大到小试；适合候选已知的场景。

**auto 模式**：

1. 从保守值开始（如 8 或 16），按 1.5–2 倍递增，直到 OOM 或达到 `batch_max`。
2. 在“最后成功值”和“首次失败值”之间二分，粒度对齐到 `granularity`。
3. 对候选值跑探针，记录峰值显存、吞吐、是否 OOM。
4. 选择满足硬约束的最大 batch；如果更大 batch 的吞吐提升小于 `throughput_plateau_ratio`，选更小的稳定值。

判定公式：

```text
stable = exit_code == 0 and not oom and peak_mem <= mem_limit_ratio * total_mem
plateau = (throughput_best - throughput_candidate) / throughput_best <= throughput_plateau_ratio
choose = max(batch where stable and plateau and host_ram_ok)
```

### 5.2 Workers 搜索

固定 batch、cache、AMP，扫 workers 候选。

- 稳态吞吐取第 2–3 epoch 中位数
- GPU 利用率取训练阶段样本的中位数/P90
- 选满足以下条件的最小 workers：

```text
throughput >= throughput_ratio * max_throughput
gpu_util_median >= gpu_util_target
cpu_pct <= cpu_limit_pct
host_ram_ok
```

如果没有任何候选达到 GPU 目标，选择吞吐最高者，并标记“数据管线瓶颈”。

### 5.3 Cache 搜索

- 估算缓存大小：`train_count × decoded_image_bytes`；磁盘模式再乘安全系数。
- 只比较 `none/False` 与 `disk`；`ram` 仅在显式允许且 RAM 余量充足时加入。
- 第 1 epoch 包含缓存构建，稳态取第 2 epoch。
- `disk` 仅在吞吐提升 ≥ `gain_threshold` 且磁盘余量足够时采用。

### 5.4 AMP / 精度搜索

默认 `amp=True`。只有出现 NaN、梯度异常或训练不稳定时，才把 `amp=False` 加入候选。

## 6. 判定引擎

采用“字典序 + 阈值”而不是单一加权分数，便于解释：

1. **可行性**：无 OOM、无 SIGKILL、退出码 0、显存/主机内存/温度达标。
2. **吞吐**：优先高吞吐。
3. **GPU 饱和**：中位利用率达到目标。
4. **稳定性**：显存余量更大、workers 更小、batch 更小者优先。
5. **可复现**：同配置重复两次，吞吐差异 >10% 时标记为噪声，需重测。

输出示例：

```json
{
  "selected": {"batch": 256, "workers": 8, "cache": false, "amp": true},
  "reasons": [
    "batch 320 OOM at epoch 1",
    "batch 256 peak 38.2/48.0 GiB (79.6%), throughput 512 img/s",
    "workers 8 reaches 99% of best throughput with GPU median 96%",
    "workers 16 no throughput gain and CPU 94%"
  ],
  "rejected": [{"batch": 320, "reason": "OOM"}, {"workers": 16, "reason": "CPU contention"}]
}
```

## 7. 记录格式

```text
autotune/
├── run_manifest.json        # 环境、配置、版本、哈希
├── state.json               # 已完成/待执行探针，支持断点续跑
├── probes.jsonl             # 每次探针一行
├── summary.md
├── summary.png
├── decision.json
└── probes/
    └── {model}/{stage}_{config}/
        ├── args.yaml
        ├── results.csv
        ├── probe.log
        ├── gpu.csv          # ts, util, mem, power, temp
        ├── host.csv         # ts, rss, available, cpu, load
        └── meta.json
```

`probes.jsonl` 推荐字段：

```json
{
  "probe_id": "modelA/batch_256",
  "model": "modelA",
  "stage": "batch",
  "config": {"batch": 256, "workers": 8, "cache": false, "amp": true, "imgsz": 640},
  "status": "ok",
  "exit_code": 0,
  "oom": false,
  "epoch_times_s": [42.1, 40.8],
  "steady_epoch_s": 40.8,
  "throughput_img_s": 497.2,
  "gpu_util": {"median": 98, "p90": 100, "max": 100, "ge90_pct": 97.5},
  "gpu_mem_peak_gib": 38.2,
  "host_ram_min_gib": 22.4,
  "cpu_pct": 71.3,
  "val": null,
  "artifacts": {"log": "...", "gpu_csv": "...", "host_csv": "..."}
}
```

## 8. 编排与安全

```text
preflight -> plan probes -> for each probe:
  check GPU idle -> start monitor -> run subprocess -> parse -> record -> cleanup
  if OOM/RAM low/timeout/temp high: mark failed, stop or fallback
-> decide -> confirm run -> report
```

- 子进程组超时 kill，避免残留 worker
- 每个 GPU 独立采样；多卡时按 rank 记录
- 主机可用内存低于阈值立即终止
- 温度/功耗异常暂停并标记
- 同一输出目录加 lockfile，防止并发写
- 探针权重默认删除，只保留日志和指标

## 9. 泛化矩阵

| 维度 | 变化 | 需要适配的部分 |
|---|---|---|
| 任务 | detect/segment/classify/pose | metrics parser、loss/val 解析、命令模板 |
| 框架 | Ultralytics/MMDetection/Detectron2/自定义 | TrainerAdapter |
| GPU 数 | 单卡/多卡 DDP | batch 是每卡值，记录 world_size；监控每卡 |
| 数据集 | 任意 data.yaml | DatasetAdapter 自动取 train/val 数量 |
| 硬件 | 不同显存/核数/内存 | 阈值用比例，不写死绝对值 |
| 精度 | AMP/FP16/BF16 | precision 候选与稳定性判定 |
| 输入尺寸 | 固定或可搜索 | imgsz 作为配置；默认固定 |
| 缓存 | none/disk/ram | 按 RAM/磁盘余量自动决定是否开放 ram |

## 10. 最小可行版本与进阶

### MVP

- 单卡、Ultralytics、固定候选列表
- batch → workers → cache → 10 轮确认
- `probes.jsonl` + `summary.md` + `decision.json`

### 进阶

- batch 自动二分、workers 自动从 CPU 核数生成
- 断点续跑、多模型队列、多卡 DDP
- 重复实验与噪声估计
- 自动生成对比图、失败原因聚类

## 11. 验收标准

- 对已知手工结果能复现到 ±1 个 batch 档位
- 所有判定都能追溯到原始日志和 CSV
- 不出现主机 OOM、残留进程、覆盖已有输出
- 相同配置重复运行，吞吐差异在可解释范围内
- `decision.json` 能说明“为什么选它、为什么不选更大的 batch/更多 workers”
