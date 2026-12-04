# ultralytics-runtime-toolkit

## 环境

Python 包版本由 uv 锁定：`pyproject.toml` 固定顶层依赖，`uv.lock` 锁定全部传递依赖
（含 torch 的 CUDA 构建来源）。

```bash
uv sync              # 按锁文件安装/校准 .venv（--inexact 保留额外包）
uv lock              # 调整 pyproject 依赖后重新锁定
uv lock --check      # 校验锁文件与 pyproject 是否一致
```

前端依赖由 `tools/webui/frontend/package-lock.json` 锁定；`./begin.sh` 一键构建启动。

## Tools

- [`tools/model-blueprint/`](tools/model-blueprint/BLUEPRINT.md)：模型蓝图编辑器，只负责 YAML 结构编辑与校验。
- [`tools/training/`](tools/training/SPEC.md)：训练规范 `SPEC.md` 与训练入口 `train.py`；
  run 目录会写 `tags.json`、`provenance/environment.json`、`provenance/git.json`；
  自动调参 MVP 见 [`autotune.py`](tools/training/autotune.py)，设计见 [`AUTOTUNE.md`](tools/training/AUTOTUNE.md)。
- [`tools/val/`](tools/val/VAL.md)：run-based 多模型验证规范 `val/v2`、入口 `val.py`
  和本地 Web UI `server.py`。
- [`tools/export/`](tools/export/EXPORT.md)：run 内平铺导出规范 `export/v2` 与独立入口 `export.py`。
- [`tools/data-tools/`](tools/data-tools/README.md)：统一数据工具（CLI + Web UI），含数据集清洗/划分/增强、视频抽帧、画框、前景合成、压缩上传。
- [`tools/webui/`](tools/webui/README.md)：FastAPI + Vue 统一工作台，汇总模型、训练、验证、导出可视化。
