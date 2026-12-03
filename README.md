# ultralytics-runtime-toolkit

## Tools

- [`tools/model-blueprint/`](tools/model-blueprint/BLUEPRINT.md)：模型蓝图编辑器，只负责 YAML 结构编辑与校验。
- [`tools/training/`](tools/training/SPEC.md)：训练规范 `SPEC.md` 与训练入口 `train.py`。
- [`tools/val/`](tools/val/VAL.md)：多模型验证规范 `val/v1` 与独立入口 `val.py`。
- [`tools/export/`](tools/export/EXPORT.md)：多模型多格式导出规范 `export/v1` 与独立入口 `export.py`。
- [`tools/data-tools/`](tools/data-tools/README.md)：统一数据工具（CLI + Web UI），含数据集清洗/划分/增强、视频抽帧、画框、前景合成、压缩上传。
