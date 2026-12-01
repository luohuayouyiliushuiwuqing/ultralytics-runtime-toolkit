#!/usr/bin/env python3
"""Unified CLI for dataset preparation, enhancement and video/foreground tools.

Core dataset commands come from enhance.py; advanced commands come from the
vendored cv_data_tools package. Start the browser UI with "datatools.py web".
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DATA_COMMANDS = {
    "count",
    "empty-labels",
    "sample",
    "crop",
    "augment",
    "find-unlabeled",
    "remap-labels",
    "motion-blur",
    "convert-jpg",
    "filter-large",
    "split",
    "extract",
    "rename",
    "split-folders",
    "voc2yolo",
    "record-video",
}

ADVANCED_COMMANDS = {
    "video2img",
    "dataset_split",
    "separate_empty_labels",
    "count_labels",
    "sample_dataset",
    "download_model",
    "get_fg",
    "pipeline",
    "draw_boxes",
    "filter_foregrounds",
    "background_mask",
    "compress",
    "upload",
    "run-script",
}

HELP = """Usage: datatools.py <command> [options]

Browser UI:
  web                        启动本地 Web UI（默认 http://127.0.0.1:8765）

Dataset commands (enhance.py):
  count                      统计每个类别的目标框数量
  empty-labels               为无标签图片创建空 txt
  sample                     随机抽取图片（可带标签）
  crop                       按 YOLO 框裁剪单个目标
  augment                    albumentations 数据增强
  find-unlabeled             找出没有标签文件的图片
  remap-labels               按映射重写类别 id
  motion-blur                生成运动模糊图和扩展标签
  convert-jpg                批量转 JPG 并重命名
  filter-large               删除过大的目标框
  split                      划分 train/val/test
  extract                    按概率随机抽取成对数据
  rename                     顺序重命名图片和标签
  split-folders              切成 folder_N 目录
  voc2yolo                   VOC XML 转 YOLO
  record-video               摄像头录制

Advanced commands (cv_data_tools):
  video2img                  视频抽帧
  dataset_split              数据集划分（原 cv_data_tools 实现）
  separate_empty_labels      分离无标签图片
  count_labels               标签统计
  sample_dataset             随机抽样子集
  download_model             下载 SegFormer 模型
  get_fg                     用 SAM 生成前景
  pipeline                   前景/背景合成增强
  draw_boxes                 绘制 YOLO 框
  filter_foregrounds         过滤断裂前景
  background_mask            生成背景遮挡 mask
  compress                   压缩为 tar.zst
  upload                     SFTP 上传（命令行专用）
  run-script                 运行包内 shell 脚本

Run "datatools.py <command> --help" for command-specific options.
Run "datatools.py advanced --help" for the advanced command group.
"""


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(HELP)
        return 0

    command = argv[0]
    if command in ("web", "ui"):
        from server import main as web_main

        return web_main(argv[1:])
    if command == "advanced":
        from cv_data_tools.cli import cli

        cli.main(args=argv[1:], prog_name="datatools.py advanced")
        return 0
    if command in DATA_COMMANDS:
        import enhance

        return enhance.main(argv)
    if command in ADVANCED_COMMANDS:
        from cv_data_tools.cli import cli

        cli.main(args=argv, prog_name="datatools.py")
        return 0

    print(f"Unknown command: {command}\n", file=sys.stderr)
    print(HELP)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
