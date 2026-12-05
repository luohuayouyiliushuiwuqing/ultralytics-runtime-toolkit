#!/usr/bin/env python3
"""Local web UI server for dataset inspection and processing jobs."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import mimetypes
import os
import shutil
import threading
import time
import traceback
import uuid
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import enhance
from utils.pathutils import IMAGE_EXTS, label_path_for, list_images
from utils.yolo import parse_box, read_label_lines

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"

JOBS = {}
JOBS_LOCK = threading.Lock()
MAX_JOBS = 80
MAX_LOG_LINES = 2000


def _append_log(job, line):
    if not line:
        return
    with JOBS_LOCK:
        job.setdefault("log", []).append(str(line).rstrip())
        if len(job["log"]) > MAX_LOG_LINES:
            del job["log"][: len(job["log"]) - MAX_LOG_LINES]


class _JobWriter(io.TextIOBase):
    def __init__(self, job):
        self.job = job

    def write(self, text):
        if not text:
            return 0
        for line in text.splitlines():
            if line.strip():
                _append_log(self.job, line)
        return len(text)

    def flush(self):
        return None


class _JobLogHandler(logging.Handler):
    def __init__(self, job):
        super().__init__()
        self.job = job

    def emit(self, record):
        try:
            _append_log(self.job, self.format(record))
        except Exception:
            return


def _public_job(job, include_log=True):
    payload = {
        key: job.get(key)
        for key in ("id", "op", "label", "status", "created", "started", "finished", "error", "result")
        if key in job
    }
    if include_log:
        payload["log"] = list(job.get("log", []))[-800:]
    return payload


def _url_for(path):
    return "/api/file?path=" + quote(str(Path(path).resolve()))


def _iter_files(root, limit):
    root = Path(root)
    if not root.exists():
        return
    if root.is_file():
        yield root
        return
    count = 0
    for item in root.rglob("*"):
        if item.is_file():
            yield item
            count += 1
            if count >= limit:
                return


def _list_files(roots, limit=80):
    items = []
    seen = set()
    for root in roots:
        if not root:
            continue
        for path in _iter_files(root, limit):
            resolved = str(path.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                size = path.stat().st_size
            except OSError:
                size = 0
            items.append(
                {
                    "path": resolved,
                    "name": path.name,
                    "size": size,
                    "image": path.suffix.lower() in IMAGE_EXTS,
                    "url": _url_for(path),
                }
            )
            if len(items) >= limit:
                return items
    return items


def _collect_outputs(args):
    roots = []
    for key in ("out", "output", "output_images", "output_labels"):
        value = args.get(key)
        if value:
            roots.append(value)
    if not roots:
        for key in ("images", "labels", "input", "base", "foregrounds", "backgrounds"):
            value = args.get(key)
            if value:
                roots.append(value)
    return _list_files(roots)


def _preview_images(folder, limit=24):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    items = []
    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            items.append(
                {
                    "name": path.name,
                    "path": str(path.resolve()),
                    "url": _url_for(path),
                }
            )
            if len(items) >= limit:
                break
    return items


def _names(args):
    try:
        return enhance._load_names(args.get("classes"), args.get("data"))
    except Exception:
        return []


def _class_label(class_id, names):
    try:
        index = int(class_id)
    except (TypeError, ValueError):
        return ""
    return names[index] if 0 <= index < len(names) else ""


def run_scan(args):
    images_dir = Path(args["images"])
    labels_dir = Path(args["labels"])
    recursive = bool(args.get("recursive", False))
    image_files = list_images(images_dir, recursive)
    label_files = enhance._label_files(labels_dir, recursive)
    counts = Counter()
    missing = empty = malformed = 0
    preview = []

    for image in image_files:
        label = label_path_for(image, images_dir, labels_dir)
        box_count = 0
        if not label.is_file():
            missing += 1
        else:
            lines = read_label_lines(label)
            if not lines:
                empty += 1
            box_count = len(lines)
            for line in lines:
                parsed = parse_box(line)
                if parsed is None:
                    malformed += 1
                    continue
                counts[parsed[0]] += 1
        if len(preview) < 24:
            preview.append(
                {
                    "name": image.name,
                    "path": str(image.resolve()),
                    "url": _url_for(image),
                    "boxes": box_count,
                }
            )

    names = _names(args)
    classes = [
        {
            "id": class_id,
            "name": _class_label(class_id, names),
            "count": counts[class_id],
        }
        for class_id in sorted(counts, key=lambda value: (0, int(value)) if value.isdigit() else (1, value))
    ]
    return {
        "message": "扫描完成",
        "stats": {
            "images": len(image_files),
            "labels": len(label_files),
            "missing_labels": missing,
            "empty_labels": empty,
            "malformed_lines": malformed,
            "boxes": sum(counts.values()),
            "classes": classes,
        },
        "preview": preview,
    }


def _namespace(fields, args):
    namespace = argparse.Namespace()
    for field in fields:
        name = field["name"]
        raw = args.get(name, field.get("default"))
        if isinstance(raw, str):
            raw = raw.strip()
        if field.get("required") and raw in (None, ""):
            raise ValueError(f"{field['label']} 必填")
        kind = field.get("type", "text")
        if kind == "path":
            value = Path(raw) if raw not in (None, "") else None
        elif kind == "int":
            value = int(raw) if raw not in (None, "") else int(field.get("default") or 0)
        elif kind == "float":
            value = float(raw) if raw not in (None, "") else float(field.get("default") or 0)
        elif kind == "bool":
            value = raw if isinstance(raw, bool) else str(raw).lower() in ("1", "true", "yes", "on")
        else:
            value = raw if raw is not None else field.get("default", "")
        setattr(namespace, name, value)
    return namespace


def _core_run(func_name, fields):
    def runner(args):
        namespace = _namespace(fields, args)
        result = getattr(enhance, func_name)(namespace)
        if result not in (0, None):
            raise RuntimeError(f"{func_name} 返回 {result}")
        return {}

    return runner


def _require(args, key):
    value = args.get(key)
    if value in (None, ""):
        raise ValueError(f"{key} 不能为空")
    return value


def run_video2img(args):
    from cv_data_tools.operations import video_processing

    source = Path(_require(args, "input"))
    output = Path(_require(args, "output"))
    interval = max(1, int(args.get("interval", 10)))
    if source.is_file():
        video_processing.extract_frames_from_video(source, output, interval)
    elif source.is_dir():
        video_processing.extract_frames_from_folder(source, output, interval)
    else:
        raise FileNotFoundError(f"输入不存在: {source}")
    return {}


def run_draw_boxes(args):
    from cv_data_tools.operations import box_processing

    box_processing.draw_boxes(
        _require(args, "images"),
        _require(args, "labels"),
        _require(args, "output"),
    )
    return {}


def run_separate_empty_labels(args):
    from cv_data_tools.operations import dataset_processing

    dataset_processing.separate_empty_labels(
        _require(args, "input"),
        _require(args, "output"),
        bool(args.get("remove", False)),
    )
    return {}


def run_filter_foregrounds(args):
    from cv_data_tools.operations import foreground_processing

    foreground_processing.filter_disconnected_foregrounds(
        _require(args, "input"),
        _require(args, "output"),
    )
    return {}


def run_compress(args):
    from cv_data_tools.operations import compress_processing

    compress_processing.compress_to_tar_zst(
        _require(args, "input"),
        _require(args, "output"),
        compression_level=int(args.get("level", 15)),
        threads=int(args.get("threads", 0)),
    )
    return {}


def run_download_model(args):
    from cv_data_tools.operations import model_processing

    model_processing.download_segformer_model(
        output_dir=args.get("output") or "./models/segformer-b0",
        repo_id=args.get("repo_id") or "nvidia/segformer-b0-finetuned-ade-512-512",
    )
    return {}


def run_get_fg(args):
    from cv_data_tools.operations import foreground_generation

    num_samples = int(args.get("num_samples") or 0)
    worker = foreground_generation.FGCreator(
        image_dir_path=_require(args, "images"),
        label_dir_path=_require(args, "labels"),
        sam_model_path=_require(args, "sam_model_path"),
        output_dir=args.get("output") or "./uav_fg",
        nums=num_samples if num_samples > 0 else float("inf"),
        min_box_size=int(args.get("min_box_size", 150)),
    )
    worker.batch()
    return {}


def run_pipeline(args):
    from cv_data_tools.operations import pipeline_processing

    augmentor = pipeline_processing.DroneDataAugmentor(
        fg_dir=_require(args, "foregrounds"),
        bg_dir=_require(args, "backgrounds"),
        out_img_dir=_require(args, "output_images"),
        out_label_dir=_require(args, "output_labels"),
        class_id=int(args.get("class_id", 0)),
        model_path=args.get("model_path") or "./models/segformer-b0",
    )
    augmentor.process_batch(int(args.get("num_samples", 10)))
    return {}


def run_background_mask(args):
    from cv_data_tools.operations import foreground_processing

    import cv2

    extractor = foreground_processing.BackgroundForegroundExtractor(
        model_path=args.get("model_path") or "./models/segformer-b0"
    )
    mask = extractor.extract_occlusion_mask(_require(args, "input"))
    output = Path(_require(args, "output"))
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), mask):
        raise RuntimeError(f"写入 mask 失败: {output}")
    return {}


def _field(name, label, kind="text", default="", required=False, help_text="", options=None):
    field = {
        "name": name,
        "label": label,
        "type": kind,
        "default": default,
        "required": required,
        "help": help_text,
    }
    if options is not None:
        field["options"] = options
    return field


def _images(required=True, help_text="包含图片的目录"):
    return _field("images", "图像目录", "path", required=required, help_text=help_text)


def _labels(required=True, help_text="包含 YOLO txt 的目录"):
    return _field("labels", "标签目录", "path", required=required, help_text=help_text)


def _out(name="out", label="输出目录", required=True):
    return _field(name, label, "path", required=required)


def _recursive():
    return _field("recursive", "递归子目录", "bool", False)


def _dry_run():
    return _field("dry_run", "只预览不写入", "bool", False)


def _seed():
    return _field("seed", "随机种子", "int", 0)


def _op(op_id, label, group, fields, runner, description=""):
    return {
        "id": op_id,
        "label": label,
        "group": group,
        "description": description,
        "fields": fields,
        "run": runner,
    }


def _core_op(op_id, label, group, func_name, fields, description=""):
    return _op(op_id, label, group, fields, _core_run(func_name, fields), description)


OPERATIONS = [
    _op(
        "scan",
        "扫描数据集",
        "数据集",
        [
            _images(),
            _labels(),
            _recursive(),
            _field("classes", "类别名（逗号分隔）", "text", ""),
            _field("data", "data.yaml（可选）", "path", ""),
        ],
        run_scan,
        "统计图片、标签、空标签和目标框数量，并生成缩略图。",
    ),
    _core_op(
        "split",
        "划分 train/val/test",
        "划分与抽样",
        "cmd_split",
        [
            _images(),
            _labels(),
            _out(),
            _field("val_ratio", "验证集比例", "float", 0.3),
            _field("test_ratio", "测试集比例", "float", 0.0),
            _seed(),
            _field("move", "移动而不是复制", "bool", False),
            _field("no_empty_labels", "不补空标签", "bool", False),
            _recursive(),
            _dry_run(),
        ],
    ),
    _core_op(
        "sample",
        "随机抽样",
        "划分与抽样",
        "cmd_sample",
        [
            _images(),
            _labels(required=False),
            _out(),
            _field("count", "抽取数量", "int", 400),
            _seed(),
            _field("move", "移动而不是复制", "bool", False),
            _field("list_out", "图片列表文件", "path", ""),
            _recursive(),
            _dry_run(),
        ],
    ),
    _core_op(
        "extract",
        "按概率抽取",
        "划分与抽样",
        "cmd_extract",
        [
            _field("base", "数据根目录（含 images/labels）", "path", required=True),
            _out(required=False),
            _field("prob", "抽取概率", "float", 0.1),
            _seed(),
            _field("allow_missing_labels", "允许无标签图片", "bool", False),
            _field("empty_labels", "补空标签", "bool", False),
            _recursive(),
            _dry_run(),
        ],
    ),
    _core_op(
        "split-folders",
        "切成 folder_N",
        "划分与抽样",
        "cmd_split_folders",
        [
            _field("base", "数据根目录（可含 images/labels）", "path", ""),
            _images(required=False),
            _labels(required=False),
            _out(),
            _field("limit", "每个目录图片数", "int", 5000),
            _field("move", "移动而不是复制", "bool", False),
            _field("no_labels", "只处理图片", "bool", False),
            _field("back_dir", "无标签图片目录", "text", "folder_back"),
            _recursive(),
            _dry_run(),
        ],
    ),
    _core_op(
        "empty-labels",
        "补空标签",
        "清洗与标注",
        "cmd_empty_labels",
        [_images(), _labels(), _recursive(), _dry_run()],
    ),
    _core_op(
        "find-unlabeled",
        "找出无标签图片",
        "清洗与标注",
        "cmd_find_unlabeled",
        [
            _images(),
            _labels(),
            _out(),
            _field(
                "action",
                "操作",
                "select",
                "copy",
                options=[{"value": "copy", "label": "复制"}, {"value": "move", "label": "移动"}],
            ),
            _recursive(),
            _dry_run(),
        ],
    ),
    _core_op(
        "remap-labels",
        "类别重映射",
        "清洗与标注",
        "cmd_remap_labels",
        [
            _labels(),
            _field("mapping", "映射（如 0=1,2=1,4=3）", "text", required=True),
            _field("drop_unmapped", "删除未映射类别", "bool", False),
            _recursive(),
            _dry_run(),
        ],
    ),
    _core_op(
        "filter-large",
        "过滤大目标",
        "清洗与标注",
        "cmd_filter_large",
        [
            _images(),
            _labels(),
            _field("max_width", "最大宽度比例", "float", 0.5),
            _field("max_height", "最大高度比例", "float", 0.8),
            _field("delete_if_empty", "全部过滤后删除图片", "bool", False),
            _recursive(),
            _dry_run(),
        ],
    ),
    _core_op(
        "rename",
        "顺序重命名",
        "清洗与标注",
        "cmd_rename",
        [
            _images(),
            _labels(),
            _field("prefix", "文件名前缀", "text", ""),
            _field("digits", "编号位数", "int", 6),
            _field("start", "起始编号", "int", 1),
            _field("ext", "扩展名（preserve 或 jpg）", "text", "preserve"),
            _field("only_ext", "只处理扩展名", "text", ""),
            _field("overwrite", "允许覆盖", "bool", False),
            _field("no_create_empty", "不补空标签", "bool", False),
            _recursive(),
            _dry_run(),
        ],
    ),
    _core_op(
        "motion-blur",
        "运动模糊",
        "增强与转换",
        "cmd_motion_blur",
        [
            _images(),
            _labels(),
            _out(),
            _field("prob", "处理概率", "float", 0.7),
            _field("degree_min", "最小模糊度", "int", 2),
            _field("degree_max", "最大模糊度", "int", 20),
            _field("angle_min", "最小角度", "int", 0),
            _field("angle_max", "最大角度", "int", 360),
            _field("expand", "框扩张系数", "float", 0.002),
            _seed(),
            _recursive(),
            _dry_run(),
        ],
    ),
    _core_op(
        "crop",
        "按框裁剪",
        "增强与转换",
        "cmd_crop",
        [
            _images(),
            _labels(),
            _out(),
            _field(
                "format",
                "输出格式",
                "select",
                "jpg",
                options=[{"value": "jpg", "label": "JPG"}, {"value": "png", "label": "PNG"}],
            ),
            _recursive(),
            _dry_run(),
        ],
    ),
    _core_op(
        "convert-jpg",
        "批量转 JPG",
        "增强与转换",
        "cmd_convert_jpg",
        [
            _field("input", "输入目录", "path", required=True),
            _out(),
            _field("prefix", "文件名前缀", "text", "image_"),
            _field("start", "起始编号", "int", 1),
            _field("digits", "编号位数", "int", 4),
            _field("quality", "JPEG 质量", "int", 95),
            _recursive(),
            _dry_run(),
        ],
    ),
    _core_op(
        "augment",
        "数据增强",
        "增强与转换",
        "cmd_augment",
        [
            _images(),
            _labels(),
            _out(),
            _field("times", "每张生成份数", "int", 1),
            _field("suffix", "文件名后缀", "text", "_Augmentation"),
            _seed(),
            _field("quality", "JPEG 质量", "int", 95),
            _field("min_area", "最小框面积", "int", 1024),
            _field("min_visibility", "最小可见比例", "float", 0.2),
            _recursive(),
            _dry_run(),
        ],
        "需要 albumentations。",
    ),
    _core_op(
        "voc2yolo",
        "VOC 转 YOLO",
        "增强与转换",
        "cmd_voc2yolo",
        [
            _images(),
            _field("annotations", "VOC XML 目录", "path", required=True),
            _out(),
            _field("classes", "类别名（逗号分隔）", "text", ""),
            _field("data", "data.yaml（可选）", "path", ""),
            _field("train_ratio", "训练集比例", "float", 0.8),
            _seed(),
            _field("keep_difficult", "保留 difficult", "bool", False),
            _field("write_data_yaml", "同时写 data.yaml", "bool", False),
            _recursive(),
            _dry_run(),
        ],
    ),
    _op(
        "video2img",
        "视频抽帧",
        "视频与可视化",
        [
            _field("input", "视频或视频目录", "path", required=True),
            _field("output", "输出图片目录", "path", required=True),
            _field("interval", "每隔 N 帧", "int", 10),
        ],
        run_video2img,
    ),
    _op(
        "draw_boxes",
        "绘制 YOLO 框",
        "视频与可视化",
        [_images(), _labels(), _out("output", "输出目录")],
        run_draw_boxes,
    ),
    _op(
        "separate_empty_labels",
        "分离无标签图片",
        "清洗与标注",
        [
            _field("input", "数据根目录（含 images/labels）", "path", required=True),
            _out("output", "输出目录"),
            _field("remove", "直接删除无标签图片", "bool", False),
        ],
        run_separate_empty_labels,
    ),
    _op(
        "filter_foregrounds",
        "过滤断裂前景",
        "高级与模型",
        [_field("input", "前景目录", "path", required=True), _out("output", "保留结果目录")],
        run_filter_foregrounds,
        "输入为 RGBA PNG。",
    ),
    _op(
        "compress",
        "压缩为 tar.zst",
        "打包与传输",
        [
            _field("input", "文件或目录", "path", required=True),
            _field("output", "输出 .tar.zst", "path", required=True),
            _field("level", "压缩级别 1-22", "int", 15),
            _field("threads", "线程数（0 自动）", "int", 0),
        ],
        run_compress,
        "需要 zstandard、tqdm。",
    ),
    _op(
        "download_model",
        "下载 SegFormer",
        "高级与模型",
        [
            _field("output", "模型目录", "path", "./models/segformer-b0"),
            _field(
                "repo_id",
                "Hugging Face repo",
                "text",
                "nvidia/segformer-b0-finetuned-ade-512-512",
            ),
        ],
        run_download_model,
        "需要 huggingface-hub。",
    ),
    _op(
        "get_fg",
        "SAM 生成前景",
        "高级与模型",
        [
            _images(),
            _labels(),
            _field("sam_model_path", "SAM 模型路径", "path", required=True),
            _field("output", "输出前景目录", "path", "./uav_fg"),
            _field("num_samples", "生成数量（0 全部）", "int", 0),
            _field("min_box_size", "最小框尺寸", "int", 150),
        ],
        run_get_fg,
        "需要 torch、ultralytics 和本地 SAM 权重。",
    ),
    _op(
        "pipeline",
        "前景背景合成",
        "高级与模型",
        [
            _field("foregrounds", "前景目录", "path", required=True),
            _field("backgrounds", "背景目录", "path", required=True),
            _out("output_images", "输出图像目录"),
            _out("output_labels", "输出标签目录"),
            _field("class_id", "类别 id", "int", 0),
            _field("num_samples", "生成数量", "int", 10),
            _field("model_path", "SegFormer 模型目录", "path", "./models/segformer-b0"),
        ],
        run_pipeline,
        "需要 torch、transformers、Pillow。",
    ),
    _op(
        "background_mask",
        "背景遮挡 mask",
        "高级与模型",
        [
            _field("input", "背景图片", "path", required=True),
            _field("output", "输出 mask", "path", required=True),
            _field("model_path", "SegFormer 模型目录", "path", "./models/segformer-b0"),
        ],
        run_background_mask,
        "需要 torch、transformers、Pillow。",
    ),
]

OPERATIONS_BY_ID = {operation["id"]: operation for operation in OPERATIONS}


def _public_operations():
    return [
        {
            "id": operation["id"],
            "label": operation["label"],
            "group": operation["group"],
            "description": operation["description"],
            "fields": operation["fields"],
        }
        for operation in OPERATIONS
    ]


def _run_job(job, operation, args):
    job["status"] = "running"
    job["started"] = time.time()
    handler = _JobLogHandler(job)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger = logging.getLogger("cvtools")
    logger.addHandler(handler)
    writer = _JobWriter(job)
    try:
        with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
            result = operation["run"](args) or {}
        if not isinstance(result, dict):
            result = {"result": result}
        if "outputs" not in result:
            result["outputs"] = _collect_outputs(args)
        job["result"] = result
        job["status"] = "done"
    except (SystemExit, Exception) as exc:
        _append_log(job, f"ERROR: {exc}")
        job["error"] = traceback.format_exc(limit=8)
        job["status"] = "error"
    finally:
        logger.removeHandler(handler)
        job["finished"] = time.time()
        callback = job.get("on_finish")
        if callable(callback):
            try:
                callback()
            except Exception:
                pass


def _start_job(op_id, args, owner=None, on_finish=None):
    operation = OPERATIONS_BY_ID.get(op_id)
    if operation is None:
        raise ValueError(f"未知操作: {op_id}")
    job = {
        "id": uuid.uuid4().hex[:12],
        "op": op_id,
        "label": operation["label"],
        "status": "queued",
        "created": time.time(),
        "log": [],
        "args": args,
        "owner": owner,
        "on_finish": on_finish,
    }
    with JOBS_LOCK:
        JOBS[job["id"]] = job
        if len(JOBS) > MAX_JOBS:
            for old_id in list(JOBS)[: len(JOBS) - MAX_JOBS]:
                JOBS.pop(old_id, None)
    thread = threading.Thread(target=_run_job, args=(job, operation, args), daemon=True)
    thread.start()
    return job


def browse(path):
    target = Path(path).expanduser() if path else Path.cwd()
    if target.is_file():
        target = target.parent
    target = target.resolve()
    if not target.is_dir():
        raise FileNotFoundError(f"目录不存在: {target}")
    dirs = []
    files = []
    image_count = label_count = 0
    try:
        entries = sorted(target.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))
    except PermissionError as exc:
        raise PermissionError(f"无权限读取: {target}") from exc
    for entry in entries:
        try:
            if entry.is_dir():
                if not entry.name.startswith("."):
                    dirs.append({"name": entry.name, "path": str(entry)})
            elif entry.is_file():
                suffix = entry.suffix.lower()
                if suffix in IMAGE_EXTS:
                    image_count += 1
                elif suffix == ".txt":
                    label_count += 1
                if len(files) < 80:
                    files.append({"name": entry.name, "path": str(entry)})
        except OSError:
            continue
    for name in ("images", "JPEGImages"):
        candidate = target / name
        if candidate.is_dir():
            image_count += sum(
                1
                for item in candidate.rglob("*")
                if item.is_file() and item.suffix.lower() in IMAGE_EXTS
            )
    for name in ("labels", "YOLOLabels"):
        candidate = target / name
        if candidate.is_dir():
            label_count += sum(
                1 for item in candidate.rglob("*") if item.is_file() and item.suffix.lower() == ".txt"
            )
    return {
        "path": str(target),
        "parent": str(target.parent) if target.parent != target else "",
        "dirs": dirs,
        "files": files,
        "images": image_count,
        "labels": label_count,
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "DataTools/1.0"

    def log_message(self, fmt, *args):
        return

    def _send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path, content_type=None):
        path = Path(path)
        if not path.is_file():
            self._send_json({"error": "文件不存在"}, 404)
            return
        content_type = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        try:
            size = path.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with path.open("rb") as handle:
                shutil.copyfileobj(handle, self.wfile)
        except OSError as exc:
            self._send_json({"error": str(exc)}, 500)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length else b"{}"
        return json.loads(body.decode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path in ("/", "/index.html"):
                self._send_file(WEB_DIR / "index.html", "text/html; charset=utf-8")
            elif parsed.path == "/api/operations":
                self._send_json({"operations": _public_operations()})
            elif parsed.path == "/api/jobs":
                with JOBS_LOCK:
                    jobs = [_public_job(job, include_log=False) for job in JOBS.values()]
                self._send_json({"jobs": list(reversed(jobs))[:40]})
            elif parsed.path.startswith("/api/jobs/"):
                job_id = parsed.path.rsplit("/", 1)[-1]
                with JOBS_LOCK:
                    job = JOBS.get(job_id)
                if job is None:
                    self._send_json({"error": "任务不存在"}, 404)
                else:
                    self._send_json({"job": _public_job(job)})
            elif parsed.path == "/api/browse":
                path = query.get("path", [""])[0]
                self._send_json(browse(path))
            elif parsed.path == "/api/file":
                path = query.get("path", [""])[0]
                if not path:
                    self._send_json({"error": "缺少 path"}, 400)
                else:
                    self._send_file(path)
            elif parsed.path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            else:
                self._send_json({"error": "Not found"}, 404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/run":
                payload = self._read_json()
                job = _start_job(payload.get("op", ""), payload.get("args", {}))
                self._send_json({"job": _public_job(job)})
            else:
                self._send_json({"error": "Not found"}, 404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 400)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Data Tools Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default 8765)")
    args = parser.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Data Tools Web UI: http://{args.host}:{args.port}/")
    print("Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
