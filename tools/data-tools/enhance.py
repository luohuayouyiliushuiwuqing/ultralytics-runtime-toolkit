#!/usr/bin/env python3
"""YOLO dataset preparation and enhancement tools (schema data-enhancement/v1).

Subcommands:
  count             count boxes per class in a label directory
  empty-labels      create empty .txt files for images without labels
  sample            randomly copy a subset of images (and labels)
  crop              crop every YOLO box into its own image
  augment           albumentations-based YOLO augmentation
  find-unlabeled    copy or move images that have no label file
  remap-labels      rewrite class ids with a mapping
  motion-blur       generate motion-blurred copies with expanded boxes
  convert-jpg       convert images to JPEG and rename sequentially
  filter-large      drop boxes that are too large
  split             split an image/label dataset into train/val/test
  extract           randomly extract paired images/labels by probability
  rename            sequentially rename image/label pairs
  split-folders     split a dataset into folder_N chunks
  voc2yolo          convert Pascal VOC XML annotations to YOLO and split
  record-video      capture a webcam video

Examples:
  python tools/data-tools/datatools.py count --labels data/labels
  python tools/data-tools/datatools.py split --images data/images --labels data/labels --out data/coco73
  python tools/data-tools/datatools.py remap-labels --labels data/labels --mapping "0=1,2=1,4=3"
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from utils.pathutils import (
    IMAGE_EXTS,
    ensure_dir,
    find_image_for_label,
    get_valid_path,
    img_possible_names,
    label_path_for,
    label_possible_names,
    list_images,
)
from utils.yolo import format_box, parse_box, read_label_lines, remap_line, write_label_lines

SCHEMA = "data-enhancement/v1"


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("需要 OpenCV: pip install opencv-python") from exc
    return cv2


def _yaml():
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("需要 PyYAML: pip install pyyaml") from exc
    return yaml


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _label_files(root, recursive=False):
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"标签目录不存在: {root}")
    pattern = "**/*.txt" if recursive else "*.txt"
    return sorted(root.glob(pattern))


def _load_names(classes=None, data=None):
    if classes:
        return [part.strip() for part in classes.split(",") if part.strip()]
    if data:
        payload = _yaml().safe_load(Path(data).read_text(encoding="utf-8")) or {}
        names = payload.get("names") or []
        if isinstance(names, dict):
            return [names[key] for key in sorted(names, key=lambda item: int(item))]
        return list(names)
    return []


def _class_name(class_id, names):
    try:
        index = int(class_id)
    except (TypeError, ValueError):
        return ""
    return names[index] if 0 <= index < len(names) else ""


def _copy_file(src, dst, move=False):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if move:
        shutil.move(str(src), str(dst))
    else:
        shutil.copy2(src, dst)


def _touch(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=True)


def _class_sort_key(class_id):
    try:
        return (0, int(class_id))
    except ValueError:
        return (1, class_id)


def cmd_count(args):
    files = _label_files(args.labels, args.recursive)
    counts = Counter()
    empty = malformed = total = 0
    for path in files:
        lines = read_label_lines(path)
        if not lines:
            empty += 1
        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                malformed += 1
            counts[parts[0]] += 1
            total += 1
    names = _load_names(args.classes, args.data)

    print(f"标签文件: {len(files)}  空标签: {empty}  格式异常行: {malformed}")
    print(f"目标总数: {total}")
    for class_id in sorted(counts, key=_class_sort_key):
        name = _class_name(class_id, names)
        suffix = f" ({name})" if name else ""
        print(f"类别 {class_id}{suffix}: {counts[class_id]}")

    if args.json:
        payload = {
            "schema": SCHEMA,
            "labels": str(Path(args.labels)),
            "files": len(files),
            "empty_labels": empty,
            "malformed_lines": malformed,
            "total_boxes": total,
            "classes": [
                {"id": class_id, "name": _class_name(class_id, names), "count": counts[class_id]}
                for class_id in sorted(counts, key=_class_sort_key)
            ],
        }
        _write_json(args.json, payload)
        print(f"JSON: {args.json}")
    return 0


def cmd_empty_labels(args):
    created = existing = 0
    for image in list_images(args.images, args.recursive):
        label = label_path_for(image, args.images, args.labels)
        if label.is_file():
            existing += 1
            continue
        if args.dry_run:
            print(f"[dry-run] create {label}")
        else:
            _touch(label)
        created += 1
    print(f"已有标签: {existing}  新建空标签: {created}")
    return 0


def cmd_sample(args):
    images = list_images(args.images, args.recursive)
    if not images:
        print("没有找到图片", file=sys.stderr)
        return 1
    count = len(images) if args.count <= 0 else min(args.count, len(images))
    selected = random.Random(args.seed).sample(images, count)
    out = Path(args.out)
    list_path = Path(args.list_out) if args.list_out else out / "sample.txt"
    lines = []
    copied_labels = 0
    for image in selected:
        rel = image.relative_to(args.images)
        dst = out / "images" / rel
        if args.dry_run:
            print(f"[dry-run] copy {image} -> {dst}")
        else:
            _copy_file(image, dst, args.move)
            if args.labels:
                label = label_path_for(image, args.images, args.labels)
                if label.is_file():
                    _copy_file(label, out / "labels" / rel.with_suffix(".txt"), args.move)
                    copied_labels += 1
        lines.append(f"./images/{rel.as_posix()}")
    if not args.dry_run:
        ensure_dir(list_path.parent)
        list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"抽取图片: {len(selected)}/{len(images)}  标签: {copied_labels}  列表: {list_path}")
    return 0


def cmd_crop(args):
    cv2 = _cv2()
    out = ensure_dir(args.out)
    images = list_images(args.images, args.recursive)
    crops = skipped = missing = 0
    for image in images:
        label = label_path_for(image, args.images, args.labels)
        if not label.is_file():
            missing += 1
            continue
        source = cv2.imread(str(image))
        if source is None:
            skipped += 1
            print(f"无法读取图像: {image}", file=sys.stderr)
            continue
        height, width = source.shape[:2]
        for index, line in enumerate(read_label_lines(label)):
            parsed = parse_box(line)
            if parsed is None:
                skipped += 1
                continue
            _, (cx, cy, bw, bh) = parsed
            x1 = max(0, int((cx - bw / 2) * width))
            y1 = max(0, int((cy - bh / 2) * height))
            x2 = min(width, int((cx + bw / 2) * width))
            y2 = min(height, int((cy + bh / 2) * height))
            if x2 <= x1 or y2 <= y1:
                skipped += 1
                continue
            crop = source[y1:y2, x1:x2]
            rel_parent = image.relative_to(args.images).parent
            dst = out / rel_parent / f"{image.stem}_crop_{index}.{args.format}"
            if args.dry_run:
                print(f"[dry-run] write {dst}")
            else:
                ensure_dir(dst.parent)
                cv2.imwrite(str(dst), crop)
            crops += 1
    print(f"裁剪图片: {crops}  跳过: {skipped}  无标签图: {missing}")
    return 0


def _build_augment(args):
    try:
        import albumentations as A
    except ImportError as exc:
        raise SystemExit("需要 albumentations: pip install albumentations") from exc

    transforms = []
    try:
        transforms.append(A.GaussNoise(std_range=(0.1, 0.2), p=0.1))
    except TypeError:
        transforms.append(A.GaussNoise(var_limit=(10.0, 50.0), p=0.1))
    transforms.extend(
        [
            A.HorizontalFlip(p=0.1),
            A.VerticalFlip(p=0.1),
            A.RandomBrightnessContrast(p=0.1),
        ]
    )
    if hasattr(A, "Morphological"):
        transforms.append(A.Morphological(scale=(2, 6), p=0.1))
    if hasattr(A, "ZoomBlur"):
        transforms.append(A.ZoomBlur(p=0.1))

    bbox_params = A.BboxParams(
        format="yolo",
        min_area=args.min_area,
        min_visibility=args.min_visibility,
        label_fields=["class_labels"],
    )
    try:
        return A.Compose(transforms, bbox_params=bbox_params, seed=args.seed)
    except TypeError:
        return A.Compose(transforms, bbox_params=bbox_params)


def cmd_augment(args):
    cv2 = _cv2()
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("需要 numpy: pip install numpy") from exc

    out = ensure_dir(args.out)
    images = list_images(args.images, args.recursive)
    transform = _build_augment(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    timestamp = time.strftime("%m%d%H")
    written = missing = failed = invalid = 0

    for image in images:
        label = label_path_for(image, args.images, args.labels)
        if not label.is_file():
            missing += 1
            continue
        if args.dry_run:
            print(f"[dry-run] augment {image}")
            written += args.times
            continue
        source = cv2.imread(str(image))
        if source is None:
            failed += 1
            print(f"无法读取图像: {image}", file=sys.stderr)
            continue
        bboxes = []
        class_labels = []
        for line in read_label_lines(label):
            parsed = parse_box(line)
            if parsed is None:
                invalid += 1
                continue
            class_id, box = parsed
            try:
                class_labels.append(int(class_id))
            except ValueError:
                invalid += 1
                continue
            bboxes.append(box)
        rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
        for index in range(args.times):
            try:
                result = transform(image=rgb, bboxes=bboxes, class_labels=class_labels)
            except Exception as exc:
                failed += 1
                print(f"增强失败 {image}: {exc}", file=sys.stderr)
                continue
            suffix = f"{args.suffix}{timestamp}"
            if args.times > 1:
                suffix += f"_{index}"
            stem = f"{image.stem}{suffix}"
            rel_parent = image.relative_to(args.images).parent
            dst_image = out / "images" / rel_parent / f"{stem}.jpg"
            dst_label = out / "labels" / rel_parent / f"{stem}.txt"
            ensure_dir(dst_image.parent)
            params = [int(cv2.IMWRITE_JPEG_QUALITY), args.quality]
            cv2.imwrite(str(dst_image), cv2.cvtColor(result["image"], cv2.COLOR_RGB2BGR), params)
            lines = [
                format_box(class_id, list(box))
                for box, class_id in zip(result.get("bboxes", []), result.get("class_labels", []))
            ]
            write_label_lines(dst_label, lines)
            written += 1

    print(f"增强图片: {written}  无标签图: {missing}  失败: {failed}  异常标注: {invalid}")
    return 0


def cmd_find_unlabeled(args):
    out = ensure_dir(args.out)
    moved = 0
    for image in list_images(args.images, args.recursive):
        label = label_path_for(image, args.images, args.labels)
        if label.is_file():
            continue
        dst = out / image.relative_to(args.images)
        if args.dry_run:
            print(f"[dry-run] {args.action} {image} -> {dst}")
        else:
            _copy_file(image, dst, args.action == "move")
        moved += 1
    print(f"无标签图片: {moved}  操作: {args.action}")
    return 0


def _parse_mapping(text):
    mapping = {}
    for item in text.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            src, dst = item.split("=", 1)
        elif ":" in item:
            src, dst = item.split(":", 1)
        else:
            raise ValueError(f"无法解析映射项: {item}")
        mapping[str(int(src.strip()))] = str(int(dst.strip()))
    if not mapping:
        raise ValueError("映射为空")
    return mapping


def cmd_remap_labels(args):
    mapping = _parse_mapping(args.mapping)
    files = _label_files(args.labels, args.recursive)
    changed = boxes = 0
    for path in files:
        lines = read_label_lines(path)
        rewritten = []
        for line in lines:
            new_line = remap_line(line, mapping, keep_unmapped=not args.drop_unmapped)
            if new_line is not None:
                rewritten.append(new_line)
        boxes += len(rewritten)
        if rewritten != lines:
            changed += 1
            if args.dry_run:
                print(f"[dry-run] rewrite {path}")
            else:
                write_label_lines(path, rewritten)
    print(f"处理标签: {len(files)}  改写文件: {changed}  保留目标框: {boxes}")
    return 0


def _motion_kernel(np, degree, angle):
    kernel = np.zeros((degree, degree), dtype=np.float32)
    center = degree // 2
    radians = np.deg2rad(angle)
    for index in range(degree):
        x = int(center + (index - center) * np.cos(radians))
        y = int(center + (index - center) * np.sin(radians))
        if 0 <= x < degree and 0 <= y < degree:
            kernel[x, y] = 1
    total = kernel.sum()
    if total == 0:
        kernel[center, center] = 1
        total = 1
    return kernel / total


def cmd_motion_blur(args):
    cv2 = _cv2()
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("需要 numpy: pip install numpy") from exc

    out = Path(args.out)
    out_images = ensure_dir(out / "images")
    out_labels = ensure_dir(out / "labels")
    rng = random.Random(args.seed)
    written = skipped = missing = 0

    for image in list_images(args.images, args.recursive):
        label = label_path_for(image, args.images, args.labels)
        if not label.is_file():
            missing += 1
            continue
        if rng.random() > args.prob:
            skipped += 1
            continue
        degree = rng.randint(args.degree_min, args.degree_max)
        angle = rng.randint(args.angle_min, args.angle_max)
        stem = f"blur_{image.stem}_{degree}_{angle}"
        rel_parent = image.relative_to(args.images).parent
        if args.dry_run:
            print(f"[dry-run] blur {image} -> {stem}")
            written += 1
            continue
        source = cv2.imread(str(image))
        if source is None:
            missing += 1
            print(f"无法读取图像: {image}", file=sys.stderr)
            continue
        blurred = cv2.filter2D(source, -1, _motion_kernel(np, degree, angle))
        ratio = 1 + degree * args.expand
        lines = []
        for line in read_label_lines(label):
            parsed = parse_box(line)
            if parsed is None:
                continue
            class_id, box = parsed
            cx, cy, bw, bh = box
            bw = min(1.0, bw * ratio)
            bh = min(1.0, bh * ratio)
            cx = min(1.0, max(0.0, cx))
            cy = min(1.0, max(0.0, cy))
            lines.append(format_box(class_id, [cx, cy, bw, bh]))
        ensure_dir(out_images / rel_parent)
        cv2.imwrite(str(out_images / rel_parent / f"{stem}.jpg"), blurred)
        write_label_lines(out_labels / rel_parent / f"{stem}.txt", lines)
        written += 1

    print(f"生成模糊图片: {written}  按概率跳过: {skipped}  无标签图: {missing}")
    return 0


def cmd_convert_jpg(args):
    cv2 = _cv2()
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("需要 numpy: pip install numpy") from exc
    out = ensure_dir(args.out)
    images = list_images(args.input, args.recursive)
    converted = failed = 0
    for index, image in enumerate(images, start=args.start):
        if args.dry_run:
            print(f"[dry-run] {image} -> {args.prefix}{index:0{args.digits}d}.jpg")
            converted += 1
            continue
        source = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
        if source is None:
            failed += 1
            print(f"无法读取图片: {image}", file=sys.stderr)
            continue
        if source.ndim == 3 and source.shape[2] == 4:
            alpha = source[:, :, 3].astype("float32") / 255.0
            rgb = source[:, :, :3].astype("float32")
            white = np.ones_like(rgb) * 255
            source = (rgb * alpha[:, :, None] + white * (1 - alpha[:, :, None])).astype("uint8")
        elif source.ndim == 3 and source.shape[2] == 1:
            source = source[:, :, 0]
        dst = out / f"{args.prefix}{index:0{args.digits}d}.jpg"
        cv2.imwrite(str(dst), source, [int(cv2.IMWRITE_JPEG_QUALITY), args.quality])
        converted += 1
    print(f"转换图片: {converted}  失败: {failed}")
    return 0


def cmd_filter_large(args):
    files = _label_files(args.labels, args.recursive)
    changed = dropped = emptied = deleted = missing_image = invalid = 0
    for path in files:
        image = find_image_for_label(path, args.images, args.labels)
        if image is None:
            missing_image += 1
            continue
        lines = read_label_lines(path)
        kept = []
        for line in lines:
            parsed = parse_box(line)
            if parsed is None:
                invalid += 1
                continue
            _, (_, _, width, height) = parsed
            if width > args.max_width or height > args.max_height:
                dropped += 1
                continue
            kept.append(line)
        if len(kept) == len(lines):
            continue
        changed += 1
        if args.dry_run:
            print(f"[dry-run] rewrite {path} ({len(kept)} kept, {len(lines) - len(kept)} dropped)")
            continue
        if kept:
            write_label_lines(path, kept)
            continue
        emptied += 1
        if args.delete_if_empty:
            path.unlink()
            image.unlink()
            deleted += 1
        else:
            write_label_lines(path, [])
    print(
        f"标签文件: {len(files)}  改写: {changed}  删除目标框: {dropped}  "
        f"空标签: {emptied}  删除图片: {deleted}  无对应图片: {missing_image}  异常行: {invalid}"
    )
    return 0


def cmd_split(args):
    if args.val_ratio < 0 or args.test_ratio < 0 or args.val_ratio + args.test_ratio >= 1:
        print("ERROR: val_ratio/test_ratio 无效，二者之和必须小于 1", file=sys.stderr)
        return 1
    images = list_images(args.images, args.recursive)
    random.Random(args.seed).shuffle(images)
    total = len(images)
    n_test = int(round(total * args.test_ratio))
    n_val = int(round(total * args.val_ratio))
    n_train = max(0, total - n_val - n_test)
    buckets = [
        ("train", images[:n_train]),
        ("val", images[n_train : n_train + n_val]),
        ("test", images[n_train + n_val :]),
    ]
    counts = {}
    for split, items in buckets:
        if split == "test" and not items:
            continue
        counts[split] = len(items)
        for image in items:
            rel = image.relative_to(args.images)
            dst_image = args.out / "images" / split / rel
            dst_label = args.out / "labels" / split / rel.with_suffix(".txt")
            if args.dry_run:
                continue
            _copy_file(image, dst_image, args.move)
            label = label_path_for(image, args.images, args.labels)
            if label.is_file():
                _copy_file(label, dst_label, args.move)
            elif not args.no_empty_labels:
                _touch(dst_label)
    summary = "  ".join(f"{name}: {count}" for name, count in counts.items())
    print(f"数据集划分: {summary}  总计: {total}")
    return 0


def cmd_extract(args):
    base = Path(args.base)
    images_root, _ = get_valid_path(base, img_possible_names)
    labels_root, _ = get_valid_path(base, label_possible_names)
    out = Path(args.out) if args.out else base / f"{args.prob * 100:g}"
    rng = random.Random(args.seed)
    copied = missing = skipped = 0
    for image in list_images(images_root, args.recursive):
        if rng.random() >= args.prob:
            continue
        label = label_path_for(image, images_root, labels_root)
        if not args.allow_missing_labels and not label.is_file():
            missing += 1
            continue
        rel = image.relative_to(images_root)
        dst_image = out / "images" / rel
        if args.dry_run:
            print(f"[dry-run] copy {image} -> {dst_image}")
            copied += 1
            continue
        _copy_file(image, dst_image)
        if label.is_file():
            _copy_file(label, out / "labels" / rel.with_suffix(".txt"))
        elif args.empty_labels:
            _touch(out / "labels" / rel.with_suffix(".txt"))
        else:
            skipped += 1
        copied += 1
    print(f"抽取图片: {copied}  无标签跳过: {missing}  标签缺失: {skipped}  输出: {out}")
    return 0


def cmd_rename(args):
    only_ext = args.only_ext.lower().lstrip(".")
    images = list_images(args.images, args.recursive)
    if only_ext:
        images = [image for image in images if image.suffix.lower() == f".{only_ext}"]
    items = []
    targets = set()
    for index, image in enumerate(images, start=args.start):
        rel = image.relative_to(args.images)
        new_stem = f"{args.prefix}{index:0{args.digits}d}"
        suffix = image.suffix if args.ext == "preserve" else f".{args.ext.lstrip('.')}"
        new_image = image.parent / f"{new_stem}{suffix}"
        old_label = label_path_for(image, args.images, args.labels)
        new_label = old_label.parent / f"{new_stem}.txt"
        if new_image in targets or new_label in targets:
            print(f"ERROR: 目标文件名重复: {new_image} / {new_label}", file=sys.stderr)
            return 1
        targets.add(new_image)
        targets.add(new_label)
        items.append((image, new_image, old_label, new_label))

    sources = {image for image, _, _, _ in items} | {label for _, _, label, _ in items if label.exists()}
    if not args.overwrite:
        for _, new_image, _, new_label in items:
            for target in (new_image, new_label):
                if target.exists() and target not in sources:
                    print(f"ERROR: 目标已存在且不在源文件集合中: {target}", file=sys.stderr)
                    return 1

    if args.dry_run:
        for image, new_image, old_label, new_label in items:
            print(f"[dry-run] {image.name} -> {new_image.name}  ({old_label.name} -> {new_label.name})")
        print(f"待重命名图片: {len(items)}")
        return 0

    pid = os.getpid()
    staged = []
    label_states = []
    for index, (image, new_image, old_label, new_label) in enumerate(items):
        if image != new_image:
            tmp = image.with_name(f".{image.name}.rename_tmp_{pid}_{index}")
            os.rename(image, tmp)
            staged.append((tmp, new_image))
        had_label = old_label.exists()
        if had_label and old_label != new_label:
            tmp = old_label.with_name(f".{old_label.name}.rename_tmp_{pid}_{index}")
            os.rename(old_label, tmp)
            staged.append((tmp, new_label))
        label_states.append((new_label, had_label))

    for tmp, final in staged:
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, final)
    if not args.no_create_empty:
        for new_label, had_label in label_states:
            if not had_label:
                _touch(new_label)

    print(f"重命名图片: {len(items)}  空标签创建: {'关闭' if args.no_create_empty else '开启'}")
    return 0


def cmd_split_folders(args):
    base = Path(args.base) if args.base else None
    if args.images:
        images_root = Path(args.images)
    elif base:
        images_root, _ = get_valid_path(base, img_possible_names)
    else:
        print("ERROR: 请提供 --base 或 --images", file=sys.stderr)
        return 1
    if args.no_labels:
        labels_root = None
    elif args.labels:
        labels_root = Path(args.labels)
    elif base:
        labels_root, _ = get_valid_path(base, label_possible_names)
    else:
        print("ERROR: 请提供 --labels，或添加 --no-labels", file=sys.stderr)
        return 1

    out = ensure_dir(args.out)
    back_root = out / args.back_dir
    placed = backed = folder_count = 0
    for image in list_images(images_root, args.recursive):
        rel = image.relative_to(images_root)
        label = label_path_for(image, images_root, labels_root) if labels_root else None
        if labels_root and not label.is_file():
            dst = back_root / "images" / rel
            if args.dry_run:
                print(f"[dry-run] back {image} -> {dst}")
            else:
                _copy_file(image, dst, args.move)
            backed += 1
            continue
        folder_index = placed // args.limit + 1
        folder = out / f"folder_{folder_index}"
        dst_image = folder / "images" / rel
        if args.dry_run:
            print(f"[dry-run] {image} -> {dst_image}")
        else:
            _copy_file(image, dst_image, args.move)
            if label is not None:
                _copy_file(label, folder / "labels" / rel.with_suffix(".txt"), args.move)
        placed += 1
        folder_count = folder_index
    print(f"已分配图片: {placed}  无标签转到 {args.back_dir}: {backed}  目录数: {folder_count}")
    return 0


def _voc_size(root):
    size = root.find("size")
    if size is None:
        return None, None
    try:
        width = int(float(size.findtext("width")))
        height = int(float(size.findtext("height")))
    except (TypeError, ValueError):
        return None, None
    return width, height


def _voc_box(obj):
    box = obj.find("bndbox")
    if box is None:
        return None
    try:
        return (
            float(box.findtext("xmin")),
            float(box.findtext("ymin")),
            float(box.findtext("xmax")),
            float(box.findtext("ymax")),
        )
    except (TypeError, ValueError):
        return None


def cmd_voc2yolo(args):
    classes = _load_names(args.classes, args.data)
    if not classes:
        print("ERROR: 需要 --classes 或包含 names 的 --data", file=sys.stderr)
        return 1
    if not 0 < args.train_ratio < 1:
        print("ERROR: --train-ratio 必须在 (0, 1) 内", file=sys.stderr)
        return 1
    yaml_module = _yaml() if args.write_data_yaml else None

    cv2 = _cv2()
    out = ensure_dir(args.out)
    pairs = []
    missing_xml = 0
    for image in list_images(args.images, args.recursive):
        xml = Path(args.annotations) / image.relative_to(args.images).with_suffix(".xml")
        if xml.is_file():
            pairs.append((image, xml))
        else:
            missing_xml += 1
    random.Random(args.seed).shuffle(pairs)
    n_train = int(round(len(pairs) * args.train_ratio))
    buckets = [("train", pairs[:n_train]), ("val", pairs[n_train:])]
    unknown = difficult = malformed = 0
    lists = {"train": [], "val": []}

    for split, items in buckets:
        for image, xml in items:
            try:
                root = ET.parse(xml).getroot()
            except ET.ParseError as exc:
                malformed += 1
                print(f"XML 解析失败 {xml}: {exc}", file=sys.stderr)
                continue
            width, height = _voc_size(root)
            if not width or not height:
                source = cv2.imread(str(image))
                if source is None:
                    malformed += 1
                    continue
                height, width = source.shape[:2]
            lines = []
            for obj in root.iter("object"):
                name = (obj.findtext("name") or "").strip()
                if name not in classes:
                    unknown += 1
                    continue
                if not args.keep_difficult and (obj.findtext("difficult") or "0").strip() == "1":
                    difficult += 1
                    continue
                box = _voc_box(obj)
                if box is None:
                    malformed += 1
                    continue
                xmin, ymin, xmax, ymax = box
                values = [
                    ((xmin + xmax) / 2) / width,
                    ((ymin + ymax) / 2) / height,
                    (xmax - xmin) / width,
                    (ymax - ymin) / height,
                ]
                values = [min(1.0, max(0.0, value)) for value in values]
                lines.append(format_box(classes.index(name), values))
            rel = image.relative_to(args.images)
            dst_image = out / "images" / split / rel
            dst_label = out / "labels" / split / rel.with_suffix(".txt")
            if not args.dry_run:
                _copy_file(image, dst_image)
                write_label_lines(dst_label, lines)
            lists[split].append(f"images/{split}/{rel.as_posix()}")

    if not args.dry_run:
        for split, lines in lists.items():
            (out / f"{split}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if args.write_data_yaml:
            payload = {
                "path": str(out.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": {index: name for index, name in enumerate(classes)},
            }
            with (out / "data.yaml").open("w", encoding="utf-8") as fh:
                yaml_module.safe_dump(payload, fh, allow_unicode=True, sort_keys=False)

    counts = "  ".join(f"{split}: {len(lines)}" for split, lines in lists.items())
    print(f"VOC 转 YOLO: {counts}  未知类别: {unknown}  difficult 跳过: {difficult}  异常: {malformed}  无 XML: {missing_xml}")
    return 0


def cmd_record_video(args):
    cv2 = _cv2()
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"无法打开摄像头: {args.camera}", file=sys.stderr)
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    writer = cv2.VideoWriter(
        str(args.out),
        cv2.VideoWriter_fourcc(*"MP4V"),
        args.fps,
        (args.width, args.height),
    )
    if not writer.isOpened():
        cap.release()
        print(f"无法创建视频: {args.out}", file=sys.stderr)
        return 1

    preview = not args.no_preview
    started = time.time()
    frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame)
            frames += 1
            if preview:
                try:
                    cv2.imshow("Camera", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error:
                    preview = False
                    print("无法显示预览窗口，继续录制", file=sys.stderr)
            if args.duration > 0 and time.time() - started >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        writer.release()
        if preview:
            cv2.destroyAllWindows()
    print(f"已保存视频: {args.out}  帧数: {frames}")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="enhance.py",
        description="YOLO 数据集准备与增强工具集",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    sp = sub.add_parser("count", help="统计每个类别的目标框数量")
    sp.add_argument("--labels", required=True, type=Path, help="标签目录")
    sp.add_argument("--recursive", action="store_true", help="递归扫描子目录")
    sp.add_argument("--classes", help="逗号分隔的类别名")
    sp.add_argument("--data", type=Path, help="data.yaml，用于读取 names")
    sp.add_argument("--json", type=Path, help="输出 JSON 统计")
    sp.set_defaults(func=cmd_count)

    sp = sub.add_parser("empty-labels", help="为无标签图片创建空 txt")
    sp.add_argument("--images", required=True, type=Path)
    sp.add_argument("--labels", required=True, type=Path)
    sp.add_argument("--recursive", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_empty_labels)

    sp = sub.add_parser("sample", help="随机抽取图片（可选标签）")
    sp.add_argument("--images", required=True, type=Path)
    sp.add_argument("--labels", type=Path, help="标签目录；提供时一并复制")
    sp.add_argument("--out", required=True, type=Path, help="输出数据集根目录")
    sp.add_argument("--count", type=int, default=400, help="抽取数量，<=0 表示全部")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--move", action="store_true", help="移动而不是复制")
    sp.add_argument("--list-out", type=Path, help="图片列表文件，默认 OUT/sample.txt")
    sp.add_argument("--recursive", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_sample)

    sp = sub.add_parser("crop", help="按 YOLO 框裁剪出单个目标")
    sp.add_argument("--images", required=True, type=Path)
    sp.add_argument("--labels", required=True, type=Path)
    sp.add_argument("--out", required=True, type=Path)
    sp.add_argument("--format", choices=["jpg", "png"], default="jpg")
    sp.add_argument("--recursive", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_crop)

    sp = sub.add_parser("augment", help="使用 albumentations 做 YOLO 数据增强")
    sp.add_argument("--images", required=True, type=Path)
    sp.add_argument("--labels", required=True, type=Path)
    sp.add_argument("--out", required=True, type=Path)
    sp.add_argument("--times", type=int, default=1, help="每张图生成几份")
    sp.add_argument("--suffix", default="_Augmentation")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--quality", type=int, default=95)
    sp.add_argument("--min-area", type=int, default=1024)
    sp.add_argument("--min-visibility", type=float, default=0.2)
    sp.add_argument("--recursive", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_augment)

    sp = sub.add_parser("find-unlabeled", help="找出没有标签文件的图片")
    sp.add_argument("--images", required=True, type=Path)
    sp.add_argument("--labels", required=True, type=Path)
    sp.add_argument("--out", required=True, type=Path)
    sp.add_argument("--action", choices=["copy", "move"], default="copy")
    sp.add_argument("--recursive", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_find_unlabeled)

    sp = sub.add_parser("remap-labels", help="按映射重写类别 id")
    sp.add_argument("--labels", required=True, type=Path)
    sp.add_argument("--mapping", required=True, help="例如 0=1,2=1,4=3")
    sp.add_argument("--drop-unmapped", action="store_true", help="删除未出现在映射中的目标")
    sp.add_argument("--recursive", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_remap_labels)

    sp = sub.add_parser("motion-blur", help="生成运动模糊图与扩展后的标签")
    sp.add_argument("--images", required=True, type=Path)
    sp.add_argument("--labels", required=True, type=Path)
    sp.add_argument("--out", required=True, type=Path)
    sp.add_argument("--prob", type=float, default=0.7, help="处理概率，默认 0.7")
    sp.add_argument("--degree-min", type=int, default=2)
    sp.add_argument("--degree-max", type=int, default=20)
    sp.add_argument("--angle-min", type=int, default=0)
    sp.add_argument("--angle-max", type=int, default=360)
    sp.add_argument("--expand", type=float, default=0.002, help="框扩展系数")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--recursive", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_motion_blur)

    sp = sub.add_parser("convert-jpg", help="批量转 JPG 并顺序重命名")
    sp.add_argument("--input", required=True, type=Path)
    sp.add_argument("--out", required=True, type=Path)
    sp.add_argument("--prefix", default="image_")
    sp.add_argument("--start", type=int, default=1)
    sp.add_argument("--digits", type=int, default=4)
    sp.add_argument("--quality", type=int, default=95)
    sp.add_argument("--recursive", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_convert_jpg)

    sp = sub.add_parser("filter-large", help="删除过大的目标框")
    sp.add_argument("--images", required=True, type=Path)
    sp.add_argument("--labels", required=True, type=Path)
    sp.add_argument("--max-width", type=float, default=0.5)
    sp.add_argument("--max-height", type=float, default=0.8)
    sp.add_argument("--delete-if-empty", action="store_true", help="全部框被删时同时删除图片")
    sp.add_argument("--recursive", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_filter_large)

    sp = sub.add_parser("split", help="按比例划分 train/val/test")
    sp.add_argument("--images", required=True, type=Path)
    sp.add_argument("--labels", required=True, type=Path)
    sp.add_argument("--out", required=True, type=Path)
    sp.add_argument("--val-ratio", type=float, default=0.3)
    sp.add_argument("--test-ratio", type=float, default=0.0)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--move", action="store_true")
    sp.add_argument("--no-empty-labels", action="store_true")
    sp.add_argument("--recursive", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_split)

    sp = sub.add_parser("extract", help="按概率随机抽取图片和标签")
    sp.add_argument("--base", required=True, type=Path, help="包含 images/ 和 labels/ 的根目录")
    sp.add_argument("--out", type=Path, help="默认 BASE/<概率百分数>")
    sp.add_argument("--prob", type=float, default=0.1)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--allow-missing-labels", action="store_true")
    sp.add_argument("--empty-labels", action="store_true", help="缺标签时创建空 txt")
    sp.add_argument("--recursive", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_extract)

    sp = sub.add_parser("rename", help="顺序重命名图片和标签")
    sp.add_argument("--images", required=True, type=Path)
    sp.add_argument("--labels", required=True, type=Path)
    sp.add_argument("--prefix", default="")
    sp.add_argument("--digits", type=int, default=6)
    sp.add_argument("--start", type=int, default=1)
    sp.add_argument("--ext", default="preserve", help="preserve 或目标扩展名，如 jpg")
    sp.add_argument("--only-ext", default="", help="只处理指定扩展名，如 jpg")
    sp.add_argument("--overwrite", action="store_true")
    sp.add_argument("--no-create-empty", action="store_true")
    sp.add_argument("--recursive", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_rename)

    sp = sub.add_parser("split-folders", help="把数据集切成 folder_N 目录")
    sp.add_argument("--base", type=Path, help="包含 images/ 和 labels/ 的根目录")
    sp.add_argument("--images", type=Path)
    sp.add_argument("--labels", type=Path)
    sp.add_argument("--out", required=True, type=Path)
    sp.add_argument("--limit", type=int, default=5000)
    sp.add_argument("--move", action="store_true")
    sp.add_argument("--no-labels", action="store_true")
    sp.add_argument("--back-dir", default="folder_back")
    sp.add_argument("--recursive", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_split_folders)

    sp = sub.add_parser("voc2yolo", help="Pascal VOC XML 转 YOLO 并划分")
    sp.add_argument("--images", required=True, type=Path)
    sp.add_argument("--annotations", required=True, type=Path)
    sp.add_argument("--out", required=True, type=Path)
    sp.add_argument("--classes", help="逗号分隔类别名")
    sp.add_argument("--data", type=Path, help="包含 names 的 data.yaml")
    sp.add_argument("--train-ratio", type=float, default=0.8)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--keep-difficult", action="store_true")
    sp.add_argument("--write-data-yaml", action="store_true")
    sp.add_argument("--recursive", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_voc2yolo)

    sp = sub.add_parser("record-video", help="摄像头录制视频")
    sp.add_argument("--out", type=Path, default=Path("output_video.mp4"))
    sp.add_argument("--camera", type=int, default=0)
    sp.add_argument("--width", type=int, default=640)
    sp.add_argument("--height", type=int, default=480)
    sp.add_argument("--fps", type=float, default=30.0)
    sp.add_argument("--duration", type=float, default=0.0, help="录制秒数，0 表示手动退出")
    sp.add_argument("--no-preview", action="store_true")
    sp.set_defaults(func=cmd_record_video)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args) or 0
    except KeyboardInterrupt:
        print("已中断", file=sys.stderr)
        return 130
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
