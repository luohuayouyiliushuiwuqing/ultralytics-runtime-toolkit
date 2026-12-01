"""Dataset path helpers shared by the data-enhancement commands."""

from __future__ import annotations

import os
from pathlib import Path

# 图像文件夹可能的名称
img_possible_names = ["images", "JPEGImages"]
# 标签文件夹可能的名称
label_possible_names = ["labels", "YOLOLabels"]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def ensure_dir(path):
    """Create *path* (and parents) if needed and return it as a Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_valid_path(base_path, possible_names):
    """Return the first existing sub-directory of *base_path* in *possible_names*."""
    base_path = Path(base_path)
    for name in possible_names:
        path = base_path / name
        if path.is_dir():
            return path, name
    raise FileNotFoundError(f"在 {base_path} 下未找到任何一个文件夹: {possible_names}")


def list_images(folder, recursive=False):
    """List image files under *folder*, sorted for deterministic processing."""
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"图像目录不存在: {folder}")
    pattern = "**/*" if recursive else "*"
    files = [p for p in folder.glob(pattern) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(files)


def label_path_for(image, images_root, labels_root):
    """Map an image path to its label path, keeping any relative sub-directories."""
    image = Path(image)
    rel = image.relative_to(Path(images_root))
    return Path(labels_root) / rel.with_suffix(".txt")


def find_image_for_label(label, images_root, labels_root, exts=None):
    """Find the image matching a label file, preserving relative sub-directories."""
    exts = exts or IMAGE_EXTS
    rel = Path(label).relative_to(Path(labels_root)).with_suffix("")
    for ext in sorted(exts):
        candidate = Path(images_root) / rel.with_suffix(ext)
        if candidate.is_file():
            return candidate
    parent = Path(images_root) / rel.parent
    if parent.is_dir():
        for candidate in parent.iterdir():
            if candidate.is_file() and candidate.stem == rel.name and candidate.suffix.lower() in exts:
                return candidate
    return None


def relative_files(folder):
    """Return files under *folder* as paths relative to *folder*."""
    folder = Path(folder)
    return sorted(p.relative_to(folder) for p in folder.rglob("*") if p.is_file())


def same_file(a, b):
    """Best-effort comparison that tolerates non-existent paths."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return Path(a).resolve() == Path(b).resolve()
