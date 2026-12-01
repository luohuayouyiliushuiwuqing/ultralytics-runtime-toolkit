"""Minimal YOLO label reading and writing helpers."""

from __future__ import annotations

from pathlib import Path


def read_label_lines(path):
    """Read a YOLO label file, dropping blank lines."""
    path = Path(path)
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip()]


def parse_box(line):
    """Parse a YOLO line into (class, [x, y, w, h]) or None."""
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        box = [float(v) for v in parts[1:5]]
    except ValueError:
        return None
    return parts[0], box


def format_box(class_id, box, digits=6):
    """Format a YOLO box with a fixed number of decimals."""
    values = " ".join(f"{v:.{digits}f}" for v in box)
    return f"{class_id} {values}"


def write_label_lines(path, lines):
    """Write label lines, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        if lines:
            fh.write("\n".join(lines) + "\n")


def remap_line(line, mapping, keep_unmapped=True):
    """Rewrite the class id of a YOLO line; return None when it should be dropped."""
    parts = line.split()
    if not parts:
        return None
    if parts[0] in mapping:
        parts[0] = mapping[parts[0]]
        return " ".join(parts)
    return " ".join(parts) if keep_unmapped else None
