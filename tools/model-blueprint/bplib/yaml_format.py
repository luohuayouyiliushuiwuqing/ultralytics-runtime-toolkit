"""Verbatim YAML layout helpers: header, per-entry comments, trailer."""

import re
from pathlib import Path

from . import YAML_SUFFIXES

ENTRY_RE = re.compile(r"^\s*-\s*\[")


def split_yaml(text):
    """Header (verbatim) + per-entry raw comments + section leads."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.split("#")[0].strip() in {"backbone:", "head:"})
    header = "\n".join(lines[:start]) + "\n"
    leads, comments, section_of_line = [], [], {}
    section_lead = {}
    current = None
    pending = []
    last_entry = start - 1
    for i in range(start, len(lines)):
        raw = lines[i]
        text_only = raw.strip()
        if not text_only:
            if current is not None:
                pending = pending + [""]
            continue
        if text_only.startswith("#"):
            pending = pending + [raw.rstrip()] if pending else [raw.rstrip()]
            continue
        stripped = raw.split("#")[0].strip()
        if stripped in {"backbone:", "head:"}:
            current = stripped[:-1]
            section_lead[current] = pending
            pending = []
            continue
        if ENTRY_RE.match(raw):
            comment = raw.split("#", 1)[1].strip() if "#" in raw else ""
            leads.append(pending)
            comments.append(comment)
            section_of_line[len(comments) - 1] = current
            pending = []
            last_entry = i
            continue
    trailer = "\n".join(lines[last_entry + 1 :]).strip("\n")
    if trailer:
        trailer += "\n"
    return header, leads, comments, section_of_line, section_lead


def trailer_of(text):
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.split("#")[0].strip() in {"backbone:", "head:"})
    last = max((i for i in range(start, len(lines)) if ENTRY_RE.match(lines[i])), default=start)
    tail = "\n".join(lines[last + 1 :]).strip("\n")
    return tail + "\n" if tail else ""


def jsonable(value):
    if isinstance(value, (int, float, bool, str)) or value is None:
        return value
    return str(value)


def safe_yaml_name(name):
    safe = Path(str(name or "model.yaml")).name
    if Path(safe).suffix.lower() not in YAML_SUFFIXES:
        safe = "model.yaml"
    return safe
