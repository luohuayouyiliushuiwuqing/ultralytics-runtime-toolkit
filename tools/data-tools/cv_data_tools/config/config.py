# coding: utf-8
"""
config.py
全局配置模块：支持 JSON 配置文件加载 + 环境变量覆盖 + 默认值。
"""

import os
import json
from pathlib import Path
from datetime import datetime


def load_default_config():
    """加载默认配置"""
    config_path = Path(__file__).parent / "config.json"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


# =====================
# 🔍 配置加载函数
# =====================
def load_json_config():
    """尝试从以下路径加载 JSON 配置文件"""
    possible_paths = [
        Path.cwd() / "config.json",
        Path(__file__).resolve().parents[2] / "config.json",
        Path.home() / ".cv_data_tools/config.json",
    ]
    for path in possible_paths:
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return data
            except Exception:
                continue
    return {}


def merge_config(base, override):
    """递归合并 JSON 配置"""
    for key, value in override.items():
        if isinstance(value, dict) and key in base:
            base[key] = merge_config(base[key], value)
        else:
            base[key] = value
    return base


# =====================
# 🧩 组装配置
# =====================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG = merge_config(load_default_config(), load_json_config())

# 读取日志路径与文件
LOG_DIR = Path(os.path.expanduser(CONFIG["log"]["dir"]))
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_LEVEL = CONFIG["log"]["level"]

LOG_FILE = LOG_DIR / f"cvtools_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

# 其他配置项
VIDEO2IMG_DEFAULTS = CONFIG["video2img"]
