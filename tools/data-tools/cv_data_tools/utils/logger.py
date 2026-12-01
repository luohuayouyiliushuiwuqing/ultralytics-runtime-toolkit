# coding: utf-8
"""
logger.py
统一日志系统：支持控制台+文件输出，带时间戳、彩色输出、自动降级。
"""

import logging
import sys

from cv_data_tools.config.config import LOG_FILE, LOG_LEVEL

# 默认日志目录（可改为项目的 logs 文件夹）
# DEFAULT_LOG_DIR = Path.home() / ".cv_data_tools_logs"
# DEFAULT_LOG_DIR.mkdir(parents=True, exist_ok=True)

# # 默认日志文件
# LOG_FILE = DEFAULT_LOG_DIR / f"cvtools_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
# LOG_LEVEL = "DEBUG"
# 尝试加载 colorlog（若不存在则自动退回标准 logging）
try:
    from colorlog import ColoredFormatter

    COLOR_AVAILABLE = True
except ImportError:
    COLOR_AVAILABLE = False


def get_logger(name: str = "cvtools") -> logging.Logger:
    """
    获取全局 logger
    支持彩色终端输出与文件日志保存。
    """

    logger = logging.getLogger(name)
    if logger.hasHandlers():
        return logger  # 避免重复创建 handler

    # ---------------------------
    # 🎚 日志等级
    # ---------------------------
    level = getattr(logging, LOG_LEVEL, logging.INFO)
    logger.setLevel(level)

    # ---------------------------
    # 🖥 控制台 Handler
    # ---------------------------
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)

    # 彩色格式（若可用）
    if COLOR_AVAILABLE:
        console_fmt = ColoredFormatter(
            "%(log_color)s%(asctime)s | %(levelname)-6s | %(filename)s:%(lineno)d | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            log_colors={
                "DEBUG": "cyan",
                "INFO": "green",
                "WARNING": "yellow",
                "ERROR": "red",
                "CRITICAL": "bold_red",
            },
            reset=True,
            style="%",
        )
    else:
        console_fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(filename)s:%(lineno)d | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    # # 彩色格式（若可用）
    # if COLOR_AVAILABLE:
    #     console_fmt = ColoredFormatter(
    #         "%(log_color)s%(asctime)s | %(levelname)-8s | %(name)s | %(filename)s:%(lineno)d | %(message)s",
    #         datefmt="%Y-%m-%d %H:%M:%S",
    #         log_colors={
    #             "DEBUG": "cyan",
    #             "INFO": "green",
    #             "WARNING": "yellow",
    #             "ERROR": "red",
    #             "CRITICAL": "bold_red",
    #         },
    #         reset=True,
    #         style="%",
    #     )
    # else:
    #     console_fmt = logging.Formatter(
    #         "%(asctime)s | %(levelname)-8s | %(name)s | %(filename)s:%(lineno)d | %(message)s",
    #         datefmt="%Y-%m-%d %H:%M:%S",
    #     )

    console_handler.setFormatter(console_fmt)

    # ---------------------------
    # 📁 文件 Handler
    # ---------------------------
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(filename)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_fmt)

    # ---------------------------
    # ✅ 添加 Handler
    # ---------------------------
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


logger = get_logger()
