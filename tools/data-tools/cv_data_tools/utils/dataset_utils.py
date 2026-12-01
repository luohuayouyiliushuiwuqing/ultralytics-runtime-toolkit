#!/usr/bin/env python
# coding=utf-8
# vim:set fileencoding=utf-8:
import os

from cv_data_tools.utils.logger import get_logger


logger = get_logger()

# 图像文件夹可能的名称
img_possible_names = ["images", "JPEGImages"]
# 标签文件夹可能的名称
label_possible_names = ["labels", "YOLOLabels"]


def get_valid_path(base_path, possible_names):
    """获取存在的文件夹路径"""
    for name in possible_names:
        path = os.path.join(base_path, name)
        if os.path.isdir(path):
            return path, name
    logger.error("No valid path found in %s", base_path)
    return "", ""
