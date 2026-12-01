import os
from typing import Dict, Tuple
import random
import shutil

from cv_data_tools.utils.dataset_utils import get_valid_path, img_possible_names, label_possible_names
from cv_data_tools.utils.logger import get_logger


logger = get_logger()


def copy_with_empty_label(src_img, src_label, dst_img, dst_label):
    """Copy image and label, create empty file if label doesn't exist"""
    shutil.copy(src_img, dst_img)
    if os.path.exists(src_label):
        shutil.copy(src_label, dst_label)
    else:
        with open(dst_label, "w", encoding="utf-8") as f:
            pass


def partition_dataset(
    input,
    output,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int = 42,
):
    # Verify if the sum of ratios equals 1
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("The sum of training, validation and test set ratios must be 1")

    # Set random seed for reproducibility
    random.seed(seed)

    # Get actual image and label folder paths
    new_image_folder, _ = get_valid_path(input, img_possible_names)
    new_label_folder, _ = get_valid_path(input, label_possible_names)

    if not os.path.exists(new_image_folder) or not os.path.exists(new_label_folder):
        logger.error("Image folder or label folder does not exist")
        return

    # Define target folders
    train_image_folder = os.path.join(output, "images", "train")
    val_image_folder = os.path.join(output, "images", "val")
    test_image_folder = os.path.join(output, "images", "test")
    train_label_folder = os.path.join(output, "labels", "train")
    val_label_folder = os.path.join(output, "labels", "val")
    test_label_folder = os.path.join(output, "labels", "test")

    # Create train, validation and test set folders
    os.makedirs(train_image_folder, exist_ok=True)
    os.makedirs(val_image_folder, exist_ok=True)
    os.makedirs(test_image_folder, exist_ok=True)
    os.makedirs(train_label_folder, exist_ok=True)
    os.makedirs(val_label_folder, exist_ok=True)
    os.makedirs(test_label_folder, exist_ok=True)

    # Counters
    total_count = 0
    train_count = 0
    val_count = 0
    test_count = 0

    # Traverse images and partition
    for file_name in os.listdir(new_image_folder):
        if not file_name.endswith(".jpg"):
            continue

        total_count += 1
        img_path = os.path.join(new_image_folder, file_name)
        label_name = file_name.replace(".jpg", ".txt")
        label_path = os.path.join(new_label_folder, label_name)

        rand_val = random.random()
        if rand_val < train_ratio:
            # Training set
            dst_img = os.path.join(train_image_folder, file_name)
            dst_label = os.path.join(train_label_folder, label_name)
            copy_with_empty_label(img_path, label_path, dst_img, dst_label)
            train_count += 1
        elif rand_val < train_ratio + val_ratio:
            # Validation set
            dst_img = os.path.join(val_image_folder, file_name)
            dst_label = os.path.join(val_label_folder, label_name)
            copy_with_empty_label(img_path, label_path, dst_img, dst_label)
            val_count += 1
        else:
            # Test set
            dst_img = os.path.join(test_image_folder, file_name)
            dst_label = os.path.join(test_label_folder, label_name)
            copy_with_empty_label(img_path, label_path, dst_img, dst_label)
            test_count += 1
    logger.info(
        f"Dataset partition completed: Total samples {total_count}, Training set {train_count}, Validation set {val_count}, Test set {test_count}"
    )


def read_label_file(file_path: str) -> list[str]:
    """Read single label file and return each line content (excluding empty lines)"""
    with open(file_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    return lines


def count_classes_in_file(file_path: str) -> Dict[str, int]:
    """Count class occurrences in a single label file"""
    class_counts = {}
    for line in read_label_file(file_path):
        parts = line.split()
        if parts:
            class_id = parts[0]
            class_counts[class_id] = class_counts.get(class_id, 0) + 1
    return class_counts


def merge_counts(total_counts: Dict[str, int], file_counts: Dict[str, int]) -> None:
    """Merge single file statistics into total statistics"""
    for class_id, count in file_counts.items():
        total_counts[class_id] = total_counts.get(class_id, 0) + count


def count_labels(label_folder_path: str):
    """Count class occurrences in all label files in a folder"""
    total_counts = {}
    total_objects = 0

    for file_name in os.listdir(label_folder_path):
        if file_name.endswith(".txt"):
            file_path = os.path.join(label_folder_path, file_name)
            file_counts = count_classes_in_file(file_path)
            merge_counts(total_counts, file_counts)
            total_objects += sum(file_counts.values())

    logger.info(f"Total objects: {total_objects}")
    for class_id in sorted(total_counts.keys(), key=lambda x: int(x)):
        logger.info(f"Class {class_id}: {total_counts[class_id]} objects")


def separate_empty_labels(label_folder_path: str, output_folder_path: str, remove_empty: bool = False):
    if not os.path.exists(output_folder_path):
        os.makedirs(output_folder_path)

    # 获取实际存在的图像和标签文件夹路径
    img_base_path, _ = get_valid_path(label_folder_path, img_possible_names)
    label_base_path, _ = get_valid_path(label_folder_path, label_possible_names)
    if img_base_path == "" or label_base_path == "":
        logger.error("No valid image or label folder found.")
        return

    img_list = os.listdir(img_base_path)

    count = 0
    for img_name in img_list:
        img_path = os.path.join(img_base_path, img_name)
        txt_name = img_name.replace(".jpg", ".txt")
        label_path = os.path.join(label_base_path, txt_name)
        if os.path.exists(label_path) is False:
            if remove_empty == True:
                os.remove(img_path)
                logger.debug(f"Removed {img_path}")
            else:
                shutil.move(img_path, os.path.join(output_folder_path, img_name))
                logger.debug(f"Moved {img_path} to {output_folder_path}")
            count += 1
    logger.info(f"Found {count} images without labels")
