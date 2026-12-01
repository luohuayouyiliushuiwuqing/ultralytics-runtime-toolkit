import random
import shutil
from pathlib import Path

from cv_data_tools.utils.logger import get_logger


logger = get_logger()

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def sample_dataset(src_img_dir, src_lab_dir, dest_root, num_samples=3000, seed=42, copy_without_label=True):
    """Randomly sample paired images and labels into a smaller dataset."""
    src_img_dir = Path(src_img_dir)
    src_lab_dir = Path(src_lab_dir)
    dest_root = Path(dest_root)

    if not src_img_dir.is_dir():
        raise FileNotFoundError(f"Image folder not found: {src_img_dir}")
    if not src_lab_dir.is_dir():
        raise FileNotFoundError(f"Label folder not found: {src_lab_dir}")

    image_files = sorted(
        [path for path in src_img_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
    )
    if not image_files:
        raise ValueError(f"No image files found in {src_img_dir}")

    if num_samples <= 0:
        raise ValueError("num_samples must be greater than 0")

    if len(image_files) < num_samples:
        logger.warning(f"Source folder has only {len(image_files)} images, sampling all of them")
        num_samples = len(image_files)

    random.seed(seed)
    sampled_images = random.sample(image_files, num_samples)

    image_output_dir = dest_root / "images"
    label_output_dir = dest_root / "labels"
    image_output_dir.mkdir(parents=True, exist_ok=True)
    label_output_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    labeled = 0
    for img_path in sampled_images:
        label_path = src_lab_dir / f"{img_path.stem}.txt"
        shutil.copy2(img_path, image_output_dir / img_path.name)
        copied += 1

        if label_path.exists():
            shutil.copy2(label_path, label_output_dir / label_path.name)
            labeled += 1
        elif not copy_without_label:
            (image_output_dir / img_path.name).unlink(missing_ok=True)
            copied -= 1
            logger.warning(f"Skipped image without label: {img_path.name}")
        else:
            (label_output_dir / label_path.name).write_text("", encoding="utf-8")

    logger.info(
        f"Sampled {copied} images into {dest_root} "
        f"({labeled} with labels, {copied - labeled} empty labels)"
    )
    return copied