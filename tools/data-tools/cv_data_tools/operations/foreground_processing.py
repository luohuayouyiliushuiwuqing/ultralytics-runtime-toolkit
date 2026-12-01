from pathlib import Path

import cv2
import numpy as np

from cv_data_tools.utils.logger import get_logger


logger = get_logger()


def filter_disconnected_foregrounds(fg_dir, output_dir, alpha_threshold=10, min_component_area=2):
    """Move foreground images that contain only a single connected foreground component."""
    fg_dir = Path(fg_dir)
    output_dir = Path(output_dir)

    if not fg_dir.is_dir():
        raise FileNotFoundError(f"Foreground folder not found: {fg_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    removed_count = 0
    kept_count = 0

    for image_path in sorted(fg_dir.glob("*.png")):
        img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if img is None or len(img.shape) < 3 or img.shape[2] != 4:
            logger.warning(f"Skip non-RGBA foreground image: {image_path}")
            continue

        alpha = img[:, :, 3]
        _, binary_mask = cv2.threshold(alpha, alpha_threshold, 255, cv2.THRESH_BINARY)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)

        valid_components = 0
        for component_index in range(1, num_labels):
            area = stats[component_index, cv2.CC_STAT_AREA]
            if area > min_component_area:
                valid_components += 1

        if valid_components > 1:
            logger.info(f"Remove disconnected foreground: {image_path} ({valid_components} components)")
            removed_count += 1
            continue

        target_path = output_dir / image_path.name
        image_path.rename(target_path)
        kept_count += 1

    logger.info(f"Filtering done: kept {kept_count}, removed {removed_count}")
    return kept_count, removed_count


class BackgroundForegroundExtractor:
    def __init__(self, model_path="./models/segformer-b0"):
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        self.torch = torch
        self.processor = SegformerImageProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_path, local_files_only=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.foreground_classes = [4, 13, 17, 29, 43, 83]

    def extract_occlusion_mask(self, bg_image_path):
        """Return a binary mask for foreground occlusions in the background image."""
        from PIL import Image

        torch = self.torch
        image = Image.open(bg_image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        upsampled_logits = torch.nn.functional.interpolate(
            outputs.logits,
            size=image.size[::-1],
            mode="bilinear",
            align_corners=False,
        )

        pred_seg = upsampled_logits.argmax(dim=1)[0].cpu().numpy()
        return np.isin(pred_seg, self.foreground_classes).astype(np.uint8) * 255
