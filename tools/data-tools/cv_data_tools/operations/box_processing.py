from pathlib import Path

import cv2

from cv_data_tools.utils.logger import get_logger


logger = get_logger()


def _load_yolo_rois(label_path: Path, image_width: int, image_height: int):
    rois = []
    if label_path.exists():
        with label_path.open("r", encoding="utf-8") as file_handle:
            for raw_line in file_handle:
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    logger.warning(f"Skip malformed label line in {label_path}: {line}")
                    continue
                class_id = int(parts[0])
                x_center, y_center, width, height = map(float, parts[1:5])
                roi_x1 = int((x_center - width / 2) * image_width)
                roi_y1 = int((y_center - height / 2) * image_height)
                roi_x2 = int((x_center + width / 2) * image_width)
                roi_y2 = int((y_center + height / 2) * image_height)
                rois.append((class_id, roi_x1, roi_y1, roi_x2, roi_y2))
    return rois


def draw_boxes(image_dir, label_dir, output_dir):
    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image folder not found: {image_dir}")
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Label folder not found: {label_dir}")

    processed = 0
    for image_path in sorted(image_dir.iterdir()):
        if not image_path.is_file():
            continue

        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            logger.warning(f"Unable to read image: {image_path}")
            continue

        height, width = image.shape[:2]
        label_path = label_dir / image_path.with_suffix(".txt").name
        rois = _load_yolo_rois(label_path, width, height)

        output_image = image.copy()
        for _, x1, y1, x2, y2 in rois:
            cv2.rectangle(output_image, (x1, y1), (x2, y2), (255, 0, 0), 2)

        output_path = output_dir / f"{image_path.stem}_box.jpg"
        cv2.imwrite(str(output_path), output_image)
        processed += 1

    logger.info(f"Saved {processed} boxed images to {output_dir}")