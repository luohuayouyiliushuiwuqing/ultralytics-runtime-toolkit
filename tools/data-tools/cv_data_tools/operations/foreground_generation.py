import os
import queue
import threading
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import SAM

from cv_data_tools.utils.logger import get_logger


logger = get_logger()


class FGCreator:
    """Generate RGBA foreground crops from images and YOLO labels using SAM."""

    def __init__(
        self,
        image_dir_path: str,
        label_dir_path: str,
        sam_model_path: str,
        output_dir: str = "./uav_fg",
        nums=np.inf,
        min_box_size: int = 150,
    ):
        self.sam_model = SAM(sam_model_path)
        self.image_dir_path = image_dir_path
        self.label_dir_path = label_dir_path
        self.output_dir = output_dir
        self.nums = nums
        self.min_box_size = min_box_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        os.makedirs(output_dir, exist_ok=True)

    def batch(self):
        in_queue = queue.Queue(maxsize=16)
        out_queue = queue.Queue(maxsize=16)
        success = 0
        fail = 0
        lock = threading.Lock()
        stop_event = threading.Event()

        def reader_worker():
            nonlocal fail
            for img_name in os.listdir(self.image_dir_path):
                if stop_event.is_set():
                    break

                img_path = os.path.join(self.image_dir_path, img_name)
                img = cv2.imread(img_path)
                if img is None:
                    logger.warning(f"Failed to read image: {img_path}")
                    with lock:
                        fail += 1
                    continue

                label_path = Path(self.label_dir_path) / f"{Path(img_name).stem}.txt"
                if not label_path.exists():
                    logger.warning(f"Label file not found: {label_path}")
                    with lock:
                        fail += 1
                    continue

                with label_path.open("r", encoding="utf-8") as file_handle:
                    lines = file_handle.readlines()

                boxes = []
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    _, cx, cy, w, h = map(float, parts)
                    img_h, img_w = img.shape[:2]
                    x1 = cx * img_w - (w * img_w) / 2
                    y1 = cy * img_h - (h * img_h) / 2
                    x2 = cx * img_w + (w * img_w) / 2
                    y2 = cy * img_h + (h * img_h) / 2

                    if abs(x2 - x1) > self.min_box_size and abs(y2 - y1) > self.min_box_size:
                        boxes.append([x1, y1, x2, y2])

                if not boxes:
                    with lock:
                        fail += 1
                    continue

                while not stop_event.is_set():
                    try:
                        in_queue.put((img_name, img_path, img, boxes), timeout=1.0)
                        break
                    except queue.Full:
                        continue

            in_queue.put(None)

        def post_worker():
            nonlocal success, fail
            while not stop_event.is_set():
                try:
                    item = out_queue.get(timeout=1.0)
                except queue.Empty:
                    continue

                if item is None:
                    out_queue.task_done()
                    break

                img_name, img_path, img, mask = item

                try:
                    if mask.shape != img.shape[:2]:
                        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

                    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
                    clean_mask = np.zeros_like(mask)
                    for i in range(1, num_labels):
                        if stats[i, cv2.CC_STAT_AREA] > 50:
                            clean_mask[labels == i] = 255
                    mask = clean_mask

                    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
                    valid_components = 0
                    for i in range(1, num_labels):
                        if stats[i, cv2.CC_STAT_AREA] > 2:
                            valid_components += 1

                    if valid_components > 1:
                        logger.info(f"Delete disconnected image: {img_path} ({valid_components} components)")
                        with lock:
                            fail += 1
                    else:
                        rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
                        rgba[:, :, 3] = mask
                        img_stem = img_name.split(".")[0]
                        output_path = Path(self.output_dir) / f"{img_stem}_fg.png"
                        cv2.imwrite(str(output_path), rgba)
                        with lock:
                            success += 1
                except Exception:
                    logger.error(f"Error post-processing {img_path}:\n{traceback.format_exc()}")
                    with lock:
                        fail += 1
                finally:
                    out_queue.task_done()

        reader_thread = threading.Thread(target=reader_worker)
        reader_thread.start()

        num_post_workers = 4
        post_threads = []
        for _ in range(num_post_workers):
            thread = threading.Thread(target=post_worker)
            thread.start()
            post_threads.append(thread)

        try:
            while not stop_event.is_set():
                with lock:
                    if success >= self.nums:
                        stop_event.set()
                        break

                try:
                    item = in_queue.get(timeout=1.0)
                except queue.Empty:
                    if not reader_thread.is_alive():
                        break
                    continue

                if item is None:
                    in_queue.task_done()
                    break

                img_name, img_path, img, boxes = item
                try:
                    sam_results = self.sam_model.predict(img, verbose=False, save=False, bboxes=boxes, device=self.device)
                    if not sam_results or sam_results[0].masks is None:
                        logger.warning(f"SAM failed to generate masks for {img_path}")
                        with lock:
                            fail += 1
                    else:
                        masks = sam_results[0].masks.data
                        mask_np = torch.any(masks, dim=0).byte().cpu().numpy() * 255

                        while not stop_event.is_set():
                            try:
                                out_queue.put((img_name, img_path, img, mask_np), timeout=1.0)
                                break
                            except queue.Full:
                                continue
                except Exception:
                    logger.error(f"GPU processing error on {img_path}:\n{traceback.format_exc()}")
                    with lock:
                        fail += 1
                finally:
                    in_queue.task_done()
        finally:
            stop_event.set()

            while not in_queue.empty():
                try:
                    in_queue.get_nowait()
                    in_queue.task_done()
                except queue.Empty:
                    break

            for _ in range(num_post_workers):
                try:
                    out_queue.put(None, timeout=1.0)
                except queue.Full:
                    pass

            reader_thread.join()
            for thread in post_threads:
                thread.join()
            logger.info(f"Foreground generation finished: success={success}, fail={fail}")
            return success, fail