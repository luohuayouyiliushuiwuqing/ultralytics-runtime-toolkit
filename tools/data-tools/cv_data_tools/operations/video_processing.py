import os

from cv_data_tools.config.config import VIDEO2IMG_DEFAULTS
from cv_data_tools.utils.logger import get_logger
import cv2
from pathlib import Path

logger = get_logger()


def extract_frames_from_video(video_path, output_folder, interval=10):
    """按间隔抽帧"""
    video_path = Path(video_path)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        logger.error(f"Video not found: {video_path}")
        # raise FileNotFoundError(video_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.error(f"Cannot open video: {video_path}")
        # raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    logger.info(f"🎬 {video_path.name} | {total_frames} frames | {fps:.1f} FPS")

    frame_count, saved = 0, 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % interval == 0:
            filename = output_folder / f"{video_path.stem}_{frame_count:06d}.jpg"
            cv2.imwrite(str(filename), frame)
            saved += 1
            logger.debug(f"Saved frame {frame_count} -> {filename}")
        frame_count += 1

    cap.release()
    logger.info(f"✅ {saved} frames saved to {output_folder}")
    return saved


def extract_frames_from_folder(folder_path, output_folder, interval=10):
    for video_name in os.listdir(folder_path):
        video_path = os.path.join(folder_path, video_name)

        if not video_name.lower().endswith(tuple(VIDEO2IMG_DEFAULTS["video_format"])):
            continue

        output_frame_folder = os.path.join(output_folder, Path(video_name).stem)
        if not os.path.exists(output_frame_folder):
            os.makedirs(output_frame_folder)
        extract_frames_from_video(video_path, output_frame_folder, interval)
