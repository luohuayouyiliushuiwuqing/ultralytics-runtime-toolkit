import glob
import os
import random
from pathlib import Path

import cv2
import numpy as np

from cv_data_tools.operations.foreground_processing import BackgroundForegroundExtractor
from cv_data_tools.operations.image_processing import rotate_and_crop_image
from cv_data_tools.utils.logger import get_logger


logger = get_logger()


class DroneDataAugmentor:
    """Blend foregrounds with backgrounds and generate YOLO labels."""

    def __init__(self, fg_dir, bg_dir, out_img_dir, out_label_dir, class_id=0, model_path="./models/segformer-b0"):
        self.fg_paths = glob.glob(os.path.join(fg_dir, "*.png"))
        self.bg_paths = glob.glob(os.path.join(bg_dir, "*.jpg"))
        self.out_img_dir = Path(out_img_dir)
        self.out_label_dir = Path(out_label_dir)
        self.class_id = class_id
        self.bg_extractor = BackgroundForegroundExtractor(model_path=model_path)
        self.bg_mask_cache = {}

        self.out_img_dir.mkdir(parents=True, exist_ok=True)
        self.out_label_dir.mkdir(parents=True, exist_ok=True)

    def _transform_foreground(self, fg_rgba, mask, bg_h, bg_w):
        bg_area = bg_h * bg_w
        fg_area = fg_rgba.shape[0] * fg_rgba.shape[1]

        max_scale = np.sqrt((0.03 * bg_area) / fg_area)
        scale = random.uniform(0.1, min(max_scale, 1.0))
        angle = random.uniform(-15, 15)

        h, w = fg_rgba.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, scale)

        cos = np.abs(matrix[0, 0])
        sin = np.abs(matrix[0, 1])
        new_w = int((h * sin) + (w * cos)) + 60
        new_h = int((h * cos) + (w * sin)) + 60
        matrix[0, 2] += (new_w / 2) - center[0]
        matrix[1, 2] += (new_h / 2) - center[1]

        transformed_fg = cv2.warpAffine(
            fg_rgba,
            matrix,
            (new_w, new_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        transformed_mask = cv2.warpAffine(
            mask,
            matrix,
            (new_w, new_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        if random.random() < 1.0:
            degree = 5
            angle_blur = random.uniform(0, 360)

            blur_matrix = cv2.getRotationMatrix2D((degree / 2.0, degree / 2.0), angle_blur, 1)
            motion_blur_kernel = np.zeros((degree, degree), dtype=np.float32)
            motion_blur_kernel[degree // 2, :] = 1.0
            motion_blur_kernel = cv2.warpAffine(motion_blur_kernel, blur_matrix, (degree, degree))
            kernel_sum = np.sum(motion_blur_kernel)
            if kernel_sum > 0:
                motion_blur_kernel = motion_blur_kernel / kernel_sum
                fg_float = transformed_fg.astype(np.float32)
                alpha_norm = fg_float[:, :, 3:] / 255.0
                fg_float[:, :, :3] = fg_float[:, :, :3] * alpha_norm

                blurred_fg = cv2.filter2D(fg_float, -1, motion_blur_kernel, borderType=cv2.BORDER_CONSTANT)
                blur_rgb = blurred_fg[:, :, :3]
                blur_alpha = blurred_fg[:, :, 3:]

                with np.errstate(divide="ignore", invalid="ignore"):
                    unpremultiplied_rgb = np.where(blur_alpha > 0, blur_rgb / (blur_alpha / 255.0), 0)

                transformed_fg[:, :, :3] = np.clip(unpremultiplied_rgb, 0, 255).astype(np.uint8)
                transformed_fg[:, :, 3] = np.clip(blur_alpha[:, :, 0], 0, 255).astype(np.uint8)
                transformed_mask = transformed_fg[:, :, 3]

        coords = cv2.findNonZero(transformed_mask)
        if coords is None:
            return None, None

        x, y, w_box, h_box = cv2.boundingRect(coords)
        cropped_fg = transformed_fg[y : y + h_box, x : x + w_box]
        cropped_mask = transformed_mask[y : y + h_box, x : x + w_box]
        return cropped_fg, cropped_mask

    def _blend_images(self, bg, fg_crop, mask, x_offset, y_offset, edge_width=2):
        h_f, w_f = fg_crop.shape[:2]
        h_b, w_b = bg.shape[:2]

        if x_offset < 0 or y_offset < 0 or x_offset + w_f > w_b or y_offset + h_f > h_b:
            raise ValueError("Foreground is out of background bounds.")

        fg_rgb = fg_crop[:, :, :3]
        bg_roi = bg[y_offset : y_offset + h_f, x_offset : x_offset + w_f]

        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        alpha = np.clip(dist / edge_width, 0, 1)
        mask_alpha = mask.astype(np.float32) / 255.0
        alpha = alpha * mask_alpha
        alpha = np.expand_dims(alpha, axis=-1)

        blended_roi = (fg_rgb * alpha + bg_roi * (1 - alpha)).astype(np.uint8)
        blended_bg = bg.copy()
        blended_bg[y_offset : y_offset + h_f, x_offset : x_offset + w_f] = blended_roi
        return blended_bg

    def _environmental_match(self, bg_roi, fg_rgba):
        result_fg = fg_rgba[:, :, :3].copy().astype(np.float32)
        fg_alpha = fg_rgba[:, :, 3:4].copy()
        bg_roi_float = bg_roi.astype(np.float32)

        bg_mean = np.mean(bg_roi_float, axis=(0, 1))
        valid_mask = fg_alpha[:, :, 0] > 0
        if np.any(valid_mask):
            fg_mean = np.mean(result_fg[valid_mask], axis=0)
        else:
            fg_mean = np.mean(result_fg, axis=(0, 1))

        eps = 1e-5
        bg_mean_norm = np.clip(bg_mean / 255.0, eps, 1.0 - eps)
        fg_mean_norm = np.clip(fg_mean / 255.0, eps, 1.0 - eps)
        gamma = np.log(bg_mean_norm) / np.log(fg_mean_norm)
        gamma = np.clip(gamma, 0.4, 2.5)

        result_fg_norm = np.clip(result_fg / 255.0, 0.0, 1.0)
        result_fg = np.power(result_fg_norm, gamma) * 255.0
        result_fg = np.clip(result_fg, 0, 255).astype(np.uint8)

        bg_gray = cv2.cvtColor(bg_roi, cv2.COLOR_BGR2GRAY)
        bg_laplacian_var = cv2.Laplacian(bg_gray, cv2.CV_64F).var()
        blur_threshold = 150.0

        if bg_laplacian_var < blur_threshold:
            k_size = int(5 - (bg_laplacian_var / blur_threshold) * 4)
            k_size = max(3, k_size | 1)
            result_fg = cv2.GaussianBlur(result_fg, (k_size, k_size), 0)

            if bg_laplacian_var < blur_threshold / 3:
                h, w = result_fg.shape[:2]
                down_scale = 0.5
                small_w, small_h = max(1, int(w * down_scale)), max(1, int(h * down_scale))
                temp = cv2.resize(result_fg, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
                result_fg = cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)

        return np.concatenate([result_fg, fg_alpha], axis=2)

    def process_batch(self, num_samples):
        success_count = 0
        fail = 0

        for _ in range(num_samples):
            bg_path = random.choice(self.bg_paths)
            fg_path = random.choice(self.fg_paths)

            bg = cv2.imread(bg_path)
            fg_rgba = cv2.imread(fg_path, cv2.IMREAD_UNCHANGED)

            if bg is None or fg_rgba is None or fg_rgba.shape[2] != 4:
                logger.warning(f"Skipping invalid data: BG {bg_path} or FG {fg_path}")
                fail += 1
                continue

            bg_h, bg_w = bg.shape[:2]
            mask = fg_rgba[:, :, 3]

            fg_crop, mask_crop = self._transform_foreground(fg_rgba, mask, bg_h, bg_w)
            if fg_crop is None:
                fail += 1
                logger.warning("Foreground transform failed")
                continue

            h_f, w_f = fg_crop.shape[:2]

            if bg_path not in self.bg_mask_cache:
                self.bg_mask_cache[bg_path] = self.bg_extractor.extract_occlusion_mask(bg_path)
            bg_mask = self.bg_mask_cache[bg_path]

            valid_y, valid_x = np.where(bg_mask > 0)

            half_w = w_f // 2
            half_h = h_f // 2
            valid_condition = (
                (valid_y >= half_h)
                & (valid_y < bg_h - (h_f - half_h))
                & (valid_x >= half_w)
                & (valid_x < bg_w - (w_f - half_w))
            )

            valid_y = valid_y[valid_condition]
            valid_x = valid_x[valid_condition]

            if len(valid_y) == 0:
                logger.warning("No valid position found for paste operation")
                fail += 1
                continue

            idx = random.randint(0, len(valid_y) - 1)
            y_offset = valid_y[idx] - half_h
            x_offset = valid_x[idx] - half_w

            roi = bg[y_offset : y_offset + h_f, x_offset : x_offset + w_f]
            fg_crop = self._environmental_match(roi, fg_crop)

            try:
                final_img = self._blend_images(bg, fg_crop, mask_crop, x_offset, y_offset)
            except ValueError as error:
                logger.warning(f"Blend error: {error}")
                fail += 1
                continue

            full_mask = np.zeros((bg_h, bg_w), dtype=np.uint8)
            full_mask[y_offset : y_offset + h_f, x_offset : x_offset + w_f] = mask_crop
            angle_full = random.uniform(0, 360)
            final_img, final_mask = rotate_and_crop_image(final_img, full_mask, angle_full, (bg_w, bg_h))

            coords = cv2.findNonZero(final_mask)
            if coords is None:
                logger.warning("Unable to generate a valid label")
                fail += 1
                continue

            rx, ry, r_w, r_h = cv2.boundingRect(coords)
            curr_h, curr_w = final_img.shape[:2]
            x_center = (rx + r_w / 2.0) / curr_w
            y_center = (ry + r_h / 2.0) / curr_h
            norm_w = r_w / curr_w
            norm_h = r_h / curr_h
            x_center, y_center = np.clip([x_center, y_center], 0, 1)
            norm_w, norm_h = np.clip([norm_w, norm_h], 0, 1)

            yolo_label = f"{self.class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}"
            out_name = f"aug_drone_{success_count:06d}"
            cv2.imwrite(str(self.out_img_dir / f"{out_name}.jpg"), final_img)

            with (self.out_label_dir / f"{out_name}.txt").open("w", encoding="utf-8") as file_handle:
                file_handle.write(yolo_label + "\n")

            success_count += 1
            if success_count % 100 == 0:
                logger.info(f"Successfully generated {success_count} samples")

        logger.info(f"Pipeline completed: success={success_count}, fail={fail}")
        return success_count, fail