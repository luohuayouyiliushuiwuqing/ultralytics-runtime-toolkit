import cv2
import numpy as np


def rotate_and_crop_image(image, mask, angle, crop_size=None):
    """Rotate an image around the foreground center and crop a centered output."""
    height, width = image.shape[:2]

    if crop_size is None:
        crop_width, crop_height = width, height
    else:
        crop_width, crop_height = crop_size

    coords = cv2.findNonZero(mask)
    if coords is None:
        center_x, center_y = width / 2.0, height / 2.0
    else:
        x, y, box_width, box_height = cv2.boundingRect(coords)
        center_x = x + box_width / 2.0
        center_y = y + box_height / 2.0

    rotation_matrix = cv2.getRotationMatrix2D((center_x, center_y), angle, 1.0)
    rotated_img = cv2.warpAffine(
        image,
        rotation_matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )
    rotated_mask = cv2.warpAffine(
        mask,
        rotation_matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    rot_coords = cv2.findNonZero(rotated_mask)
    if rot_coords is None:
        rotated_center_x, rotated_center_y = center_x, center_y
    else:
        rot_x, rot_y, rot_width, rot_height = cv2.boundingRect(rot_coords)
        rotated_center_x = rot_x + rot_width / 2.0
        rotated_center_y = rot_y + rot_height / 2.0

    start_x = int(rotated_center_x - crop_width / 2.0)
    start_y = int(rotated_center_y - crop_height / 2.0)

    cropped_img = np.full((crop_height, crop_width, 3), 114, dtype=np.uint8)
    cropped_mask = np.zeros((crop_height, crop_width), dtype=np.uint8)

    x1 = max(0, start_x)
    y1 = max(0, start_y)
    x2 = min(width, start_x + crop_width)
    y2 = min(height, start_y + crop_height)

    dx1 = max(0, -start_x)
    dy1 = max(0, -start_y)
    copy_width = x2 - x1
    copy_height = y2 - y1

    if copy_width > 0 and copy_height > 0:
        cropped_img[dy1:dy1 + copy_height, dx1:dx1 + copy_width] = rotated_img[y1:y2, x1:x2]
        cropped_mask[dy1:dy1 + copy_height, dx1:dx1 + copy_width] = rotated_mask[y1:y2, x1:x2]

    return cropped_img, cropped_mask