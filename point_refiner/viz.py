from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def overlay_mask(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 0),
    alpha: float = 0.45,
) -> np.ndarray:
    mask_u8 = (mask > 0).astype(np.uint8)
    overlay = image_bgr.copy()
    overlay[mask_u8 > 0] = (np.array(color, dtype=np.uint8) * alpha + overlay[mask_u8 > 0] * (1 - alpha)).astype(
        np.uint8
    )
    return overlay


def draw_box(image_bgr: np.ndarray, box_xyxy: Tuple[int, int, int, int], color=(0, 0, 255), thickness: int = 2):
    x1, y1, x2, y2 = map(int, box_xyxy)
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, thickness)
    return image_bgr


def draw_point(image_bgr: np.ndarray, point_xy: Tuple[int, int], color=(255, 0, 0), radius: int = 4):
    x, y = map(int, point_xy)
    cv2.circle(image_bgr, (x, y), radius, color, -1, lineType=cv2.LINE_AA)
    return image_bgr

