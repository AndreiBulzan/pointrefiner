from __future__ import annotations

from typing import Tuple

import torch
import cv2
import numpy as np


@torch.no_grad()
def mask_iou_from_probs(probs: torch.Tensor, gt: torch.Tensor, thr: float = 0.5) -> torch.Tensor:
    pred = (probs > thr).float()
    inter = (pred * gt).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + gt.sum(dim=(1, 2, 3)) - inter
    return inter / (union + 1e-6)


def mask_to_box_xyxy(mask: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return 0, 0, 0, 0
    x1 = int(xs.min())
    y1 = int(ys.min())
    x2 = int(xs.max() + 1)
    y2 = int(ys.max() + 1)
    return x1, y1, x2, y2


def box_iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return float(inter / (area_a + area_b - inter + 1e-6))


def boundary_f1(pred_mask: np.ndarray, gt_mask: np.ndarray, tol: int = 2) -> float:
    """
    Boundary F-measure with pixel tolerance, using morphological edge + dilation.
    """
    pred = (pred_mask > 0).astype(np.uint8)
    gt = (gt_mask > 0).astype(np.uint8)
    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0
    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0

    k = np.ones((3, 3), np.uint8)
    pred_edge = cv2.morphologyEx(pred, cv2.MORPH_GRADIENT, k)
    gt_edge = cv2.morphologyEx(gt, cv2.MORPH_GRADIENT, k)

    if tol > 0:
        kt = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
        gt_d = cv2.dilate(gt_edge, kt)
        pred_d = cv2.dilate(pred_edge, kt)
    else:
        gt_d = gt_edge
        pred_d = pred_edge

    tp_p = float((pred_edge & gt_d).sum())
    tp_r = float((gt_edge & pred_d).sum())
    p = tp_p / (float(pred_edge.sum()) + 1e-6)
    r = tp_r / (float(gt_edge.sum()) + 1e-6)
    return float(2 * p * r / (p + r + 1e-6))
