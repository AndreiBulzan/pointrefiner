#!/usr/bin/env python3
from __future__ import annotations

"""
Classical baseline: GrabCut seeded from a single click.

Protocol matches `paper_eval.py` / `baseline_eval_sam.py`:
- LVIS/COCO-style annotations JSON
- shared click list JSON from `paper_results/make_click_list.py`
- full-image IoU against GT mask, plus Success@{0.5,0.75,0.9} and box IoU

This is intentionally a simple heuristic baseline:
- build a square rectangle around the click (rect_side)
- run GrabCut with rect init
- enforce a small definite-FG disk at the click and refine with mask init

Notes:
- GrabCut is slow; use --max-samples or --max-side to keep it practical.
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

# Try hard to avoid /dev/shm usage in restricted environments.
# (OpenCV / NumPy may trigger Intel OpenMP SHM code paths.)
os.environ.setdefault("KMP_USE_SHM", "0")
os.environ.setdefault("KMP_DISABLE_SHM", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from tqdm import tqdm

def _image_basename(image_info: dict) -> str:
    file_name = image_info.get("file_name")
    if file_name:
        return str(file_name)
    coco_url = image_info.get("coco_url") or image_info.get("flickr_url")
    if coco_url:
        return str(coco_url).rstrip("/").split("/")[-1]
    img_id = int(image_info.get("id", 0))
    return f"{img_id:012d}.jpg"


def resolve_image_path(images_dir: Path, image_info: dict) -> Path:
    base = _image_basename(image_info)
    p = images_dir / base
    if p.exists():
        return p

    coco_url = image_info.get("coco_url") or ""
    split = None
    for candidate in ("train2017", "val2017", "test2017"):
        if f"/{candidate}/" in str(coco_url):
            split = candidate
            break

    if split is not None:
        p2 = images_dir / split / base
        if p2.exists():
            return p2
        p3 = images_dir.parent / split / base
        if p3.exists():
            return p3

    p4 = images_dir.parent / base
    if p4.exists():
        return p4

    raise FileNotFoundError(f"Could not resolve image path for id={image_info.get('id')} basename={base} under {images_dir}")


def decode_segmentation(seg, h: int, w: int) -> np.ndarray:
    """
    Returns a binary mask (H,W) uint8 for COCO/LVIS `segmentation`.
    Supports polygons (list) and RLE (dict).
    """
    if seg is None:
        return np.zeros((h, w), dtype=np.uint8)
    if isinstance(seg, list):
        rles = mask_utils.frPyObjects(seg, h, w)
        rle = mask_utils.merge(rles)
        m = mask_utils.decode(rle)
    elif isinstance(seg, dict):
        m = mask_utils.decode(seg)
    else:
        raise TypeError(f"Unknown segmentation type: {type(seg)}")

    if m.ndim == 3:
        m = m[..., 0]
    return (m > 0).astype(np.uint8)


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


def _load_instances(ann_path: Path, min_box: int) -> Tuple[Dict[int, dict], Dict[int, List[dict]]]:
    data = json.loads(ann_path.read_text())
    images = {int(img["id"]): img for img in data.get("images", [])}
    anns_by_img: Dict[int, List[dict]] = {}
    for ann in data.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        if "bbox" not in ann or "segmentation" not in ann:
            continue
        x, y, bw, bh = ann["bbox"]
        if float(bw) < float(min_box) or float(bh) < float(min_box):
            continue
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)
    return images, anns_by_img


def _load_click_list(path: Path) -> List[dict]:
    data = json.loads(path.read_text())
    items = data.get("items", data)
    if not isinstance(items, list):
        raise ValueError("click-list JSON must be a list or have an 'items' list")
    return items


def _build_click_map(items: List[dict], click_policy: str) -> Dict[Tuple[int, int], Tuple[int, int]]:
    """
    Build a fast lookup: (image_id, ann_idx) -> (x,y) click.

    This is critical for performance: scanning the full click list per instance
    is O(N^2) and will be extremely slow on LVIS-val sized lists.
    """
    k = f"click_{click_policy}"
    m: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for it in items:
        if "image_id" not in it or "ann_idx" not in it:
            continue
        image_id = int(it["image_id"])
        ann_idx = int(it["ann_idx"])
        if k in it:
            xy = it[k]
        elif click_policy == "uniform" and "click_uniform" in it:
            xy = it["click_uniform"]
        else:
            continue
        if isinstance(xy, (list, tuple)) and len(xy) == 2:
            m[(image_id, ann_idx)] = (int(xy[0]), int(xy[1]))
    return m


def _iou(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_u8 = (pred > 0).astype(np.uint8)
    gt_u8 = (gt > 0).astype(np.uint8)
    inter = float((pred_u8 & gt_u8).sum())
    union = float(pred_u8.sum() + gt_u8.sum() - inter)
    return float(inter / (union + 1e-6))


def _success_counts(ious: List[float], thrs: Tuple[float, ...] = (0.5, 0.75, 0.9)) -> Dict[str, float]:
    n = max(1, len(ious))
    out: Dict[str, float] = {}
    for t in thrs:
        out[str(t)] = float(sum(1 for x in ious if x >= t) / n)
    return out


def _resize_max_side(img: np.ndarray, max_side: int) -> Tuple[np.ndarray, float]:
    if int(max_side) <= 0:
        return img, 1.0
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= int(max_side):
        return img, 1.0
    s = float(max_side) / float(m)
    nh, nw = int(round(h * s)), int(round(w * s))
    out = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out, s


def _disk(mask: np.ndarray, cx: int, cy: int, r: int, value: int) -> None:
    h, w = mask.shape[:2]
    x0, x1 = max(0, cx - r), min(w, cx + r + 1)
    y0, y1 = max(0, cy - r), min(h, cy + r + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    sel = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    mask[y0:y1, x0:x1][sel] = value


def _grabcut_from_click(
    img_bgr_u8: np.ndarray,
    click_xy: Tuple[int, int],
    rect_side: int,
    iters_rect: int,
    iters_mask: int,
    fg_radius: int,
) -> np.ndarray:
    h, w = img_bgr_u8.shape[:2]
    cx, cy = int(click_xy[0]), int(click_xy[1])
    cx = int(np.clip(cx, 0, w - 1))
    cy = int(np.clip(cy, 0, h - 1))

    half = int(rect_side) // 2
    x0 = int(np.clip(cx - half, 0, w - 1))
    y0 = int(np.clip(cy - half, 0, h - 1))
    x1 = int(np.clip(cx + half, x0 + 1, w))
    y1 = int(np.clip(cy + half, y0 + 1, h))
    rect = (x0, y0, x1 - x0, y1 - y0)

    # First pass: rect init.
    mask = np.zeros((h, w), dtype=np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_bgr_u8, mask, rect, bgd, fgd, int(iters_rect), mode=cv2.GC_INIT_WITH_RECT)

    # Second pass: force click as definite FG and refine using mask init.
    _disk(mask, cx, cy, int(fg_radius), int(cv2.GC_FGD))
    cv2.grabCut(img_bgr_u8, mask, None, bgd, fgd, int(iters_mask), mode=cv2.GC_INIT_WITH_MASK)

    pred = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    return pred


def _crop_square(img: np.ndarray, cx: int, cy: int, side: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    h, w = img.shape[:2]
    side = int(max(2, side))
    half = side // 2
    x0 = int(np.clip(cx - half, 0, max(0, w - 1)))
    y0 = int(np.clip(cy - half, 0, max(0, h - 1)))
    x1 = int(np.clip(x0 + side, x0 + 1, w))
    y1 = int(np.clip(y0 + side, y0 + 1, h))
    return img[y0:y1, x0:x1].copy(), (x0, y0)


def main() -> None:
    p = argparse.ArgumentParser(description="GrabCut baseline for 1-click instance segmentation.")
    p.add_argument("--images-dir", type=str, required=True)
    p.add_argument("--annotations", type=str, required=True)
    p.add_argument("--click-list", type=str, required=True)
    p.add_argument("--click-policy", type=str, default="uniform", choices=["uniform", "dt_max", "eroded"])
    p.add_argument("--min-box-size", type=int, default=10)
    p.add_argument("--max-samples", type=int, default=0, help="0=all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rect-side", type=int, default=512, help="Square rect side (in pixels, after optional resize).")
    p.add_argument("--fg-radius", type=int, default=7, help="Definite-FG disk radius at click (after optional resize).")
    p.add_argument("--iters-rect", type=int, default=5)
    p.add_argument("--iters-mask", type=int, default=2)
    p.add_argument("--max-side", type=int, default=512, help="Resize image so max(H,W)<=max_side for speed; 0 disables.")
    p.add_argument(
        "--patch-side",
        type=int,
        default=1024,
        help="Optional square patch side around click (after resize) to run GrabCut on; 0 disables (uses full resized image).",
    )
    p.add_argument("--out-json", type=str, default="paper_results/baseline_grabcut.json")
    args = p.parse_args()

    images_dir = Path(args.images_dir)
    ann_path = Path(args.annotations)
    click_list_path = Path(args.click_list)

    images, anns_by_img = _load_instances(ann_path, min_box=int(args.min_box_size))
    click_items = _load_click_list(click_list_path)
    click_map = _build_click_map(click_items, str(args.click_policy))

    # Restrict evaluation order to the click list (canonical protocol).
    pairs: List[Tuple[int, int]] = []
    for it in click_items:
        pairs.append((int(it["image_id"]), int(it["ann_idx"])))

    if int(args.max_samples) and int(args.max_samples) > 0:
        rng = np.random.default_rng(int(args.seed))
        idx = rng.choice(len(pairs), size=min(len(pairs), int(args.max_samples)), replace=False)
        pairs = [pairs[int(i)] for i in idx]

    total_t0 = time.perf_counter()
    ious: List[float] = []
    box_ious: List[float] = []
    sec_total_grabcut = 0.0

    # Cache decoded images by image_id to avoid repeated disk I/O.
    img_cache: Dict[int, np.ndarray] = {}

    for image_id, ann_idx in tqdm(pairs, desc="Eval", ncols=100):
        img_info = images.get(int(image_id))
        if not img_info:
            continue
        anns = anns_by_img.get(int(image_id), [])
        if int(ann_idx) < 0 or int(ann_idx) >= len(anns):
            continue
        ann = anns[int(ann_idx)]

        click_xy = click_map.get((int(image_id), int(ann_idx)))
        if click_xy is None:
            continue

        if int(image_id) not in img_cache:
            img_path = resolve_image_path(images_dir, img_info)
            rgb = np.array(Image.open(img_path).convert("RGB"))
            bgr = rgb[..., ::-1].copy()
            img_cache[int(image_id)] = bgr
        img_bgr = img_cache[int(image_id)]
        h, w = img_bgr.shape[:2]

        gt = decode_segmentation(ann["segmentation"], h, w).astype(np.uint8)
        if int(gt.sum()) == 0:
            continue

        # Optional resize for speed.
        img_small, s = _resize_max_side(img_bgr, int(args.max_side))
        gt_small = gt
        click_small = click_xy
        if s != 1.0:
            gt_small = cv2.resize(gt, (img_small.shape[1], img_small.shape[0]), interpolation=cv2.INTER_NEAREST)
            click_small = (int(round(click_xy[0] * s)), int(round(click_xy[1] * s)))

        # Optional crop around click for much faster GrabCut.
        patch_off = (0, 0)
        img_gc = img_small
        gt_gc = gt_small
        click_gc = click_small
        if int(args.patch_side) and int(args.patch_side) > 0:
            img_gc, patch_off = _crop_square(img_small, click_small[0], click_small[1], int(args.patch_side))
            gt_gc, _ = _crop_square(gt_small, click_small[0], click_small[1], int(args.patch_side))
            click_gc = (int(click_small[0] - patch_off[0]), int(click_small[1] - patch_off[1]))

        t0 = time.perf_counter()
        pred_small = _grabcut_from_click(
            img_bgr_u8=img_gc,
            click_xy=click_gc,
            rect_side=int(args.rect_side),
            iters_rect=int(args.iters_rect),
            iters_mask=int(args.iters_mask),
            fg_radius=int(args.fg_radius),
        )
        sec_total_grabcut += time.perf_counter() - t0

        # Paste patch back to resized coords if needed.
        if patch_off != (0, 0):
            ph, pw = img_small.shape[:2]
            full = np.zeros((ph, pw), dtype=np.uint8)
            x0, y0 = patch_off
            x1 = min(pw, x0 + pred_small.shape[1])
            y1 = min(ph, y0 + pred_small.shape[0])
            full[y0:y1, x0:x1] = pred_small[: y1 - y0, : x1 - x0]
            pred_small = full

        # Paste back to full-res coords if resized.
        if s != 1.0:
            pred = cv2.resize(pred_small, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            pred = pred_small

        ious.append(_iou(pred, gt))
        pb = mask_to_box_xyxy(pred)
        gb = mask_to_box_xyxy(gt)
        box_ious.append(box_iou_xyxy(pb, gb))

    sec_total = time.perf_counter() - total_t0
    mean_iou = float(np.mean(ious)) if ious else 0.0
    mean_box_iou = float(np.mean(box_ious)) if box_ious else 0.0

    out = {
        "samples": int(len(ious)),
        "mean_iou": mean_iou,
        "mean_box_iou": mean_box_iou,
        "success": _success_counts(ious),
        "sec_total": float(sec_total),
        "sec_per_sample": float(sec_total / max(1, len(ious))),
        "sec_grabcut_total": float(sec_total_grabcut),
        "sec_grabcut_per_sample": float(sec_total_grabcut / max(1, len(ious))),
        "settings": {
            "images_dir": str(images_dir),
            "annotations": str(ann_path),
            "click_list": str(click_list_path),
            "click_policy": str(args.click_policy),
            "min_box_size": int(args.min_box_size),
            "max_samples": int(args.max_samples),
            "seed": int(args.seed),
            "rect_side": int(args.rect_side),
            "fg_radius": int(args.fg_radius),
            "iters_rect": int(args.iters_rect),
            "iters_mask": int(args.iters_mask),
            "max_side": int(args.max_side),
            "patch_side": int(args.patch_side),
            "out_json": str(args.out_json),
        },
        "baseline": {"model": "grabcut"},
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
