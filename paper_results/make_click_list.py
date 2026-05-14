#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# Some environments (notably restricted /dev/shm) can crash when OpenMP tries to use SHM.
# Ensure the setting is present before importing NumPy/OpenCV.
os.environ.setdefault("KMP_USE_SHM", "FALSE")

import cv2
import numpy as np
from pycocotools import mask as mask_utils
from tqdm import tqdm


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


def _stable_rng(seed: int, image_id: int, ann_id: int) -> random.Random:
    # Per-instance RNG so clicks are stable even if evaluation order/subset changes.
    s = int(seed) ^ (int(image_id) * 1_000_003) ^ (int(ann_id) * 9_973)
    return random.Random(s)


def _sample_uniform(mask_u8: np.ndarray, rng: random.Random) -> Tuple[int, int]:
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0:
        return 0, 0
    j = rng.randrange(len(xs))
    return int(xs[j]), int(ys[j])


def _sample_eroded(mask_u8: np.ndarray, rng: random.Random, iters: int) -> Tuple[int, int]:
    if int(iters) <= 0:
        return _sample_uniform(mask_u8, rng)
    k = np.ones((3, 3), np.uint8)
    er = cv2.erode(mask_u8, k, iterations=int(iters))
    if int(er.sum()) == 0:
        return _sample_uniform(mask_u8, rng)
    return _sample_uniform(er, rng)


def _sample_dt_max(mask_u8: np.ndarray, rng: random.Random) -> Tuple[int, int]:
    if int(mask_u8.sum()) == 0:
        return 0, 0
    dist = cv2.distanceTransform(mask_u8, distanceType=cv2.DIST_L2, maskSize=5)
    mx = float(dist.max())
    if mx <= 0:
        return _sample_uniform(mask_u8, rng)
    ys, xs = np.where(dist >= mx - 1e-6)
    if len(xs) == 0:
        return _sample_uniform(mask_u8, rng)
    j = rng.randrange(len(xs))
    return int(xs[j]), int(ys[j])


@dataclass
class ClickItem:
    image_id: int
    ann_idx: int
    ann_id: int
    click_uniform: Tuple[int, int]
    click_eroded: Tuple[int, int]
    click_dt_max: Tuple[int, int]


def _bbox_crop(mask: np.ndarray, bbox_xywh: List[float], w: int, h: int, pad: int = 2) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Crop a mask to (padded) annotation bbox for speed, returning (mask_crop, (x0,y0)).
    """
    x, y, bw, bh = map(float, bbox_xywh)
    x0 = int(max(0, np.floor(x) - pad))
    y0 = int(max(0, np.floor(y) - pad))
    x1 = int(min(w, np.ceil(x + bw) + pad))
    y1 = int(min(h, np.ceil(y + bh) + pad))
    if x1 <= x0 or y1 <= y0:
        return mask, (0, 0)
    return mask[y0:y1, x0:x1], (x0, y0)


def _parse_policies(s: str) -> List[str]:
    out: List[str] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(part)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Pre-generate deterministic click prompts for LVIS/COCO instance eval.")
    p.add_argument("--annotations", type=str, required=True)
    p.add_argument("--min-box-size", type=int, default=10)
    p.add_argument("--erode-iters", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-samples", type=int, default=0, help="0=all")
    p.add_argument(
        "--policies",
        type=str,
        default="uniform,eroded,dt_max",
        help="Comma-separated click policies to generate (uniform, eroded, dt_max).",
    )
    p.add_argument("--out", type=str, required=True, help="Output JSON file")
    args = p.parse_args()

    ann_path = Path(args.annotations)
    images, anns_by_img = _load_instances(ann_path, min_box=int(args.min_box_size))

    policies = _parse_policies(args.policies)
    for pol in policies:
        if pol not in ("uniform", "eroded", "dt_max"):
            raise SystemExit(f"Unknown policy: {pol}")

    # If output ends in .jsonl, stream lines to disk to avoid holding everything in memory.
    out_path = Path(args.out)
    jsonl = out_path.suffix.lower() == ".jsonl"
    if jsonl:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "annotations": str(ann_path),
            "min_box_size": int(args.min_box_size),
            "erode_iters": int(args.erode_iters),
            "seed": int(args.seed),
            "max_samples": int(args.max_samples),
            "policies": policies,
        }
        with out_path.open("w") as f:
            f.write(json.dumps({"meta": meta}) + "\n")

    items: List[ClickItem] = []
    img_ids = sorted(anns_by_img.keys())
    pbar = tqdm(img_ids, desc="Images", dynamic_ncols=True)
    for img_id in pbar:
        img = images.get(int(img_id))
        anns = anns_by_img.get(int(img_id)) or []
        if not img or not anns:
            continue
        h = int(img.get("height", 0))
        w = int(img.get("width", 0))
        if h <= 0 or w <= 0:
            continue
        for j, ann in enumerate(anns):
            ann_id = int(ann.get("id", j))
            seg = ann.get("segmentation")
            gt = decode_segmentation(seg, h, w)
            if int(gt.sum()) == 0:
                continue
            rng = _stable_rng(int(args.seed), int(img_id), int(ann_id))

            # Speed: run all click computations on a bbox-cropped mask.
            bbox = ann.get("bbox", [0, 0, 0, 0])
            mask_crop, (x0, y0) = _bbox_crop(gt, bbox_xywh=bbox, w=w, h=h, pad=2)
            mask_u8 = (mask_crop > 0).astype(np.uint8)

            u = (0, 0)
            e = (0, 0)
            d = (0, 0)
            if "uniform" in policies:
                ux, uy = _sample_uniform(mask_u8, rng)
                u = (int(ux + x0), int(uy + y0))
            if "eroded" in policies:
                ex, ey = _sample_eroded(mask_u8, rng, iters=int(args.erode_iters))
                e = (int(ex + x0), int(ey + y0))
            if "dt_max" in policies:
                dx, dy = _sample_dt_max(mask_u8, rng)
                d = (int(dx + x0), int(dy + y0))

            it = ClickItem(
                image_id=int(img_id),
                ann_idx=int(j),
                ann_id=int(ann_id),
                click_uniform=u,
                click_eroded=e,
                click_dt_max=d,
            )

            if jsonl:
                obj = {
                    "image_id": it.image_id,
                    "ann_idx": it.ann_idx,
                    "ann_id": it.ann_id,
                    "click_uniform": list(map(int, it.click_uniform)),
                    "click_eroded": list(map(int, it.click_eroded)),
                    "click_dt_max": list(map(int, it.click_dt_max)),
                }
                with out_path.open("a") as f:
                    f.write(json.dumps(obj) + "\n")
            else:
                items.append(it)

            if args.max_samples and int(args.max_samples) > 0 and len(items) >= int(args.max_samples):
                break
        if args.max_samples and int(args.max_samples) > 0 and len(items) >= int(args.max_samples):
            break

    if jsonl:
        print(f"Wrote {out_path} (jsonl; items streamed)")
        return

    out = {
        "meta": {
            "annotations": str(ann_path),
            "min_box_size": int(args.min_box_size),
            "erode_iters": int(args.erode_iters),
            "seed": int(args.seed),
            "max_samples": int(args.max_samples),
            "policies": policies,
            "count": len(items),
        },
        "items": [
            {
                "image_id": it.image_id,
                "ann_idx": it.ann_idx,
                "ann_id": it.ann_id,
                "click_uniform": list(map(int, it.click_uniform)),
                "click_eroded": list(map(int, it.click_eroded)),
                "click_dt_max": list(map(int, it.click_dt_max)),
            }
            for it in items
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out))
    print(f"Wrote {out_path} ({len(items)} items)")


if __name__ == "__main__":
    main()
