#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("KMP_USE_SHM", "0")

import torch
import numpy as np
import cv2
import torchvision.transforms.functional as TF
from PIL import Image

from point_refiner.data import (
    clamp_xyxy,
    crop_resize_point,
    decode_segmentation,
    resolve_image_path,
    sample_point_inside_mask,
    xywh_to_xyxy,
)
from point_refiner.metrics import boundary_f1, box_iou_xyxy, mask_to_box_xyxy
from point_refiner.model import build_point_refiner
from point_refiner.viz import draw_box, draw_point, overlay_mask


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a = (a > 0).astype(np.uint8)
    b = (b > 0).astype(np.uint8)
    inter = float((a & b).sum())
    union = float((a | b).sum())
    return float(inter / (union + 1e-6))


def _pick_instances(
    anns_by_img: Dict[int, List[dict]],
    images: Dict[int, dict],
    num_samples: int,
    rng: random.Random,
    *,
    prefer_large: bool,
    topk_per_image: int,
    min_box_size: int,
    min_area: float,
    min_area_frac: float,
    border: int,
) -> List[Tuple[int, int]]:
    eligible_images = [img_id for img_id, anns in anns_by_img.items() if anns]
    if not eligible_images:
        raise SystemExit("No eligible images (bbox+segmentation, non-crowd) found.")

    picked: List[Tuple[int, int]] = []
    seen = set()
    tries = 0
    while len(picked) < num_samples and tries < num_samples * 400:
        tries += 1
        img_id = rng.choice(eligible_images)
        anns = anns_by_img[img_id]
        if not anns:
            continue
        if prefer_large:
            areas = [float(a.get("area", 0.0)) for a in anns]
            order = sorted(range(len(anns)), key=lambda i: areas[i], reverse=True)
            topk = max(1, min(int(topk_per_image), len(order)))
            ann_idx = rng.choice(order[:topk])
        else:
            ann_idx = rng.randrange(len(anns))

        ann = anns[ann_idx]
        x, y, bw, bh = ann.get("bbox", [0, 0, 0, 0])
        if float(bw) < float(min_box_size) or float(bh) < float(min_box_size):
            continue
        area = float(ann.get("area", float(bw) * float(bh)))
        if area < float(min_area):
            continue
        img_info = images.get(img_id)
        if img_info is not None:
            w = int(img_info.get("width", 0))
            h = int(img_info.get("height", 0))
            if w > 0 and h > 0:
                if float(min_area_frac) > 0.0 and area / float(w * h) < float(min_area_frac):
                    continue
                if border > 0:
                    if float(x) < border or float(y) < border or float(x + bw) > (w - border) or float(y + bh) > (h - border):
                        continue
        key = (img_id, ann_idx)
        if key in seen:
            continue
        seen.add(key)
        picked.append(key)
    return picked


def _build_crop_params(
    gt_box_xyxy: np.ndarray,
    image_wh: Tuple[int, int],
    point_xy: Tuple[int, int],
    rng: random.Random,
    scale_min: float,
    scale_max: float,
    min_crop_side: int,
    max_crop_side: int,
    center_jitter: float,
    global_crop_prob: float,
) -> Tuple[float, Tuple[float, float]]:
    w, h = image_wh
    bw = float(max(1.0, gt_box_xyxy[2] - gt_box_xyxy[0]))
    bh = float(max(1.0, gt_box_xyxy[3] - gt_box_xyxy[1]))
    base = max(bw, bh)

    if rng.random() < float(global_crop_prob):
        crop_side = float(max(w, h)) * rng.uniform(0.55, 1.05)
    else:
        crop_side = base * rng.uniform(float(scale_min), float(scale_max))

    crop_side = float(np.clip(crop_side, float(min_crop_side), float(max_crop_side)))

    jitter = float(center_jitter) * crop_side
    cx = float(point_xy[0]) + rng.uniform(-jitter, jitter)
    cy = float(point_xy[1]) + rng.uniform(-jitter, jitter)
    return crop_side, (cx, cy)


def _paste_mask(prob_roi: np.ndarray, meta: torch.Tensor, out_hw: Tuple[int, int], thr: float) -> np.ndarray:
    h, w = out_hw
    left, top, crop_side = meta.tolist()
    left_i, top_i, crop_side_i = int(round(left)), int(round(top)), int(round(crop_side))
    crop_side_i = max(2, crop_side_i)

    prob_crop = cv2.resize(prob_roi, (crop_side_i, crop_side_i), interpolation=cv2.INTER_LINEAR)
    mask_crop = (prob_crop > float(thr)).astype(np.uint8)

    full = np.zeros((h, w), dtype=np.uint8)
    x1_dst = max(0, left_i)
    y1_dst = max(0, top_i)
    x2_dst = min(w, left_i + crop_side_i)
    y2_dst = min(h, top_i + crop_side_i)
    x1_src = max(0, -left_i)
    y1_src = max(0, -top_i)
    x2_src = x1_src + (x2_dst - x1_dst)
    y2_src = y1_src + (y2_dst - y1_dst)
    if x2_dst > x1_dst and y2_dst > y1_dst:
        full[y1_dst:y2_dst, x1_dst:x2_dst] = mask_crop[y1_src:y2_src, x1_src:x2_src]
    return full


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description="Visualize point-refiner on LVIS GT clicks (random point inside GT mask)")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--images-dir", type=str, required=True)
    p.add_argument("--annotations", type=str, required=True)
    p.add_argument("--out-dir", type=str, default="viz_point_refiner")
    p.add_argument("--num-samples", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--thr", type=float, default=0.5)
    p.add_argument("--boundary-tol", type=int, default=2)
    p.add_argument("--min-box-size", type=int, default=10, help="Filter tiny instances (bbox w/h in pixels)")
    p.add_argument("--min-area", type=float, default=0.0, help="Filter tiny instances (mask area in pixels^2)")
    p.add_argument("--min-area-frac", type=float, default=0.0, help="Filter tiny instances (area / image_area)")
    p.add_argument("--border", type=int, default=0, help="Filter instances too close to borders (in pixels)")
    p.add_argument("--prefer-large", action=argparse.BooleanOptionalAction, default=True, help="Prefer larger instances for nicer visuals")
    p.add_argument("--topk-per-image", type=int, default=5, help="If --prefer-large: sample among top-k largest instances in an image")
    p.add_argument("--save-roi", action=argparse.BooleanOptionalAction, default=True, help="Also save ROI-space debug overlays")

    p.add_argument("--roi-size", type=int, default=None, help="Override checkpoint roi_size")
    p.add_argument("--scale-min", type=float, default=None)
    p.add_argument("--scale-max", type=float, default=None)
    p.add_argument("--min-crop-side", type=int, default=None)
    p.add_argument("--max-crop-side", type=int, default=None)
    p.add_argument("--center-jitter", type=float, default=None)
    p.add_argument("--global-crop-prob", type=float, default=None)
    p.add_argument("--heatmap-sigma", type=float, default=None)
    args = p.parse_args()

    rng = random.Random(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    ckpt_args = ckpt.get("args", {}) or {}
    variant = ckpt_args.get("variant", "tiny")
    roi_size = int(args.roi_size or ckpt_args.get("roi_size", 256))

    scale_min = float(args.scale_min if args.scale_min is not None else ckpt_args.get("scale_min", 1.4))
    scale_max = float(args.scale_max if args.scale_max is not None else ckpt_args.get("scale_max", 3.0))
    min_crop_side = int(args.min_crop_side if args.min_crop_side is not None else ckpt_args.get("min_crop_side", 128))
    max_crop_side = int(args.max_crop_side if args.max_crop_side is not None else ckpt_args.get("max_crop_side", 1024))
    center_jitter = float(args.center_jitter if args.center_jitter is not None else ckpt_args.get("center_jitter", 0.20))
    global_crop_prob = float(
        args.global_crop_prob if args.global_crop_prob is not None else ckpt_args.get("global_crop_prob", 0.08)
    )
    heatmap_sigma = float(args.heatmap_sigma if args.heatmap_sigma is not None else ckpt_args.get("heatmap_sigma", 10.0))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, _ = build_point_refiner(variant=variant, roi_size=roi_size)
    model.load_state_dict(ckpt["model"], strict=True)
    model = model.to(device).eval()

    ann_path = Path(args.annotations)
    images_dir = Path(args.images_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(ann_path.read_text())
    images = {int(img["id"]): img for img in data.get("images", [])}
    cats = {int(c["id"]): c.get("name", str(c.get("id"))) for c in data.get("categories", [])}
    anns_by_img: Dict[int, List[dict]] = {}
    for ann in data.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        if "bbox" not in ann or "segmentation" not in ann:
            continue
        x, y, bw, bh = ann["bbox"]
        if float(bw) < float(args.min_box_size) or float(bh) < float(args.min_box_size):
            continue
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    picked = _pick_instances(
        anns_by_img,
        images,
        args.num_samples,
        rng,
        prefer_large=bool(args.prefer_large),
        topk_per_image=int(args.topk_per_image),
        min_box_size=int(args.min_box_size),
        min_area=float(args.min_area),
        min_area_frac=float(args.min_area_frac),
        border=int(args.border),
    )

    ious = []
    ious_roi = []
    box_ious = []
    box_ious_roi = []
    bfs = []
    bfs_roi = []
    written = 0

    for k, (img_id, ann_idx) in enumerate(picked):
        image_info = images.get(img_id)
        if image_info is None:
            continue
        try:
            img_path = resolve_image_path(images_dir, image_info)
        except FileNotFoundError:
            continue

        image = Image.open(img_path).convert("RGB")
        w, h = image.size
        ann = anns_by_img[img_id][ann_idx]

        gt_box = clamp_xyxy(xywh_to_xyxy(ann["bbox"]), w, h)
        gt_mask = decode_segmentation(ann["segmentation"], h, w)
        cat_id = int(ann.get("category_id", -1))
        cat_name = cats.get(cat_id, str(cat_id))
        ann_area = float(ann.get("area", 0.0))

        point_xy = sample_point_inside_mask(gt_mask, gt_box)
        crop_side, center_xy = _build_crop_params(
            gt_box_xyxy=gt_box,
            image_wh=(w, h),
            point_xy=point_xy,
            rng=rng,
            scale_min=scale_min,
            scale_max=scale_max,
            min_crop_side=min_crop_side,
            max_crop_side=max_crop_side,
            center_jitter=center_jitter,
            global_crop_prob=global_crop_prob,
        )

        crop = crop_resize_point(
            image=image,
            mask=gt_mask,
            point_xy=point_xy,
            gt_box_xyxy=gt_box,
            roi_size=roi_size,
            crop_side=crop_side,
            center_xy=center_xy,
            heatmap_sigma=heatmap_sigma,
        )
        roi = TF.normalize(crop["roi"], mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).unsqueeze(0).to(device)
        cond = crop["cond"].unsqueeze(0).to(device)

        out = model(roi, cond)
        prob_roi = torch.sigmoid(out["mask_logits"])[0, 0].cpu().numpy()
        pred_full = _paste_mask(prob_roi, crop["meta"], (h, w), thr=float(args.thr))
        pred_roi = (prob_roi > float(args.thr)).astype(np.uint8)
        gt_roi = (crop["mask"][0].cpu().numpy() > 0.5).astype(np.uint8)

        iou_full = _iou(pred_full, gt_mask)
        iou_r = _iou(pred_roi, gt_roi)

        pb = mask_to_box_xyxy(pred_full)
        gb = mask_to_box_xyxy(gt_mask)
        biou_full = box_iou_xyxy(pb, gb)

        pb_r = mask_to_box_xyxy(pred_roi)
        gb_r = mask_to_box_xyxy(gt_roi)
        biou_r = box_iou_xyxy(pb_r, gb_r)

        bf_full = boundary_f1(pred_full, gt_mask, tol=int(args.boundary_tol))
        bf_r = boundary_f1(pred_roi, gt_roi, tol=max(1, int(args.boundary_tol)))

        ious.append(iou_full)
        ious_roi.append(iou_r)
        box_ious.append(biou_full)
        box_ious_roi.append(biou_r)
        bfs.append(bf_full)
        bfs_roi.append(bf_r)

        img_rgb = np.array(image)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        vis = img_bgr.copy()
        vis = overlay_mask(vis, gt_mask, color=(0, 255, 0), alpha=0.25)
        vis = overlay_mask(vis, pred_full, color=(255, 0, 0), alpha=0.25)

        draw_box(vis, tuple(int(v) for v in gt_box.tolist()), color=(0, 255, 0), thickness=2)
        if pb != (0, 0, 0, 0):
            draw_box(vis, pb, color=(255, 0, 0), thickness=2)
        draw_point(vis, point_xy, color=(0, 0, 255), radius=4)

        left, top, crop_side_px = crop["meta"].tolist()
        cx1, cy1 = int(round(left)), int(round(top))
        cx2, cy2 = cx1 + int(round(crop_side_px)), cy1 + int(round(crop_side_px))
        draw_box(vis, (cx1, cy1, cx2, cy2), color=(0, 255, 255), thickness=1)

        label = (
            f"{cat_name} (id={cat_id}) | img_id={img_id} ann={ann_idx} "
            f"area={ann_area:.0f} box={int(gt_box[2]-gt_box[0])}x{int(gt_box[3]-gt_box[1])} | "
            f"IoU roi/full={iou_r:.3f}/{iou_full:.3f} boxIoU roi/full={biou_r:.3f}/{biou_full:.3f} BF roi/full={bf_r:.3f}/{bf_full:.3f}"
        )
        cv2.putText(vis, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        out_path = out_dir / f"sample_{k:03d}_img{img_id}_ann{ann_idx}.png"
        cv2.imwrite(str(out_path), vis)

        if args.save_roi:
            roi_rgb = np.array(TF.to_pil_image(crop["roi"]))
            roi_bgr = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2BGR)
            roi_vis = roi_bgr.copy()
            roi_vis = overlay_mask(roi_vis, gt_roi, color=(0, 255, 0), alpha=0.25)
            roi_vis = overlay_mask(roi_vis, pred_roi, color=(255, 0, 0), alpha=0.25)
            pr = crop.get("point_xy_roi")
            if pr is not None:
                draw_point(roi_vis, (int(pr[0].item()), int(pr[1].item())), color=(0, 0, 255), radius=4)
            # GT box in ROI (green)
            gbn = crop["gt_box_xyxy"].tolist()
            gx1, gy1, gx2, gy2 = [int(v * roi_size) for v in gbn]
            draw_box(roi_vis, (gx1, gy1, gx2, gy2), color=(0, 255, 0), thickness=2)
            # predicted box head (magenta)
            bx = out["box_xyxy"][0].cpu().numpy()
            px1, py1, px2, py2 = [int(float(v) * roi_size) for v in bx.tolist()]
            draw_box(roi_vis, (px1, py1, px2, py2), color=(255, 0, 255), thickness=1)
            # tight box from pred mask (blue)
            if pb_r != (0, 0, 0, 0):
                draw_box(roi_vis, pb_r, color=(255, 0, 0), thickness=1)

            out_path_roi = out_dir / f"sample_{k:03d}_img{img_id}_ann{ann_idx}_roi.png"
            cv2.imwrite(str(out_path_roi), roi_vis)

        written += 1
        print(f"Wrote {out_path} ({label})")

    if written:
        print(
            f"mean IoU roi/full={float(np.mean(ious_roi)):.4f}/{float(np.mean(ious)):.4f} | "
            f"mean boxIoU roi/full={float(np.mean(box_ious_roi)):.4f}/{float(np.mean(box_ious)):.4f} | "
            f"mean BF roi/full={float(np.mean(bfs_roi)):.4f}/{float(np.mean(bfs)):.4f} "
            f"({written} samples) -> {out_dir}"
        )


if __name__ == "__main__":
    main()
