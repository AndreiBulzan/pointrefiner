#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import cv2
import numpy as np
import torchvision.transforms.functional as TF
from PIL import Image

from point_refiner.data import crop_resize_point
from point_refiner.metrics import mask_to_box_xyxy
from point_refiner.model import build_point_refiner
from point_refiner.viz import draw_box, draw_point, overlay_mask


def contours_from_mask(mask_u8: np.ndarray, approx_eps: float = 1.5):
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cnts:
        if len(c) < 3:
            continue
        c2 = cv2.approxPolyDP(c, epsilon=float(approx_eps), closed=True)
        polys.append(c2[:, 0, :].tolist())
    return polys


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description="Predict mask/box/contour from a single click")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--image", type=str, required=True)
    p.add_argument("--x", type=int, required=True)
    p.add_argument("--y", type=int, required=True)
    p.add_argument("--crop-side", type=int, default=512, help="ROI crop side in original pixels (auto-ish)")
    p.add_argument("--roi-size", type=int, default=256)
    p.add_argument("--thr", type=float, default=0.5)
    p.add_argument("--approx-eps", type=float, default=1.5)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-dir", type=str, default="out")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    variant = ckpt.get("args", {}).get("variant", "tiny")
    model, _ = build_point_refiner(variant=variant, roi_size=int(args.roi_size))
    model.load_state_dict(ckpt["model"], strict=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    img_pil = Image.open(args.image).convert("RGB")
    w, h = img_pil.size
    x = int(np.clip(args.x, 0, max(0, w - 1)))
    y = int(np.clip(args.y, 0, max(0, h - 1)))

    dummy_mask = np.zeros((h, w), dtype=np.uint8)
    dummy_box = np.array([x, y, x + 1, y + 1], dtype=np.float32)
    crop = crop_resize_point(
        image=img_pil,
        mask=dummy_mask,
        point_xy=(x, y),
        gt_box_xyxy=dummy_box,
        roi_size=int(args.roi_size),
        crop_side=float(args.crop_side),
        center_xy=(float(x), float(y)),
        heatmap_sigma=float(ckpt.get("args", {}).get("heatmap_sigma", 10.0)),
    )
    roi = TF.normalize(crop["roi"], mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).unsqueeze(0).to(device)
    cond = crop["cond"].unsqueeze(0).to(device)

    out = model(roi, cond)
    prob = torch.sigmoid(out["mask_logits"])[0, 0].cpu().numpy()
    mask_roi = (prob > float(args.thr)).astype(np.uint8)

    box_roi = mask_to_box_xyxy(mask_roi)
    if box_roi == (0, 0, 0, 0):
        bx = out["box_xyxy"][0].cpu().numpy()
        box_roi = (
            int(bx[0] * args.roi_size),
            int(bx[1] * args.roi_size),
            int(bx[2] * args.roi_size),
            int(bx[3] * args.roi_size),
        )

    left, top, crop_side = crop["meta"].tolist()
    left_i, top_i, crop_side_i = int(round(left)), int(round(top)), int(round(crop_side))
    prob_crop = cv2.resize(prob, (crop_side_i, crop_side_i), interpolation=cv2.INTER_LINEAR)
    mask_crop = (prob_crop > float(args.thr)).astype(np.uint8)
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
        full[y1_dst:y2_dst, x1_dst:x2_dst] = (mask_crop[y1_src:y2_src, x1_src:x2_src] * 255).astype(np.uint8)

    box_full = mask_to_box_xyxy((full > 0).astype(np.uint8))
    polys = contours_from_mask((full > 0).astype(np.uint8), approx_eps=float(args.approx_eps))

    cv2.imwrite(str(out_dir / "mask_roi.png"), (mask_roi * 255).astype(np.uint8))
    cv2.imwrite(str(out_dir / "mask.png"), full)

    roi_rgb = np.array(TF.to_pil_image(crop["roi"]))
    roi_bgr = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2BGR)
    overlay_roi = overlay_mask(roi_bgr, mask_roi)
    overlay_roi = draw_box(overlay_roi, box_roi)
    pr = crop.get("point_xy_roi")
    if pr is not None:
        overlay_roi = draw_point(overlay_roi, (int(pr[0].item()), int(pr[1].item())))
    cv2.imwrite(str(out_dir / "overlay_roi.png"), overlay_roi)

    img_bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img_bgr is not None:
        overlay_full = overlay_mask(img_bgr, (full > 0).astype(np.uint8))
        overlay_full = draw_box(overlay_full, box_full)
        overlay_full = draw_point(overlay_full, (x, y))
        cv2.imwrite(str(out_dir / "overlay.png"), overlay_full)

    (out_dir / "pred.json").write_text(
        json.dumps(
            {
                "image": str(Path(args.image)),
                "point_xy": [x, y],
                "crop_box_xyxy": [left_i, top_i, left_i + crop_side_i, top_i + crop_side_i],
                "pred_box_xyxy": list(map(int, box_full)),
                "pred_contours": polys,
                "roi_box_xyxy": list(map(int, box_roi)),
            },
            indent=2,
        )
    )
    print(f"Wrote {out_dir}/mask.png {out_dir}/overlay.png {out_dir}/pred.json")


if __name__ == "__main__":
    main()
