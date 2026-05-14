#!/usr/bin/env python3
"""Single-image inference for PointRefiner.

Given an image and a foreground click (x, y), produces a binary mask, a tight
bounding box, and an overlay visualisation. Uses ScaleNet to pick the crop scale
when --scalenet-ckpt is supplied; otherwise falls back to a fixed --crop-side.

Typical usage (canonical paper pipeline):

    python predict.py \\
      --ckpt weights/pointrefiner_large.pt \\
      --scalenet-ckpt weights/scalenet_base.pt \\
      --image path/to/image.jpg \\
      --click 532 410 \\
      --out-dir out
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from point_refiner.data import crop_resize_point
from point_refiner.metrics import mask_to_box_xyxy
from point_refiner.model import build_point_refiner
from point_refiner.scalenet import build_scalenet
from point_refiner.viz import draw_box, draw_point, overlay_mask


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def contours_from_mask(mask_u8: np.ndarray, approx_eps: float = 1.5) -> List[List[List[int]]]:
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys: List[List[List[int]]] = []
    for c in cnts:
        if len(c) < 3:
            continue
        approx = cv2.approxPolyDP(c, epsilon=float(approx_eps), closed=True)
        polys.append(approx[:, 0, :].tolist())
    return polys


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        print("warning: --device cuda requested but no CUDA available; falling back to cpu")
        return torch.device("cpu")
    return torch.device(requested)


def load_scalenet(ckpt_path: str, device: torch.device) -> Tuple[torch.nn.Module, dict]:
    sckpt = torch.load(ckpt_path, map_location="cpu")
    sargs = sckpt.get("args", {}) or {}

    bins = [int(b) for b in (sckpt.get("bins") or [])]
    if not bins:
        bins_str = str(sargs.get("bins", "256,384,512,768,1024,1536,2048"))
        bins = [int(x.strip()) for x in bins_str.split(",") if x.strip()]
    bins = sorted(set(int(b) for b in bins))

    variant = str(sargs.get("variant", "base"))
    model, _ = build_scalenet(variant=variant, num_classes=len(bins))
    model.load_state_dict(sckpt["model"], strict=True)
    model = model.to(device).eval()

    cfg = {
        "bins": bins,
        "ctx_roi_size": int(sargs.get("ctx_roi_size", 160)),
        "ctx_crop_mode": str(sargs.get("ctx_crop_mode", "fixed")),
        "ctx_crop_side": int(sargs.get("ctx_crop_side", 768)),
        "ctx_crop_frac": float(sargs.get("ctx_crop_frac", 1.0)),
        "heatmap_sigma": float(sargs.get("heatmap_sigma", 10.0)),
    }
    return model, cfg


@torch.no_grad()
def predict_crop_side(
    scalenet: torch.nn.Module,
    scalenet_cfg: dict,
    image: Image.Image,
    point_xy: Tuple[int, int],
    device: torch.device,
) -> int:
    w, h = image.size
    x, y = point_xy
    if scalenet_cfg["ctx_crop_mode"] == "fixed":
        ctx_side = int(scalenet_cfg["ctx_crop_side"])
    else:
        ctx_side = int(max(2, round(scalenet_cfg["ctx_crop_frac"] * max(w, h))))

    dummy_box = np.array([x, y, x + 1, y + 1], dtype=np.float32)
    crop = crop_resize_point(
        image=image,
        mask=None,
        point_xy=(x, y),
        gt_box_xyxy=dummy_box,
        roi_size=int(scalenet_cfg["ctx_roi_size"]),
        crop_side=float(ctx_side),
        center_xy=(float(x), float(y)),
        heatmap_sigma=float(scalenet_cfg["heatmap_sigma"]),
    )
    roi = TF.normalize(crop["roi"], mean=IMAGENET_MEAN, std=IMAGENET_STD).unsqueeze(0).to(device)
    cond = crop["cond"].unsqueeze(0).to(device)
    logits = scalenet(roi, cond)["logits"]
    idx = int(logits.argmax(dim=1).item())
    idx = int(np.clip(idx, 0, max(0, len(scalenet_cfg["bins"]) - 1)))
    return int(scalenet_cfg["bins"][idx])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Predict mask + box + contour from a single click",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--ckpt", type=str, required=True, help="PointRefiner refiner checkpoint")
    p.add_argument(
        "--scalenet-ckpt",
        type=str,
        default=None,
        help="ScaleNet checkpoint (optional; recommended to match the paper pipeline). "
             "When omitted, --crop-side is used directly.",
    )
    p.add_argument("--image", type=str, required=True, help="Input image path")

    click_group = p.add_mutually_exclusive_group(required=True)
    click_group.add_argument(
        "--click",
        nargs=2,
        type=int,
        metavar=("X", "Y"),
        help="Click coordinates in original image pixels",
    )
    click_group.add_argument(
        "--xy",
        nargs=2,
        type=int,
        metavar=("X", "Y"),
        help="Alias for --click",
    )

    p.add_argument(
        "--crop-side",
        type=int,
        default=None,
        help="ROI crop side in original pixels. Ignored if --scalenet-ckpt is provided. "
             "Defaults to 512 if neither is given (this is the −9.9 mIoU ablation case).",
    )
    p.add_argument("--roi-size", type=int, default=None, help="Override refiner ROI size (default: from checkpoint)")
    p.add_argument("--thr", type=float, default=0.5, help="Mask binarisation threshold")
    p.add_argument("--keep-click-component", action=argparse.BooleanOptionalAction, default=True,
                   help="Keep only the connected component containing the click (paper default: on)")
    p.add_argument("--approx-eps", type=float, default=1.5, help="Polygon simplification epsilon for the saved contours")
    p.add_argument("--device", type=str, default="cuda", help="Torch device: 'cuda' (default) or 'cpu'")
    p.add_argument("--out-dir", type=str, default="out", help="Output directory for mask/overlay/pred.json")
    return p.parse_args()


def keep_component_containing(mask_u8: np.ndarray, click_xy: Tuple[int, int]) -> np.ndarray:
    if mask_u8.sum() == 0:
        return mask_u8
    num, labels = cv2.connectedComponents(mask_u8, connectivity=8)
    x, y = click_xy
    h, w = mask_u8.shape
    x = int(np.clip(x, 0, w - 1))
    y = int(np.clip(y, 0, h - 1))
    label = int(labels[y, x])
    if label == 0:
        # Click landed on background; fall back to the largest component
        sizes = [(labels == i).sum() for i in range(1, num)]
        if not sizes:
            return mask_u8
        label = int(np.argmax(sizes) + 1)
    out = (labels == label).astype(np.uint8)
    return out


@torch.no_grad()
def main() -> None:
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)

    # --- Refiner ---
    ckpt = torch.load(args.ckpt, map_location="cpu")
    ckpt_args = ckpt.get("args", {}) or {}
    variant = str(ckpt_args.get("variant", "tiny"))
    roi_size = int(args.roi_size if args.roi_size is not None else ckpt_args.get("roi_size", 256))
    heatmap_sigma = float(ckpt_args.get("heatmap_sigma", 10.0))

    refiner, _ = build_point_refiner(variant=variant, roi_size=roi_size)
    refiner.load_state_dict(ckpt["model"], strict=True)
    refiner = refiner.to(device).eval()

    # --- Image and click ---
    img_pil = Image.open(args.image).convert("RGB")
    w, h = img_pil.size
    click = args.click if args.click is not None else args.xy
    x = int(np.clip(click[0], 0, max(0, w - 1)))
    y = int(np.clip(click[1], 0, max(0, h - 1)))

    # --- Crop scale ---
    scalenet_used = False
    if args.scalenet_ckpt:
        scalenet, scalenet_cfg = load_scalenet(args.scalenet_ckpt, device)
        crop_side = predict_crop_side(scalenet, scalenet_cfg, img_pil, (x, y), device)
        scalenet_used = True
    else:
        if args.crop_side is not None:
            crop_side = int(args.crop_side)
        else:
            crop_side = 512  # legacy default for fixed-crop fallback

    # --- Refiner forward ---
    dummy_box = np.array([x, y, x + 1, y + 1], dtype=np.float32)
    crop = crop_resize_point(
        image=img_pil,
        mask=None,
        point_xy=(x, y),
        gt_box_xyxy=dummy_box,
        roi_size=roi_size,
        crop_side=float(crop_side),
        center_xy=(float(x), float(y)),
        heatmap_sigma=heatmap_sigma,
    )
    roi = TF.normalize(crop["roi"], mean=IMAGENET_MEAN, std=IMAGENET_STD).unsqueeze(0).to(device)
    cond = crop["cond"].unsqueeze(0).to(device)

    out = refiner(roi, cond)
    prob = torch.sigmoid(out["mask_logits"])[0, 0].cpu().numpy()
    mask_roi = (prob > float(args.thr)).astype(np.uint8)

    if args.keep_click_component:
        pr = crop.get("point_xy_roi")
        if pr is not None:
            mask_roi = keep_component_containing(mask_roi, (int(pr[0].item()), int(pr[1].item())))

    # --- Paste mask back to full image coordinates ---
    left, top, crop_side_meta = crop["meta"].tolist()
    left_i, top_i, crop_side_i = int(round(left)), int(round(top)), int(round(crop_side_meta))
    prob_crop = cv2.resize(prob, (crop_side_i, crop_side_i), interpolation=cv2.INTER_LINEAR)
    mask_crop = (prob_crop > float(args.thr)).astype(np.uint8)
    full = np.zeros((h, w), dtype=np.uint8)
    x1_dst, y1_dst = max(0, left_i), max(0, top_i)
    x2_dst = min(w, left_i + crop_side_i)
    y2_dst = min(h, top_i + crop_side_i)
    x1_src, y1_src = max(0, -left_i), max(0, -top_i)
    x2_src = x1_src + (x2_dst - x1_dst)
    y2_src = y1_src + (y2_dst - y1_dst)
    if x2_dst > x1_dst and y2_dst > y1_dst:
        full[y1_dst:y2_dst, x1_dst:x2_dst] = (mask_crop[y1_src:y2_src, x1_src:x2_src] * 255).astype(np.uint8)

    if args.keep_click_component:
        full = (keep_component_containing((full > 0).astype(np.uint8), (x, y)) * 255).astype(np.uint8)

    box_full = mask_to_box_xyxy((full > 0).astype(np.uint8))
    polys = contours_from_mask((full > 0).astype(np.uint8), approx_eps=float(args.approx_eps))

    # --- Outputs ---
    cv2.imwrite(str(out_dir / "mask.png"), full)
    cv2.imwrite(str(out_dir / "mask_roi.png"), (mask_roi * 255).astype(np.uint8))

    roi_rgb = np.array(TF.to_pil_image(crop["roi"]))
    roi_bgr = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2BGR)
    overlay_roi = overlay_mask(roi_bgr, mask_roi)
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

    pred = {
        "image": str(Path(args.image)),
        "point_xy": [x, y],
        "crop_side": int(crop_side_i),
        "crop_box_xyxy": [left_i, top_i, left_i + crop_side_i, top_i + crop_side_i],
        "scalenet_used": bool(scalenet_used),
        "pred_box_xyxy": list(map(int, box_full)),
        "pred_contours": polys,
    }
    (out_dir / "pred.json").write_text(json.dumps(pred, indent=2))

    print(
        f"Wrote {out_dir}/mask.png, {out_dir}/overlay.png, {out_dir}/pred.json "
        f"(crop_side={crop_side_i}px, scalenet_used={scalenet_used})"
    )


if __name__ == "__main__":
    main()
