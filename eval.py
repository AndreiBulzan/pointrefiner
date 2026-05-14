#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from time import time

import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from point_refiner.data import LvisPointRefinerDataset, PointCropConfig, collate_fn
from point_refiner.metrics import boundary_f1, box_iou_xyxy, mask_iou_from_probs, mask_to_box_xyxy
from point_refiner.model import build_point_refiner


def create_loader(dataset, batch_size: int, num_workers: int):
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description="Evaluate a point-refiner checkpoint on a LVIS/COCO json")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--images-dir", type=str, required=True)
    p.add_argument("--annotations", type=str, required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--thr", type=float, default=0.5)
    p.add_argument("--boundary-tol", type=int, default=2)
    p.add_argument("--max-samples", type=int, default=0, help="0 = all")
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    ckpt_args = ckpt.get("args", {}) or {}
    variant = ckpt_args.get("variant", "tiny")
    roi_size = int(ckpt_args.get("roi_size", 256))
    model, _ = build_point_refiner(variant=variant, roi_size=roi_size)
    model.load_state_dict(ckpt["model"], strict=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    crop_cfg = PointCropConfig(
        roi_size=roi_size,
        heatmap_sigma=float(ckpt_args.get("heatmap_sigma", 10.0)),
        fixed_crop_prob=float(ckpt_args.get("fixed_crop_prob", 0.0)),
        fixed_crop_sides=tuple(int(s) for s in str(ckpt_args.get("fixed_crop_sides", "512")).split(",") if str(s).strip()),
        scale_min=float(ckpt_args.get("scale_min", 1.4)),
        scale_max=float(ckpt_args.get("scale_max", 3.0)),
        min_crop_side=int(ckpt_args.get("min_crop_side", 128)),
        max_crop_side=int(ckpt_args.get("max_crop_side", 1024)),
        center_jitter=float(ckpt_args.get("center_jitter", 0.20)),
        global_crop_prob=float(ckpt_args.get("global_crop_prob", 0.08)),
        global_crop_min=float(ckpt_args.get("global_crop_min", 0.55)),
        global_crop_max=float(ckpt_args.get("global_crop_max", 1.05)),
        crop_strategy=str(ckpt_args.get("crop_strategy", "legacy")),
        bin_margin=float(ckpt_args.get("bin_margin", 1.10)),
        gt_bin_prob=float(ckpt_args.get("gt_prob_end", ckpt_args.get("gt_prob_start", 1.0))),
        scalenet_ckpt=str(ckpt_args.get("scalenet_ckpt", "")),
        scalenet_ctx_roi_size=int(ckpt_args.get("scalenet_ctx_roi_size", 0)),
        scalenet_ctx_crop_mode=str(ckpt_args.get("scalenet_ctx_crop_mode", "")),
        scalenet_ctx_crop_side=int(ckpt_args.get("scalenet_ctx_crop_side", 0)),
        scalenet_ctx_crop_frac=float(ckpt_args.get("scalenet_ctx_crop_frac", 0.0)),
        scalenet_heatmap_sigma=float(ckpt_args.get("scalenet_heatmap_sigma", 0.0)),
    )
    ds = LvisPointRefinerDataset(images_dir=args.images_dir, annotations_file=args.annotations, crop_cfg=crop_cfg, augment=False)
    if args.max_samples and args.max_samples > 0:
        ds.samples = ds.samples[: int(args.max_samples)]

    loader = create_loader(ds, args.batch_size, args.num_workers)

    miou_sum = 0.0
    biou_sum = 0.0
    bf_sum = 0.0
    n = 0
    t0 = time()

    for batch in tqdm(loader, desc="Eval"):
        roi = batch["roi"].to(device)
        cond = batch["cond"].to(device)
        gt = batch["mask"].to(device)

        out = model(roi, cond)
        probs = torch.sigmoid(out["mask_logits"])
        ious = mask_iou_from_probs(probs, gt, thr=args.thr).cpu().numpy()

        pred_bin = (probs > args.thr).float().cpu().numpy()
        gt_np = gt.cpu().numpy()
        for i in range(pred_bin.shape[0]):
            pm = pred_bin[i, 0].astype(np.uint8)
            gm = gt_np[i, 0].astype(np.uint8)
            pb = mask_to_box_xyxy(pm)
            gb = mask_to_box_xyxy(gm)
            biou_sum += box_iou_xyxy(pb, gb)
            bf_sum += boundary_f1(pm, gm, tol=int(args.boundary_tol))
            miou_sum += float(ious[i])
            n += 1

    dt = time() - t0
    print(f"samples={n} time={dt:.1f}s ({(dt/max(1,n)):.4f}s/sample)")
    print(f"mask mIoU@{args.thr:.2f}: {miou_sum/max(1,n):.4f}")
    print(f"box IoU (tight boxes): {biou_sum/max(1,n):.4f}")
    print(f"boundary F1 (tol={args.boundary_tol}px): {bf_sum/max(1,n):.4f}")


if __name__ == "__main__":
    main()
