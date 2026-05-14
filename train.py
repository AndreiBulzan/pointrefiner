#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("KMP_USE_SHM", "0")

import torch
import numpy as np
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from point_refiner.data import LvisPointRefinerDataset, PointCropConfig, collate_fn
from point_refiner.losses import LossWeights, compute_losses
from point_refiner.metrics import mask_iou_from_probs
from point_refiner.model import build_point_refiner


def create_loader(
    dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    prefetch_factor: int = 2,
    persistent_workers: bool = True,
):
    kwargs = dict(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    if num_workers > 0:
        kwargs["prefetch_factor"] = prefetch_factor
        kwargs["persistent_workers"] = bool(persistent_workers)
    return DataLoader(**kwargs)


def train_one_epoch(model, loader, opt, sched, device, scaler: GradScaler | None, amp: bool, loss_w: LossWeights, miou_thr: float):
    model.train()
    total = 0.0
    total_iou = 0.0
    n = 0
    pbar = tqdm(loader, desc="Train", leave=False, dynamic_ncols=True)
    for batch in pbar:
        roi = batch["roi"].to(device)
        cond = batch["cond"].to(device)
        targets = {
            "mask": batch["mask"].to(device),
            "gt_box_cxcywh": batch["gt_box_cxcywh"].to(device),
        }
        opt.zero_grad(set_to_none=True)
        with autocast("cuda", enabled=amp):
            out = model(roi, cond)
        # Compute losses in fp32 for stability under AMP (especially at larger ROI sizes).
        out_loss = out
        if amp:
            out_loss = {k: (v.float() if torch.is_tensor(v) else v) for k, v in out.items()}
        losses = compute_losses(out_loss, targets, weights=loss_w)
        loss = losses["total"]

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        sched.step()

        with torch.no_grad():
            # Metric in fp32 for stability under AMP.
            probs = torch.sigmoid(out["mask_logits"].float())
            miou = mask_iou_from_probs(probs, targets["mask"], thr=float(miou_thr)).mean().item()
            total += float(loss.item())
            total_iou += float(miou)
            n += 1
            pbar.set_postfix_str(f"miou={total_iou/n:.3f} loss={total/n:.4f} lr={sched.get_last_lr()[0]:.1e}")
    return total / max(1, n), total_iou / max(1, n)


@torch.no_grad()
def validate(model, loader, device, loss_w: LossWeights, miou_thr: float):
    model.eval()
    total = 0.0
    total_iou = 0.0
    n = 0
    for batch in tqdm(loader, desc="Val", leave=False, dynamic_ncols=True):
        roi = batch["roi"].to(device)
        cond = batch["cond"].to(device)
        targets = {
            "mask": batch["mask"].to(device),
            "gt_box_cxcywh": batch["gt_box_cxcywh"].to(device),
        }
        out = model(roi, cond)
        losses = compute_losses(out, targets, weights=loss_w)
        probs = torch.sigmoid(out["mask_logits"].float())
        miou = mask_iou_from_probs(probs, targets["mask"], thr=float(miou_thr)).mean().item()
        total += float(losses["total"].item())
        total_iou += float(miou)
        n += 1
    return total / max(1, n), total_iou / max(1, n)


def main():
    p = argparse.ArgumentParser(description="Train LVIS point->mask/box refiner")
    p.add_argument("--images-dir", type=str, required=True, help="COCO images dir (either .../images or .../train2017)")
    p.add_argument("--annotations", type=str, required=True, help="LVIS/COCO json with instance masks")
    p.add_argument("--val-images-dir", type=str, required=True)
    p.add_argument("--val-annotations", type=str, required=True)

    p.add_argument("--variant", type=str, default="tiny", choices=["tiny", "small", "base", "large"])
    p.add_argument("--roi-size", type=int, default=256)
    p.add_argument("--heatmap-sigma", type=float, default=10.0)
    p.add_argument("--scale-min", type=float, default=1.4)
    p.add_argument("--scale-max", type=float, default=3.0)
    p.add_argument("--min-crop-side", type=int, default=128)
    p.add_argument("--max-crop-side", type=int, default=1024)
    p.add_argument("--center-jitter", type=float, default=0.20)
    p.add_argument("--global-crop-prob", type=float, default=0.08)
    p.add_argument("--global-crop-min", type=float, default=0.55)
    p.add_argument("--global-crop-max", type=float, default=1.05)
    p.add_argument("--fixed-crop-prob", type=float, default=0.0, help="Probability of using a fixed crop_side (GT-free).")
    p.add_argument("--fixed-crop-sides", type=str, default="512", help="Comma-separated list of fixed crop sides (pixels).")
    p.add_argument(
        "--crop-strategy",
        type=str,
        default="legacy",
        choices=["legacy", "gt_bin", "scalenet_bin", "mix_gt_scalenet"],
        help="How to choose crop_side (advanced; see PointCropConfig.crop_strategy).",
    )
    p.add_argument("--bin-margin", type=float, default=1.10, help="Margin for GT-guided bin sizing (gt_bin/mix).")
    p.add_argument("--gt-prob-start", type=float, default=1.0, help="For mix_gt_scalenet: initial prob of GT-guided bin.")
    p.add_argument("--gt-prob-end", type=float, default=0.2, help="For mix_gt_scalenet: final prob of GT-guided bin.")
    p.add_argument("--scalenet-ckpt", type=str, default=None, help="ScaleNet checkpoint used for scalenet_bin/mix.")
    p.add_argument("--scalenet-ctx-roi-size", type=int, default=0, help="ScaleNet context ROI size (0=use ckpt).")
    p.add_argument("--scalenet-ctx-crop-mode", type=str, default="", choices=["", "fixed", "image_frac"])
    p.add_argument("--scalenet-ctx-crop-side", type=int, default=0)
    p.add_argument("--scalenet-ctx-crop-frac", type=float, default=0.0)
    p.add_argument("--scalenet-heatmap-sigma", type=float, default=0.0)
    p.add_argument(
        "--bin-recompute-after-jitter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="For gt_bin/mix crops: if center_jitter>0, recompute the GT-guided bin for the jittered center so the GT object stays inside.",
    )
    p.add_argument(
        "--scalenet-center-jitter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to apply center_jitter when using ScaleNet-selected bins (set --no-scalenet-center-jitter to match inference).",
    )

    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--prefetch-factor", type=int, default=2)
    p.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--device", type=str, default="cuda")

    p.add_argument("--loss-mask", type=float, default=1.0)
    p.add_argument("--loss-edge", type=float, default=0.25)
    p.add_argument("--loss-box", type=float, default=0.25)
    p.add_argument("--miou-thr", type=float, default=0.5, help="Threshold used for the printed ROI mIoU metric.")

    p.add_argument("--output-dir", type=str, default="runs")
    p.add_argument("--exp-name", type=str, default=None)
    p.add_argument("--save-interval", type=int, default=1)
    p.add_argument("--max-train-samples", type=int, default=0, help="0 = all (use for smoke tests)")
    p.add_argument("--max-val-samples", type=int, default=0, help="0 = all (use for smoke tests)")
    args = p.parse_args()

    if args.exp_name is None:
        args.exp_name = f"pointrefiner_{args.variant}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    exp_dir = Path(args.output_dir) / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, cfg = build_point_refiner(args.variant, roi_size=args.roi_size)
    model = model.to(device)

    crop_cfg = PointCropConfig(
        roi_size=args.roi_size,
        heatmap_sigma=args.heatmap_sigma,
        fixed_crop_prob=float(args.fixed_crop_prob),
        fixed_crop_sides=tuple(int(s) for s in str(args.fixed_crop_sides).split(",") if s.strip()),
        scale_min=args.scale_min,
        scale_max=args.scale_max,
        min_crop_side=args.min_crop_side,
        max_crop_side=args.max_crop_side,
        center_jitter=args.center_jitter,
        global_crop_prob=args.global_crop_prob,
        global_crop_min=args.global_crop_min,
        global_crop_max=args.global_crop_max,
        crop_strategy=str(args.crop_strategy),
        bin_margin=float(args.bin_margin),
        gt_bin_prob=float(args.gt_prob_start),
        scalenet_ckpt=str(args.scalenet_ckpt or ""),
        scalenet_ctx_roi_size=int(args.scalenet_ctx_roi_size),
        scalenet_ctx_crop_mode=str(args.scalenet_ctx_crop_mode or ""),
        scalenet_ctx_crop_side=int(args.scalenet_ctx_crop_side),
        scalenet_ctx_crop_frac=float(args.scalenet_ctx_crop_frac),
        scalenet_heatmap_sigma=float(args.scalenet_heatmap_sigma),
        bin_recompute_after_jitter=bool(args.bin_recompute_after_jitter),
        scalenet_center_jitter=bool(args.scalenet_center_jitter),
    )

    train_ds = LvisPointRefinerDataset(
        images_dir=args.images_dir,
        annotations_file=args.annotations,
        crop_cfg=crop_cfg,
        augment=True,
    )
    val_ds = LvisPointRefinerDataset(
        images_dir=args.val_images_dir,
        annotations_file=args.val_annotations,
        crop_cfg=crop_cfg,
        augment=False,
    )
    if args.max_train_samples and args.max_train_samples > 0:
        train_ds.samples = train_ds.samples[: int(args.max_train_samples)]
    if args.max_val_samples and args.max_val_samples > 0:
        val_ds.samples = val_ds.samples[: int(args.max_val_samples)]

    persistent_workers = bool(args.persistent_workers)
    if str(args.crop_strategy) == "mix_gt_scalenet" and args.num_workers > 0 and persistent_workers:
        print("Note: disabling persistent_workers for mix_gt_scalenet so gt_bin_prob schedule is applied each epoch.")
        persistent_workers = False

    train_loader = create_loader(
        train_ds,
        args.batch_size,
        args.num_workers,
        shuffle=True,
        prefetch_factor=args.prefetch_factor,
        persistent_workers=persistent_workers,
    )
    val_loader = create_loader(
        val_ds,
        args.batch_size,
        args.num_workers,
        shuffle=False,
        prefetch_factor=args.prefetch_factor,
        persistent_workers=persistent_workers,
    )

    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * max(1, len(train_loader))
    sched = OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1, div_factor=25.0, final_div_factor=100.0)

    amp = bool(args.amp and device.type == "cuda")
    scaler = GradScaler("cuda") if amp else None
    loss_w = LossWeights(mask=args.loss_mask, edge=args.loss_edge, box=args.loss_box)
    miou_thr = float(args.miou_thr)

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        if str(args.crop_strategy) == "mix_gt_scalenet":
            if args.epochs > 1:
                t = float(epoch - 1) / float(args.epochs - 1)
            else:
                t = 1.0
            gt_prob = float(args.gt_prob_start) + (float(args.gt_prob_end) - float(args.gt_prob_start)) * t
            gt_prob = float(np.clip(gt_prob, 0.0, 1.0))
            train_ds.crop_cfg.gt_bin_prob = gt_prob
            val_ds.crop_cfg.gt_bin_prob = gt_prob
            print(f"Epoch {epoch:03d} | mix_gt_scalenet gt_bin_prob={gt_prob:.3f}")

        tr_loss, tr_iou = train_one_epoch(model, train_loader, opt, sched, device, scaler, amp, loss_w, miou_thr=miou_thr)
        va_loss, va_iou = validate(model, val_loader, device, loss_w, miou_thr=miou_thr)
        print(f"Epoch {epoch:03d} | train loss {tr_loss:.4f} miou {tr_iou:.3f} | val loss {va_loss:.4f} miou {va_iou:.3f}")

        if epoch % int(args.save_interval) == 0:
            ckpt = {"model": model.state_dict(), "cfg": cfg.__dict__, "args": vars(args), "epoch": epoch, "val_miou": va_iou}
            torch.save(ckpt, exp_dir / f"epoch_{epoch:03d}.pt")
        if va_iou > best:
            best = va_iou
            ckpt = {"model": model.state_dict(), "cfg": cfg.__dict__, "args": vars(args), "epoch": epoch, "val_miou": va_iou}
            torch.save(ckpt, exp_dir / "best.pt")

    print(f"Best val mIoU: {best:.3f} | {exp_dir}")


if __name__ == "__main__":
    main()
