#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("KMP_USE_SHM", "0")

import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from point_refiner.data import collate_fn
from point_refiner.scalenet import build_scalenet
from point_refiner.scalenet_data import LvisScaleNetDataset, ScaleNetSampleConfig


def _parse_int_list(s: str) -> list[int]:
    out: list[int] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out


def create_loader(dataset, batch_size: int, num_workers: int, shuffle: bool, prefetch_factor: int = 2):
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
        kwargs["persistent_workers"] = True
    return DataLoader(**kwargs)


def _accuracy(logits: torch.Tensor, target: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return float((pred == target).float().mean().item())


def train_one_epoch(model, loader, opt, sched, device, scaler: GradScaler | None, amp: bool):
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    pbar = tqdm(loader, desc="Train", leave=False, dynamic_ncols=True)
    for batch in pbar:
        roi = batch["roi"].to(device)
        cond = batch["cond"].to(device)
        target = batch["target"].to(device)

        opt.zero_grad(set_to_none=True)
        with autocast("cuda", enabled=amp):
            logits = model(roi, cond)["logits"]
            loss = F.cross_entropy(logits, target)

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
            acc = _accuracy(logits, target)
            total_loss += float(loss.item())
            total_acc += float(acc)
            n += 1
            pbar.set_postfix_str(f"acc={total_acc/n:.3f} loss={total_loss/n:.4f} lr={sched.get_last_lr()[0]:.1e}")

    return total_loss / max(1, n), total_acc / max(1, n)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for batch in tqdm(loader, desc="Val", leave=False, dynamic_ncols=True):
        roi = batch["roi"].to(device)
        cond = batch["cond"].to(device)
        target = batch["target"].to(device)
        logits = model(roi, cond)["logits"]
        loss = F.cross_entropy(logits, target)
        acc = _accuracy(logits, target)
        total_loss += float(loss.item())
        total_acc += float(acc)
        n += 1
    return total_loss / max(1, n), total_acc / max(1, n)


def main() -> None:
    p = argparse.ArgumentParser(description="Train ScaleNet: click+context -> crop-side bucket")
    p.add_argument("--images-dir", type=str, required=True)
    p.add_argument("--annotations", type=str, required=True)
    p.add_argument("--val-images-dir", type=str, required=True)
    p.add_argument("--val-annotations", type=str, required=True)

    p.add_argument("--variant", type=str, default="tiny", choices=["tiny", "small", "base"])
    p.add_argument("--bins", type=str, default="256,384,512,768,1024", help="Comma-separated crop-side bins (pixels)")

    p.add_argument("--ctx-roi-size", type=int, default=128)
    p.add_argument("--ctx-crop-mode", type=str, default="image_frac", choices=["fixed", "image_frac"])
    p.add_argument("--ctx-crop-side", type=int, default=1024)
    p.add_argument("--ctx-crop-frac", type=float, default=1.0)
    p.add_argument("--heatmap-sigma", type=float, default=10.0)

    p.add_argument("--click-source", type=str, default="mask", choices=["mask", "bbox"], help="How to sample the click.")
    p.add_argument("--click-policy", type=str, default="uniform", choices=["uniform", "eroded"])
    p.add_argument("--erode-iters", type=int, default=6)
    p.add_argument("--click-jitter", type=int, default=0)

    p.add_argument("--target-from", type=str, default="mask", choices=["mask", "bbox"], help="How to derive the bucket target.")
    p.add_argument("--size-margin", type=float, default=1.10)
    p.add_argument("--min-target-side", type=int, default=128)
    p.add_argument("--max-target-side", type=int, default=2048)

    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--prefetch-factor", type=int, default=2)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--device", type=str, default="cuda")

    p.add_argument("--output-dir", type=str, default="runs")
    p.add_argument("--exp-name", type=str, default=None)
    p.add_argument("--save-interval", type=int, default=1)
    p.add_argument("--max-train-samples", type=int, default=0)
    p.add_argument("--max-val-samples", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    bins = _parse_int_list(args.bins)
    if len(bins) < 2:
        raise ValueError("--bins must contain at least 2 values")
    bins = sorted(set(int(b) for b in bins))

    if args.exp_name is None:
        args.exp_name = f"scalenet_{args.variant}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    exp_dir = Path(args.output_dir) / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, cfg = build_scalenet(variant=args.variant, num_classes=len(bins))
    model = model.to(device)

    sample_cfg = ScaleNetSampleConfig(
        ctx_roi_size=int(args.ctx_roi_size),
        ctx_crop_mode=str(args.ctx_crop_mode),
        ctx_crop_side=int(args.ctx_crop_side),
        ctx_crop_frac=float(args.ctx_crop_frac),
        heatmap_sigma=float(args.heatmap_sigma),
        click_source=str(args.click_source),
        click_policy=str(args.click_policy),
        erode_iters=int(args.erode_iters),
        click_jitter=int(args.click_jitter),
        target_from=str(args.target_from),
        size_margin=float(args.size_margin),
        min_target_side=int(args.min_target_side),
        max_target_side=int(args.max_target_side),
    )

    train_ds = LvisScaleNetDataset(
        images_dir=args.images_dir,
        annotations_file=args.annotations,
        bins=bins,
        sample_cfg=sample_cfg,
        augment=True,
        seed=int(args.seed),
    )
    val_ds = LvisScaleNetDataset(
        images_dir=args.val_images_dir,
        annotations_file=args.val_annotations,
        bins=bins,
        sample_cfg=sample_cfg,
        augment=False,
        seed=int(args.seed),
    )
    if args.max_train_samples and args.max_train_samples > 0:
        train_ds.samples = train_ds.samples[: int(args.max_train_samples)]
    if args.max_val_samples and args.max_val_samples > 0:
        val_ds.samples = val_ds.samples[: int(args.max_val_samples)]

    train_loader = create_loader(train_ds, args.batch_size, args.num_workers, shuffle=True, prefetch_factor=args.prefetch_factor)
    val_loader = create_loader(val_ds, args.batch_size, args.num_workers, shuffle=False, prefetch_factor=args.prefetch_factor)

    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * max(1, len(train_loader))
    sched = OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1, div_factor=25.0, final_div_factor=100.0)

    amp = bool(args.amp and device.type == "cuda")
    scaler = GradScaler("cuda") if amp else None

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, opt, sched, device, scaler, amp)
        va_loss, va_acc = validate(model, val_loader, device)
        print(f"Epoch {epoch:03d} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | val loss {va_loss:.4f} acc {va_acc:.3f}")

        if epoch % int(args.save_interval) == 0:
            ckpt = {
                "model": model.state_dict(),
                "cfg": cfg.__dict__,
                "args": vars(args),
                "epoch": epoch,
                "val_acc": va_acc,
                "bins": bins,
            }
            torch.save(ckpt, exp_dir / f"epoch_{epoch:03d}.pt")
        if va_acc > best:
            best = va_acc
            ckpt = {
                "model": model.state_dict(),
                "cfg": cfg.__dict__,
                "args": vars(args),
                "epoch": epoch,
                "val_acc": va_acc,
                "bins": bins,
            }
            torch.save(ckpt, exp_dir / "best.pt")

    print(f"Best val acc: {best:.3f} | {exp_dir}")


if __name__ == "__main__":
    main()
