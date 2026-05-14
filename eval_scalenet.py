#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import time
from typing import List

os.environ.setdefault("KMP_USE_SHM", "0")

import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from point_refiner.data import collate_fn
from point_refiner.scalenet import build_scalenet
from point_refiner.scalenet_data import LvisScaleNetDataset, ScaleNetSampleConfig


def _parse_int_list(s: str) -> List[int]:
    out: List[int] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a ScaleNet checkpoint (bucket accuracy + diagnostics)")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--images-dir", type=str, required=True)
    p.add_argument("--annotations", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--prefetch-factor", type=int, default=2)
    p.add_argument("--max-samples", type=int, default=0, help="0 = all")
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    ckpt_args = ckpt.get("args", {}) or {}
    bins = [int(b) for b in (ckpt.get("bins") or [])]
    if not bins:
        bins = _parse_int_list(ckpt_args.get("bins", "256,384,512,768,1024"))
    bins = sorted(set(int(b) for b in bins))

    variant = str(ckpt_args.get("variant", "tiny"))
    model, _ = build_scalenet(variant=variant, num_classes=len(bins))
    model.load_state_dict(ckpt["model"], strict=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    sample_cfg = ScaleNetSampleConfig(
        ctx_roi_size=int(ckpt_args.get("ctx_roi_size", 128)),
        ctx_crop_mode=str(ckpt_args.get("ctx_crop_mode", "image_frac")),
        ctx_crop_side=int(ckpt_args.get("ctx_crop_side", 1024)),
        ctx_crop_frac=float(ckpt_args.get("ctx_crop_frac", 1.0)),
        heatmap_sigma=float(ckpt_args.get("heatmap_sigma", 10.0)),
        click_policy=str(ckpt_args.get("click_policy", "uniform")),
        erode_iters=int(ckpt_args.get("erode_iters", 6)),
        click_jitter=int(ckpt_args.get("click_jitter", 0)),
        size_margin=float(ckpt_args.get("size_margin", 1.10)),
        min_target_side=int(ckpt_args.get("min_target_side", 128)),
        max_target_side=int(ckpt_args.get("max_target_side", 2048)),
    )

    ds = LvisScaleNetDataset(
        images_dir=args.images_dir,
        annotations_file=args.annotations,
        bins=bins,
        sample_cfg=sample_cfg,
        augment=False,
        seed=int(ckpt_args.get("seed", 0) or 0),
    )
    if args.max_samples and args.max_samples > 0:
        ds.samples = ds.samples[: int(args.max_samples)]

    loader_kwargs = dict(
        dataset=ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=int(args.num_workers),
        pin_memory=True,
        collate_fn=collate_fn,
    )
    if int(args.num_workers) > 0:
        loader_kwargs["prefetch_factor"] = int(args.prefetch_factor)
        loader_kwargs["persistent_workers"] = True
    loader = DataLoader(**loader_kwargs)

    k = len(bins)
    conf = np.zeros((k, k), dtype=np.int64)
    tgt_hist = np.zeros((k,), dtype=np.int64)
    pred_hist = np.zeros((k,), dtype=np.int64)

    correct = 0
    correct_top2 = 0
    within1 = 0
    n = 0
    abs_log2_err_sum = 0.0
    cover_rate = 0
    t0 = time()

    for batch in tqdm(loader, desc="Eval", dynamic_ncols=True):
        roi = batch["roi"].to(device)
        cond = batch["cond"].to(device)
        target = batch["target"].cpu().numpy().astype(np.int64)
        req_side = batch["req_side"].cpu().numpy().astype(np.float32)

        logits = model(roi, cond)["logits"].detach().cpu()
        probs = torch.softmax(logits, dim=1)
        pred = probs.argmax(dim=1).numpy().astype(np.int64)
        top2 = torch.topk(probs, k=min(2, k), dim=1).indices.numpy().astype(np.int64)

        for i in range(len(pred)):
            ti = int(target[i])
            pi = int(pred[i])
            if 0 <= ti < k and 0 <= pi < k:
                conf[ti, pi] += 1
                tgt_hist[ti] += 1
                pred_hist[pi] += 1

            if pi == ti:
                correct += 1
            if int(ti) in set(map(int, top2[i].tolist())):
                correct_top2 += 1
            if abs(pi - ti) <= 1:
                within1 += 1

            pred_side = float(bins[max(0, min(k - 1, pi))])
            rs = float(req_side[i])
            abs_log2_err_sum += float(abs(np.log2((pred_side + 1e-6) / (rs + 1e-6))))
            if pred_side >= rs:
                cover_rate += 1
            n += 1

    dt = time() - t0
    acc = correct / max(1, n)
    acc_top2 = correct_top2 / max(1, n)
    acc_within1 = within1 / max(1, n)
    mean_abs_log2_err = abs_log2_err_sum / max(1, n)
    cover = cover_rate / max(1, n)

    per_class_acc = []
    for i in range(k):
        denom = int(conf[i].sum())
        per_class_acc.append(float(conf[i, i] / denom) if denom > 0 else 0.0)

    summary = {
        "samples": n,
        "bins": bins,
        "acc": acc,
        "acc_top2": acc_top2,
        "acc_within1": acc_within1,
        "mean_abs_log2_err": mean_abs_log2_err,
        "cover_rate_pred_ge_req": cover,
        "target_hist": tgt_hist.tolist(),
        "pred_hist": pred_hist.tolist(),
        "per_class_acc": per_class_acc,
        "confusion": conf.tolist(),
        "sec_total": dt,
        "sec_per_sample": dt / max(1, n),
        "ckpt": str(Path(args.ckpt)),
        "settings": vars(args),
    }
    print(json.dumps(summary, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary))


if __name__ == "__main__":
    main()

