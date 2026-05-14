#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

os.environ.setdefault("KMP_USE_SHM", "0")

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm

from point_refiner.data import (
    crop_resize_point,
    decode_segmentation,
    resolve_image_path,
    xywh_to_xyxy,
)
from point_refiner.metrics import box_iou_xyxy, mask_to_box_xyxy
from point_refiner.model import build_point_refiner
from point_refiner.scalenet import build_scalenet


def _sample_click_uniform(mask: np.ndarray, rng: random.Random) -> Tuple[int, int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return 0, 0
    j = rng.randrange(len(xs))
    return int(xs[j]), int(ys[j])


def _sample_click_eroded(mask: np.ndarray, rng: random.Random, iters: int = 6) -> Tuple[int, int]:
    if mask.dtype != np.uint8:
        mask_u8 = (mask > 0).astype(np.uint8)
    else:
        mask_u8 = mask
    if iters <= 0:
        return _sample_click_uniform(mask_u8, rng)
    k = np.ones((3, 3), np.uint8)
    er = cv2.erode(mask_u8, k, iterations=int(iters))
    if er.sum() == 0:
        return _sample_click_uniform(mask_u8, rng)
    return _sample_click_uniform(er, rng)


def _sample_click_dt_max(mask: np.ndarray, rng: random.Random) -> Tuple[int, int]:
    """
    Farthest-from-boundary click: choose a foreground pixel maximizing the distance transform.

    This approximates the "center-ish" click policies used in parts of the SAM literature.
    We sample uniformly among argmax pixels (seeded RNG) to avoid scan-order bias.
    """
    if mask.dtype != np.uint8:
        mask_u8 = (mask > 0).astype(np.uint8)
    else:
        mask_u8 = (mask > 0).astype(np.uint8) if mask.max() > 1 else mask
    if int(mask_u8.sum()) == 0:
        return 0, 0
    dist = cv2.distanceTransform(mask_u8, distanceType=cv2.DIST_L2, maskSize=5)
    mx = float(dist.max())
    if mx <= 0:
        return _sample_click_uniform(mask_u8, rng)
    ys, xs = np.where(dist >= mx - 1e-6)
    if len(xs) == 0:
        return _sample_click_uniform(mask_u8, rng)
    j = rng.randrange(len(xs))
    return int(xs[j]), int(ys[j])


def _select_click_component(
    prob: np.ndarray,
    thr: float,
    click_xy: Tuple[int, int],
    seed_thr: float = 0.35,
    radius: int = 5,
) -> np.ndarray:
    """
    GT-free post-processing: keep only the component (in a lower-threshold seed mask)
    corresponding to the click, then apply the final threshold within that component.

    This usually improves 1-click quality by suppressing spurious disconnected blobs.
    """
    h, w = prob.shape
    thr_f = float(thr)
    seed_thr_f = float(min(seed_thr, thr_f))
    seed = (prob > seed_thr_f).astype(np.uint8)
    final = (prob > thr_f).astype(np.uint8)
    if seed.sum() == 0:
        return final

    sx, sy = map(int, click_xy)
    if not (0 <= sx < w and 0 <= sy < h):
        return final

    if seed[sy, sx] == 0 and int(radius) > 0:
        r = int(radius)
        x0 = max(0, sx - r)
        x1 = min(w, sx + r + 1)
        y0 = max(0, sy - r)
        y1 = min(h, sy + r + 1)
        win = prob[y0:y1, x0:x1]
        if win.size > 0:
            wy, wx = np.unravel_index(int(win.argmax()), win.shape)
            sx2, sy2 = x0 + int(wx), y0 + int(wy)
            if seed[sy2, sx2] != 0:
                sx, sy = sx2, sy2

    if seed[sy, sx] == 0:
        return final

    _n, labels = cv2.connectedComponents(seed, connectivity=4)
    lbl = int(labels[sy, sx])
    if lbl <= 0:
        return final
    comp = (labels == lbl).astype(np.uint8)
    return (final & comp).astype(np.uint8)


def _crop_side_from_mode(mode: str, w: int, h: int, fixed: int, frac: float) -> int:
    if mode == "fixed":
        return int(fixed)
    if mode == "image_frac":
        return int(max(2, round(float(frac) * float(max(w, h)))))
    raise ValueError(f"unknown crop mode: {mode}")


def _roi_inputs(
    img_pil: Image.Image,
    point_xy: Tuple[int, int],
    center_xy: Tuple[float, float],
    crop_side: int,
    roi_size: int,
    heatmap_sigma: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[float, float, float]]:
    w, h = img_pil.size
    x, y = point_xy
    x = int(np.clip(x, 0, max(0, w - 1)))
    y = int(np.clip(y, 0, max(0, h - 1)))

    dummy_box = np.array([x, y, x + 1, y + 1], dtype=np.float32)
    crop = crop_resize_point(
        image=img_pil,
        mask=None,
        point_xy=(x, y),
        gt_box_xyxy=dummy_box,
        roi_size=int(roi_size),
        crop_side=float(crop_side),
        center_xy=center_xy,
        heatmap_sigma=float(heatmap_sigma),
    )
    roi = TF.normalize(crop["roi"], mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).to(device)
    cond = crop["cond"].to(device)
    left, top, side = crop["meta"].cpu().tolist()
    return roi, cond, (float(left), float(top), float(side))


def _mask_crop_from_roi(
    prob_roi: np.ndarray,
    meta: Tuple[float, float, float],
    out_hw: Tuple[int, int],
    thr: float,
    click_xy_full: Tuple[int, int] | None = None,
    keep_click_component: bool = True,
    cc_seed_thr: float = 0.35,
    cc_radius: int = 5,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    h, w = out_hw
    left, top, crop_side = meta
    left_i, top_i, crop_side_i = int(round(left)), int(round(top)), int(round(crop_side))
    crop_side_i = max(2, crop_side_i)

    # Resize ROI probabilities to crop pixel resolution.
    prob_crop = cv2.resize(prob_roi, (crop_side_i, crop_side_i), interpolation=cv2.INTER_LINEAR)

    # Compute its placement in full-image coords.
    x1_dst = max(0, left_i)
    y1_dst = max(0, top_i)
    x2_dst = min(w, left_i + crop_side_i)
    y2_dst = min(h, top_i + crop_side_i)
    x1_src = max(0, -left_i)
    y1_src = max(0, -top_i)
    x2_src = x1_src + (x2_dst - x1_dst)
    y2_src = y1_src + (y2_dst - y1_dst)

    crop_rect = (x1_dst, y1_dst, x2_dst, y2_dst)
    if x2_dst <= x1_dst or y2_dst <= y1_dst:
        return np.zeros((1, 1), dtype=np.uint8), crop_rect

    prob_slice = prob_crop[y1_src:y2_src, x1_src:x2_src]
    pred_slice = (prob_slice > float(thr)).astype(np.uint8)
    if keep_click_component and click_xy_full is not None:
        cx = int(click_xy_full[0]) - int(x1_dst)
        cy = int(click_xy_full[1]) - int(y1_dst)
        pred_slice = _select_click_component(
            prob=prob_slice,
            thr=float(thr),
            click_xy=(cx, cy),
            seed_thr=float(cc_seed_thr),
            radius=int(cc_radius),
        )
    return pred_slice, crop_rect


def _iou_from_crop(pred_crop: np.ndarray, crop_rect: Tuple[int, int, int, int], gt: np.ndarray) -> float:
    x1, y1, x2, y2 = crop_rect
    if x2 <= x1 or y2 <= y1:
        return 0.0
    gt_crop = gt[y1:y2, x1:x2]
    pred_u8 = (pred_crop > 0).astype(np.uint8)
    gt_u8 = (gt_crop > 0).astype(np.uint8)
    inter = float((pred_u8 & gt_u8).sum())
    pred_area = float(pred_u8.sum())
    gt_area = float((gt > 0).sum())
    union = pred_area + gt_area - inter
    return float(inter / (union + 1e-6))


def _box_from_crop(pred_crop: np.ndarray, crop_rect: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    x1, y1, _, _ = crop_rect
    pb = mask_to_box_xyxy((pred_crop > 0).astype(np.uint8))
    if pb == (0, 0, 0, 0):
        return pb
    px1, py1, px2, py2 = pb
    return int(px1 + x1), int(py1 + y1), int(px2 + x1), int(py2 + y1)


def _tight_box_from_mask(mask: np.ndarray) -> Tuple[int, int, int, int]:
    return mask_to_box_xyxy((mask > 0).astype(np.uint8))


def _load_instances(ann_path: Path, min_box: int) -> Tuple[Dict[int, dict], Dict[int, List[dict]], Dict[int, str]]:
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
        if float(bw) < float(min_box) or float(bh) < float(min_box):
            continue
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)
    return images, anns_by_img, cats


def _iter_instances(anns_by_img: Dict[int, List[dict]]) -> Iterable[Tuple[int, int]]:
    for img_id, anns in anns_by_img.items():
        for j in range(len(anns)):
            yield img_id, j


def _load_click_list(path: Path) -> Tuple[List[dict], Dict[Tuple[int, int], dict]]:
    """
    Load a pre-generated click list (see `paper_results/make_click_list.py`).
    Returns (items_in_order, mapping keyed by (image_id, ann_idx)).
    """
    if path.suffix.lower() == ".jsonl":
        items: List[dict] = []
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict) and "meta" in obj and "image_id" not in obj:
                continue
            items.append(obj)
    else:
        data = json.loads(path.read_text())
        items = data.get("items", data)
        if not isinstance(items, list):
            raise ValueError("click-list JSON must be a list or have an 'items' list")
    out: Dict[Tuple[int, int], dict] = {}
    for it in items:
        img_id = int(it["image_id"])
        ann_idx = int(it["ann_idx"])
        out[(img_id, ann_idx)] = it
    return items, out


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description="Paper-style 1-click evaluation (full-image IoU; no GT beyond click)")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--images-dir", type=str, required=True)
    p.add_argument("--annotations", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch-size", type=int, default=32, help="Batch size for model forward on ROI crops.")

    p.add_argument("--thr", type=float, default=0.5)
    p.add_argument(
        "--keep-click-component",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep only the connected component containing the click (recommended).",
    )
    p.add_argument("--cc-seed-thr", type=float, default=0.35, help="Seed threshold for component selection (<= thr).")
    p.add_argument("--cc-radius", type=int, default=5, help="Seed search radius if click pixel is background.")
    p.add_argument("--click-policy", type=str, default="uniform", choices=["uniform", "eroded", "dt_max"])
    p.add_argument("--erode-iters", type=int, default=6)
    p.add_argument("--click-jitter", type=int, default=0, help="Uniform jitter in pixels added to click (0=off)")

    p.add_argument("--crop-mode", type=str, default="fixed", choices=["fixed", "image_frac"])
    p.add_argument("--crop-side", type=int, default=512, help="Used when --crop-mode=fixed")
    p.add_argument("--crop-frac", type=float, default=0.9, help="Used when --crop-mode=image_frac")

    p.add_argument("--auto-refine", action=argparse.BooleanOptionalAction, default=False, help="2nd pass recrop from predicted box")
    p.add_argument("--refine-context", type=float, default=2.0, help="Stage2 crop_side = context * max(pred_box_w,h)")
    p.add_argument("--refine-min-side", type=int, default=128)
    p.add_argument("--refine-max-side", type=int, default=1024)

    p.add_argument("--min-box-size", type=int, default=0, help="Filter tiny instances by GT bbox w/h (pixels)")
    p.add_argument("--max-samples", type=int, default=0, help="0 = all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--click-list",
        type=str,
        default=None,
        help="Optional JSON file with pre-generated clicks per (image_id, ann_idx). When set, overrides click sampling.",
    )
    p.add_argument("--out-json", type=str, default=None, help="Optional JSON output with summary + per-instance IoUs")
    p.add_argument(
        "--save-per-instance",
        action="store_true",
        help="When writing --out-json, include per-instance IoU lists (can be large).",
    )
    # Optional: ScaleNet crop-side prediction (stage1 crop size becomes per-instance).
    p.add_argument("--scalenet-ckpt", type=str, default=None, help="Optional ScaleNet checkpoint for crop size prediction.")
    p.add_argument("--scalenet-bins", type=str, default="", help="Override bins (comma-separated pixels). Empty = use ckpt.")
    p.add_argument("--scalenet-ctx-roi-size", type=int, default=0, help="Context ROI size (0 = use ckpt).")
    p.add_argument("--scalenet-ctx-crop-mode", type=str, default="", choices=["", "fixed", "image_frac"])
    p.add_argument("--scalenet-ctx-crop-side", type=int, default=0)
    p.add_argument("--scalenet-ctx-crop-frac", type=float, default=0.0)
    p.add_argument("--scalenet-heatmap-sigma", type=float, default=0.0)

    # ── v2 inference improvements ──────────────────────────────────────
    p.add_argument("--tta-hflip", action="store_true",
                   help="Horizontal-flip TTA: run each ROI twice, average probabilities.")
    p.add_argument("--top2-fallback", action="store_true",
                   help="When ScaleNet confidence is low, also try the 2nd-best bin and keep the better mask.")
    p.add_argument("--top2-confidence-thr", type=float, default=0.5,
                   help="ScaleNet softmax threshold below which top-2 fallback triggers.")
    p.add_argument("--selective-refine", action="store_true",
                   help="Auto-refine only low-confidence masks (requires --auto-refine).")
    p.add_argument("--refine-quality-thr", type=float, default=0.65,
                   help="Mean mask probability below which selective refine triggers.")
    args = p.parse_args()

    def _parse_bins(s: str) -> List[int]:
        out: List[int] = []
        for part in str(s).split(","):
            part = part.strip()
            if not part:
                continue
            out.append(int(part))
        return out

    rng = random.Random(int(args.seed))
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    ckpt = torch.load(args.ckpt, map_location="cpu")
    ckpt_args = ckpt.get("args", {}) or {}
    variant = ckpt_args.get("variant", "tiny")
    roi_size = int(ckpt_args.get("roi_size", 256))
    heatmap_sigma = float(ckpt_args.get("heatmap_sigma", 10.0))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, _ = build_point_refiner(variant=variant, roi_size=roi_size)
    model.load_state_dict(ckpt["model"], strict=True)
    model = model.to(device).eval()
    model_params = int(sum(p.numel() for p in model.parameters()))
    model_mb_fp32 = float(model_params) * 4.0 / 1e6

    scalenet = None
    scalenet_bins: List[int] = []
    scalenet_ctx_roi_size = 0
    scalenet_ctx_crop_mode = ""
    scalenet_ctx_crop_side = 0
    scalenet_ctx_crop_frac = 0.0
    scalenet_heatmap_sigma = 0.0

    if args.scalenet_ckpt:
        sckpt = torch.load(args.scalenet_ckpt, map_location="cpu")
        sargs = sckpt.get("args", {}) or {}

        scalenet_bins = [int(b) for b in (sckpt.get("bins") or [])] or _parse_bins(args.scalenet_bins)
        if not scalenet_bins:
            scalenet_bins = _parse_bins(sargs.get("bins", "256,384,512,768,1024"))
        scalenet_bins = sorted(set(int(b) for b in scalenet_bins))

        svar = str(sargs.get("variant", "tiny"))
        scalenet_ctx_roi_size = int(args.scalenet_ctx_roi_size or sargs.get("ctx_roi_size", 128))
        scalenet_ctx_crop_mode = str(args.scalenet_ctx_crop_mode or sargs.get("ctx_crop_mode", "image_frac"))
        scalenet_ctx_crop_side = int(args.scalenet_ctx_crop_side or sargs.get("ctx_crop_side", 1024))
        scalenet_ctx_crop_frac = float(args.scalenet_ctx_crop_frac or sargs.get("ctx_crop_frac", 1.0))
        scalenet_heatmap_sigma = float(args.scalenet_heatmap_sigma or sargs.get("heatmap_sigma", heatmap_sigma))

        scalenet, _ = build_scalenet(variant=svar, num_classes=len(scalenet_bins))
        scalenet.load_state_dict(sckpt["model"], strict=True)
        scalenet = scalenet.to(device).eval()
        scalenet_params = int(sum(p.numel() for p in scalenet.parameters()))
        scalenet_mb_fp32 = float(scalenet_params) * 4.0 / 1e6
    else:
        scalenet_params = 0
        scalenet_mb_fp32 = 0.0

    ann_path = Path(args.annotations)
    images_dir = Path(args.images_dir)
    images, anns_by_img, _cats = _load_instances(ann_path, min_box=int(args.min_box_size))
    click_items: List[dict] | None = None
    click_map: Dict[Tuple[int, int], dict] | None = None
    if args.click_list:
        click_items, click_map = _load_click_list(Path(args.click_list))

    if click_items is not None:
        # When using a click list, the list defines the evaluation set and order.
        pairs = [(int(it["image_id"]), int(it["ann_idx"])) for it in click_items]
        if args.max_samples and int(args.max_samples) > 0:
            pairs = pairs[: int(args.max_samples)]
    else:
        pairs = list(_iter_instances(anns_by_img))
        rng.shuffle(pairs)
        if args.max_samples and args.max_samples > 0:
            pairs = pairs[: int(args.max_samples)]

    img_ids_order: List[int] = []
    pairs_by_img: Dict[int, List[int]] = {}
    for img_id, ann_idx in pairs:
        img_id_i = int(img_id)
        if img_id_i not in pairs_by_img:
            pairs_by_img[img_id_i] = []
            img_ids_order.append(img_id_i)
        pairs_by_img[img_id_i].append(int(ann_idx))

    success_t = [0.5, 0.75, 0.9]
    succ_counts = {t: 0 for t in success_t}
    iou_sum = 0.0
    box_iou_sum = 0.0
    n = 0
    per_iou: List[float] = []
    per_box_iou: List[float] = []

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    forward_sec = 0.0
    scalenet_forward_sec = 0.0
    t0 = time.perf_counter()
    pbar = tqdm(total=len(pairs), desc="Eval", dynamic_ncols=True)
    batch_rois: List[torch.Tensor] = []
    batch_conds: List[torch.Tensor] = []
    batch_ctx_rois: List[torch.Tensor] = []
    batch_ctx_conds: List[torch.Tensor] = []
    batch_metas: List[Tuple[float, float, float]] = []
    batch_clicks: List[Tuple[int, int]] = []
    batch_gt_masks: List[np.ndarray] = []
    batch_gt_boxes: List[Tuple[int, int, int, int]] = []
    batch_hw: List[Tuple[int, int]] = []
    batch_imgs: List[Image.Image] = []

    def _forward_with_tta(mdl, roi_b, cond_b, do_hflip):
        """Run model forward, optionally with hflip TTA (average probs)."""
        logits = mdl(roi_b, cond_b)["mask_logits"]
        if not do_hflip:
            return torch.sigmoid(logits)
        # Flip input: roi flips spatially, cond flips spatially + negate dx channel
        roi_f = torch.flip(roi_b, dims=[-1])
        cond_f = torch.flip(cond_b, dims=[-1])
        cond_f = cond_f.clone()
        cond_f[:, 1] = -cond_f[:, 1]  # negate dx (horizontal offset reverses)
        logits_f = mdl(roi_f, cond_f)["mask_logits"]
        probs_f = torch.flip(torch.sigmoid(logits_f), dims=[-1])  # flip output back
        return (torch.sigmoid(logits) + probs_f) * 0.5

    def flush_batch():
        nonlocal forward_sec, scalenet_forward_sec, iou_sum, box_iou_sum, n
        if not batch_imgs:
            return

        if scalenet is not None:
            ctx_b = torch.stack(batch_ctx_rois, dim=0)
            ctxc_b = torch.stack(batch_ctx_conds, dim=0)
            _sync()
            t_s0 = time.perf_counter()
            slogits = scalenet(ctx_b, ctxc_b)["logits"]
            _sync()
            scalenet_forward_sec += time.perf_counter() - t_s0

            # ── v2: top-2 fallback bookkeeping ──
            top2_indices: List[int] = []  # batch indices needing a second-bin run
            alt_crop_sides: Dict[int, int] = {}  # batch_idx -> alternative crop side
            if args.top2_fallback and len(scalenet_bins) >= 2:
                sprobs = F.softmax(slogits, dim=1)
                top2 = sprobs.topk(2, dim=1)
                top1_conf = top2.values[:, 0].detach().cpu().tolist()
                top1_idx = top2.indices[:, 0].detach().cpu().tolist()
                top2_idx = top2.indices[:, 1].detach().cpu().tolist()
                crop_sides = [int(scalenet_bins[int(i)]) for i in top1_idx]
                for i in range(len(batch_imgs)):
                    if top1_conf[i] < float(args.top2_confidence_thr):
                        top2_indices.append(i)
                        alt_crop_sides[i] = int(scalenet_bins[int(top2_idx[i])])
            else:
                pred_idx = slogits.argmax(dim=1).detach().cpu().tolist()
                crop_sides = [int(scalenet_bins[int(i)]) for i in pred_idx]

            seg_rois: List[torch.Tensor] = []
            seg_conds: List[torch.Tensor] = []
            seg_metas: List[Tuple[float, float, float]] = []
            for i in range(len(batch_imgs)):
                x, y = batch_clicks[i]
                roi_i, cond_i, meta_i = _roi_inputs(
                    batch_imgs[i],
                    (x, y),
                    center_xy=(float(x), float(y)),
                    crop_side=int(crop_sides[i]),
                    roi_size=roi_size,
                    heatmap_sigma=heatmap_sigma,
                    device=device,
                )
                seg_rois.append(roi_i)
                seg_conds.append(cond_i)
                seg_metas.append(meta_i)
            roi_b = torch.stack(seg_rois, dim=0)
            cond_b = torch.stack(seg_conds, dim=0)
            metas = seg_metas
        else:
            roi_b = torch.stack(batch_rois, dim=0)
            cond_b = torch.stack(batch_conds, dim=0)
            metas = batch_metas
            top2_indices = []
            alt_crop_sides = {}

        # ── Forward pass (with optional hflip TTA) ──
        _sync()
        t_f0 = time.perf_counter()
        probs_b = _forward_with_tta(model, roi_b, cond_b, args.tta_hflip).detach().cpu().numpy()
        _sync()
        forward_sec += time.perf_counter() - t_f0

        # ── v2: top-2 fallback — run alternative bins for low-confidence samples ──
        if top2_indices and scalenet is not None:
            alt_rois: List[torch.Tensor] = []
            alt_conds: List[torch.Tensor] = []
            alt_metas_list: List[Tuple[float, float, float]] = []
            for i in top2_indices:
                x, y = batch_clicks[i]
                roi_a, cond_a, meta_a = _roi_inputs(
                    batch_imgs[i], (x, y),
                    center_xy=(float(x), float(y)),
                    crop_side=int(alt_crop_sides[i]),
                    roi_size=roi_size,
                    heatmap_sigma=heatmap_sigma,
                    device=device,
                )
                alt_rois.append(roi_a)
                alt_conds.append(cond_a)
                alt_metas_list.append(meta_a)
            alt_roi_b = torch.stack(alt_rois, dim=0)
            alt_cond_b = torch.stack(alt_conds, dim=0)
            _sync()
            t_fa = time.perf_counter()
            alt_probs = _forward_with_tta(model, alt_roi_b, alt_cond_b, args.tta_hflip).detach().cpu().numpy()
            _sync()
            forward_sec += time.perf_counter() - t_fa
            # Pick the bin whose mask has higher mean foreground probability
            for j, i in enumerate(top2_indices):
                mean_top1 = float(probs_b[i, 0][probs_b[i, 0] > 0.3].mean()) if (probs_b[i, 0] > 0.3).any() else 0.0
                mean_alt = float(alt_probs[j, 0][alt_probs[j, 0] > 0.3].mean()) if (alt_probs[j, 0] > 0.3).any() else 0.0
                if mean_alt > mean_top1:
                    probs_b[i] = alt_probs[j]
                    metas[i] = alt_metas_list[j]

        # Stage 1 predictions.
        pred_crops: List[np.ndarray] = []
        crop_rects: List[Tuple[int, int, int, int]] = []
        stage1_quality: List[float] = []  # v2: per-sample mask confidence
        for i in range(len(batch_imgs)):
            h, w = batch_hw[i]
            prob_roi = probs_b[i, 0]
            pred_crop, crop_rect = _mask_crop_from_roi(
                prob_roi,
                metas[i],
                (h, w),
                thr=float(args.thr),
                click_xy_full=batch_clicks[i] if bool(args.keep_click_component) else None,
                keep_click_component=bool(args.keep_click_component),
                cc_seed_thr=float(args.cc_seed_thr),
                cc_radius=int(args.cc_radius),
            )
            pred_crops.append(pred_crop)
            crop_rects.append(crop_rect)
            # v2: compute mask quality as mean probability of foreground pixels
            fg = prob_roi[prob_roi > float(args.thr)]
            stage1_quality.append(float(fg.mean()) if fg.size > 0 else 0.0)

        # Optional stage 2 refinement from predicted box.
        do_refine = args.auto_refine or args.selective_refine
        if do_refine:
            refine_map: List[int] = []
            refine_rois: List[torch.Tensor] = []
            refine_conds: List[torch.Tensor] = []
            refine_metas: List[Tuple[float, float, float]] = []
            refine_hw: List[Tuple[int, int]] = []
            refine_imgs: List[Image.Image] = []
            for i in range(len(batch_imgs)):
                # v2: selective refine — skip high-confidence masks
                if args.selective_refine and stage1_quality[i] >= float(args.refine_quality_thr):
                    continue
                pred_box_full = _box_from_crop(pred_crops[i], crop_rects[i])
                if pred_box_full == (0, 0, 0, 0):
                    continue
                px1, py1, px2, py2 = pred_box_full
                bw = max(2.0, float(px2 - px1))
                bh = max(2.0, float(py2 - py1))
                cx = 0.5 * (px1 + px2)
                cy = 0.5 * (py1 + py2)
                crop2 = float(args.refine_context) * max(bw, bh)
                crop2 = float(np.clip(crop2, float(args.refine_min_side), float(args.refine_max_side)))
                x, y = batch_clicks[i]
                roi2, cond2, meta2 = _roi_inputs(
                    batch_imgs[i],
                    (x, y),
                    center_xy=(cx, cy),
                    crop_side=int(round(crop2)),
                    roi_size=roi_size,
                    heatmap_sigma=heatmap_sigma,
                    device=device,
                )
                refine_map.append(i)
                refine_rois.append(roi2)
                refine_conds.append(cond2)
                refine_metas.append(meta2)
                refine_hw.append(batch_hw[i])
                refine_imgs.append(batch_imgs[i])

            if refine_rois:
                for start in range(0, len(refine_rois), int(args.batch_size)):
                    rr = torch.stack(refine_rois[start : start + int(args.batch_size)], dim=0)
                    rc = torch.stack(refine_conds[start : start + int(args.batch_size)], dim=0)

                    _sync()
                    t_f1 = time.perf_counter()
                    probs2 = _forward_with_tta(model, rr, rc, args.tta_hflip).detach().cpu().numpy()
                    _sync()
                    forward_sec += time.perf_counter() - t_f1

                    for j in range(probs2.shape[0]):
                        i0 = refine_map[start + j]
                        h, w = refine_hw[start + j]
                        pred_crop2, crop_rect2 = _mask_crop_from_roi(
                            probs2[j, 0],
                            refine_metas[start + j],
                            (h, w),
                            thr=float(args.thr),
                            click_xy_full=batch_clicks[i0] if bool(args.keep_click_component) else None,
                            keep_click_component=bool(args.keep_click_component),
                            cc_seed_thr=float(args.cc_seed_thr),
                            cc_radius=int(args.cc_radius),
                        )
                        pred_crops[i0] = pred_crop2
                        crop_rects[i0] = crop_rect2

        # Metrics.
        for i in range(len(batch_imgs)):
            gt_mask = batch_gt_masks[i]
            iou = _iou_from_crop(pred_crops[i], crop_rects[i], gt_mask)
            iou_sum += float(iou)
            per_iou.append(float(iou))
            for t in success_t:
                if iou >= t:
                    succ_counts[t] += 1

            pred_box = _box_from_crop(pred_crops[i], crop_rects[i])
            gt_box = batch_gt_boxes[i]
            b_iou = box_iou_xyxy(pred_box, gt_box) if pred_box != (0, 0, 0, 0) and gt_box != (0, 0, 0, 0) else 0.0
            box_iou_sum += float(b_iou)
            per_box_iou.append(float(b_iou))
            n += 1

        batch_rois.clear()
        batch_conds.clear()
        batch_ctx_rois.clear()
        batch_ctx_conds.clear()
        batch_metas.clear()
        batch_clicks.clear()
        batch_gt_masks.clear()
        batch_gt_boxes.clear()
        batch_hw.clear()
        batch_imgs.clear()

    for img_id in img_ids_order:
        ann_indices = pairs_by_img.get(int(img_id))
        if not ann_indices:
            continue
        image_info = images.get(int(img_id))
        anns = anns_by_img.get(int(img_id))
        if image_info is None or not anns:
            pbar.update(len(ann_indices))
            continue

        try:
            img_path = resolve_image_path(images_dir, image_info)
        except FileNotFoundError:
            pbar.update(len(ann_indices))
            continue

        img_pil = Image.open(img_path).convert("RGB")
        w, h = img_pil.size
        crop_side = _crop_side_from_mode(args.crop_mode, w, h, fixed=int(args.crop_side), frac=float(args.crop_frac))
        if scalenet is not None:
            ctx_side = _crop_side_from_mode(
                scalenet_ctx_crop_mode,
                w,
                h,
                fixed=int(scalenet_ctx_crop_side),
                frac=float(scalenet_ctx_crop_frac),
            )

        for ann_idx in ann_indices:
            if ann_idx < 0 or ann_idx >= len(anns):
                pbar.update(1)
                continue
            ann = anns[ann_idx]

            gt_mask = decode_segmentation(ann.get("segmentation"), h, w)
            if gt_mask.sum() == 0:
                pbar.update(1)
                continue

            if click_map is not None:
                it = click_map.get((int(img_id), int(ann_idx)))
                if it is None:
                    pbar.update(1)
                    continue
                key = f"click_{args.click_policy}"
                if key not in it:
                    raise ValueError(f"click-list missing field '{key}' for image_id={img_id} ann_idx={ann_idx}")
                x, y = map(int, it[key])
            else:
                if args.click_policy == "uniform":
                    x, y = _sample_click_uniform(gt_mask, rng)
                elif args.click_policy == "eroded":
                    x, y = _sample_click_eroded(gt_mask, rng, iters=int(args.erode_iters))
                else:
                    x, y = _sample_click_dt_max(gt_mask, rng)

            if args.click_jitter and int(args.click_jitter) > 0:
                j = int(args.click_jitter)
                x = int(np.clip(x + rng.randint(-j, j), 0, max(0, w - 1)))
                y = int(np.clip(y + rng.randint(-j, j), 0, max(0, h - 1)))

            if scalenet is not None:
                ctx_roi, ctx_cond, _ = _roi_inputs(
                    img_pil,
                    (x, y),
                    center_xy=(float(x), float(y)),
                    crop_side=int(ctx_side),
                    roi_size=int(scalenet_ctx_roi_size),
                    heatmap_sigma=float(scalenet_heatmap_sigma),
                    device=device,
                )
                batch_ctx_rois.append(ctx_roi)
                batch_ctx_conds.append(ctx_cond)
            else:
                roi, cond, meta = _roi_inputs(
                    img_pil,
                    (x, y),
                    center_xy=(float(x), float(y)),
                    crop_side=crop_side,
                    roi_size=roi_size,
                    heatmap_sigma=heatmap_sigma,
                    device=device,
                )
                batch_rois.append(roi)
                batch_conds.append(cond)
                batch_metas.append(meta)
            batch_clicks.append((x, y))
            batch_gt_masks.append(gt_mask)
            gt_box = xywh_to_xyxy(ann.get("bbox", [0, 0, 0, 0]))
            batch_gt_boxes.append(tuple(int(round(v)) for v in gt_box.tolist()))
            batch_hw.append((h, w))
            batch_imgs.append(img_pil)

            if len(batch_imgs) >= int(args.batch_size):
                flush_batch()

            pbar.update(1)

        flush_batch()

    pbar.close()

    dt = time.perf_counter() - t0
    mean_iou = iou_sum / max(1, n)
    mean_box_iou = box_iou_sum / max(1, n)
    summary = {
        "samples": n,
        "mean_iou": mean_iou,
        "mean_box_iou": mean_box_iou,
        "success": {str(t): succ_counts[t] / max(1, n) for t in success_t},
        "sec_total": dt,
        "sec_per_sample": dt / max(1, n),
        "sec_forward_total": forward_sec,
        "sec_forward_per_sample": forward_sec / max(1, n),
        "sec_scalenet_forward_total": scalenet_forward_sec,
        "sec_scalenet_forward_per_sample": scalenet_forward_sec / max(1, n),
        "ckpt": str(Path(args.ckpt)),
        "settings": vars(args),
        "model": {
            "variant": variant,
            "roi_size": roi_size,
            "heatmap_sigma": heatmap_sigma,
            "params": model_params,
            "mb_fp32": model_mb_fp32,
            "scalenet_params": scalenet_params,
            "scalenet_mb_fp32": scalenet_mb_fp32,
        },
    }
    print(json.dumps(summary, indent=2))

    if args.out_json:
        out = {"summary": summary}
        if args.save_per_instance:
            out["ious"] = per_iou
            out["box_ious"] = per_box_iou
        Path(args.out_json).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
