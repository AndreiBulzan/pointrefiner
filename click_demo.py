#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from time import time
from typing import List, Optional

os.environ.setdefault("KMP_USE_SHM", "0")

import torch
import cv2
import numpy as np
import torchvision.transforms.functional as TF
from PIL import Image

from point_refiner.data import crop_resize_point
from point_refiner.metrics import mask_to_box_xyxy
from point_refiner.model import build_point_refiner
from point_refiner.scalenet import build_scalenet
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


def _select_click_component(
    prob: np.ndarray,
    thr: float,
    click_xy: tuple[int, int],
    seed_thr: float = 0.35,
    radius: int = 5,
) -> np.ndarray:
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


def paste_mask_to_full(
    prob_roi: np.ndarray,
    meta: torch.Tensor,
    out_hw: tuple[int, int],
    thr: float,
    click_xy: tuple[int, int] | None = None,
    keep_click_component: bool = True,
    cc_seed_thr: float = 0.35,
    cc_radius: int = 5,
) -> np.ndarray:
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
        prob_slice = prob_crop[y1_src:y2_src, x1_src:x2_src]
        mask_slice = mask_crop[y1_src:y2_src, x1_src:x2_src]
        if keep_click_component and click_xy is not None:
            cx = int(click_xy[0]) - int(x1_dst)
            cy = int(click_xy[1]) - int(y1_dst)
            mask_slice = _select_click_component(
                prob=prob_slice,
                thr=float(thr),
                click_xy=(cx, cy),
                seed_thr=float(cc_seed_thr),
                radius=int(cc_radius),
            )
        full[y1_dst:y2_dst, x1_dst:x2_dst] = mask_slice
    return full


def build_coco_image_list(images_dir: Path, split: str) -> List[Path]:
    """
    Build a list of image paths from a COCO-style images folder.

    Accepts either:
      - images_dir contains train2017/val2017 subfolders
      - images_dir points directly to a split folder
    """
    images_dir = Path(images_dir)
    root = images_dir / split
    if root.exists():
        scan_root = root
    else:
        scan_root = images_dir

    exts = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
    paths: List[Path] = []
    for pat in exts:
        paths.extend(sorted(scan_root.glob(pat)))
    if not paths:
        raise SystemExit(f"No images found under {scan_root} (split={split}).")
    return paths


def _resolve_start_index(paths: List[Path], start: Optional[str]) -> int:
    if not start:
        return 0
    s = str(start)
    # Allow image id like 397133 -> 000000397133.jpg
    if s.isdigit():
        s = f"{int(s):012d}.jpg"
    for i, p in enumerate(paths):
        if p.name == s or p.stem == s:
            return i
    raise SystemExit(f"--start '{start}' not found in image list.")


@torch.no_grad()
def run_once(
    model,
    device: torch.device,
    img_pil: Image.Image,
    point_xy: tuple[int, int],
    roi_size: int,
    crop_side: int,
    thr: float,
    heatmap_sigma: float,
    keep_click_component: bool = True,
    cc_seed_thr: float = 0.35,
    cc_radius: int = 5,
) -> dict:
    w, h = img_pil.size
    x, y = point_xy

    dummy_mask = np.zeros((h, w), dtype=np.uint8)
    dummy_box = np.array([x, y, x + 1, y + 1], dtype=np.float32)
    crop = crop_resize_point(
        image=img_pil,
        mask=dummy_mask,
        point_xy=(x, y),
        gt_box_xyxy=dummy_box,
        roi_size=int(roi_size),
        crop_side=float(crop_side),
        center_xy=(float(x), float(y)),
        heatmap_sigma=float(heatmap_sigma),
    )

    roi = TF.normalize(crop["roi"], mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).unsqueeze(0).to(device)
    cond = crop["cond"].unsqueeze(0).to(device)
    out = model(roi, cond)
    prob_roi = torch.sigmoid(out["mask_logits"])[0, 0].cpu().numpy()
    mask_full = paste_mask_to_full(
        prob_roi,
        crop["meta"],
        (h, w),
        thr=float(thr),
        click_xy=(x, y),
        keep_click_component=bool(keep_click_component),
        cc_seed_thr=float(cc_seed_thr),
        cc_radius=int(cc_radius),
    )

    box_full = mask_to_box_xyxy(mask_full)
    polys = contours_from_mask(mask_full, approx_eps=1.5)
    return {
        "crop": crop,
        "prob_roi": prob_roi,
        "mask_full": mask_full,
        "mask_roi": (prob_roi > float(thr)).astype(np.uint8),
        "box_full": box_full,
        "polys_full": polys,
        "out": out,
    }


def main():
    p = argparse.ArgumentParser(description="Interactive click->mask demo (OpenCV)")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--scalenet-ckpt", type=str, default=None, help="Optional ScaleNet ckpt to auto-set crop_side on click.")
    p.add_argument(
        "--scalenet-autoset",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When using --scalenet-ckpt, auto-set crop_side from ScaleNet on click (can be toggled with 's').",
    )
    p.add_argument("--image", type=str, default=None, help="Single image path (optional if using --images-dir)")
    p.add_argument("--images-dir", type=str, default=None, help="COCO images dir (contains train2017/val2017)")
    p.add_argument("--split", type=str, default="val2017", help="If using --images-dir, which split to read")
    p.add_argument("--start", type=str, default=None, help="Start from filename or COCO image id")
    p.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=False, help="Shuffle image list at start")
    p.add_argument("--seed", type=int, default=0, help="Shuffle/random seed")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--roi-size", type=int, default=None, help="Override checkpoint roi_size")
    p.add_argument("--crop-side", type=int, default=None, help="Initial crop side in pixels (trackbar adjustable)")
    p.add_argument("--thr", type=float, default=0.5, help="Initial threshold (trackbar adjustable)")
    p.add_argument(
        "--keep-click-component",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep only the connected component containing the click (recommended).",
    )
    p.add_argument("--cc-seed-thr", type=float, default=0.35, help="Seed threshold for component selection (<= thr).")
    p.add_argument("--cc-radius", type=int, default=5, help="Seed search radius if click pixel is background.")
    p.add_argument(
        "--auto-expand",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Auto-increase crop_side if predicted mask touches ROI border (helps under-crops).",
    )
    p.add_argument("--expand-factor", type=float, default=1.6, help="crop_side multiplier when auto-expanding.")
    p.add_argument(
        "--expand-touch-frac",
        type=float,
        default=0.005,
        help="Expand when (border_pixels / mask_pixels) >= this (and mask_pixels >= 64).",
    )
    p.add_argument("--expand-max-iter", type=int, default=3, help="Max auto-expand steps per click.")
    p.add_argument("--expand-max-side", type=int, default=2048, help="Max crop_side allowed by auto-expand.")
    p.add_argument("--out-dir", type=str, default="click_out")
    p.add_argument("--x", type=int, default=None, help="Optional headless mode click x")
    p.add_argument("--y", type=int, default=None, help="Optional headless mode click y")
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    ckpt_args = ckpt.get("args", {}) or {}
    variant = ckpt_args.get("variant", "tiny")
    roi_size = int(args.roi_size or ckpt_args.get("roi_size", 256))
    heatmap_sigma = float(ckpt_args.get("heatmap_sigma", 10.0))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, _ = build_point_refiner(variant=variant, roi_size=roi_size)
    model.load_state_dict(ckpt["model"], strict=True)
    model = model.to(device).eval()

    scalenet = None
    scalenet_bins: List[int] = []
    scalenet_ctx_roi_size = 128
    scalenet_ctx_crop_mode = "image_frac"
    scalenet_ctx_crop_side = 1024
    scalenet_ctx_crop_frac = 1.0
    scalenet_heatmap_sigma = heatmap_sigma

    if args.scalenet_ckpt:
        sckpt = torch.load(args.scalenet_ckpt, map_location="cpu")
        sargs = sckpt.get("args", {}) or {}
        scalenet_bins = [int(b) for b in (sckpt.get("bins") or [])]
        if not scalenet_bins:
            bins_str = str(sargs.get("bins", "256,384,512,768,1024"))
            scalenet_bins = [int(x.strip()) for x in bins_str.split(",") if x.strip()]
        scalenet_bins = sorted(set(int(b) for b in scalenet_bins))
        svar = str(sargs.get("variant", "tiny"))
        scalenet_ctx_roi_size = int(sargs.get("ctx_roi_size", 128))
        scalenet_ctx_crop_mode = str(sargs.get("ctx_crop_mode", "image_frac"))
        scalenet_ctx_crop_side = int(sargs.get("ctx_crop_side", 1024))
        scalenet_ctx_crop_frac = float(sargs.get("ctx_crop_frac", 1.0))
        scalenet_heatmap_sigma = float(sargs.get("heatmap_sigma", heatmap_sigma))

        scalenet, _ = build_scalenet(variant=svar, num_classes=len(scalenet_bins))
        scalenet.load_state_dict(sckpt["model"], strict=True)
        scalenet = scalenet.to(device).eval()

    rng = random.Random(int(args.seed))

    img_paths: List[Path] = []
    if args.image:
        img_paths = [Path(args.image)]
    elif args.images_dir:
        img_paths = build_coco_image_list(Path(args.images_dir), split=str(args.split))
        if args.shuffle:
            rng.shuffle(img_paths)
        start_idx = _resolve_start_index(img_paths, args.start)
        if start_idx:
            img_paths = img_paths[start_idx:] + img_paths[:start_idx]
    else:
        raise SystemExit("Provide either --image or --images-dir.")

    cur_idx = 0

    def _border_touch_frac(mask_roi_u8: np.ndarray) -> float:
        m = (mask_roi_u8 > 0).astype(np.uint8)
        area = int(m.sum())
        if area <= 0:
            return 0.0
        top = int(m[0, :].sum())
        bot = int(m[-1, :].sum())
        left = int(m[:, 0].sum())
        right = int(m[:, -1].sum())
        touch = top + bot + left + right
        return float(touch) / float(area)

    def _run_with_auto_expand(img_pil_in: Image.Image, click_xy: tuple[int, int], crop_side0: int, thr: float):
        crop_side = int(crop_side0)
        last = None
        for it in range(int(max(1, args.expand_max_iter)) if args.auto_expand else 1):
            last = run_once(
                model,
                device,
                img_pil_in,
                click_xy,
                roi_size,
                crop_side,
                thr,
                heatmap_sigma,
                keep_click_component=bool(args.keep_click_component),
                cc_seed_thr=float(args.cc_seed_thr),
                cc_radius=int(args.cc_radius),
            )
            if not args.auto_expand:
                break
            frac = _border_touch_frac(last["mask_roi"])
            area = int((last["mask_roi"] > 0).sum())
            if area < 64 or frac < float(args.expand_touch_frac):
                break
            nxt = int(round(float(crop_side) * float(args.expand_factor)))
            nxt = int(np.clip(nxt, 64, int(args.expand_max_side)))
            if nxt <= crop_side:
                break
            crop_side = nxt
        return last, crop_side

    def load_image(path: Path):
        img_pil = Image.open(path).convert("RGB")
        img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Could not read image: {path}")
        h, w = img_bgr.shape[:2]
        return img_pil, img_bgr, (h, w)

    img_path = img_paths[cur_idx]
    img_pil, img_bgr, (h, w) = load_image(img_path)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def suggest_crop_side(img_pil_in: Image.Image, xy: tuple[int, int]) -> Optional[int]:
        if scalenet is None:
            return None
        w0, h0 = img_pil_in.size
        x0, y0 = xy
        if scalenet_ctx_crop_mode == "fixed":
            ctx_side = int(scalenet_ctx_crop_side)
        else:
            ctx_side = int(max(2, round(float(scalenet_ctx_crop_frac) * float(max(w0, h0)))))
        dummy_box = np.array([x0, y0, x0 + 1, y0 + 1], dtype=np.float32)
        crop = crop_resize_point(
            image=img_pil_in,
            mask=None,
            point_xy=(x0, y0),
            gt_box_xyxy=dummy_box,
            roi_size=int(scalenet_ctx_roi_size),
            crop_side=float(ctx_side),
            center_xy=(float(x0), float(y0)),
            heatmap_sigma=float(scalenet_heatmap_sigma),
        )
        roi = (
            TF.normalize(crop["roi"], mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            .unsqueeze(0)
            .to(device)
        )
        cond = crop["cond"].unsqueeze(0).to(device)
        logits = scalenet(roi, cond)["logits"]
        idx = int(logits.argmax(dim=1).item())
        if idx < 0 or idx >= len(scalenet_bins):
            return None
        return int(scalenet_bins[idx])

    # Headless mode: run a single click and write outputs.
    if args.x is not None and args.y is not None:
        x = int(np.clip(args.x, 0, max(0, w - 1)))
        y = int(np.clip(args.y, 0, max(0, h - 1)))
        crop_side = int(args.crop_side or suggest_crop_side(img_pil, (x, y)) or min(max(256, roi_size * 2), max(w, h)))
        thr = float(args.thr)
        pred, crop_side_used = _run_with_auto_expand(img_pil, (x, y), crop_side, thr)
        mask = (pred["mask_full"] * 255).astype(np.uint8)
        cv2.imwrite(str(out_dir / "mask.png"), mask)
        overlay = overlay_mask(img_bgr, pred["mask_full"], color=(255, 0, 0), alpha=0.35)
        if pred["box_full"] != (0, 0, 0, 0):
            draw_box(overlay, pred["box_full"], color=(255, 0, 0), thickness=2)
        draw_point(overlay, (x, y), color=(0, 0, 255), radius=4)
        cv2.imwrite(str(out_dir / "overlay.png"), overlay)
        (out_dir / "pred.json").write_text(
            json.dumps(
                {
                    "image": str(img_path),
                    "point_xy": [x, y],
                    "crop_side_used": int(crop_side_used),
                    "pred_box_xyxy": list(map(int, pred["box_full"])),
                    "pred_contours": pred["polys_full"],
                },
                indent=2,
            )
        )
        print(f"Wrote {out_dir}/overlay.png {out_dir}/mask.png {out_dir}/pred.json")
        return

    if os.name != "nt" and not os.environ.get("DISPLAY"):
        raise SystemExit("No DISPLAY detected; run with --x/--y for headless inference or use X forwarding.")

    state = {
        "x": None,
        "y": None,
        "last": None,
        "save_idx": 0,
        "dirty": False,
        "last_render_s": 0.0,
        "programmatic_trackbar": False,
        "manual_crop_override": False,
        "scalenet_autoset": bool(args.scalenet_autoset),
    }

    win = "click_refiner"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    init_crop = int(args.crop_side or min(max(256, roi_size * 2), max(w, h)))
    init_thr = int(np.clip(int(round(float(args.thr) * 100)), 1, 99))

    def _mark_dirty(_v: int):
        state["dirty"] = True
        if not state.get("programmatic_trackbar", False):
            state["manual_crop_override"] = True

    cv2.createTrackbar("crop_side", win, int(np.clip(init_crop, 64, 2048)), 2048, _mark_dirty)
    cv2.createTrackbar("thr(%)", win, init_thr, 99, _mark_dirty)

    def render():
        x = state["x"]
        y = state["y"]
        base = img_bgr.copy()
        if x is None or y is None:
            prefix = f"{img_path.name} [{cur_idx+1}/{len(img_paths)}]"
            msg = f"{prefix} | click to predict | keys: n/p or ←/→ (a/d) prev/next, r random, c clear, w save, q quit"
            cv2.putText(
                base,
                msg,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(win, base)
            return

        crop_side = max(64, cv2.getTrackbarPos("crop_side", win))
        thr = max(1, cv2.getTrackbarPos("thr(%)", win)) / 100.0
        pred, crop_side_used = _run_with_auto_expand(img_pil, (int(x), int(y)), crop_side, thr)
        if bool(args.auto_expand) and int(crop_side_used) != int(crop_side):
            state["programmatic_trackbar"] = True
            cv2.setTrackbarPos("crop_side", win, int(np.clip(int(crop_side_used), 64, 2048)))
            state["programmatic_trackbar"] = False
        state["last"] = pred

        mask = pred["mask_full"]
        vis = overlay_mask(base, mask, color=(255, 0, 0), alpha=0.35)
        if pred["box_full"] != (0, 0, 0, 0):
            draw_box(vis, pred["box_full"], color=(255, 0, 0), thickness=2)
        draw_point(vis, (int(x), int(y)), color=(0, 0, 255), radius=4)

        prefix = f"{img_path.name} [{cur_idx+1}/{len(img_paths)}]"
        autoset = "on" if (scalenet is not None and bool(state.get("scalenet_autoset", False)) and not bool(state.get("manual_crop_override", False))) else "off"
        msg = (
            f"{prefix} | crop={int(crop_side_used)}px thr={thr:.2f} | scalenet_autoset={autoset} "
            f"| n/p or ←/→ (a/d) prev/next | s toggle autoset | r random c clear w save"
        )
        cv2.putText(vis, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(win, vis)

        # ROI debug window
        crop = pred["crop"]
        prob_roi = pred["prob_roi"]
        mask_roi = (prob_roi > thr).astype(np.uint8)
        roi_rgb = np.array(TF.to_pil_image(crop["roi"]))
        roi_bgr = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2BGR)
        roi_vis = overlay_mask(roi_bgr, mask_roi, color=(255, 0, 0), alpha=0.35)
        pr = crop.get("point_xy_roi")
        if pr is not None:
            draw_point(roi_vis, (int(pr[0].item()), int(pr[1].item())), color=(0, 0, 255), radius=4)
        cv2.imshow(win + "_roi", roi_vis)

    def on_mouse(event, mx, my, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["x"], state["y"] = int(mx), int(my)
            if scalenet is not None:
                if bool(state.get("scalenet_autoset", False)) and not bool(state.get("manual_crop_override", False)):
                    sug = suggest_crop_side(img_pil, (int(mx), int(my)))
                    if sug is not None:
                        state["programmatic_trackbar"] = True
                        cv2.setTrackbarPos("crop_side", win, int(np.clip(int(sug), 64, 2048)))
                        state["programmatic_trackbar"] = False
            state["dirty"] = True
            render()

    cv2.setMouseCallback(win, on_mouse)
    render()

    while True:
        key = cv2.waitKeyEx(30)
        # Trackbar changes don't generate key events; re-render opportunistically when "dirty".
        if state["x"] is not None:
            if state["dirty"] and (time() - float(state["last_render_s"])) > 0.05:
                state["dirty"] = False
                state["last_render_s"] = time()
                render()

        if key == -1:
            continue

        key_low = key & 0xFF
        if key_low in (27, ord("q"), ord("Q")):
            break
        if key_low in (ord("s"), ord("S")):
            state["scalenet_autoset"] = not bool(state.get("scalenet_autoset", False))
            if bool(state["scalenet_autoset"]):
                state["manual_crop_override"] = False
            state["dirty"] = True
            continue

        is_left = key in (2424832, 65361)
        is_right = key in (2555904, 65363)
        if (key_low in (ord("n"), ord("N"), ord("d"), ord("D")) or is_right) and len(img_paths) > 1:
            cur_idx = (cur_idx + 1) % len(img_paths)
            img_path = img_paths[cur_idx]
            img_pil, img_bgr, (h, w) = load_image(img_path)
            state["x"] = None
            state["y"] = None
            state["last"] = None
            state["dirty"] = False
            state["manual_crop_override"] = False
            render()
            continue
        if (key_low in (ord("p"), ord("P"), ord("a"), ord("A")) or is_left) and len(img_paths) > 1:
            cur_idx = (cur_idx - 1) % len(img_paths)
            img_path = img_paths[cur_idx]
            img_pil, img_bgr, (h, w) = load_image(img_path)
            state["x"] = None
            state["y"] = None
            state["last"] = None
            state["dirty"] = False
            state["manual_crop_override"] = False
            render()
            continue
        if key_low in (ord("r"), ord("R")) and len(img_paths) > 1:
            cur_idx = rng.randrange(len(img_paths))
            img_path = img_paths[cur_idx]
            img_pil, img_bgr, (h, w) = load_image(img_path)
            state["x"] = None
            state["y"] = None
            state["last"] = None
            state["dirty"] = False
            state["manual_crop_override"] = False
            render()
            continue
        if key_low in (ord("w"), ord("W")):
            pred = state.get("last")
            if pred is None:
                continue
            idx = int(state["save_idx"])
            state["save_idx"] = idx + 1
            mask = (pred["mask_full"] * 255).astype(np.uint8)
            stem = img_path.stem
            x = int(state["x"])
            y = int(state["y"])
            cv2.imwrite(str(out_dir / f"{stem}_{idx:03d}_x{x}_y{y}_mask.png"), mask)
            # Save overlay as currently rendered
            overlay = overlay_mask(img_bgr, pred["mask_full"], color=(255, 0, 0), alpha=0.35)
            if pred["box_full"] != (0, 0, 0, 0):
                draw_box(overlay, pred["box_full"], color=(255, 0, 0), thickness=2)
            draw_point(overlay, (x, y), color=(0, 0, 255), radius=4)
            cv2.imwrite(str(out_dir / f"{stem}_{idx:03d}_x{x}_y{y}_overlay.png"), overlay)
            (out_dir / f"{stem}_{idx:03d}_x{x}_y{y}_pred.json").write_text(
                json.dumps(
                    {
                        "image": str(img_path),
                        "point_xy": [x, y],
                        "pred_box_xyxy": list(map(int, pred["box_full"])),
                        "pred_contours": pred["polys_full"],
                    },
                    indent=2,
                )
            )
            print(f"Wrote {out_dir}/{stem}_{idx:03d}_x{x}_y{y}_overlay.png + mask + pred.json")
        if key_low in (ord("c"), ord("C")):
            state["x"] = None
            state["y"] = None
            state["last"] = None
            state["dirty"] = False
            state["manual_crop_override"] = False
            render()
            continue

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
