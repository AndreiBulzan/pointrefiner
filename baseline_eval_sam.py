#!/usr/bin/env python3
from __future__ import annotations

"""
Baseline evaluator for SAM-family point-prompted segmentation under the same protocol as `paper_eval.py`.

Key features:
- Evaluates on LVIS/COCO-style JSON annotations (instance masks).
- Uses a pre-generated click list (`paper_results/make_click_list.py`) for reproducibility.
- Caches per-image embeddings for SAM-like predictors (set_image once per image, many clicks).
- Outputs a JSON summary compatible with `paper_eval.py` style fields.

This script intentionally does not download any checkpoints; it expects local paths.
"""

import argparse
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Avoid Intel OpenMP shared-memory usage on restricted systems.
os.environ.setdefault("KMP_USE_SHM", "FALSE")

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from point_refiner.data import decode_segmentation, resolve_image_path, xywh_to_xyxy
from point_refiner.metrics import box_iou_xyxy, mask_to_box_xyxy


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


def _load_click_list(path: Path) -> List[dict]:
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
        return items
    data = json.loads(path.read_text())
    items = data.get("items", data)
    if not isinstance(items, list):
        raise ValueError("click-list JSON must be a list or have an 'items' list")
    return items


def _iter_click_pairs(items: List[dict]) -> Iterable[Tuple[int, int]]:
    for it in items:
        yield int(it["image_id"]), int(it["ann_idx"])


def _iou(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_u8 = (pred > 0).astype(np.uint8)
    gt_u8 = (gt > 0).astype(np.uint8)
    inter = float((pred_u8 & gt_u8).sum())
    union = float(pred_u8.sum() + gt_u8.sum() - inter)
    return float(inter / (union + 1e-6))


def _tight_box(mask: np.ndarray) -> Tuple[int, int, int, int]:
    return mask_to_box_xyxy((mask > 0).astype(np.uint8))


@dataclass
class Timing:
    encoder_sec: float = 0.0
    decoder_sec: float = 0.0


class SamLikePredictor:
    """
    Minimal adapter interface across SAM-family predictors.
    """

    def set_image(self, image_rgb_u8: np.ndarray) -> float:
        raise NotImplementedError

    def predict_one(self, x: int, y: int) -> Tuple[np.ndarray, float]:
        """
        Returns (mask_u8, decoder_time_sec) where mask_u8 is HxW uint8 {0,1}.
        """
        raise NotImplementedError

    def param_count(self) -> int:
        return 0


class Sam1Predictor(SamLikePredictor):
    def __init__(self, backend: str, model_type: str, ckpt: str, device: str, repo: str = ""):
        backend = str(backend)
        if repo:
            repo_p = str(Path(repo).resolve())
            if repo_p not in os.sys.path:
                os.sys.path.insert(0, repo_p)

        try:
            if backend == "segment_anything":
                from segment_anything import SamPredictor, sam_model_registry  # type: ignore
            elif backend == "mobile_sam":
                from mobile_sam import SamPredictor, sam_model_registry  # type: ignore
            elif backend == "edge_sam":
                from edge_sam import SamPredictor, sam_model_registry  # type: ignore
            else:
                raise ValueError(f"Unknown SAM1 backend: {backend}")
        except Exception as e:
            raise RuntimeError(
                f"Could not import SAM backend '{backend}'. Provide --sam1-repo pointing to the repo or install it in the environment."
            ) from e

        if model_type not in sam_model_registry:
            raise ValueError(f"Unknown model_type '{model_type}' for backend '{backend}'. Available: {sorted(sam_model_registry.keys())}")
        sam = sam_model_registry[model_type](checkpoint=str(ckpt))
        sam.to(device=device)
        self._model = sam
        self.predictor = SamPredictor(sam)

    def set_image(self, image_rgb_u8: np.ndarray) -> float:
        t0 = time.perf_counter()
        self.predictor.set_image(image_rgb_u8)
        return time.perf_counter() - t0

    def predict_one(self, x: int, y: int) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        try:
            masks, scores, _logits = self.predictor.predict(
                point_coords=np.array([[x, y]], dtype=np.float32),
                point_labels=np.array([1], dtype=np.int32),
                multimask_output=True,
            )
        except TypeError as e:
            # EdgeSAM uses `num_multimask_outputs` instead of `multimask_output`.
            msg = str(e)
            if "multimask_output" in msg and "num_multimask_outputs" in msg:
                masks, scores, _logits = self.predictor.predict(
                    point_coords=np.array([[x, y]], dtype=np.float32),
                    point_labels=np.array([1], dtype=np.int32),
                    num_multimask_outputs=3,
                )
            else:
                raise
        dt = time.perf_counter() - t0
        j = int(np.argmax(scores))
        m = masks[j].astype(np.uint8)
        return m, dt

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self._model.parameters()))


class Sam2Predictor(SamLikePredictor):
    def __init__(self, model_cfg: str, ckpt: str, device: str, repo: str = ""):
        try:
            if repo:
                repo_p = str(Path(repo).resolve())
                if repo_p not in os.sys.path:
                    os.sys.path.insert(0, repo_p)
            from sam2.build_sam import build_sam2  # type: ignore
            from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "sam2 is not installed. Provide --sam2-repo pointing to a local clone, or install it (clone https://github.com/facebookresearch/sam2 and `pip install -e .`)."
            ) from e

        model = build_sam2(model_cfg, ckpt, device=device)
        self._model = model
        self.predictor = SAM2ImagePredictor(model)

    def set_image(self, image_rgb_u8: np.ndarray) -> float:
        t0 = time.perf_counter()
        self.predictor.set_image(image_rgb_u8)
        return time.perf_counter() - t0

    def predict_one(self, x: int, y: int) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        masks, scores, _logits = self.predictor.predict(
            point_coords=np.array([[x, y]], dtype=np.float32),
            point_labels=np.array([1], dtype=np.int32),
            multimask_output=True,
        )
        dt = time.perf_counter() - t0
        j = int(np.argmax(scores))
        m = masks[j].astype(np.uint8)
        return m, dt

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self._model.parameters()))


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate SAM-family baselines on LVIS/COCO with a shared click list.")
    p.add_argument("--images-dir", type=str, required=True)
    p.add_argument("--annotations", type=str, required=True)
    p.add_argument("--click-list", type=str, required=True)
    p.add_argument("--click-policy", type=str, default="uniform", choices=["uniform", "eroded", "dt_max"])
    p.add_argument("--min-box-size", type=int, default=10)
    p.add_argument("--max-samples", type=int, default=0, help="0=all items from click list")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-json", type=str, default=None)
    p.add_argument("--save-per-instance", action="store_true")

    p.add_argument("--model", type=str, required=True, choices=["sam1", "sam2"])
    # SAM1 / MobileSAM / EdgeSAM typically share the segment_anything predictor interface.
    p.add_argument(
        "--sam1-backend",
        type=str,
        default="segment_anything",
        choices=["segment_anything", "mobile_sam", "edge_sam"],
        help="Which SAM1-style backend to use.",
    )
    p.add_argument("--sam1-model-type", type=str, default="vit_h", help="segment_anything registry key (vit_h/vit_b/...).")
    p.add_argument("--sam1-ckpt", type=str, default="")
    p.add_argument("--sam1-repo", type=str, default="", help="Optional path to a local clone (segment-anything/MobileSAM/EdgeSAM).")
    # SAM2 uses a config file plus checkpoint.
    p.add_argument("--sam2-repo", type=str, default="", help="Optional path to a local clone of facebookresearch/sam2.")
    p.add_argument("--sam2-cfg", type=str, default="")
    p.add_argument("--sam2-ckpt", type=str, default="")
    args = p.parse_args()

    rng = random.Random(int(args.seed))
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    ann_path = Path(args.annotations)
    images_dir = Path(args.images_dir)
    images, anns_by_img = _load_instances(ann_path, min_box=int(args.min_box_size))
    click_items = _load_click_list(Path(args.click_list))
    pairs = list(_iter_click_pairs(click_items))
    if args.max_samples and int(args.max_samples) > 0:
        pairs = pairs[: int(args.max_samples)]

    # Group by image for embedding caching.
    img_ids_order: List[int] = []
    pairs_by_img: Dict[int, List[int]] = {}
    for img_id, ann_idx in pairs:
        if img_id not in pairs_by_img:
            pairs_by_img[img_id] = []
            img_ids_order.append(img_id)
        pairs_by_img[img_id].append(int(ann_idx))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.model == "sam1":
        if not args.sam1_ckpt:
            raise SystemExit("--sam1-ckpt is required for --model sam1")
        predictor: SamLikePredictor = Sam1Predictor(
            backend=str(args.sam1_backend),
            model_type=str(args.sam1_model_type),
            ckpt=str(args.sam1_ckpt),
            device=str(device),
            repo=str(args.sam1_repo or ""),
        )
        model_tag = f"{args.sam1_backend}:{args.sam1_model_type}"
    else:
        if not args.sam2_cfg or not args.sam2_ckpt:
            raise SystemExit("--sam2-cfg and --sam2-ckpt are required for --model sam2")
        cfg = str(args.sam2_cfg)
        if args.sam2_repo and not Path(cfg).exists():
            cand = Path(args.sam2_repo) / cfg
            if cand.exists():
                cfg = str(cand)
        predictor = Sam2Predictor(model_cfg=str(cfg), ckpt=str(args.sam2_ckpt), device=str(device), repo=str(args.sam2_repo or ""))
        model_tag = "sam2"

    # Build a quick lookup from (img_id, ann_idx) -> click coords.
    click_map: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for it in click_items:
        img_id = int(it["image_id"])
        ann_idx = int(it["ann_idx"])
        key = f"click_{args.click_policy}"
        if key not in it:
            continue
        x, y = map(int, it[key])
        click_map[(img_id, ann_idx)] = (x, y)

    success_t = [0.5, 0.75, 0.9]
    succ_counts = {t: 0 for t in success_t}
    iou_sum = 0.0
    box_iou_sum = 0.0
    n = 0
    per_iou: List[float] = []
    per_box_iou: List[float] = []

    timing = Timing()
    t0 = time.perf_counter()
    pbar = tqdm(total=len(pairs), desc="Eval", dynamic_ncols=True)

    for img_id in img_ids_order:
        ann_indices = pairs_by_img.get(int(img_id)) or []
        image_info = images.get(int(img_id))
        anns = anns_by_img.get(int(img_id)) or []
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
        img_rgb = np.array(img_pil, dtype=np.uint8)

        # Encoder step once per image.
        enc_dt = predictor.set_image(img_rgb)
        timing.encoder_sec += float(enc_dt)

        for ann_idx in ann_indices:
            if ann_idx < 0 or ann_idx >= len(anns):
                pbar.update(1)
                continue
            ann = anns[int(ann_idx)]

            gt_mask = decode_segmentation(ann.get("segmentation"), h, w)
            if int(gt_mask.sum()) == 0:
                pbar.update(1)
                continue

            xy = click_map.get((int(img_id), int(ann_idx)))
            if xy is None:
                # Click list may contain fewer items; skip.
                pbar.update(1)
                continue
            x, y = xy

            pred_mask_u8, dec_dt = predictor.predict_one(int(x), int(y))
            timing.decoder_sec += float(dec_dt)

            iou = _iou(pred_mask_u8, gt_mask)
            iou_sum += float(iou)
            per_iou.append(float(iou))
            for t in success_t:
                if iou >= t:
                    succ_counts[t] += 1

            pred_box = _tight_box(pred_mask_u8)
            gt_box = xywh_to_xyxy(ann.get("bbox", [0, 0, 0, 0]))
            gt_box_t = tuple(int(round(v)) for v in gt_box.tolist())
            b_iou = box_iou_xyxy(pred_box, gt_box_t) if pred_box != (0, 0, 0, 0) and gt_box_t != (0, 0, 0, 0) else 0.0
            box_iou_sum += float(b_iou)
            per_box_iou.append(float(b_iou))
            n += 1
            pbar.update(1)

    pbar.close()
    dt_total = time.perf_counter() - t0

    mean_iou = iou_sum / max(1, n)
    mean_box_iou = box_iou_sum / max(1, n)
    enc_per = timing.encoder_sec / max(1, n)  # amortized per instance
    dec_per = timing.decoder_sec / max(1, n)

    summary = {
        "samples": n,
        "mean_iou": mean_iou,
        "mean_box_iou": mean_box_iou,
        "success": {str(t): succ_counts[t] / max(1, n) for t in success_t},
        "sec_total": dt_total,
        "sec_per_sample": dt_total / max(1, n),
        "sec_encoder_total": timing.encoder_sec,
        "sec_encoder_per_sample_amortized": enc_per,
        "sec_decoder_total": timing.decoder_sec,
        "sec_decoder_per_sample": dec_per,
        "model_params": int(predictor.param_count()),
        "model_mb_fp32": float(predictor.param_count()) * 4.0 / 1e6,
        "settings": vars(args),
        "baseline": {"model": model_tag},
    }
    print(json.dumps(summary, indent=2))

    if args.out_json:
        out: Dict[str, Any] = {"summary": summary}
        if args.save_per_instance:
            out["ious"] = per_iou
            out["box_ious"] = per_box_iou
        Path(args.out_json).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
