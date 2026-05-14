from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

from point_refiner.data import crop_resize_point, decode_segmentation, resolve_image_path, xywh_to_xyxy
from point_refiner.metrics import mask_to_box_xyxy


def _sample_click_uniform(mask: np.ndarray, rng: random.Random) -> Tuple[int, int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return 0, 0
    j = rng.randrange(len(xs))
    return int(xs[j]), int(ys[j])


def _sample_click_eroded(mask: np.ndarray, rng: random.Random, iters: int = 6) -> Tuple[int, int]:
    mask_u8 = (mask > 0).astype(np.uint8)
    if iters <= 0:
        return _sample_click_uniform(mask_u8, rng)
    k = np.ones((3, 3), np.uint8)
    er = cv2.erode(mask_u8, k, iterations=int(iters))
    if int(er.sum()) == 0:
        return _sample_click_uniform(mask_u8, rng)
    return _sample_click_uniform(er, rng)


def _crop_side_from_mode(mode: str, w: int, h: int, fixed: int, frac: float) -> int:
    if mode == "fixed":
        return int(fixed)
    if mode == "image_frac":
        return int(max(2, round(float(frac) * float(max(w, h)))))
    raise ValueError(f"unknown crop mode: {mode}")


def _required_square_side_for_box(click_xy: Tuple[int, int], box_xyxy: Tuple[int, int, int, int], margin: float) -> float:
    x, y = click_xy
    x1, y1, x2, y2 = box_xyxy
    left = float(x - x1)
    right = float(x2 - x)
    top = float(y - y1)
    bottom = float(y2 - y)
    r = max(left, right, top, bottom)
    return float(max(2.0, 2.0 * r * float(margin)))


def _quantize_side(side: float, bins: List[int]) -> int:
    v = float(side)
    for i, b in enumerate(bins):
        if v <= float(b):
            return int(i)
    return int(len(bins) - 1)


@dataclass
class ScaleNetSampleConfig:
    ctx_roi_size: int = 128
    ctx_crop_mode: str = "image_frac"  # fixed | image_frac
    ctx_crop_side: int = 1024
    ctx_crop_frac: float = 1.0
    heatmap_sigma: float = 10.0

    # Click sampling source.
    # - "mask": sample click inside decoded GT mask (slow but matches evaluation).
    # - "bbox": sample click inside GT bbox (fast; avoids mask decoding).
    click_source: str = "mask"  # mask | bbox

    click_policy: str = "uniform"  # uniform | eroded
    erode_iters: int = 6
    click_jitter: int = 0

    # Target definition.
    # - "mask": derive tight box from decoded GT mask (slowest; tightest).
    # - "bbox": derive required crop directly from GT bbox (fast; slightly looser).
    target_from: str = "mask"  # mask | bbox
    size_margin: float = 1.10  # required side multiplier
    min_target_side: int = 128
    max_target_side: int = 2048


class LvisScaleNetDataset(Dataset):
    """
    Dataset for training ScaleNet: (context crop around click) -> crop side bucket.

    The bucket target is derived from GT geometry (mask/box) but ScaleNet input is only
    RGB + click conditioning.
    """

    def __init__(
        self,
        images_dir: Union[str, Path],
        annotations_file: Union[str, Path],
        bins: List[int],
        sample_cfg: ScaleNetSampleConfig | None = None,
        image_ids: Optional[List[int]] = None,
        min_box_size: int = 10,
        max_objects_per_image: int = 50,
        augment: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.images_dir = Path(images_dir)
        self.annotations_file = Path(annotations_file)
        self.sample_cfg = sample_cfg or ScaleNetSampleConfig()
        self.bins = [int(b) for b in bins]
        self.min_box_size = int(min_box_size)
        self.max_objects_per_image = int(max_objects_per_image)
        self.augment = bool(augment)
        self._rng = random.Random(int(seed))

        with open(self.annotations_file, "r") as f:
            data = json.load(f)

        self.images = {int(img["id"]): img for img in data["images"]}
        anns_by_img: Dict[int, List[dict]] = {}
        for ann in data["annotations"]:
            if ann.get("iscrowd", 0):
                continue
            if "bbox" not in ann or "segmentation" not in ann:
                continue
            x, y, bw, bh = ann["bbox"]
            if float(bw) < float(self.min_box_size) or float(bh) < float(self.min_box_size):
                continue
            img_id = int(ann["image_id"])
            anns_by_img.setdefault(img_id, []).append(ann)

        if image_ids is None:
            image_ids = list(anns_by_img.keys())

        self.anns_by_img = anns_by_img
        self.samples: List[Tuple[int, int]] = []
        for img_id in image_ids:
            anns = anns_by_img.get(img_id)
            if not anns:
                continue
            anns = anns[: self.max_objects_per_image]
            for obj_idx in range(len(anns)):
                self.samples.append((int(img_id), int(obj_idx)))

        print(f"LVIS-scale samples: {len(self.samples):,} from {len(set(i for i, _ in self.samples)):,} images")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_id, obj_idx = self.samples[idx]
        image_info = self.images[img_id]
        img_path = resolve_image_path(self.images_dir, image_info)
        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        ann = self.anns_by_img[img_id][obj_idx]
        cfg = self.sample_cfg

        bbox_xyxy = xywh_to_xyxy(ann["bbox"]).astype(np.float32)
        x1, y1, x2, y2 = bbox_xyxy.tolist()
        x1i = int(np.clip(math.floor(x1), 0, max(0, w - 1)))
        y1i = int(np.clip(math.floor(y1), 0, max(0, h - 1)))
        x2i = int(np.clip(math.ceil(x2), 0, w))
        y2i = int(np.clip(math.ceil(y2), 0, h))
        x2i = max(x2i, x1i + 1)
        y2i = max(y2i, y1i + 1)

        gt_mask = None
        if str(cfg.click_source) == "mask" or str(cfg.target_from) == "mask":
            gt_mask = decode_segmentation(ann["segmentation"], h, w)

        if self.augment and self._rng.random() < 0.5:
            image = TF.hflip(image)
            if gt_mask is not None:
                gt_mask = np.ascontiguousarray(gt_mask[:, ::-1])
            # Mirror bbox for bbox-based click/targets.
            x1i2 = int(max(0, w - x2i))
            x2i2 = int(min(w, w - x1i))
            x1i, x2i = x1i2, x2i2

        if self.augment and self._rng.random() < 0.6:
            image = TF.adjust_brightness(image, 0.8 + 0.4 * self._rng.random())
            image = TF.adjust_contrast(image, 0.8 + 0.4 * self._rng.random())
            image = TF.adjust_saturation(image, 0.8 + 0.4 * self._rng.random())

        if str(cfg.click_source) == "bbox":
            x = int(self._rng.randint(x1i, x2i - 1))
            y = int(self._rng.randint(y1i, y2i - 1))
        else:
            assert gt_mask is not None
            if cfg.click_policy == "uniform":
                x, y = _sample_click_uniform(gt_mask, self._rng)
            else:
                x, y = _sample_click_eroded(gt_mask, self._rng, iters=int(cfg.erode_iters))

        if cfg.click_jitter and int(cfg.click_jitter) > 0:
            j = int(cfg.click_jitter)
            x = int(np.clip(x + self._rng.randint(-j, j), 0, max(0, w - 1)))
            y = int(np.clip(y + self._rng.randint(-j, j), 0, max(0, h - 1)))

        # Target: smallest square centered at click that contains GT box (with margin).
        if str(cfg.target_from) == "bbox":
            tight_box = (int(x1i), int(y1i), int(x2i), int(y2i))
        else:
            assert gt_mask is not None
            tight_box = mask_to_box_xyxy((gt_mask > 0).astype(np.uint8))
            if tight_box == (0, 0, 0, 0):
                tight_box = (int(x1i), int(y1i), int(x2i), int(y2i))
        req = _required_square_side_for_box((x, y), tight_box, margin=float(cfg.size_margin))
        req = float(np.clip(req, float(cfg.min_target_side), float(cfg.max_target_side)))
        target = _quantize_side(req, self.bins)

        ctx_side = _crop_side_from_mode(
            cfg.ctx_crop_mode, w, h, fixed=int(cfg.ctx_crop_side), frac=float(cfg.ctx_crop_frac)
        )

        dummy_box = np.array([x, y, x + 1, y + 1], dtype=np.float32)
        crop = crop_resize_point(
            image=image,
            mask=None,
            point_xy=(x, y),
            gt_box_xyxy=dummy_box,
            roi_size=int(cfg.ctx_roi_size),
            crop_side=float(ctx_side),
            center_xy=(float(x), float(y)),
            heatmap_sigma=float(cfg.heatmap_sigma),
        )
        roi = TF.normalize(crop["roi"], mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        return {
            "roi": roi,
            "cond": crop["cond"],
            "target": torch.tensor(int(target), dtype=torch.long),
            "req_side": torch.tensor(float(req), dtype=torch.float32),
        }
