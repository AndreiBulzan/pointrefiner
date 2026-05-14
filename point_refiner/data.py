from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


def xywh_to_xyxy(b: Union[List[float], Tuple[float, float, float, float]]) -> np.ndarray:
    x, y, w, h = map(float, b)
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def clamp_xyxy(box: np.ndarray, w: int, h: int, min_size: float = 2.0) -> np.ndarray:
    x1, y1, x2, y2 = box.astype(np.float32)
    x1 = float(np.clip(x1, 0, max(0, w - 1)))
    y1 = float(np.clip(y1, 0, max(0, h - 1)))
    x2 = float(np.clip(x2, 0, max(0, w - 1)))
    y2 = float(np.clip(y2, 0, max(0, h - 1)))
    if x2 - x1 < min_size:
        x2 = min(max(0.0, w - 1.0), x1 + min_size)
    if y2 - y1 < min_size:
        y2 = min(max(0.0, h - 1.0), y1 + min_size)
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def decode_segmentation(seg, h: int, w: int) -> np.ndarray:
    """
    Returns a binary mask (H,W) uint8 for COCO/LVIS `segmentation`.
    Supports polygons (list) and RLE (dict).
    """
    if seg is None:
        return np.zeros((h, w), dtype=np.uint8)
    if isinstance(seg, list):
        rles = mask_utils.frPyObjects(seg, h, w)
        rle = mask_utils.merge(rles)
        m = mask_utils.decode(rle)
    elif isinstance(seg, dict):
        m = mask_utils.decode(seg)
    else:
        raise TypeError(f"Unknown segmentation type: {type(seg)}")

    if m.ndim == 3:
        m = m[..., 0]
    return (m > 0).astype(np.uint8)


def _image_basename(image_info: dict) -> str:
    file_name = image_info.get("file_name")
    if file_name:
        return str(file_name)

    coco_url = image_info.get("coco_url") or image_info.get("flickr_url")
    if coco_url:
        return str(coco_url).rstrip("/").split("/")[-1]

    img_id = int(image_info.get("id", 0))
    return f"{img_id:012d}.jpg"


def resolve_image_path(images_dir: Path, image_info: dict) -> Path:
    """
    Resolve an image path given a base images directory and LVIS/COCO image info.

    Supports either:
      - images_dir == .../images/train2017 (or val2017)
      - images_dir == .../images (contains train2017/val2017 subfolders)
    """
    base = _image_basename(image_info)
    p = images_dir / base
    if p.exists():
        return p

    coco_url = image_info.get("coco_url") or ""
    split = None
    for candidate in ("train2017", "val2017", "test2017"):
        if f"/{candidate}/" in str(coco_url):
            split = candidate
            break

    if split is not None:
        p2 = images_dir / split / base
        if p2.exists():
            return p2
        p3 = images_dir.parent / split / base
        if p3.exists():
            return p3

    p4 = images_dir.parent / base
    if p4.exists():
        return p4

    raise FileNotFoundError(
        f"Could not resolve image path for id={image_info.get('id')} basename={base} under {images_dir}"
    )


def _sample_point_inside_mask(mask: np.ndarray, bbox_xyxy: np.ndarray, max_tries: int = 64) -> Tuple[int, int]:
    h, w = mask.shape
    x1, y1, x2, y2 = bbox_xyxy.astype(np.float32)
    x1i = int(np.clip(math.floor(x1), 0, max(0, w - 1)))
    y1i = int(np.clip(math.floor(y1), 0, max(0, h - 1)))
    x2i = int(np.clip(math.ceil(x2), 0, w))
    y2i = int(np.clip(math.ceil(y2), 0, h))
    x2i = max(x2i, x1i + 1)
    y2i = max(y2i, y1i + 1)

    for _ in range(max_tries):
        x = random.randint(x1i, x2i - 1)
        y = random.randint(y1i, y2i - 1)
        if mask[y, x] > 0:
            return x, y

    roi = mask[y1i:y2i, x1i:x2i]
    ys, xs = np.where(roi > 0)
    if len(xs) > 0:
        j = random.randrange(len(xs))
        return int(xs[j] + x1i), int(ys[j] + y1i)

    cx = int(np.clip((x1i + x2i) // 2, 0, max(0, w - 1)))
    cy = int(np.clip((y1i + y2i) // 2, 0, max(0, h - 1)))
    return cx, cy


def sample_point_inside_mask(mask: np.ndarray, bbox_xyxy: np.ndarray, max_tries: int = 64) -> Tuple[int, int]:
    """
    Public wrapper for point sampling inside a binary mask.

    Returns (x, y) integer pixel coordinates.
    """
    return _sample_point_inside_mask(mask=mask, bbox_xyxy=bbox_xyxy, max_tries=max_tries)


_GRID_CACHE: dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}


def _coord_grid(roi_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    cached = _GRID_CACHE.get(int(roi_size))
    if cached is not None:
        return cached
    coords = torch.arange(roi_size, dtype=torch.float32) + 0.5
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    _GRID_CACHE[int(roi_size)] = (xx, yy)
    return xx, yy


def _gaussian_heatmap(
    roi_size: int, x: float, y: float, sigma: float = 10.0, device: torch.device | None = None
) -> torch.Tensor:
    xx, yy = _coord_grid(roi_size)
    if device is not None and xx.device != device:
        xx = xx.to(device)
        yy = yy.to(device)
    g = torch.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma * sigma))
    return g


def crop_resize_point(
    image: Image.Image,
    mask: np.ndarray | None,
    point_xy: Tuple[int, int],
    gt_box_xyxy: np.ndarray,
    roi_size: int,
    crop_side: float,
    center_xy: Optional[Tuple[float, float]] = None,
    heatmap_sigma: float = 10.0,
) -> Dict[str, torch.Tensor]:
    """
    Crop a square ROI around a chosen center with side `crop_side` (in original pixels),
    resize to `roi_size`, and build conditioning maps from the point.

    Returns:
      roi: (3,S,S) float in [0,1]
      cond: (3,S,S) float [heat, dx, dy]
      mask: (1,S,S) float {0,1}
      gt_box_xyxy: (4,) float normalized in ROI coords
      gt_box_cxcywh: (4,) float normalized in ROI coords
    """
    px, py = point_xy
    if center_xy is None:
        cx, cy = float(px), float(py)
    else:
        cx, cy = map(float, center_xy)

    crop_side_px = int(round(max(2.0, float(crop_side))))
    left = int(round(cx - crop_side_px / 2.0))
    top = int(round(cy - crop_side_px / 2.0))
    right = left + crop_side_px
    bottom = top + crop_side_px

    roi_img = image.crop((left, top, right, bottom)).resize((roi_size, roi_size), Image.BILINEAR)

    roi_t = TF.to_tensor(roi_img)
    if mask is not None:
        mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
        roi_mask_img = mask_img.crop((left, top, right, bottom)).resize((roi_size, roi_size), Image.NEAREST)
        roi_mask = (torch.from_numpy(np.array(roi_mask_img)) > 0).float().unsqueeze(0)
    else:
        roi_mask = torch.zeros((1, roi_size, roi_size), dtype=torch.float32)

    scale = float(roi_size) / float(crop_side_px)
    px_roi = (float(px) - float(left)) * scale
    py_roi = (float(py) - float(top)) * scale

    heat = _gaussian_heatmap(roi_size, px_roi + 0.5, py_roi + 0.5, sigma=heatmap_sigma)
    xx, yy = _coord_grid(roi_size)
    dx = (xx - (px_roi + 0.5)) / float(roi_size)
    dy = (yy - (py_roi + 0.5)) / float(roi_size)
    cond = torch.stack([heat, dx, dy], dim=0)

    x1, y1, x2, y2 = gt_box_xyxy.astype(np.float32)
    x1n = float((x1 - float(left)) / float(crop_side_px))
    y1n = float((y1 - float(top)) / float(crop_side_px))
    x2n = float((x2 - float(left)) / float(crop_side_px))
    y2n = float((y2 - float(top)) / float(crop_side_px))
    gt_box_n = torch.tensor([x1n, y1n, x2n, y2n], dtype=torch.float32).clamp(0.0, 1.0)

    # xyxy -> cxcywh
    gx1, gy1, gx2, gy2 = gt_box_n.tolist()
    gcx = 0.5 * (gx1 + gx2)
    gcy = 0.5 * (gy1 + gy2)
    gw = max(1e-6, gx2 - gx1)
    gh = max(1e-6, gy2 - gy1)
    gt_cxcywh = torch.tensor([gcx, gcy, gw, gh], dtype=torch.float32).clamp(0.0, 1.0)

    return {
        "roi": roi_t,
        "cond": cond,
        "mask": roi_mask,
        "gt_box_xyxy": gt_box_n,
        "gt_box_cxcywh": gt_cxcywh,
        "meta": torch.tensor([float(left), float(top), float(crop_side_px)], dtype=torch.float32),
        "point_xy": torch.tensor([float(px), float(py)], dtype=torch.float32),
        "point_xy_roi": torch.tensor([float(px_roi), float(py_roi)], dtype=torch.float32),
    }


@dataclass
class PointCropConfig:
    roi_size: int = 256
    heatmap_sigma: float = 10.0

    # Crop sampling policies.
    # Default behavior is GT-relative crop (via scale_min/scale_max), optionally mixed with
    # global crops (full-image fraction). Fixed crops are GT-free and help match inference.
    fixed_crop_prob: float = 0.0
    fixed_crop_sides: Tuple[int, ...] = (512,)

    global_crop_prob: float = 0.08
    global_crop_min: float = 0.55
    global_crop_max: float = 1.05

    scale_min: float = 1.4
    scale_max: float = 3.0
    min_crop_side: int = 128
    max_crop_side: int = 1024
    center_jitter: float = 0.20

    # Training-time crop selection strategies (advanced).
    # - "legacy": random mix of (fixed/global/gt-relative) as defined above.
    # - "gt_bin": choose a bin from fixed_crop_sides that covers the GT box around the (jittered) crop center.
    # - "scalenet_bin": choose a bin from a ScaleNet prediction (GT-free at inference; GT only for ScaleNet supervision).
    # - "mix_gt_scalenet": choose between gt_bin and scalenet_bin with probability gt_bin_prob.
    crop_strategy: str = "legacy"  # legacy | gt_bin | scalenet_bin | mix_gt_scalenet
    bin_margin: float = 1.10
    gt_bin_prob: float = 1.0

    scalenet_ckpt: str = ""
    scalenet_ctx_roi_size: int = 0  # 0 = use ckpt
    scalenet_ctx_crop_mode: str = ""  # "" = use ckpt, else fixed|image_frac
    scalenet_ctx_crop_side: int = 0
    scalenet_ctx_crop_frac: float = 0.0
    scalenet_heatmap_sigma: float = 0.0

    # Training/inference alignment knobs (kept opt-in for backwards compatibility).
    # - bin_recompute_after_jitter: when using GT-derived bins with a jittered crop center, recompute the bin
    #   based on the jittered center to avoid truncating the GT object in the ROI.
    # - scalenet_center_jitter: whether to jitter the crop center when using ScaleNet-selected bins.
    bin_recompute_after_jitter: bool = False
    scalenet_center_jitter: bool = True


class LvisPointRefinerDataset(Dataset):
    """
    LVIS/COCO-style instance segmentation dataset -> synthetic (point -> mask/box) pairs.

    Each sample:
      - picks an instance
      - samples a random point inside its GT mask
      - builds a square ROI around that point at a random scale
      - returns ROI image + point conditioning maps + ROI mask + ROI-normalized GT box
    """

    def __init__(
        self,
        images_dir: Union[str, Path],
        annotations_file: Union[str, Path],
        crop_cfg: PointCropConfig | None = None,
        image_ids: Optional[List[int]] = None,
        min_box_size: int = 10,
        max_objects_per_image: int = 50,
        augment: bool = True,
    ) -> None:
        super().__init__()
        self.images_dir = Path(images_dir)
        self.annotations_file = Path(annotations_file)
        self.crop_cfg = crop_cfg or PointCropConfig()
        self.min_box_size = int(min_box_size)
        self.max_objects_per_image = int(max_objects_per_image)
        self.augment = bool(augment)
        self._scalenet = None
        self._scalenet_bins: Tuple[int, ...] = ()
        self._scalenet_ctx_roi_size = 0
        self._scalenet_ctx_crop_mode = ""
        self._scalenet_ctx_crop_side = 0
        self._scalenet_ctx_crop_frac = 0.0
        self._scalenet_heatmap_sigma = 0.0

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
            if bw < self.min_box_size or bh < self.min_box_size:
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
                self.samples.append((img_id, obj_idx))

        print(f"LVIS-point samples: {len(self.samples):,} from {len(set(i for i, _ in self.samples)):,} images")

    def _required_square_side_for_box(self, center_xy: Tuple[float, float], box_xyxy: np.ndarray, margin: float) -> float:
        cx, cy = map(float, center_xy)
        x1, y1, x2, y2 = map(float, box_xyxy.tolist())
        left = cx - x1
        right = x2 - cx
        top = cy - y1
        bottom = y2 - cy
        r = max(left, right, top, bottom, 1.0)
        return float(2.0 * r * float(margin))

    def _covering_bin(self, required_side: float, bins: Tuple[int, ...]) -> int:
        if not bins:
            return int(max(2.0, required_side))
        v = float(required_side)
        for b in sorted(set(int(x) for x in bins)):
            if v <= float(b):
                return int(b)
        return int(max(int(x) for x in bins))

    def _ensure_scalenet(self) -> None:
        if self._scalenet is not None:
            return
        cfg = self.crop_cfg
        if not cfg.scalenet_ckpt:
            raise RuntimeError("ScaleNet is required for crop_strategy=scalenet_bin/mix_gt_scalenet but scalenet_ckpt is empty.")

        from point_refiner.scalenet import build_scalenet

        ckpt = torch.load(cfg.scalenet_ckpt, map_location="cpu")
        args = ckpt.get("args", {}) or {}
        bins = ckpt.get("bins") or []
        bins = [int(b) for b in bins] if bins else [int(x.strip()) for x in str(args.get("bins", "")).split(",") if x.strip()]
        if not bins:
            bins = [256, 384, 512, 768, 1024]
        bins = sorted(set(int(b) for b in bins))
        cfg_bins = sorted(set(int(s) for s in cfg.fixed_crop_sides)) if cfg.fixed_crop_sides else []
        if cfg_bins and set(cfg_bins) != set(bins):
            raise RuntimeError(
                f"ScaleNet bins {bins} do not match fixed_crop_sides {cfg_bins}. "
                "Use the same bin list for both."
            )

        variant = str(args.get("variant", "tiny"))
        model, _ = build_scalenet(variant=variant, num_classes=len(bins))
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()
        self._scalenet = model
        self._scalenet_bins = tuple(bins)

        self._scalenet_ctx_roi_size = int(cfg.scalenet_ctx_roi_size or args.get("ctx_roi_size", 128))
        self._scalenet_ctx_crop_mode = str(cfg.scalenet_ctx_crop_mode or args.get("ctx_crop_mode", "image_frac"))
        self._scalenet_ctx_crop_side = int(cfg.scalenet_ctx_crop_side or args.get("ctx_crop_side", 1024))
        self._scalenet_ctx_crop_frac = float(cfg.scalenet_ctx_crop_frac or args.get("ctx_crop_frac", 1.0))
        self._scalenet_heatmap_sigma = float(cfg.scalenet_heatmap_sigma or args.get("heatmap_sigma", cfg.heatmap_sigma))

    @torch.no_grad()
    def _predict_bin_crop_side(self, image: Image.Image, point_xy: Tuple[int, int]) -> int:
        self._ensure_scalenet()
        assert self._scalenet is not None
        bins = self._scalenet_bins
        cfg = self.crop_cfg

        w, h = image.size
        if self._scalenet_ctx_crop_mode == "fixed":
            ctx_side = int(self._scalenet_ctx_crop_side)
        else:
            ctx_side = int(max(2, round(float(self._scalenet_ctx_crop_frac) * float(max(w, h)))))
        ctx_side = int(np.clip(ctx_side, cfg.min_crop_side, max(cfg.max_crop_side, ctx_side)))

        x, y = point_xy
        dummy_box = np.array([x, y, x + 1, y + 1], dtype=np.float32)
        crop = crop_resize_point(
            image=image,
            mask=None,
            point_xy=(x, y),
            gt_box_xyxy=dummy_box,
            roi_size=int(self._scalenet_ctx_roi_size),
            crop_side=float(ctx_side),
            center_xy=(float(x), float(y)),
            heatmap_sigma=float(self._scalenet_heatmap_sigma),
        )
        roi = TF.normalize(crop["roi"], mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).unsqueeze(0)
        cond = crop["cond"].unsqueeze(0)
        logits = self._scalenet(roi, cond)["logits"]
        idx = int(logits.argmax(dim=1).item())
        idx = int(np.clip(idx, 0, max(0, len(bins) - 1)))
        return int(bins[idx])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_id, obj_idx = self.samples[idx]
        image_info = self.images[img_id]
        img_path = resolve_image_path(self.images_dir, image_info)
        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        ann = self.anns_by_img[img_id][obj_idx]
        gt_box_xyxy = clamp_xyxy(xywh_to_xyxy(ann["bbox"]), w, h)
        gt_mask = decode_segmentation(ann["segmentation"], h, w)

        if self.augment and random.random() < 0.5:
            image = TF.hflip(image)
            gt_mask = np.ascontiguousarray(gt_mask[:, ::-1])
            gt_box_xyxy = np.array([w - gt_box_xyxy[2], gt_box_xyxy[1], w - gt_box_xyxy[0], gt_box_xyxy[3]], dtype=np.float32)

        if self.augment and random.random() < 0.6:
            image = TF.adjust_brightness(image, 0.8 + 0.4 * random.random())
            image = TF.adjust_contrast(image, 0.8 + 0.4 * random.random())
            image = TF.adjust_saturation(image, 0.8 + 0.4 * random.random())

        point_xy = _sample_point_inside_mask(gt_mask, gt_box_xyxy)

        bw = float(max(1.0, gt_box_xyxy[2] - gt_box_xyxy[0]))
        bh = float(max(1.0, gt_box_xyxy[3] - gt_box_xyxy[1]))
        base = max(bw, bh)

        cfg = self.crop_cfg
        strategy = str(cfg.crop_strategy or "legacy")

        # Default crop center is the click (augmentation may jitter this later).
        cx = float(point_xy[0])
        cy = float(point_xy[1])

        if strategy == "legacy":
            r = random.random()
            fixed_prob = float(max(0.0, cfg.fixed_crop_prob))
            global_prob = float(max(0.0, cfg.global_crop_prob))
            if cfg.fixed_crop_sides and r < fixed_prob:
                crop_side = float(random.choice(tuple(int(s) for s in cfg.fixed_crop_sides)))
            elif r < fixed_prob + global_prob:
                frac = random.uniform(float(cfg.global_crop_min), float(cfg.global_crop_max))
                crop_side = float(max(w, h)) * float(frac)
            else:
                crop_side = base * random.uniform(float(cfg.scale_min), float(cfg.scale_max))

            crop_side = float(np.clip(crop_side, cfg.min_crop_side, cfg.max_crop_side))
            jitter = float(cfg.center_jitter) * crop_side
            cx = float(point_xy[0]) + random.uniform(-jitter, jitter)
            cy = float(point_xy[1]) + random.uniform(-jitter, jitter)

        else:
            # Choose crop_side as a discrete bin (teacher-forcing / learned).
            bins = tuple(int(s) for s in cfg.fixed_crop_sides) if cfg.fixed_crop_sides else (256, 384, 512, 768, 1024)
            # Teacher-forcing bin derived from GT extent around the click.
            gt_bin_side_click = float(
                self._covering_bin(
                    self._required_square_side_for_box((float(point_xy[0]), float(point_xy[1])), gt_box_xyxy, margin=float(cfg.bin_margin)),
                    bins=bins,
                )
            )
            gt_bin_side_click = float(np.clip(gt_bin_side_click, cfg.min_crop_side, cfg.max_crop_side))

            # Decide which bin source to use.
            if strategy == "gt_bin":
                use_gt_bin = True
            elif strategy == "scalenet_bin":
                use_gt_bin = False
            elif strategy == "mix_gt_scalenet":
                use_gt_bin = random.random() < float(np.clip(cfg.gt_bin_prob, 0.0, 1.0))
            else:
                raise ValueError(f"Unknown crop_strategy: {strategy}")

            if use_gt_bin:
                if bool(cfg.bin_recompute_after_jitter):
                    # Jitter the crop center and then recompute the GT-guided bin for that center so the
                    # object stays fully inside the crop even when off-center (reduces paper-eval drop).
                    jitter = float(cfg.center_jitter) * gt_bin_side_click
                    cx = float(point_xy[0]) + random.uniform(-jitter, jitter)
                    cy = float(point_xy[1]) + random.uniform(-jitter, jitter)
                    required_side = self._required_square_side_for_box((cx, cy), gt_box_xyxy, margin=float(cfg.bin_margin))
                    crop_side = float(self._covering_bin(required_side, bins=bins))
                else:
                    crop_side = gt_bin_side_click
                    jitter = float(cfg.center_jitter) * crop_side
                    cx = float(point_xy[0]) + random.uniform(-jitter, jitter)
                    cy = float(point_xy[1]) + random.uniform(-jitter, jitter)
            else:
                crop_side = float(self._predict_bin_crop_side(image, point_xy))
                if bool(cfg.scalenet_center_jitter):
                    jitter = float(cfg.center_jitter) * crop_side
                    cx = float(point_xy[0]) + random.uniform(-jitter, jitter)
                    cy = float(point_xy[1]) + random.uniform(-jitter, jitter)
                else:
                    cx = float(point_xy[0])
                    cy = float(point_xy[1])

            crop_side = float(np.clip(crop_side, cfg.min_crop_side, cfg.max_crop_side))

        out = crop_resize_point(
            image=image,
            mask=gt_mask,
            point_xy=point_xy,
            gt_box_xyxy=gt_box_xyxy,
            roi_size=cfg.roi_size,
            crop_side=crop_side,
            center_xy=(cx, cy),
            heatmap_sigma=cfg.heatmap_sigma,
        )

        # Normalize ROI image (ImageNet) for stability.
        out["roi"] = TF.normalize(out["roi"], mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        return out


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    keys = batch[0].keys()
    for k in keys:
        out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out
