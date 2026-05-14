from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F
from torch.amp import autocast


def dice_loss_from_logits(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # Compute in fp32 for numerical stability under AMP and large ROI sizes.
    logits_f = logits.float()
    targets_f = targets.float()
    probs = torch.sigmoid(logits_f)
    num = 2.0 * (probs * targets_f).sum(dim=(1, 2, 3))
    den = (probs + targets_f).sum(dim=(1, 2, 3))
    return 1.0 - (num + eps) / (den + eps)


def bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # Compute in fp32 to avoid threshold-like collapse when probabilities sit near 0.5 under AMP.
    logits_f = logits.float()
    targets_f = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none").mean(dim=(1, 2, 3))
    d = dice_loss_from_logits(logits_f, targets_f)
    return (bce + d).mean()


def soft_edge_map(x: torch.Tensor) -> torch.Tensor:
    """
    Differentiable-ish edge magnitude via morphological gradient.
    x: (B,1,H,W) in [0,1] (or logits passed through sigmoid before calling).
    """
    maxp = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)
    minp = -F.max_pool2d(-x, kernel_size=3, stride=1, padding=1)
    return (maxp - minp).clamp(0.0, 1.0)


@dataclass
class LossWeights:
    mask: float = 1.0
    edge: float = 0.25
    box: float = 0.25


def compute_losses(
    outputs: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    weights: LossWeights | None = None,
) -> Dict[str, torch.Tensor]:
    w = weights or LossWeights()
    logits = outputs["mask_logits"]
    gt_mask = targets["mask"]
    loss_mask = bce_dice_loss(logits, gt_mask)

    probs = torch.sigmoid(logits.float())
    pred_edge = soft_edge_map(probs)
    gt_edge = soft_edge_map(gt_mask.float())
    # BCE on probabilities is unsafe under AMP autocast; compute in fp32 explicitly.
    with autocast(device_type=str(logits.device.type), enabled=False):
        loss_edge = F.binary_cross_entropy(pred_edge.float(), gt_edge.float())

    loss_box = torch.tensor(0.0, device=logits.device)
    if "box_cxcywh" in outputs and "gt_box_cxcywh" in targets:
        loss_box = F.smooth_l1_loss(outputs["box_cxcywh"].float(), targets["gt_box_cxcywh"].float())

    total = w.mask * loss_mask + w.edge * loss_edge + w.box * loss_box
    return {
        "total": total,
        "mask": loss_mask.detach(),
        "edge": loss_edge.detach(),
        "box": loss_box.detach(),
    }
