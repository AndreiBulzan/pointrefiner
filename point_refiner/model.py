from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PointRefinerConfig:
    roi_size: int = 256
    cond_channels: int = 3  # heat, dx, dy
    width_mult: float = 0.5
    num_blocks: int = 4
    use_spatial_attn: bool = False


class SpatialAttention(nn.Module):
    """
    Lightweight CBAM-style spatial attention: sigmoid(conv([avg,max])).
    Adds negligible params and can help suppress distractor regions in large-context crops.
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        k = int(kernel_size)
        if k not in (3, 5, 7):
            raise ValueError("kernel_size must be 3, 5, or 7")
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        attn = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * attn


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, se_ratio: float = 0.25):
        super().__init__()
        c = int(channels)
        r = float(se_ratio)
        if r <= 0:
            self.fc1 = None
            self.fc2 = None
            return
        hidden = max(8, int(round(c * r)))
        self.fc1 = nn.Conv2d(c, hidden, 1)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fc1 is None:
            return x
        s = x.mean(dim=(2, 3), keepdim=True)
        s = self.fc2(self.act(self.fc1(s)))
        return x * torch.sigmoid(s)


class DWConv(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.dw = nn.Conv2d(channels, channels, kernel_size, padding=padding, groups=channels, bias=False)
        self.pw = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        return self.act(x)


class ResDWConvSE(nn.Module):
    """
    Residual depthwise-separable conv with squeeze-excite.
    Used for the larger variant(s) to improve accuracy while staying lightweight.
    """

    def __init__(self, channels: int, kernel_size: int = 3, se_ratio: float = 0.25):
        super().__init__()
        padding = kernel_size // 2
        self.dw = nn.Conv2d(channels, channels, kernel_size, padding=padding, groups=channels, bias=False)
        self.pw = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        self.se = SqueezeExcite(channels, se_ratio=se_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw(x)
        y = self.pw(y)
        y = self.bn(y)
        y = self.act(y)
        y = self.se(y)
        return x + y

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


def _make_divisible(v: float, divisor: int = 8) -> int:
    return int(max(divisor, int(v + divisor / 2) // divisor * divisor))


def cxcywh_to_xyxy(box: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = box.unbind(-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


class TinyUNetPointRefiner(nn.Module):
    """
    ROI-in, (mask + box)-out point refiner.

    Inputs:
      - roi:  (B, 3, S, S) normalized RGB
      - cond: (B, Cc, S, S) point conditioning maps

    Outputs:
      - mask_logits: (B, 1, S, S)
      - box_cxcywh: (B, 4) normalized ROI coords (0..1)
      - box_xyxy: (B, 4) normalized ROI coords (0..1)
    """

    def __init__(self, cfg: PointRefinerConfig, dw_cls: type[nn.Module] = DWConv, dw_kwargs: dict | None = None):
        super().__init__()
        self.cfg = cfg
        dw_kwargs = dict(dw_kwargs or {})

        def _dw(ch: int) -> nn.Module:
            return dw_cls(int(ch), **dw_kwargs)

        c1 = _make_divisible(32 * cfg.width_mult)
        c2 = _make_divisible(48 * cfg.width_mult)
        c3 = _make_divisible(64 * cfg.width_mult)
        c4 = _make_divisible(96 * cfg.width_mult)

        self.cond = nn.Sequential(
            nn.Conv2d(3 + cfg.cond_channels, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
        )

        self.down1 = nn.Sequential(ConvBlock(c1, c2, stride=2), _dw(c2))
        self.down2 = nn.Sequential(ConvBlock(c2, c3, stride=2), _dw(c3))
        self.down3 = nn.Sequential(ConvBlock(c3, c4, stride=2), _dw(c4))

        self.mid = nn.Sequential(*[_dw(c4) for _ in range(cfg.num_blocks)])
        self.sattn = SpatialAttention(kernel_size=7) if bool(cfg.use_spatial_attn) else nn.Identity()

        self.up2 = nn.Sequential(ConvBlock(c4 + c3, c3), _dw(c3))
        self.up1 = nn.Sequential(ConvBlock(c3 + c2, c2), _dw(c2))
        self.up0 = nn.Sequential(ConvBlock(c2 + c1, c1), _dw(c1))

        self.mask_head = nn.Conv2d(c1, 1, 1)

        self.box_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c4, c4),
            nn.SiLU(inplace=True),
            nn.Linear(c4, 4),
        )

    def forward(self, roi: torch.Tensor, cond: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, _, h, w = roi.shape
        if cond.shape[-2:] != (h, w):
            raise ValueError(f"cond spatial size {cond.shape[-2:]} must match roi {(h, w)}")

        x = torch.cat([roi, cond], dim=1)
        x0 = self.cond(x)

        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x3 = self.sattn(self.mid(x3))

        u2 = F.interpolate(x3, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.up2(torch.cat([u2, x2], dim=1))

        u1 = F.interpolate(u2, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.up1(torch.cat([u1, x1], dim=1))

        u0 = F.interpolate(u1, size=x0.shape[-2:], mode="bilinear", align_corners=False)
        u0 = self.up0(torch.cat([u0, x0], dim=1))

        mask_logits = self.mask_head(u0)

        box_raw = self.box_head(x3)
        box_cxcywh = torch.sigmoid(box_raw)
        box_xyxy = cxcywh_to_xyxy(box_cxcywh).clamp(0.0, 1.0)

        return {"mask_logits": mask_logits, "box_cxcywh": box_cxcywh, "box_xyxy": box_xyxy}


def build_point_refiner(
    variant: str = "tiny",
    roi_size: int = 256,
) -> Tuple[nn.Module, PointRefinerConfig]:
    if variant == "tiny":
        cfg = PointRefinerConfig(roi_size=roi_size, width_mult=0.35, num_blocks=3)
    elif variant == "small":
        cfg = PointRefinerConfig(roi_size=roi_size, width_mult=0.6, num_blocks=4)
    elif variant == "base":
        cfg = PointRefinerConfig(roi_size=roi_size, width_mult=1.0, num_blocks=5)
    elif variant == "large":
        cfg = PointRefinerConfig(roi_size=roi_size, width_mult=1.5, num_blocks=6, use_spatial_attn=True)
    else:
        raise ValueError(f"Unknown variant: {variant}")
    if variant == "large":
        return TinyUNetPointRefiner(cfg, dw_cls=ResDWConvSE, dw_kwargs={"se_ratio": 0.25}), cfg
    return TinyUNetPointRefiner(cfg), cfg
