from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn


def _make_divisible(v: float, divisor: int = 8) -> int:
    return int(max(divisor, int(v + divisor / 2) // divisor * divisor))


class DWConv(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, stride: int = 1):
        super().__init__()
        padding = kernel_size // 2
        self.dw = nn.Conv2d(channels, channels, kernel_size, stride=stride, padding=padding, groups=channels, bias=False)
        self.pw = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        return self.act(x)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


@dataclass
class ScaleNetConfig:
    cond_channels: int = 3
    width_mult: float = 0.5
    num_blocks: int = 2
    num_classes: int = 5


class TinyScaleNet(nn.Module):
    """
    Predict a discrete crop size bucket from a low-res context crop around the click.

    Inputs:
      - roi:  (B, 3, S, S) normalized RGB (context crop, resized)
      - cond: (B, Cc, S, S) point conditioning maps

    Outputs:
      - logits: (B, K) crop size bucket logits
    """

    def __init__(self, cfg: ScaleNetConfig):
        super().__init__()
        self.cfg = cfg

        c1 = _make_divisible(24 * cfg.width_mult)
        c2 = _make_divisible(32 * cfg.width_mult)
        c3 = _make_divisible(48 * cfg.width_mult)
        c4 = _make_divisible(64 * cfg.width_mult)

        self.stem = nn.Sequential(
            nn.Conv2d(3 + cfg.cond_channels, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
        )

        self.down1 = nn.Sequential(ConvBlock(c1, c2, stride=2), DWConv(c2))
        self.down2 = nn.Sequential(ConvBlock(c2, c3, stride=2), DWConv(c3))
        self.down3 = nn.Sequential(ConvBlock(c3, c4, stride=2), DWConv(c4))

        self.mid = nn.Sequential(*[DWConv(c4) for _ in range(int(cfg.num_blocks))])

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c4, c4),
            nn.SiLU(inplace=True),
            nn.Linear(c4, int(cfg.num_classes)),
        )

    def forward(self, roi: torch.Tensor, cond: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = torch.cat([roi, cond], dim=1)
        x = self.stem(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.down3(x)
        x = self.mid(x)
        logits = self.head(x)
        return {"logits": logits}


def build_scalenet(
    variant: str = "tiny",
    num_classes: int = 5,
) -> Tuple[nn.Module, ScaleNetConfig]:
    if variant == "tiny":
        cfg = ScaleNetConfig(width_mult=0.35, num_blocks=1, num_classes=int(num_classes))
    elif variant == "small":
        cfg = ScaleNetConfig(width_mult=0.6, num_blocks=2, num_classes=int(num_classes))
    elif variant == "base":
        cfg = ScaleNetConfig(width_mult=1.0, num_blocks=3, num_classes=int(num_classes))
    else:
        raise ValueError(f"Unknown ScaleNet variant: {variant}")
    return TinyScaleNet(cfg), cfg
