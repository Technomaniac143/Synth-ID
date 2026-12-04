"""Perceptual shaping of the perturbation (opt-in via ProtectConfig).

``texture_budget`` gives a per-pixel L-inf budget. People notice changes on smooth areas (skin,
sky, walls) far more than inside texture (hair, fabric, foliage), so smooth pixels get only a
small fraction of eps and textured pixels the full eps.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_LUMA = (0.299, 0.587, 0.114)


def _box(x: torch.Tensor, k: int) -> torch.Tensor:
    return F.avg_pool2d(F.pad(x, (k // 2,) * 4, mode="reflect"), k, stride=1)


@torch.no_grad()
def texture_map(x: torch.Tensor, window: int = 9, percentile: float = 0.9) -> torch.Tensor:
    """(B,3,H,W) in [0,1] -> (B,1,H,W) in [0,1]: 0 = flat, 1 = strongly textured."""
    w = torch.tensor(_LUMA, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    y = (x * w).sum(1, keepdim=True)
    std = (_box(y * y, window) - _box(y, window) ** 2).clamp_min(0).sqrt()
    ref = torch.quantile(std.flatten(1), percentile, dim=1).clamp_min(1e-4).view(-1, 1, 1, 1)
    t = (std / ref).clamp(0, 1)
    return _box(t, window).clamp(0, 1)  # soften the mask so budget changes have no hard edges


@torch.no_grad()
def texture_budget(x: torch.Tensor, eps: float, strength: float, floor: float = 0.0) -> torch.Tensor:
    """Per-pixel budget (B,1,H,W): eps * ((1 - strength) + strength * texture), at least eps*floor."""
    frac = (1.0 - strength) + strength * texture_map(x)
    return eps * frac.clamp_min(floor)
