"""Junk target images / latents for the disruption loss."""
from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn.functional as F

TARGET_KINDS = ("gray", "pattern", "noise")


def _encoder_device(encoder) -> torch.device:
    """Device of the encoder's weights (CPU for parameter-free callables)."""
    dev = getattr(encoder, "device", None)
    if isinstance(dev, torch.device):
        return dev
    params = getattr(encoder, "parameters", None)
    if callable(params):
        p = next(iter(params()), None)
        if p is not None:
            return p.device
    return torch.device("cpu")


def make_target_image(kind: str, h: int, w: int, device: Optional[str | torch.device] = None,
                      seed: int = 0) -> torch.Tensor:
    """Return a (1,3,h,w) target image in [0,1] on `device` (None -> CPU).

    gray    : flat 0.5 gray
    pattern : high-contrast black/white checkerboard (16 px cells)
    noise   : structured (low-res, bilinearly upsampled) colour noise, fixed seed
              (drawn on a CPU generator so it is identical on every device)
    <path>  : any image file, resized to (h, w)
    """
    device = torch.device(device) if device is not None else torch.device("cpu")
    if kind == "gray":
        return torch.full((1, 3, h, w), 0.5, device=device)
    if kind == "pattern":
        yy = torch.arange(h, device=device).view(-1, 1) // 16
        xx = torch.arange(w, device=device).view(1, -1) // 16
        board = ((yy + xx) % 2).float()
        return board.expand(1, 3, h, w).clone()
    if kind == "noise":
        g = torch.Generator().manual_seed(seed)
        small = torch.rand(1, 3, max(1, h // 16), max(1, w // 16), generator=g)
        return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False).to(device)
    if os.path.isfile(kind):
        from .io import load_image

        return load_image(kind, size=(h, w)).to(device)
    raise ValueError(f"Unknown target {kind!r}; use one of {TARGET_KINDS} or an image path")


@torch.no_grad()
def make_target_latent(encoder, kind: str, h: int, w: int, device: Optional[str | torch.device] = None,
                       seed: int = 0) -> torch.Tensor:
    """Encode the target image -> (1,C,h/8,w/8) latent on `device` (None -> the encoder's device)."""
    device = torch.device(device) if device is not None else _encoder_device(encoder)
    return encoder(make_target_image(kind, h, w, device=device, seed=seed)).to(device)
