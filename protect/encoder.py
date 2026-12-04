"""Stable Diffusion VAE encoder as a standalone, frozen, differentiable module."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

# SD 1.5 (the editor attacked by PhotoGuard/Mist). Only the `vae` subfolder is downloaded.
DEFAULT_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEFAULT_SUBFOLDER = "vae"


class VAEEncoder(nn.Module):
    """Maps images in [0, 1] (B,3,H,W) to scaled SD latents (B,4,H/8,W/8).

    Uses the latent distribution mean (not a sample) for a stable gradient.
    """

    def __init__(self, vae: nn.Module):
        super().__init__()
        self.vae = vae
        self.scaling_factor = float(getattr(vae.config, "scaling_factor", 0.18215))

    @property
    def dtype(self) -> torch.dtype:
        return next(self.vae.parameters()).dtype

    @property
    def device(self) -> torch.device:
        return next(self.vae.parameters()).device

    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        """Input may live on any device; the latent is returned on the input's device
        (the transfer is differentiable, so gradients still reach x01)."""
        x = (x01 * 2.0 - 1.0).to(device=self.device, dtype=self.dtype)
        z = self.vae.encode(x).latent_dist.mean * self.scaling_factor
        return z.float().to(x01.device)

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Latent -> image in [0, 1] on z's device. Used for round-trip checks and visualising targets."""
        x = self.vae.decode((z / self.scaling_factor).to(device=self.device, dtype=self.dtype)).sample
        return ((x.float() + 1.0) / 2.0).clamp(0, 1).to(z.device)


_CACHE: Dict[Tuple, VAEEncoder] = {}


def _resolve_device(device: Optional[str | torch.device]) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def load_vae_encoder(
    model_id: str = DEFAULT_MODEL_ID,
    subfolder: Optional[str] = DEFAULT_SUBFOLDER,
    device: Optional[str | torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> VAEEncoder:
    """Load (and cache) a frozen VAE encoder on `device` (None -> CUDA if available, else CPU).
    fp16 only makes sense on CUDA."""
    device = _resolve_device(device)
    key = (model_id, subfolder, str(device), dtype)
    if key not in _CACHE:
        from diffusers import AutoencoderKL

        vae = AutoencoderKL.from_pretrained(model_id, subfolder=subfolder, torch_dtype=dtype)
        vae.requires_grad_(False)
        vae.eval()
        _CACHE[key] = VAEEncoder(vae).to(device)
    return _CACHE[key]
