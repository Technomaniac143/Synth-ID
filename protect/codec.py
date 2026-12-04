"""Codec hook between the perturbed image and the encoder.

Shared interface (locked with Person B):
    codec_layer(x: Tensor, quality: Optional[float] = None) -> Tensor
    x is (B, 3, H, W) in [0, 1]; output is in [0, 1] and differentiable w.r.t. x.

Person B's implementation is `eval.codec:codec_layer` (the default of `load_codec()`);
`identity_codec` is the no-compression baseline and the fallback when `eval` is unavailable.
"""
from __future__ import annotations

import importlib
import warnings
from typing import Callable, Optional

import torch

CodecFn = Callable[..., torch.Tensor]

DEFAULT_CODEC = "eval.codec:codec_layer"


def identity_codec(x: torch.Tensor, quality: Optional[float] = None) -> torch.Tensor:
    """No-compression stub with the same signature as Person B's codec_layer."""
    return x


def load_codec(spec: str | None = "auto") -> CodecFn:
    """Resolve a codec from a string.

    "auto" (default)        -> eval.codec:codec_layer, or identity_codec if eval.codec can't be imported
    "identity" / None / ""  -> identity_codec (no-compression baseline)
    "package.module:attr"   -> imported callable, e.g. "eval.codec:codec_layer"
    """
    if spec in (None, "", "identity"):
        return identity_codec
    if spec == "auto":
        try:
            from eval.codec import codec_layer
        except ImportError as e:
            warnings.warn(f"eval.codec not importable ({e}); falling back to identity_codec")
            return identity_codec
        return codec_layer
    if ":" not in spec:
        raise ValueError(f"Codec spec must be 'identity' or 'module:attr', got {spec!r}")
    mod_name, attr = spec.split(":", 1)
    fn = getattr(importlib.import_module(mod_name), attr)
    if not callable(fn):
        raise TypeError(f"{spec} is not callable")
    return fn
