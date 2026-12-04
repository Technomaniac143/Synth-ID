"""Fast tests with a tiny mock encoder (no model download). Run: python -m pytest tests -q"""
import torch
import torch.nn as nn
import pytest

from protect import ProtectConfig, identity_codec, load_codec, protect
from protect.metrics import psnr, ssim, real_jpeg


class MockEncoder(nn.Module):
    """Stride-8 conv stack, 3 -> 4 channels, like the SD VAE's shape contract."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(8, 8, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(8, 4, 3, 2, 1),
        )
        self.requires_grad_(False)

    def forward(self, x):
        return self.net(x * 2 - 1)


@pytest.fixture
def enc():
    return MockEncoder()


@pytest.fixture
def img():
    g = torch.Generator().manual_seed(1)
    return torch.rand(2, 3, 64, 64, generator=g)


def _loss_to_target(enc, x, kind="gray"):
    from protect.targets import make_target_latent
    zt = make_target_latent(enc, kind, x.shape[2], x.shape[3])
    return (enc(x) - zt).pow(2).mean().item()


@pytest.mark.parametrize("eps", [4 / 255, 8 / 255, 16 / 255])
def test_linf_and_range(enc, img, eps):
    out = protect(img, eps, encoder=enc, iters=10)
    assert out.shape == img.shape
    assert (out - img).abs().max().item() <= eps + 1e-6
    assert out.min() >= 0 and out.max() <= 1
    assert not out.requires_grad


def test_moves_toward_target(enc, img):
    out, info = protect(img, 8 / 255, encoder=enc, iters=30, return_info=True)
    assert _loss_to_target(enc, out) < _loss_to_target(enc, img)
    assert all(a < b for a, b in zip(info["target_dist_l2_after"], info["target_dist_l2_before"]))
    assert len(info["loss_history"]) == 30


@pytest.mark.parametrize("mode", ["shift", "hybrid"])
@pytest.mark.parametrize("dist", ["l2", "cosine"])
def test_modes(enc, img, mode, dist):
    out, info = protect(img, 8 / 255, encoder=enc, iters=10, mode=mode, dist=dist, return_info=True)
    assert (out - img).abs().max() <= 8 / 255 + 1e-6
    assert min(info["latent_shift_l2"]) > 0


def test_codec_called_with_quality(enc, img):
    seen = []

    def codec(x, quality=None):
        seen.append(quality)
        return x

    protect(img, 8 / 255, codec, encoder=enc, iters=5, quality_range=(30, 95), eot_samples=2)
    assert len(seen) == 10 and all(30 <= q <= 95 for q in seen)


def test_codec_without_quality_gets_plain_call(enc, img):
    calls = []
    protect(img, 8 / 255, lambda x: calls.append(1) or x, encoder=enc, iters=3)
    assert len(calls) == 3


def test_codec_that_changes_size(enc, img):
    """B's codec may crop/resize; target latent must be re-matched, not crash."""
    def crop_codec(x, quality=None):
        return x[:, :, 8:56, 8:56]

    out = protect(img, 8 / 255, crop_codec, encoder=enc, iters=5)
    assert out.shape == img.shape


def test_eot_aug_and_grad_smooth(enc, img):
    out = protect(img, 8 / 255, encoder=enc, iters=5, resize_range=(0.5, 1.0), max_shift=4,
                  grad_smooth=5, mode="hybrid")
    assert (out - img).abs().max() <= 8 / 255 + 1e-6


def test_deterministic(enc, img):
    a = protect(img, 8 / 255, encoder=enc, iters=5, seed=3)
    b = protect(img, 8 / 255, encoder=enc, iters=5, seed=3)
    assert torch.equal(a, b)


def test_single_image_3d(enc, img):
    out = protect(img[0], 8 / 255, encoder=enc, iters=3)
    assert out.shape == img[0].shape


def test_config_roundtrip_and_validation():
    cfg = ProtectConfig.from_dict({"eps": 0.03, "quality_range": [30, 95]})
    assert cfg.quality_range == (30, 95)
    assert ProtectConfig.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError):
        ProtectConfig.from_dict({"bogus": 1})
    with pytest.raises(ValueError):
        ProtectConfig(eps=8).validate()


def test_bad_input(enc):
    with pytest.raises(ValueError):
        protect(torch.rand(1, 3, 32, 32) * 2, 8 / 255, encoder=enc, iters=1)


def test_load_codec():
    assert load_codec("identity") is identity_codec
    assert load_codec(None) is identity_codec
    assert load_codec("protect.codec:identity_codec") is identity_codec
    with pytest.raises(ValueError):
        load_codec("nocolon")


def test_load_codec_default_is_person_b_codec_layer():
    from eval.codec import codec_layer
    assert load_codec() is codec_layer
    assert load_codec("auto") is codec_layer
    assert load_codec("eval.codec:codec_layer") is codec_layer


def test_load_codec_auto_falls_back_without_eval(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "eval.codec", None)  # makes `import eval.codec` raise ImportError
    with pytest.warns(UserWarning, match="falling back"):
        assert load_codec() is identity_codec


def test_protect_with_real_codec_layer(enc, img):
    from eval.codec import CodecLayer, codec_layer
    out = protect(img, 8 / 255, codec_layer, encoder=enc, iters=3)
    assert out.shape == img.shape and (out - img).abs().max() <= 8 / 255 + 1e-6
    out = protect(img, 8 / 255, CodecLayer(), encoder=enc, iters=2, quality_range=(50, 90))
    assert out.shape == img.shape


def test_no_double_eot_with_self_augmenting_codec(enc, img, monkeypatch):
    """codec_layer(x) already runs crop/rescale/shift EoT; protect must not stack its own on top."""
    from eval.codec import codec_layer
    import protect.attack as attack

    sampled = []
    real = attack._sample_aug
    monkeypatch.setattr(attack, "_sample_aug", lambda *a: sampled.append(1) or real(*a))
    with pytest.warns(UserWarning, match="double augmentation"):
        protect(img, 8 / 255, codec_layer, encoder=enc, iters=2, resize_range=(0.75, 1.0), max_shift=4)
    assert sampled == []
    # a plain codec, or an explicit quality (codec_layer then skips its own augmentation), keeps them
    protect(img, 8 / 255, identity_codec, encoder=enc, iters=2, max_shift=4)
    protect(img, 8 / 255, codec_layer, encoder=enc, iters=2, max_shift=4, quality_range=(50, 90))
    assert len(sampled) == 4


def test_codec_eot_config_has_no_internal_warps():
    import json
    from pathlib import Path
    cfg = ProtectConfig.from_dict(json.loads(
        (Path(__file__).resolve().parents[1] / "configs" / "codec_eot.json").read_text()))
    cfg.validate()
    assert cfg.quality_range is None and cfg.resize_range is None and cfg.max_shift == 0


def test_target_latent_follows_encoder_device(enc):
    from protect.targets import make_target_latent
    z = make_target_latent(enc, "noise", 64, 64)
    assert z.device == next(enc.parameters()).device and z.shape == (1, 4, 8, 8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_protect_on_cuda(enc, img):
    from eval.codec import codec_layer
    enc = enc.cuda()
    x = img.cuda()
    out = protect(x, 8 / 255, codec_layer, encoder=enc, iters=3)
    assert out.device == x.device and (out - x).abs().max() <= 8 / 255 + 1e-6


def _mid_img():
    """Values well inside (0, 1) so [0,1] clipping never breaks per-channel equality."""
    g = torch.Generator().manual_seed(2)
    return 0.2 + 0.6 * torch.rand(2, 3, 64, 64, generator=g)


def test_luma_only_changes_rgb_equally(enc):
    x = _mid_img()
    d = protect(x, 8 / 255, encoder=enc, iters=5, luma_only=True) - x
    assert d.abs().max() <= 8 / 255 + 1e-6 and d.abs().max() > 0
    assert torch.allclose(d[:, 0], d[:, 1], atol=1e-6) and torch.allclose(d[:, 1], d[:, 2], atol=1e-6)


def test_texture_mask_spends_budget_on_texture(enc):
    x = torch.full((1, 3, 64, 64), 0.5)
    x[..., :, 32:] = 0.2 + 0.6 * torch.rand(1, 3, 64, 32, generator=torch.Generator().manual_seed(3))
    d = (protect(x, 8 / 255, encoder=enc, iters=10, texture_mask=0.9) - x).abs()
    assert d.max() <= 8 / 255 + 1e-6
    flat, textured = d[..., 8:56, 4:20].mean(), d[..., 8:56, 44:60].mean()
    assert flat < 0.5 * textured


def test_callback_reports_progress(enc, img):
    seen = []
    protect(img, 8 / 255, encoder=enc, iters=4, callback=lambda i, n: seen.append((i, n)))
    assert seen == [(1, 4), (2, 4), (3, 4), (4, 4)]


def test_perceptual_config_validation():
    with pytest.raises(ValueError):
        ProtectConfig(texture_mask=1.5).validate()


def test_metrics(img):
    x = img[:1]
    assert ssim(x, x) == pytest.approx(1.0, abs=1e-5)
    assert psnr(x, x) == float("inf")
    y = real_jpeg(x, 75)
    assert y.shape == x.shape and 0 < ssim(x, y) < 1
