import numpy as np
import pytest
import torch

gr = pytest.importorskip("gradio")

from demo import app  # noqa: E402
from eval.stubs import fake_protect  # noqa: E402
from eval.transforms import to_pil  # noqa: E402
from protect import ProtectConfig, protect  # noqa: E402


@pytest.fixture
def fast_protect(monkeypatch):
    """Random +-eps noise instead of the SD-VAE attack (no download, instant)."""
    calls = []

    def fake(x, eps, codec, callback=None, **kw):
        calls.append((tuple(x.shape), kw))
        if callback:
            callback(1, 1)
        return fake_protect(x, eps)

    monkeypatch.setattr(app, "PROTECT", fake)
    return calls


def test_real_protect_is_wired_in():
    assert app.PROTECT is protect


def test_modes_are_valid_protect_configs():
    for kw in app.MODES.values():
        ProtectConfig(**kw).validate()
    assert app.INVISIBLE in app.MODES and app.MAXIMUM in app.MODES


def test_build_ui():
    assert isinstance(app.build_ui(), gr.Blocks)


def test_full_resolution_output(fast_protect):
    img = to_pil(torch.rand(3, 600, 1000))                       # bigger than the working size
    out, path = app.protect_image(img, app.INVISIBLE)
    assert out.size == (1000, 600) and path.endswith(".png")
    assert fast_protect[0][0] == (1, 3, 304, 512)                 # optimised at the working size
    kw = dict(app.MODES[app.INVISIBLE])
    eps_255 = round(kw.pop("eps") * 255)
    assert fast_protect[0][1] == kw
    diff = np.abs(np.asarray(out, dtype=int) - np.asarray(img, dtype=int))
    assert 0 < diff.max() <= eps_255                               # budget respected at full res


def test_small_image_not_resized(fast_protect):
    img = to_pil(torch.rand(3, 64, 48))
    out, _ = app.protect_image(img, app.MAXIMUM)
    assert out.size == (48, 64) and fast_protect[0][0] == (1, 3, 64, 48)


def test_requires_image():
    with pytest.raises(gr.Error):
        app.protect_image(None)
