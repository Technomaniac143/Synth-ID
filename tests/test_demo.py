import pytest
import torch

gr = pytest.importorskip("gradio")

from demo import app  # noqa: E402
from eval.data import SyntheticImages  # noqa: E402
from eval.transforms import to_pil  # noqa: E402


@pytest.fixture(scope="module")
def protected():
    img = to_pil(SyntheticImages(1, 72)[0][:, :70, :] )  # 72x70 -> cropped to 72x64
    return app.do_protect(img, 8, app.STUB, True)


def test_build_ui():
    assert isinstance(app.build_ui(), gr.Blocks)


def test_protect_outputs(protected):
    prot, delta, table, path, state = protected
    assert prot.size == (72, 64) and delta.size == (72, 64)
    assert state["x"].shape == (64, 72, 3) and state["xa"].dtype.name == "uint8"
    assert int(abs(state["xa"].astype(int) - state["x"].astype(int)).max()) <= 8
    assert path.endswith(".png") and "PSNR (dB)" in set(table["metric"])


def test_attack_and_survival(protected):
    state = protected[-1]
    a_orig, a_prot, table = app.do_attack(state, "jpeg_q75", False)
    assert a_orig.size == a_prot.size == (72, 64) and len(table) == 3
    assert app.do_survival(state, False) is not None


def test_requires_state():
    with pytest.raises(gr.Error):
        app.do_attack(None, "jpeg_q75", False)


def test_prepare_crops_to_multiple_of_8():
    t = app.prepare(to_pil(torch.rand(3, 700, 1030)))
    assert t.shape[1] % 8 == 0 and t.shape[2] % 8 == 0 and max(t.shape[1:]) <= 512
