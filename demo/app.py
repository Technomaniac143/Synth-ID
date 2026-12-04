"""Synth-ID demo: upload a photo, get back a protected copy at its original resolution.

    python demo/app.py [--host 127.0.0.1] [--port 7860] [--share]

The protection is optimised at a working size (longest side <= 512 px, what SD-style editors
use), then the perturbation is upscaled and added to the full-resolution photo, so the result
keeps the original size and sharpness. Runs on the GPU when torch can see one.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from eval.codec import codec_layer  # noqa: E402
from eval.transforms import pil_to_tensor, quantize, to_pil  # noqa: E402
from protect import protect  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK_SIDE = 512          # longest side the protection is optimised at
INVISIBLE, MAXIMUM = "Invisible (recommended)", "Maximum (visible pattern)"
MODES = {
    # 4/255, brightness only, concentrated in textured areas: no visible change at 100% zoom
    # (measured on a 1920x1080 portrait: PSNR 43.8 dB, SSIM 0.991)
    INVISIBLE: dict(eps=4 / 255, luma_only=True, texture_mask=0.8),
    # 8/255 everywhere, colour included: strongest, but a visible camouflage-like pattern
    MAXIMUM: dict(eps=8 / 255),
}
PROTECT = protect        # indirection so tests can swap in a fast stand-in


def _work_size(w: int, h: int) -> tuple:
    s = min(1.0, WORK_SIDE / max(w, h))
    return max(16, round(w * s / 8) * 8), max(16, round(h * s / 8) * 8)


def protect_image(img: Image.Image, mode: str = INVISIBLE, progress=None):
    """PIL photo -> (protected PIL at the same size, path of the PNG to download)."""
    if img is None:
        raise gr.Error("Upload a photo first.")
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    if min(w, h) < 16:
        raise gr.Error("That image is too small (needs at least 16 x 16 pixels).")

    full = pil_to_tensor(img)                                     # (3, H, W) exact 8-bit values
    ww, wh = _work_size(w, h)
    small = full if (ww, wh) == (w, h) else pil_to_tensor(img.resize((ww, wh), Image.Resampling.LANCZOS))
    x = small[None].to(DEVICE)

    kw = dict(MODES[mode])
    eps = kw.pop("eps")
    cb = (lambda i, n: progress(i / n, desc=f"Protecting... {i}/{n}")) if progress is not None else None
    t0 = time.perf_counter()
    xp = PROTECT(x, eps, codec_layer, callback=cb, **kw)
    delta = (xp - x).float()
    if (ww, wh) != (w, h):
        delta = F.interpolate(delta, size=(h, w), mode="bicubic", align_corners=False)
    delta = delta.clamp(-eps, eps).cpu()[0]
    out = quantize((full + delta).clamp(0, 1))
    print(f"[demo] {w}x{h} protected in {time.perf_counter() - t0:.1f}s on {DEVICE} ({mode})", flush=True)

    out_pil = to_pil(out)
    path = Path(tempfile.mkdtemp(prefix="synthid_")) / "protected.png"
    out_pil.save(path)
    return out_pil, str(path)


def _on_protect(img, mode, progress=gr.Progress()):
    out, path = protect_image(img, mode, progress)
    return out, gr.DownloadButton(value=path, visible=True)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Synth-ID", theme=gr.themes.Soft()) as ui:
        gr.Markdown("# Synth-ID\nProtect your photos from AI editing. Upload a photo, press **Protect**, "
                    "and download the protected copy. It keeps your photo's full size.")
        with gr.Row(equal_height=True):
            inp = gr.Image(type="pil", label="Your photo", sources=["upload", "clipboard"], height=480)
            out = gr.Image(type="pil", format="png", label="Protected photo", interactive=False,
                           show_download_button=False, height=480)
        mode = gr.Radio(list(MODES), value=INVISIBLE, label="Protection",
                        info="Invisible keeps the photo looking unchanged. Maximum protects more strongly "
                             "but adds a visible pattern.")
        btn = gr.Button("Protect", variant="primary", size="lg")
        dl = gr.DownloadButton("Download protected photo (PNG)", visible=False, variant="secondary")
        btn.click(_on_protect, [inp, mode], [out, dl])
        inp.change(lambda: (None, gr.DownloadButton(visible=False)), None, [out, dl])
    return ui


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    a = ap.parse_args(argv)
    print(f"[demo] device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else
                                         "  (no CUDA GPU visible: expect several minutes per photo)"))
    build_ui().queue(default_concurrency_limit=1).launch(server_name=a.host, server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
