"""Synth-ID Protect: upload a photo, video or voice clip, press Protect, get the protected file back.

    python demo/app.py [--port 7860] [--share]

Runs the whole pipeline (synthid.protect_file): content-based routing, perceptual mask, AI
disruption (Person A's PGD with Person B's codec layer in the loop, when PyTorch is installed),
error-corrected owner-ID watermark, codec-aware output at the original resolution, encrypted
verification record. Photos come back in their own format; video keeps its resolution, frame
rate and rotation, with the same owner ID in its audio track. The lab UI with metrics, attacks
and survival curves is ``python demo/lab.py``.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402

from synthid import Settings, Vault, protect_file  # noqa: E402
from synthid.config import load  # noqa: E402
from synthid.router import detect_modality  # noqa: E402

CFG = load()
_VAULT = {}


def _vault() -> Vault:
    if "v" not in _VAULT:
        _VAULT["v"] = Vault()
    return _VAULT["v"]


def _hide(n):
    return [gr.update(value=None, visible=False) for _ in range(n)]


def protect(file, owner, progress=gr.Progress()):
    """One button: route by content, run every stage, hand back the protected file."""
    if file is None:
        raise gr.Error("Choose a photo, video or audio file first.")
    src = Path(file if isinstance(file, str) else file.name)
    try:
        modality, _ = detect_modality(src)
    except Exception as e:
        raise gr.Error(f"Unsupported file: {e}")
    progress(0.05, desc=f"Protecting {modality}…")
    out_dir = Path(tempfile.mkdtemp(prefix="synthid_"))
    work = out_dir / src.name                      # keep the user's file name in the output name
    shutil.copy(src, work)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        rep = protect_file(work, (owner or "").strip() or "Synth-ID user",
                           settings=Settings.from_config(CFG), vault=_vault(), cfg=CFG)
    work.unlink(missing_ok=True)                   # the copy of the original; only the protected file stays
    out = rep["output"]
    progress(1.0, desc="Done")
    if modality == "image":
        size = f"{rep['size'][0]}×{rep['size'][1]}"
    elif modality == "video":
        size = f"{rep['width']}×{rep['height']}, {rep['frames']} frames at {rep['fps']:g} fps"
    else:
        size = f"{rep['seconds']} s, {rep['sample_rate']} Hz"
    layers = "AI-disruption + owner watermark" if rep.get("disrupted") else "owner watermark"
    note = "" if rep.get("disrupted") or modality == "audio" else \
        " (install PyTorch for the AI-disruption layer)" if any("PyTorch" in str(w.message) for w in ws) else ""
    status = (f"**Protected.** {Path(out).name} · {size}, same as the original · "
              f"{rep['bytes'] / 1024:.0f} KB · {layers}{note}")
    img, vid, aud = _hide(3)
    if modality == "image":
        img = gr.update(value=out, visible=True)
    elif modality == "video":
        vid = gr.update(value=out, visible=True)
    else:
        aud = gr.update(value=out, visible=True)
    return img, vid, aud, gr.update(value=out, visible=True), status


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Synth-ID Protect") as ui:
        gr.Markdown("# Synth-ID Protect\nUpload a photo, video or voice clip and press **Protect**. "
                    "You get the same file back, at the same resolution, protected.")
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.File(label="Photo, video or audio", file_types=["image", "video", "audio"])
                owner = gr.Textbox(label="Owner name (optional)", placeholder="Your name or handle")
                go = gr.Button("Protect", variant="primary", size="lg")
                status = gr.Markdown()
            with gr.Column(scale=1):
                img = gr.Image(label="Protected photo", type="filepath", format="png", interactive=False, visible=False)
                vid = gr.Video(label="Protected video", interactive=False, visible=False)
                aud = gr.Audio(label="Protected audio", type="filepath", interactive=False, visible=False)
                out = gr.File(label="Download protected file", visible=False)
        go.click(protect, [inp, owner], [img, vid, aud, out, status])
    return ui


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    a = ap.parse_args(argv)
    build_ui().queue().launch(server_name=a.host, server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
