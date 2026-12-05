<div align="center">

# 🛡️ Synth-ID

### Compression-surviving protective watermarking for images, video and voice

**Break AI editors, deepfake and voice-cloning tools, and keep a recoverable owner ID that survives JPEG, H.264/H.265, MP3/AAC/Opus, resizing, cropping and re-uploads.**

![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![Media](https://img.shields.io/badge/media-image%20%C2%B7%20video%20%C2%B7%20voice-0EA5E9)
![Gradio](https://img.shields.io/badge/demo-Gradio-F97316?logo=gradio&logoColor=white)
![ffmpeg](https://img.shields.io/badge/needs-ffmpeg-007808?logo=ffmpeg&logoColor=white)

[Quick start](#-quick-start) · [How it works](#-how-it-works) · [Results](#-measured-results) · [Settings](#%EF%B8%8F-settings) · [Limits](#%EF%B8%8F-known-limits)

</div>

---

With a handful of public photos or a few seconds of someone's voice, anyone can produce a convincing deepfake. Checking a fake *after* it goes viral is too late.

**Synth-ID** protects media *before* it is shared. It embeds an imperceptible signal that does two jobs:

| | Layer | What it does |
|---|---|---|
| 🧪 | **AI disruption** | Pushes generative models' view of the media toward junk, so AI editors, deepfake and cloning tools produce garbage |
| 🔖 | **Owner ID watermark** | Carries an error-corrected owner ID that can be recovered after compression, resizing, cropping and re-uploads, without the original |

One pipeline ties together the protection engine (`protect/`) and the codec layer, attack suite and demos (`eval/`, `demo/`).

---

## 📌 Contents

- [Quick start](#-quick-start)
- [How it works](#-how-it-works)
- [Pipeline stages](#-pipeline-stages)
- [Verification](#-verification)
- [Measured results](#-measured-results)
- [Settings](#%EF%B8%8F-settings)
- [Project layout](#-project-layout)
- [Development](#-development)
- [Known limits](#%EF%B8%8F-known-limits)

---

## 🚀 Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate

# 1) PyTorch first (RTX 50xx needs a CUDA 12.8+ build)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# CPU only: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 2) Everything else, plus ffmpeg + ffprobe on PATH for video and audio
pip install -r requirements.txt

# 3) Check the GPU is visible
python -c "import torch; print(torch.cuda.is_available())"
```

> **Tip:** if `transformers` refuses to import because of `huggingface-hub`, run `pip install "huggingface-hub>=1.3,<2"`.

### Use it

```bash
# 🛡️ Protect: writes photo.protected.jpg, clip.protected.mp4, ...
python -m synthid protect photo.jpg clip.mp4 voice.mp3 --owner "your name"

# 🔍 Verify: blind, no original needed
python -m synthid verify photo.protected.jpg some_reupload.png

# 🗄️ Encrypted verification records
python -m synthid records list
python -m synthid records delete --owner "your name"

# 🧠 Attack several AI encoders at once (better transfer to unseen models)
python -m synthid protect photo.jpg --owner "your name" --ensemble sd_vae_ft_mse=1,sdxl_vae=1,clip_laion_b32=0.5

# 🔑 Key for the browser page, so verify attributes its marks to you
python -m synthid key
```

### Or click

| Interface | Command | What you get |
|---|---|---|
| **Protect app** | `python demo/app.py [--share]` | Upload → **Protect** → download, at http://127.0.0.1:7860 |
| **Lab** | `python demo/lab.py` | Metrics, attacks, survival curves, AI-edit test, verify |
| **Browser only** | open `web/protect.html` | No install. Photos in any browser; H.264/HEVC video in Chrome/Edge via WebCodecs |

> The browser version adds the owner watermark only (the AI-disruption layer and the audio watermark need the Python pipeline). It keeps the original resolution, format, frame rate, rotation and audio. Browser H.264 encoders need ~1.5× the source bitrate to match quality, so browser-protected video is ~30–45 % larger; the Python/x264 path stays within 2–5 %.

Without PyTorch the pipeline still runs end to end in **watermark-only** mode and says so.

---

## 💡 How it works

```mermaid
flowchart LR
    IN["📥 Photo · video · voice"] --> R["🧭 Router<br/>sniff content"]
    R --> M["🎭 Perceptual mask<br/>where change hides"]
    M --> W["🔖 Owner-ID watermark<br/>error-corrected"]
    W --> D["🧪 AI disruption<br/>PGD, codec in the loop"]
    D --> OUT["📤 Protected file<br/>same format & resolution"]
    OUT --> V["🗄️ Encrypted record<br/>AES-256-GCM"]

    OUT --> UP["🌐 Upload · re-encode<br/>resize · crop"]
    UP --> AI["🤖 AI editor / cloner"] --> JUNK["❌ Junk output"]
    UP --> VER["🔍 verify"] --> OWN["✅ Owner recovered"]

    style W fill:#0ea5e9,color:#fff,stroke:#0369a1
    style D fill:#8b5cf6,color:#fff,stroke:#6d28d9
    style JUNK fill:#dc2626,color:#fff,stroke:#991b1b
    style OWN fill:#16a34a,color:#fff,stroke:#166534
```

The watermark goes in first; PGD then runs on the watermarked pixels. Both share one hard total L∞ cap per pixel: by default **10/255 = 3 watermark + 7 disruption**.

---

## 🧩 Pipeline stages

| # | Stage | Code | What it does |
|---|---|---|---|
| 1 | **Input & routing** | `synthid/router.py` | Sniffs content, not the extension: image / video / audio, plus container and codec |
| 2 | **Preprocessing** | `synthid/media_io.py`, `synthid/masks.py` | Images whole (PGD in 512 px tiles); video one GOP at a time through ffmpeg pipes; audio in 3 s windows. Masks: luma texture + chroma + brightness for pixels, smoothed host spectral envelope for audio |
| 3 | **AI disruption** | `synthid/disrupt.py` → `protect/` + `eval/codec.py` | See below |
| 3 | **Redundancy** | `synthid/payload.py`, `wm_image.py`, `wm_audio.py` | 32-bit owner tag + CRC-16 → rate-½ K=7 convolutional code (108 bits), soft Viterbi decoding |
| 4 | **Embedding** | `synthid/pipeline.py` | Watermark, then PGD, inside the total L∞ cap. JPEG sources are re-encoded on their **own quantisation tables**. Video carries the same owner ID in frames *and* audio (**cross-modal binding**) |
| 5 | **Output & storage** | `synthid/pipeline.py`, `synthid/vault.py` | Writes only the protected file (no sidecar), self-verifies it, stores a ~500-byte encrypted record. Scratch files live in an auto-deleted temp dir |

<details>
<summary><b>🧪 AI disruption per medium</b></summary>

| Medium | Method |
|---|---|
| 🖼️ **Image** | PGD toward a junk VAE latent; per-pixel budget `eps × mask`; low-frequency gradient smoothing; rate penalty; differentiable JPEG `CodecLayer` with EoT augmentations in the loop |
| 🎞️ **Video** | PGD on each GOP's I-frame, projected to luma and reused across the GOP: temporally consistent, strongest on I-frames |
| 🎙️ **Voice** | PGD against an ECAPA speaker encoder, 1–4 kHz only, below the host envelope, through a phone-band / μ-law / noise codec proxy (needs `speechbrain`) |

</details>

<details>
<summary><b>🔖 Watermark per medium</b></summary>

| Medium | Method |
|---|---|
| 🖼️ **Image / video** | Keyed 128 px tile of 4 px cells (mid-frequency), repeated over the frame; sync pattern recovers crop offsets; blind resize estimation |
| 🎙️ **Audio** | Band-limited spread spectrum at 1–3.5 kHz, shaped by the host so it sits 18 dB under it in every time-frequency cell |

</details>

<details>
<summary><b>🗄️ What the encrypted record holds</b></summary>

`{owner, owner_tag, file sha256, key id, seed, retention}`, encrypted with AES-256-GCM. No pixels, no audio. Stored in `~/.synthid` (or `$SYNTHID_HOME`). Records expire after `retention_days` and can be deleted on demand. `--delete-original` removes each input once it is protected.

</details>

---

## 🔍 Verification

Verification is **blind**: it needs the watermark key, never the original file. The key is derived from the vault's master key, or set directly with `SYNTHID_WM_KEY` (hex) to share only verification rights.

```mermaid
flowchart LR
    F["❓ Suspect file"] --> S["Find sync pattern<br/>crop offset · scale"]
    S --> E["Extract soft bits"]
    E --> VIT["Viterbi decode<br/>+ CRC-16 check"]
    VIT --> OK{"Valid?"}
    OK -- yes --> O["✅ owner_tag<br/>+ record lookup"]
    OK -- no --> N["⬜ No watermark"]
```

For **video**, it reports whether frames and audio carry the same owner (`match`), or only one of them: a sign of a face or voice swap.

`verify` also reads marks made by **`web/protect.html`**. Its `scheme` field says which kind it found:
- **`python`:** made by the Python pipeline.
- **`browser`:** made in the page with your key from `python -m synthid key`.
- **`browser-demo`:** made in the page with its public demo key. That shows the file passed through Synth-ID, but anyone can make this mark, so it isn't proof of ownership.

The page's pattern layout comes from a 32-bit seed, so its marks are easier to forge than Python marks.

---

## 📊 Measured results

CPU, watermark layer at 3/255. Content: matplotlib's Grace Hopper photo (512×600), flite TTS speech (25 s), and a 12 s 640×480 pan over the photo with that speech as its AAC track.

| Medium | Imperceptibility · size | ✅ Owner ID survives | ❌ Fails |
|---|---|---|---|
| 🖼️ **Image** | PSNR 41.8 dB · SSIM 0.984 · **+1.9 %** size · L∞ 3 | JPEG Q30 · WebP Q50/60 · rescale 0.5/0.75 · 3-hop re-upload (resize 0.8 → 0.9, Q85/80/70) · 64 % crop + JPEG · blur σ 1 · screenshot rescale · with a 5/255 PGD-sized perturbation on top | crop to 256×300 px at 3/255 (passes at 4/255) |
| 🖼️ **Large photo** (1536×1800) | PSNR 42.6 dB · +0.6 % (JPEG) / +3.6 % (PNG) | native size, and downscaled to 0.7 / 0.5 / 0.25 + JPEG Q75 (phone photo → social size) | — |
| 🎙️ **Voice** | SNR 41 dB · **+0 %** size | MP3 32/64/128k · AAC 96k · Opus 32k · Opus 16k VoIP · 8 kHz phone band · 7–8 s cut · resampling | very short clips (< ~5 s) on quiet hosts |
| 🎞️ **Video** | PSNR 41.7 dB · **+3.6 %** size | H.264 CRF 28/32 · HEVC CRF 30 · VP9 200 kbps · half-res + CRF 26 · 75 % crop + 15 fps · WhatsApp-like 426 px / 250 kbps · audio/video swap detected | frames at CRF 35 (≈100 kbps); the audio track still identifies the owner |

**No false positives** on any unprotected image, clip or recording.

> **Not measured here:** AI-disruption strength. It needs PyTorch and the SD VAE on a GPU. `tests/test_disrupt.py` and `tests/test_protect.py` cover it with mock encoders. For edit grids and survival curves, run `scripts/edit_check.py` and `python -m eval.run --protect protect:protect` on a GPU.

---

## ⚙️ Settings

All in `configs/default.yaml`, `synthid:` section.

| Key | Default | Meaning |
|---|---|---|
| `eps_255` | `10` | Total L∞ budget per pixel, in /255 |
| `wm_strength_255` | `3` | Watermark share of the budget; PGD gets the rest |
| `disrupt` | `auto` | `auto`: PGD for images when torch is installed, for video only with CUDA · `on` · `off` |
| `preset` | `pipeline` | `configs/protect/<preset>.json`: `pipeline` (GPU) · `fast` (CPU) · `codec_eot` · `baseline` |
| `ensemble` | `null` | Encoders attacked jointly, e.g. `sd_vae_ft_mse=1,sdxl_vae=1,clip_laion_b32=0.5` (see `protect/ensemble.py`); `null` = SD VAE only |
| `video_crf` | `18` | x264/x265 quality for protected video |
| `video_min_bpp` | `0.03` | Bitrate floor so the mark survives |
| `retention_days` | `365` | Record expiry |
| `delete_original` | `false` | Remove inputs after protecting |

PGD presets keep the protection engine's loss choices and leave JPEG quality to the codec layer, so its full EoT chain runs.

> 💻 **CPU-only machines:** with `disrupt: auto`, the app runs PGD on every photo, which takes a very long time on CPU. Use `python -m synthid protect ... --disrupt off` (or `--preset fast`) there, and the full pipeline on a GPU.

---

## 🗂️ Project layout

```text
synthid/   integration: router, masks, payload (ECC), wm_image, wm_audio, disrupt, pipeline, vault, cli
protect/   PGD protector with per-pixel mask budget and rate penalty
eval/      differentiable JPEG + EoT, real-codec attack suite, harness, plots
demo/      app.py: one-button Protect app · lab.py: metrics / attacks / survival / AI edit / verify
web/       protect.html: in-browser Protect (no install)
scripts/   run_protect.py sweeps · edit_check.py SD img2img ground truth
configs/   default.yaml (shared) + protect/*.json PGD presets
tests/     test_synthid (no torch) · test_disrupt + test_protect (torch, mock encoders) · test_codec / eval / demo
```

More detail: [protect/README.md](protect/README.md) · [eval/README.md](eval/README.md)

---

## 🧰 Development

```bash
python -m pytest tests/test_synthid.py -q     # core pipeline, no torch needed
python -m pytest tests -q                     # everything (ffmpeg and CUDA tests skip when missing)

python -m eval.run --synthetic 2 --protect protect:protect --encoders toy   # survival smoke test
python -m eval.run --data data/images --protect protect:protect             # real run
python scripts/edit_check.py --orig data/images --prot runs/codec/eps8 --out runs/codec/edits
```

Put test images in `data/images/` (see `data/images/README.txt`).

---

## ⚠️ Known limits

- **Strength vs. visibility:** stronger survival needs a stronger, more visible signal.
- **Disruption ages:** diffusion purification and new model versions erode the disruption layer, so it needs retraining over time.
- **Not proof:** the owner-ID mark is more durable, but it is not cryptographic proof.
- **Audio:** over-the-air playback and speed changes are not handled.
- **Codec accuracy tests:** `test_forward_matches_real_jpeg[30|50|75]` and `test_evaluate_structure` currently fail: the differentiable JPEG differs from real JPEG by up to ~23/255 on a few pixels, while the average-accuracy checks pass.

Treat Synth-ID as one layer next to provenance metadata (C2PA), platform policy and legal safeguards.
