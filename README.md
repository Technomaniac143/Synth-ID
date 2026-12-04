<div align="center">

# 🛡️ Synth-ID

**Proactive Deepfake Shield — Poison your photos against AI editing & face-swapping with perturbations that survive social-media compression.**

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![Stable Diffusion](https://img.shields.io/badge/target-SD%201.5%20VAE-8A2BE2)
![Gradio](https://img.shields.io/badge/demo-Gradio-F97316?logo=gradio&logoColor=white)

</div>

With just a few public photos from social media, scammers can generate convincing deepfakes to impersonate people, defraud families, or spread misinformation. Waiting to verify a fake *after* it goes viral is too late.

**Synth-ID** is the **proactive image-shielding engine** for a **Deepfake Shield & Live Fake-Media Detector** platform. Before a creator posts a photo online, Synth-ID injects a tiny, bounded adversarial perturbation that pushes generative models' internal representation (the Stable Diffusion 1.5 VAE latent) toward a meaningless "junk" target—causing downstream AI editors to produce distorted, unusable outputs.

Unlike naive perturbations that break the moment an image is uploaded, Synth-ID optimizes **through a differentiable JPEG codec with random resizes, crops, and blur (EoT)** so the shield survives real-world social-media re-compression.

---

## 📌 Contents

- [Problem Alignment & Dual-Defense Scope](#-problem-alignment--dual-defense-scope)
- [How It Works](#-how-it-works)
- [Architecture](#-architecture)
- [The Protection Engine](#-the-protection-engine)
- [Shield Studio (Full-Resolution Demo)](#-shield-studio-full-resolution-demo)
- [Evaluation Harness](#-evaluation-harness)
- [Visibility vs. Protection](#-visibility-vs-protection)
- [Setup](#-setup)
- [Commands](#-commands)
- [Known Limitations & Roadmap](#-known-limitations--roadmap)

---

## 🎯 Problem Alignment & Dual-Defense Scope

A complete defense against modern deepfake scams requires two layers:

| Layer | Role | Status in This Repo |
|---|---|---|
| **1. Proactive Shield (Before Sharing)** | Poison photos before posting so AI editors/cloners output broken junk, even after platform compression. | ✅ **Implemented** (`protect/`, `eval/`, `demo/app.py`) |
| **2. Compression Survival Benchmark** | Prove the shield beats random noise after JPEG, WebP, rescaling, cropping, blur, and re-upload chains. | ✅ **Implemented** (`eval/`, `scripts/edit_check.py`) |
| **3. Audio/Video Shield & Tamper-Proof Stamp** | Extend adversarial poisoning to 10-second voice clips, video frames, and cryptographic provenance stamps. | 🗺️ **Roadmap** |
| **4. Live Call Deepfake Detector** | Browser-side sub-second detection flagging swapped faces and cloned voices with region/timestamp highlights. | 🗺️ **Roadmap** |

---

## 💡 How It Works

```mermaid
flowchart LR
    A["📷 Creator's photo"] --> B["🛡️ Synth-ID Shield<br/>protect()"]
    B --> C["Protected photo<br/>(normal to human eyes)"]
    C --> D["🌐 Social media upload<br/>JPEG · resize · crop"]
    D --> E["🤖 Scammer's AI editor<br/>(Stable Diffusion img2img)"]
    E --> F["❌ Broken, distorted junk<br/>(design goal)"]

    A -.-> G["Unprotected upload"] -.-> H["🤖 Scammer's AI editor"] -.-> I["✅ Convincing fake"]

    style B fill:#2563eb,color:#fff,stroke:#1e40af
    style F fill:#dc2626,color:#fff,stroke:#991b1b
    style I fill:#16a34a,color:#fff,stroke:#166534
```

> **Note:** "Normal to human eyes" applies to the **Invisible** mode; see [Visibility vs. Protection](#-visibility-vs-protection) for the measured trade-off.

---

## 🏗️ Architecture

```mermaid
flowchart TB
    subgraph A["protect/ — proactive shield engine"]
        direction TB
        A1["attack.py<br/>PGD loop · ProtectConfig"]
        A2["encoder.py<br/>SD 1.5 VAE encoder"]
        A3["targets.py<br/>junk target latents"]
        A4["perceptual.py<br/>texture mask"]
        A5["codec.py<br/>load_codec()"]
    end

    subgraph B["eval/ — codec + survival benchmark"]
        direction TB
        B1["codec.py<br/>differentiable JPEG codec_layer"]
        B2["augment.py<br/>EoT augmentations"]
        B3["harness.py<br/>evaluate() · bind_protect()"]
        B4["transforms.py<br/>real-world attack suite"]
        B5["models.py · metrics.py · plots.py"]
    end

    subgraph C["Entry points"]
        direction TB
        C1["demo/app.py<br/>Shield Studio (Gradio)"]
        C2["scripts/run_protect.py<br/>batch shield + metrics"]
        C3["scripts/edit_check.py<br/>SD img2img ground truth"]
        C4["python -m eval.run<br/>survival benchmark"]
    end

    CFG[("configs/<br/>default.yaml<br/>baseline.json · codec_eot.json")]

    A5 -- "default: eval.codec:codec_layer" --> B1
    B1 --> B2
    A1 --> A2 & A3 & A4
    C1 --> A1 & B1
    C2 --> A1 & A5
    C4 --> B3 --> A1
    B3 --> B4 & B5
    CFG -.-> C2 & C4 & C1
```

```text
protect/   PGD shield engine (SD 1.5 VAE encoder, junk targets, EoT loop, perceptual shaping)
eval/      differentiable JPEG codec_layer + EoT augmentations, evaluation harness, plots
demo/      Shield Studio (Gradio): upload a photo → Protect → download full-resolution copy
scripts/   run_protect.py (batch shield + metrics), edit_check.py (SD img2img ground truth)
configs/   default.yaml (shared eval config), baseline.json + codec_eot.json (ProtectConfig)
tests/     pytest suite for all modules (mock/toy encoders, no downloads required)
```

### Locked Interfaces

```python
from protect import protect            # x: (B,3,H,W) or (3,H,W) float in [0,1], H, W multiples of 8
from eval import codec_layer, bind_protect, evaluate

x_prot = protect(x, eps=8/255, codec=codec_layer)   # same shape/device, |x_prot - x|∞ <= eps
y = codec_layer(x, quality=None)    # None: random JPEG q in [30, 95] + EoT augmentations; q: deterministic JPEG
results = evaluate(bind_protect(protect, 8/255, codec_layer), dataset)
```

- `protect.load_codec()` defaults to `eval.codec:codec_layer` (falls back to `identity_codec` if `eval` is not importable). `protect()` itself defaults to `identity_codec`.
- Everything runs on the input tensor's device; the SD VAE is loaded on `x.device` (CUDA or CPU).

---

## ⚙️ The Protection Engine

`protect()` runs projected gradient descent (PGD): each iteration nudges pixels within an $L_\infty$ budget so the VAE latent of the **compressed and augmented** image converges toward a flat-gray junk target.

```mermaid
flowchart LR
    X["Photo x"] --> ADD(("x + δ"))
    D0["δ: random start<br/>inside the budget"] --> ADD
    ADD --> COD["codec_layer<br/>crop · rescale · shift · blur · noise<br/>+ differentiable JPEG q∈[30,95]"]
    COD --> ENC["SD 1.5 VAE encoder"]
    ENC --> Z["latent z"]
    T["junk target latent<br/>(flat gray)"] --> L
    Z --> L["loss = ‖z − z_target‖²"]
    L --> G["∇δ loss<br/>(averaged over EoT samples)"]
    G --> S["step: δ ← δ − α·sign(∇)<br/>luma_only → same step on R, G, B"]
    S --> P["project: |δ| ≤ per-pixel budget<br/>texture_mask → small budget on smooth skin/sky"]
    P -- "repeat 200×<br/>(cosine step decay)" --> ADD
    P --> OUT["Protected x + δ"]

    style COD fill:#f59e0b,color:#000
    style ENC fill:#8b5cf6,color:#fff
    style OUT fill:#2563eb,color:#fff
```

Key `ProtectConfig` options (full table in [protect/README.md](protect/README.md)):

| Option | Default | What it does |
|---|---|---|
| `eps` | `8/255` | Max change per pixel ($L_\infty$ budget) |
| `iters` | `200` | PGD iterations |
| `mode` | `target` | `target` (junk latent), `shift` (away from original), `hybrid` |
| `quality_range` | `null` | `null` → `codec_layer` does all EoT; a range → fixed-quality JPEG per step |
| `texture_mask` | `0` | Concentrates perturbation in textured regions, keeping smooth skin/sky clean |
| `luma_only` | `false` | Perturbs brightness only, preventing visible color blotches |

> When the codec is `codec_layer` and `quality_range` is unset, the codec owns all augmentation and `protect()` disables its own `resize_range`/`max_shift` so gradients are never double-warped.

---

## 🖼️ Shield Studio (Full-Resolution Demo)

Creators upload high-resolution photos, not 512 px thumbnails. Shield Studio optimizes the perturbation at the working resolution used by generative editors, then transfers it back to the original image so the downloaded file retains full resolution and sharpness.

```mermaid
sequenceDiagram
    autonumber
    actor U as Creator
    participant UI as Shield Studio (Gradio)
    participant D as demo/app.py
    participant P as protect() on GPU

    U->>UI: Upload photo (e.g. 1920×1080), pick mode, press Protect
    UI->>D: protect_image(photo, mode)
    D->>D: Fix EXIF rotation, downscale to working size (≤ 512 px)
    D->>P: protect(x_small, eps, codec_layer, mode options)
    loop 200 iterations
        P-->>UI: progress callback (bar updates)
    end
    P->>D: x_small + δ
    D->>D: Upscale δ (bicubic) to 1920×1080, clamp to ±eps
    D->>D: Add δ to original photo, round to 8-bit
    D->>UI: Protected photo + PNG download
    UI->>U: Preview + "Download protected photo"
```

| Mode | Budget | Shaping | Visual Quality |
|---|---|---|---|
| **Invisible** (default) | `4/255` | brightness only + texture mask `0.8` | No visible change at 100% zoom |
| **Maximum** | `8/255` | none | Strongest disruption, visible camouflage-like pattern |

---

## 📊 Evaluation Harness

`python -m eval.run` shields a dataset, saves real 8-bit files, runs both originals and protected copies through a suite of real-world social-media degradations, and measures how much protection survives.

```mermaid
flowchart LR
    DS[("Images<br/>data/images or synthetic")] --> PF["protect_fn<br/>bind_protect(protect, eps, codec)"]
    DS --> Q0["8-bit original"]
    PF --> Q1["8-bit protected"]

    Q0 & Q1 --> IMP["Imperceptibility<br/>PSNR · SSIM · LPIPS · L∞ · file size"]

    Q0 & Q1 --> ATK{"Attack suite T"}
    ATK --> J["JPEG q30–95"]
    ATK --> W["WebP"]
    ATK --> R["Rescale · crop"]
    ATK --> BL["Blur"]
    ATK --> RU["Re-upload chains"]
    ATK --> DP["Diffusion purifier<br/>(optional)"]

    J & W & R & BL & RU & DP --> EN["Encoders<br/>SD-VAE · CLIP · toy"]
    EN --> RET["Retention =<br/>dist after T / dist with no attack"]
    RET --> OUT["results.json<br/>+ survival plots"]
    IMP --> OUT

    BASE["Random-noise baseline<br/>(same eps)"] -.-> PF
```

A valid shield must beat the random-noise baseline at the same `eps`. In the smoke test (`--synthetic 2 --encoders toy`), retention after JPEG q30–95 is **~1.0** for `protect` versus **0.67–0.96** for random noise.

---

## 🎚️ Visibility vs. Protection

Measured on a 1920×1080 portrait (200 iterations, `codec_layer` in the loop). *Pull toward junk* measures how far the editor's view of the photo (downscaled to 512 px, then JPEG-75) shifts toward the junk target.

| Setting | PSNR ↑ | SSIM ↑ | Pull toward junk ↑ | Visible at 100%? |
|---|---|---|---|---|
| `eps 8` (Maximum) | ~32 dB | ~0.80 | ~36% | 🔴 Yes, camouflage-like pattern |
| `eps 8` + luma + texture mask | 37.9 dB | 0.971 | 18.5% | 🟡 Faint patches on skin |
| **`eps 4` + luma + texture mask (Invisible)** | **43.8 dB** | **0.991** | **12.2%** | 🟢 **No** |

```mermaid
quadrantChart
    title Visibility vs. protection (higher protection, lower visibility is better)
    x-axis Less visible --> More visible
    y-axis Weaker --> Stronger protection
    quadrant-1 Strong but visible
    quadrant-2 Ideal
    quadrant-3 Invisible but weak
    quadrant-4 Worst
    Maximum eps8: [0.85, 0.85]
    eps8 luma mask: [0.45, 0.45]
    Invisible eps4: [0.12, 0.30]
```

The pull metric is a fast proxy; ground truth is whether a real SD img2img edit breaks (`scripts/edit_check.py`).

---

## 🚀 Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate

# 1) PyTorch + torchvision for your platform (RTX 50xx needs a CUDA 12.8+ build)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # CUDA 13.0
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU only

# 2) Dependencies
pip install -r requirements.txt

# 3) Verify GPU visibility (otherwise runs slowly on CPU)
python -c "import torch; print(torch.cuda.is_available())"
```

Model weights download from Hugging Face on first use: SD 1.5 VAE (~335 MB) for `protect`, and optionally `sd-vae-ft-mse`/CLIP for evaluation and full SD 1.5 (~4 GB) for img2img ground-truth checks.

| Hardware | 256×256, 200 iters | 512×512, 200 iters |
|---|---|---|
| RTX 5050 Laptop GPU | ~15 s | ~60 s |
| CPU | ~4 min | ~15–20 min |

---

## 🧰 Commands

```bash
# Shield Studio: upload a photo, protect it, download it  →  http://127.0.0.1:7860
python demo/app.py [--port 7860] [--share]

# Unit tests (fast, no model downloads)
python -m pytest tests -q

# Batch protect a folder of images + log eps vs. disruption vs. visibility (outputs in runs/)
python scripts/run_protect.py --input data/images --out runs/baseline --config configs/baseline.json --codec identity --eps 4 8 12
python scripts/run_protect.py --input data/images --out runs/codec --config configs/codec_eot.json    # --codec auto = codec_layer

# Survival benchmark: protect → real attacks → retention metrics + plots (outputs in results/latest/)
python -m eval.run --synthetic 2 --protect protect:protect --encoders toy   # end-to-end smoke test
python -m eval.run --data data/images --protect protect:protect             # real run (+ random-noise baseline)
python -m eval.run --data data/images --protect protect:protect --diffusion-purifier --editor

# Ground truth: SD 1.5 img2img on originals vs. protected images (heavy; GPU recommended)
python scripts/edit_check.py --orig data/images --prot runs/codec/eps8 --out runs/codec/edits
```

Place test images in `data/images/` (see `data/images/README.txt`).

---

## ⚠️ Known Limitations & Roadmap

### Current Limitations
- **Visibility vs. strength trade-off:** The Invisible mode protects noticeably less than Maximum, and whether it consistently breaks real SD img2img edits is still under verification.
- **Codec accuracy tests:** `test_forward_matches_real_jpeg[30|50|75]`, `test_cuda_matches_cpu`, and `test_evaluate_structure` currently fail on PyTorch 2.14/2.15 (differentiable JPEG differs from Pillow's real JPEG by up to ~23/255 on a few pixels; CUDA vs. CPU differs by up to 2/255). All other tests pass.
- **Toy encoder scope:** Toy encoder runs validate pipeline wiring only; use `vae`/`clip` encoders and `edit_check.py` for real protection claims.

### Next Milestones (Full Dual-Defense Platform)
- **Tamper-Proof Provenance Stamp:** Embed an invisible cryptographic watermark alongside the adversarial perturbation to verify authentic creator media.
- **Voice & Video Shielding:** Extend EoT-based adversarial poisoning to 10-second voice clips (disrupting zero-shot voice cloners) and video frames.
- **Live Fake-Media Detector:** Lightweight browser extension/overlay that analyzes live video-call streams in under a second, flagging swapped faces and cloned voices with region and timestamp highlights.

More detail: [protect/README.md](protect/README.md) · [eval/README.md](eval/README.md)
