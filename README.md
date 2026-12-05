<div align="center">

# Synth-ID: Deepfake Shield & Live Fake-Media Detector

**A dual-defense platform that poisons media against AI cloning and detects deepfakes live in video calls.**

[![CI](https://github.com/Technomaniac143/Synth-ID/actions/workflows/ci.yml/badge.svg)](https://github.com/Technomaniac143/Synth-ID/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Lint](https://img.shields.io/badge/lint-ruff-D7FF64)
![Types](https://img.shields.io/badge/types-mypy-2A6DB2)
![License](https://img.shields.io/badge/license-MIT-green)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![Interface](https://img.shields.io/badge/interface-Gradio%20%7C%20Chrome-F97316?logo=gradio&logoColor=white)

</div>

---

## The Problem

With just a 10-second voice note or a few public photos from social media, scammers can now create frighteningly realistic fake videos and cloned voices to cheat families, impersonate bosses on video calls, or spread false news. Waiting to check whether a video is fake after it has already gone viral is too late.

People need a **two-way defense**:

1. **Protect before sharing:** a way to protect their real photos, videos and voices *before* they go online.
2. **Detect while it happens:** a fast detector that spots fake faces and cloned voices *live*, during the call.

Synth-ID is both halves, running entirely on the user's own machine.

| Defense | What the user gets | Where it lives |
|---|---|---|
| **1. Shield Studio** (before posting) | Photo, video and voice clip go in; they come out looking and sounding the same, carrying an **invisible protective layer** that makes AI face-swappers, image editors and voice cloners produce junk, plus a keyed **owner-ID stamp** that shows who published the file and whether it was altered. | `demo/app.py` (Photo · Video · Voice · Verify tabs), `python -m synthid`, `web/protect.html` (offline, in the browser) |
| **2. Live Fake-Media Detector** (during a call) | A Chrome extension that scores the call's faces and voice **every second**, flashes a clear green / amber / red alert, and highlights **the exact suspicious seconds and face regions**. | `extension/` + local service `python -m detect` |

---

## The Scenario, Step by Step

### Part 1: A creator protects a new photo and voice clip before posting

```mermaid
flowchart LR
    C["Creator's photo<br/>+ voice clip"] --> S["Shield Studio<br/>Photo / Voice tab"]
    S --> P["Protected files<br/>look & sound normal"]
    P --> U["Posted online<br/>(JPEG / resize / re-encode)"]
    U --> AI["Scammer's AI<br/>face-swap · img2img · voice clone"]
    AI --> J["Broken junk output"]
    U --> V["Verify tab<br/>owner + was it altered?"]

    style S fill:#1d4ed8,color:#fff,stroke:#1e3a8a
    style J fill:#b91c1c,color:#fff,stroke:#7f1d1d
    style V fill:#15803d,color:#fff,stroke:#14532d
```

| What the scenario asks | What Synth-ID does | Code |
|---|---|---|
| *"runs their new photo and voice clip through your Shield Studio"* | `python demo/app.py` opens Shield Studio: drop a photo on the **Photo** tab, a voice clip on the **Voice** tab (upload or record), a clip on the **Video** tab, and press **Protect**. Each output keeps the original's resolution and format, saved as `name.protected.ext`. The same pipeline runs from the command line (`python -m synthid protect`) and, for photos and video, offline in the browser (`web/protect.html`). | `demo/app.py`, `synthid/pipeline.py` |
| *"looks and sounds completely normal to humans"* | Photos and video: no pixel moves by more than **10/255** in total (3/255 owner stamp + 7/255 protective layer, `configs/default.yaml`), and a perceptual mask puts the change into texture, so smooth skin and sky get only a fraction of it. Measured through Shield Studio on a photo-like 1024×768 test image: **35.7 dB PSNR, SSIM 0.957**, owner ID verified. The lighter **Invisible** setting (4/255) measures **43.8 dB PSNR, SSIM 0.991**, with no visible change at 100% zoom ([Section 8](#8-visibility-vs-protection-trade-off)). Voice: the stamp sits 18 dB below the voice in its own frequency band (a stamped clip measures **32.2 dB SNR**), and the anti-cloning layer stays 20 dB under the speech envelope. | `protect/attack.py`, `synthid/wm_audio.py` |
| *"adds an invisible protective layer"* | **Images and video:** projected gradient descent shifts what the AI's image encoder (Stable Diffusion VAE, optionally a CLIP ensemble) "sees" toward a meaningless target. It is optimised *through* a differentiable JPEG codec with random resizes, crops and blur, so it **survives social-media re-compression**. Video gets this on every keyframe. **Voice:** the same idea against a speaker-identity encoder in the 1–4 kHz band (enabled when `speechbrain` is installed; the Voice tab says whether it ran). | `protect/`, `eval/codec.py`, `synthid/disrupt.py`, `synthid/video.py` |
| *"and a tamper-proof stamp"* | Every photo, video and voice clip carries an **owner-ID stamp**: a keyed, error-corrected watermark that survives JPEG, resizing, cropping and re-encoding but cannot be read or forged without the owner's vault key (marks made with the browser page's public demo key are labelled as such). The **Verify** tab reads it back and says whether the file is **the exact file as protected** or **changed since** (its hash is checked against an AES-256-GCM encrypted record). In a video the same ID sits in the frames *and* the audio, so a **swapped face or swapped voice shows up as a mismatch**. | `synthid/wm_image.py`, `synthid/wm_audio.py`, `synthid/vault.py`, `synthid/payload.py` |
| *"AI face-swappers and voice cloners produce broken junk when they try to copy it"* | The protective layer targets the encoders that generative editors build on, so their output degrades. This is checked against a **random-noise baseline** after real JPEG, WebP, rescale, crop, blur and re-upload chains (`python -m eval.run`), and against **real Stable Diffusion img2img edits** (`scripts/edit_check.py`). | `eval/harness.py`, `scripts/edit_check.py` |

### Part 2: A scammer joins a video call with a cloned voice and a swapped face

```mermaid
sequenceDiagram
    autonumber
    participant Call as Video call tab<br/>(Meet / Zoom web / WhatsApp web)
    participant Ext as Synth-ID extension
    participant Det as Local detector<br/>(python -m detect)
    Call->>Ext: tab audio + video (captured locally)
    loop every second
        Ext->>Det: 16 kHz voice audio + face frames
        Det->>Det: voice-clone model · face-swap model · fusion
        Det-->>Ext: verdict, per-second timeline, face boxes, heatmap
        Ext-->>Call: overlay: ✓ Likely real · ! Suspicious · ✕ Likely fake
    end
    Note over Ext,Det: Nothing is recorded or uploaded. Audio and frames live in RAM and are wiped when the call ends.
```

| What the scenario asks | What Synth-ID does | Code |
|---|---|---|
| *"during a live video call, a scammer uses a cloned voice and swapped face"* | Click the extension on the call tab. It streams the tab's audio and frames to a detector on `127.0.0.1` (web pages are refused). The **voice** branch scores every speech window with a cloned-voice classifier; the **face** branch finds and tracks up to four faces and scores each with a face-swap classifier. | `extension/`, `detect/audio.py`, `detect/video.py`, `detect/server.py` |
| *"your browser tool flashes a clear alert within a second"* | A verdict arrives **every second**. The overlay badge turns **red: "✕ Likely fake"** and a screen-reader alert fires. By default two suspicious seconds in a row are needed so a single glitch does not alarm (about 2–3 s from the swap in our tests). Set `fusion.hold_ticks: 1` to alert on the first suspicious second. | `detect/fusion.py`, `detect/engine.py`, `extension/overlay.js` |
| *"highlights the exact suspicious seconds"* | A per-second risk timeline of the last two minutes, plus a list of **suspicious moments as timestamps** (e.g. "Likely fake: 01:12 to 01:19"). It can be exported as a scores-only report. | `detect/fusion.py`, `extension/overlay.js` |
| *"and face regions"* | Each face gets a coloured outline on the video, and a suspicious face also gets an **occlusion heatmap** of where it looks altered, also given in words ("most suspicious area: upper left"). | `detect/video.py`, `extension/overlay.js` |

Every colour cue has a text equivalent, alerts are announced to screen readers, and the panel closes with Esc ([Section 6](#6-shield-studio--accessibility--efficiency)). Setup and model downloads: [detect/README.md](detect/README.md).

---

## Contents

1. [Problem Statement Alignment & Dual-Defense Scope](#1-problem-statement-alignment--dual-defense-scope)
2. [Evaluation Evidence](#2-evaluation-evidence)
3. [How It Works](#3-how-it-works)
4. [System Architecture & Code Quality](#4-system-architecture--code-quality)
5. [The Protection Engine](#5-the-protection-engine)
6. [Shield Studio — Accessibility & Efficiency](#6-shield-studio--accessibility--efficiency)
7. [Testing & Evaluation Harness](#7-testing--evaluation-harness)
8. [Visibility vs. Protection Trade-Off](#8-visibility-vs-protection-trade-off)
9. [Security & Responsible Implementation](#9-security--responsible-implementation)
10. [Setup & Hardware Benchmarks](#10-setup--hardware-benchmarks)
11. [Commands](#11-commands)
12. [Known Limitations & Roadmap](#12-known-limitations--roadmap)

---

## 1. Problem Statement Alignment & Dual-Defense Scope

Defending against modern deepfake impersonation requires a two-way architecture: **proactive poisoning before publication** and **real-time detection during live communication**.

```mermaid
flowchart TB
    subgraph L1["Layer 1: Proactive Shield Studio (Pre-Publication)"]
        direction LR
        P1["Image Shielding<br/>(Synth-ID PGD + EoT)<br/>Status: Implemented"]
        P2["Compression Survival<br/>Benchmark Harness<br/>Status: Implemented"]
        P3["Video & Voice Shielding +<br/>Owner-ID Stamp<br/>Status: Implemented"]
    end

    subgraph L2["Layer 2: Live Fake-Media Detector (Real-Time Call Defense)"]
        direction LR
        D1["Browser Extension Overlay<br/>Per-Second Face & Voice Alerts<br/>Status: Implemented (MVP)"]
    end

    U1["Creator publishes media"] --> L1
    L1 --> M["Protected Media Online<br/>AI cloners output junk"]
    U2["Live Video Call"] --> L2
    L2 --> A["Real-Time Alert +<br/>Suspicious Region/Timestamp"]

    style P1 fill:#1e40af,color:#fff,stroke:#1e3a8a
    style P2 fill:#1e40af,color:#fff,stroke:#1e3a8a
    style P3 fill:#1e40af,color:#fff,stroke:#1e3a8a
    style D1 fill:#1e40af,color:#fff,stroke:#1e3a8a
```

| Platform Component | Role in Dual-Defense Scenario | Current Status |
|---|---|---|
| **Proactive Image Shield** | Poisons creator photos before posting so AI editors produce distorted junk, even after platform re-compression. | **Implemented** (`protect/`, `eval/`, `demo/app.py`) |
| **Compression Survival Benchmark** | Proves the shield outperforms random noise after JPEG, WebP, rescaling, cropping, blur, and re-upload chains. | **Implemented** (`eval/`, `scripts/edit_check.py`) |
| **Video & Voice Shield + Owner-ID Stamp** | Video: PGD on each GOP keyframe, reused across the GOP. Voice: PGD against a speaker encoder in the 1-4 kHz band (optional, needs `speechbrain`). Every photo, video and audio file carries a keyed, error-corrected owner ID; video binds frame and audio marks so a face or voice swap shows as a mismatch. Each protection is logged in an AES-256-GCM vault. | **Implemented** (`synthid/disrupt.py`, `synthid/wm_image.py`, `synthid/wm_audio.py`, `synthid/vault.py`) |
| **Live Call Deepfake Detector** | Chrome extension + local service that scores face and voice every second during browser calls, alerts green/amber/red, and highlights suspicious timestamps and face regions. Nothing is recorded. | **Implemented (MVP)** (`detect/`, `extension/`; see [detect/README.md](detect/README.md)) |

---

## 2. Evaluation Evidence

Every claim below points at the file or CI job that proves it. CI (`.github/workflows/ci.yml`) runs lint, types, security, web and Python tests on every push; `.github/workflows/codeql.yml` adds CodeQL.

| Area | Impact | What is in place | Evidence |
|---|---|---|---|
| **Problem Statement Alignment** | High | Both halves of the deepfake-shield problem are working code: **protect before posting** (owner-ID watermark + compression-surviving adversarial perturbation for photos and video, audio watermark) and **detect during a call** (Chrome extension + local service, per-second face and voice verdicts, suspicious regions and timestamps). | `synthid/pipeline.py`, `protect/attack.py`, `detect/`, `extension/`, [Section 1](#1-problem-statement-alignment--dual-defense-scope) |
| **Code Quality** | High | Layered packages with documented import rules ([ARCHITECTURE.md](ARCHITECTURE.md)). **ruff** with pycodestyle, pyflakes, bugbear, security, annotations, pytest style, **complexity ≤ 10**, **≤ 12 branches / 50 statements / 8 arguments** and **docstrings on every public module, class, method and function**: zero findings. **mypy** with `disallow_untyped_defs`: zero errors. **ESLint** on the Chrome extension. All enforced in CI. **Architecture tests** fail the build if a package imports across layers, a module passes 450 lines, or a model download is unpinned. Config-driven experiments (`configs/`), typed dataclass settings, small pure modules for security checks (`detect/guard.py`). | `pyproject.toml`, `eslint.config.mjs`, `tests/test_architecture.py`, `.github/workflows/ci.yml`, [CONTRIBUTING.md](CONTRIBUTING.md) |
| **Security** | Medium | Local-only processing. The detector refuses web-page origins at the WebSocket handshake, caps and validates every message, limits sessions and sends security headers. **Every model download is pinned to a commit and loaded from safetensors.** AES-256-GCM vault with HKDF keys. The offline web tool's CSP allows **only its own script and stylesheet, pinned by SHA-256** (no `unsafe-inline`), and `connect-src 'none'`. **bandit** (no medium or high findings), **pip-audit** and **npm audit** block CI; **CodeQL** (Python, JavaScript, Actions) runs on every push and weekly; every GitHub Action is **pinned to a commit SHA** and kept current by **Dependabot**. | [SECURITY.md](SECURITY.md) (threat → mitigation → test), `detect/guard.py`, `protect/hub.py`, `synthid/vault.py`, `scripts/csp_hashes.py`, `.github/` |
| **Efficiency** | Medium | PGD runs at ≤ 512 px and δ is upscaled to the full-resolution original (4K stays sharp, VRAM stays flat). Tiled PGD for large images; video PGD once per GOP keyframe and reused across the GOP; detector heatmaps on a worker thread so the 1 s verdict never waits. | `synthid/disrupt.py`, `synthid/pipeline.py`, `detect/engine.py`, [Section 10](#10-setup--hardware-benchmarks) |
| **Testing** | Low | **200+ offline pytest tests** (stub, toy and fake Hugging Face / ONNX models, no downloads), **91% line coverage with an 88% floor enforced in CI**: L∞ bounds, codec-vs-libjpeg accuracy, gradients, watermark survival under JPEG, resize, crop and re-upload, vault encryption, detector fusion, WebSocket round trip, **fuzzed input checks**, model loaders always passing pinned revisions, and a **bit-exact Python ↔ browser watermark parity test**. **Node tests** (jsdom) for the live-call overlay's text alternatives, live regions and keyboard close. Survival benchmark against a random-noise baseline; SD 1.5 img2img ground truth. | `tests/`, `tests/js/`, `tests/test_web_parity.py`, `python -m eval.run`, `scripts/edit_check.py` |
| **Accessibility** | Low | No-code Gradio UI with plain-language tabs and presets; the live overlay supports screen readers, keyboard (Alt+Shift+S), colour **and** text status, and `prefers-reduced-motion`. The offline web tool has `lang`, labelled inputs, an ARIA progress bar and live status region, and visible focus rings. | `demo/app.py`, `extension/overlay.js`, `extension/overlay.css`, `web/protect.html` |


---

## 3. How It Works

```mermaid
flowchart LR
    A["Creator's Photo"] --> B["Synth-ID Shield<br/>protect()"]
    B --> C["Protected Photo<br/>(Normal to Human Eyes)"]
    C --> D["Social Media Upload<br/>JPEG · Resize · Crop"]
    D --> E["Scammer's AI Editor<br/>(SD 1.5 img2img)"]
    E --> F["Broken, Distorted Output<br/>(Design Goal)"]

    A -.-> G["Unprotected Upload"] -.-> H["Scammer's AI Editor"] -.-> I["Convincing Deepfake"]

    style B fill:#1d4ed8,color:#fff,stroke:#1e3a8a
    style F fill:#b91c1c,color:#fff,stroke:#7f1d1d
    style I fill:#15803d,color:#fff,stroke:#14532d
```

> **Note:** "Normal to Human Eyes" applies to the **Invisible** mode. See [Section 8: Visibility vs. Protection Trade-Off](#8-visibility-vs-protection-trade-off) for measured PSNR/SSIM metrics.

---

## 4. System Architecture & Code Quality

The repository is organized into decoupled modules with locked interfaces so the protection engine, differentiable codec, evaluation harness, and UI can be tested, swapped, or extended independently.

```mermaid
flowchart TB
    subgraph A["protect/ — Proactive Shield Engine"]
        direction TB
        A1["attack.py<br/>PGD Loop · ProtectConfig"]
        A2["encoder.py<br/>SD 1.5 VAE Encoder"]
        A3["targets.py<br/>Junk Target Latents"]
        A4["hub.py<br/>Pinned Model Revisions"]
        A5["codec.py<br/>load_codec()"]
    end

    subgraph B["eval/ — Codec & Survival Benchmark"]
        direction TB
        B1["codec.py<br/>Differentiable JPEG codec_layer"]
        B2["augment.py<br/>EoT Augmentations"]
        B3["harness.py<br/>evaluate() · bind_protect()"]
        B4["transforms.py<br/>Real-World Attack Suite"]
        B5["models.py · metrics.py · plots.py"]
    end

    subgraph C["Entry Points"]
        direction TB
        C1["demo/app.py<br/>Shield Studio (Gradio)"]
        C2["scripts/run_protect.py<br/>Batch Shield + Metrics"]
        C3["scripts/edit_check.py<br/>SD img2img Ground Truth"]
        C4["python -m eval.run<br/>Survival Benchmark"]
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

### Repository Layout

```text
synthid/   End-to-end workflow: modality routing, owner-ID watermark, tiled PGD, encrypted vault, CLI
protect/   PGD shield engine (SD 1.5 VAE encoder, encoder ensemble, junk targets, EoT loop, pinned models)
detect/    Live fake-media detector: local WebSocket service, input guard, face + voice models, fusion
extension/ Chrome extension: captures the call tab, shows the live overlay
eval/      Differentiable JPEG codec_layer + EoT augmentations, evaluation harness, plots
demo/      Shield Studio (Gradio): Photo / Video / Voice / Verify tabs -> Protect -> download
scripts/   run_protect.py (batch shield + metrics), edit_check.py (SD img2img ground truth)
configs/   default.yaml (shared eval config), baseline.json + codec_eot.json (ProtectConfig)
tests/     pytest suite for all modules (mock/toy encoders, zero downloads required)
docs/      PRD, SRS, project overview, development log
```

### Locked Interfaces

```python
from protect import protect  # x: (B,3,H,W) or (3,H,W) float in [0,1]; H, W multiples of 8
from eval import codec_layer, bind_protect, evaluate

x_prot = protect(x, eps=8 / 255, codec=codec_layer)  # same shape/device, |x_prot - x|_inf <= eps
y = codec_layer(x, quality=None)  # None: random JPEG q in [30, 95] + EoT; q: deterministic JPEG
results = evaluate(bind_protect(protect, 8 / 255, codec_layer), dataset)
```

- **Graceful Decoupling:** `protect.load_codec()` defaults to `eval.codec:codec_layer` and falls back to `identity_codec` if `eval` is not importable. `protect()` itself defaults to `identity_codec`.
- **Device Transparency:** Execution automatically follows `x.device` (CUDA or CPU), loading the SD 1.5 VAE onto the matching device.

---

## 5. The Protection Engine

`protect()` runs Projected Gradient Descent (PGD). Each iteration nudges pixels within an $L_\infty$ budget so the VAE latent of the **compressed and augmented** image converges toward a flat-gray junk target latent.

```mermaid
flowchart LR
    X["Photo x"] --> ADD(("x + δ"))
    D0["δ: Random Start<br/>Within Budget"] --> ADD
    ADD --> COD["codec_layer<br/>Crop · Rescale · Shift · Blur · Noise<br/>+ Differentiable JPEG q ∈ [30, 95]"]
    COD --> ENC["SD 1.5 VAE Encoder"]
    ENC --> Z["Latent z"]
    T["Junk Target Latent<br/>(Flat Gray)"] --> L
    Z --> L["Loss = ‖z − z_target‖²"]
    L --> G["∇δ Loss<br/>(Averaged Over EoT Samples)"]
    G --> S["Step: δ ← δ − α·sign(∇)<br/>luma_only → Uniform R, G, B Step"]
    S --> P["Project: |δ| ≤ Per-Pixel Budget<br/>texture_mask → Low Budget on Smooth Skin/Sky"]
    P -- "Repeat 200×<br/>(Cosine Step Decay)" --> ADD
    P --> OUT["Protected x + δ"]

    style COD fill:#d97706,color:#fff,stroke:#b45309
    style ENC fill:#6d28d9,color:#fff,stroke:#5b21b6
    style OUT fill:#1d4ed8,color:#fff,stroke:#1e3a8a
```

### Key `ProtectConfig` Parameters

Full parameter reference is available in [protect/README.md](protect/README.md).

| Option | Default | Function |
|---|---|---|
| `eps` | `8/255` | Maximum per-pixel perturbation ($L_\infty$ budget). |
| `iters` | `200` | Number of PGD optimization iterations. |
| `mode` | `target` | `target` (pull toward junk latent), `shift` (push away from original), or `hybrid`. |
| `quality_range` | `null` | `null` delegates all EoT to `codec_layer`; a range applies fixed-quality JPEG per step. |
| `texture_mask` | `0` | Concentrates perturbation in high-texture regions, keeping smooth skin and sky clean. |
| `luma_only` | `false` | Perturbs luminance only, eliminating visible chroma blotches. |

> When `codec_layer` is active and `quality_range` is unset, `codec_layer` owns all augmentation and `protect()` disables its internal `resize_range`/`max_shift` to prevent double-warping gradients.

---

## 6. Shield Studio — Accessibility & Efficiency

Real creators upload high-resolution photos, not $512\text{ px}$ thumbnails. **Shield Studio** (`demo/app.py`) pairs resource efficiency with straightforward usability:

- **Resolution-Decoupled Efficiency:** Optimizes $\delta$ at the working resolution used by generative editors ($\le 512\text{ px}$), then bicubically upscales and clamps $\delta$ onto the full-resolution original—minimizing VRAM usage and compute time while preserving 1080p/4K sharpness.
- **Video:** the Video tab runs the same resolution-decoupled PGD on each GOP keyframe (512 px short side, preset `video`, 30 iters), projected to luma and reused across the GOP, plus the owner-ID watermark in frames and audio. A 30 s 1080p clip takes ~3 min on an RTX 5050; phone rotation is applied so output is upright. Settings: `video_pgd_preset`, `video_pgd_side` in `configs/default.yaml`.
- **Voice tab:** upload or record a voice clip; it gets the owner-ID stamp and, with `speechbrain` installed, the anti-cloning layer. The status line says which ran.
- **Verify tab:** reads the owner ID from any photo, video or audio file, says whether it is the exact protected file or a changed copy, and flags face/voice swaps (frame and audio marks that disagree).
- **Accessible Design:** Two plain-language presets (**Invisible** vs. **Maximum**), automatic EXIF orientation correction, live progress bar updates per iteration, and one-click lossless PNG download.

```mermaid
sequenceDiagram
    autonumber
    actor U as Creator
    participant UI as Shield Studio (Gradio)
    participant D as demo/app.py
    participant P as protect() on GPU

    U->>UI: Upload photo (e.g. 1920x1080), select mode, click Protect
    UI->>D: protect_image(photo, mode)
    D->>D: Correct EXIF rotation, downscale to working size (<= 512 px)
    D->>P: protect(x_small, eps, codec_layer, mode options)
    loop 200 iterations
        P-->>UI: Progress callback updates bar
    end
    P->>D: Return x_small + δ
    D->>D: Bicubically upscale δ to 1920x1080, clamp to ±eps
    D->>D: Add δ to original photo, round to 8-bit
    D->>UI: Render preview + lossless PNG download
    UI->>U: Display preview and download button
```

| Mode | Budget ($\epsilon$) | Perceptual Shaping | Visual Appearance |
|---|---|---|---|
| **Invisible** (default) | `4/255` | Luminance only + texture mask `0.8` | No visible artifacts at 100% zoom. |
| **Maximum** | `8/255` | None | Strongest disruption; visible camouflage-like texture. |

---

## 7. Testing & Evaluation Harness

Validation is structured across three tiers:

1. **Unit & Contract Tests (`pytest tests -q`):** Fast, offline verification of tensor shapes, $L_\infty$ bounds, codec gradients, and harness wiring using mock/toy encoders (no model downloads).
2. **Compression Survival Benchmark (`python -m eval.run`):** Shields a dataset, writes real 8-bit files, subjects both originals and protected copies to real-world social-media degradations, and compares retention against a random-noise baseline at the same $\epsilon$.
3. **Ground-Truth Edit Check (`scripts/edit_check.py`):** Runs actual Stable Diffusion 1.5 `img2img` edits on originals versus protected images.

```mermaid
flowchart LR
    DS[("Dataset<br/>data/images or Synthetic")] --> PF["protect_fn<br/>bind_protect(protect, eps, codec)"]
    DS --> Q0["8-bit Original"]
    PF --> Q1["8-bit Protected"]

    Q0 & Q1 --> IMP["Imperceptibility<br/>PSNR · SSIM · LPIPS · L∞ · File Size"]

    Q0 & Q1 --> ATK{"Real-World Attack Suite T"}
    ATK --> J["JPEG q30–95"]
    ATK --> W["WebP"]
    ATK --> R["Rescale · Crop"]
    ATK --> BL["Blur"]
    ATK --> RU["Re-Upload Chains"]
    ATK --> DP["Diffusion Purifier<br/>(Optional)"]

    J & W & R & BL & RU & DP --> EN["Encoders<br/>SD-VAE · CLIP · Toy"]
    EN --> RET["Retention =<br/>dist(after T) / dist(no attack)"]
    RET --> OUT["results.json<br/>+ Survival Plots"]
    IMP --> OUT

    BASE["Random-Noise Baseline<br/>(Same eps)"] -.-> PF
```

A valid shield must outperform the random-noise baseline at the same $\epsilon$. Smoothing attacks strip unoptimised noise: in the smoke test (`--synthetic 2 --encoders toy`), random noise keeps only **~18%** of its residual after `blur_s2` and **~38%** after `rescale_0.5`. Toy-encoder runs check wiring only; use the `vae` encoder and `edit_check.py` for protection claims.

---

## 8. Visibility vs. Protection Trade-Off

Measured on a $1920 \times 1080$ portrait (200 iterations, `codec_layer` in the loop). *Pull toward junk* measures how far the editor's view of the photo (downscaled to $512\text{ px}$, then compressed at JPEG-75) shifts toward the junk target latent.

| Setting | PSNR ($\uparrow$) | SSIM ($\uparrow$) | Pull Toward Junk ($\uparrow$) | Visible at 100% Zoom? |
|---|---|---|---|---|
| `eps 8` (Maximum) | ~32 dB | ~0.80 | ~36% | Yes — camouflage-like pattern |
| `eps 8` + luma + texture mask | 37.9 dB | 0.971 | 18.5% | Slight — faint patches on smooth skin |
| **`eps 4` + luma + texture mask (Invisible)** | **43.8 dB** | **0.991** | **12.2%** | **No** |

```mermaid
quadrantChart
    title Visibility vs. Protection Trade-Off
    x-axis Less Visible --> More Visible
    y-axis Weaker Protection --> Stronger Protection
    quadrant-1 Strong but Visible
    quadrant-2 Ideal Target Zone
    quadrant-3 Invisible but Weaker
    quadrant-4 Ineffective
    Maximum (eps 8): [0.85, 0.85]
    eps 8 + Luma + Mask: [0.45, 0.45]
    Invisible (eps 4): [0.12, 0.30]
```

The pull metric serves as a fast optimization proxy; ground truth is whether a real Stable Diffusion `img2img` edit fails (`scripts/edit_check.py`).

---

## 9. Security & Responsible Implementation

- **Local-First Privacy:** All perturbation and evaluation runs locally on the user's GPU or CPU. Personal photos are never transmitted to external APIs or stored on third-party servers.
- **Strictly Bounded Modifications:** Perturbations are hard-clamped to $[-\epsilon, +\epsilon]$ in $L_\infty$ norm and quantized to valid 8-bit image ranges prior to export.
- **Hardened Local Services:** The live detector only accepts the extension (Origin check), validates and caps every message, and sends security headers; model downloads are pinned to commits and loaded from safetensors. Full threat model: [SECURITY.md](SECURITY.md).
- **Transparent Security Boundaries:** Synth-ID is a defensive disruption layer, not an absolute cryptographic guarantee. Trade-offs between invisibility and protection strength, along with known codec precision discrepancies, are documented openly so users can make informed decisions.

---

## 10. Setup & Hardware Benchmarks

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# 1) Install PyTorch + torchvision for your platform (RTX 50xx requires CUDA 12.8+)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # CUDA 13.0
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU only

# 2) Install remaining dependencies
pip install -r requirements.txt        # requirements-dev.txt adds pytest, ruff, bandit

# 3) Verify GPU availability (otherwise runs on CPU)
python -c "import torch; print(torch.cuda.is_available())"
```

Model weights download automatically from Hugging Face on first use: SD 1.5 VAE (~335 MB) for `protect`, and optionally `sd-vae-ft-mse`/CLIP for evaluation and full SD 1.5 (~4 GB) for `img2img` ground-truth checks.

| Hardware | $256 \times 256$, 200 Iters | $512 \times 512$, 200 Iters |
|---|---|---|
| RTX 5050 Laptop GPU | ~15 s | ~60 s |
| CPU | ~4 min | ~15–20 min |

---

## 11. Commands

```bash
# Shield Studio: Photo / Video / Voice / Verify tabs -> http://127.0.0.1:7860
python demo/app.py [--port 7860] [--share]

# Quality gate (same as CI): lint, types, security, tests
ruff check .
mypy                              # settings in pyproject.toml
bandit -c pyproject.toml -r protect eval synthid detect demo scripts --severity-level medium
python scripts/csp_hashes.py --check
python -m pytest --cov            # fast, offline, no model downloads; fails under 88% coverage
npm ci && npm run lint && npm test   # extension lint + overlay and web-watermark tests (Node 20+)

# Batch protect a folder of images + log eps vs. disruption vs. visibility (outputs in runs/)
python scripts/run_protect.py --input data/images --out runs/baseline --config configs/baseline.json --codec identity --eps 4 8 12
python scripts/run_protect.py --input data/images --out runs/codec --config configs/codec_eot.json

# Survival benchmark: protect -> real attacks -> retention metrics + plots (outputs in results/latest/)
python -m eval.run --synthetic 2 --protect protect:protect --encoders toy   # end-to-end smoke test
python -m eval.run --data data/images --protect protect:protect             # real run (+ random-noise baseline)
python -m eval.run --data data/images --protect protect:protect --diffusion-purifier --editor

# Ground truth: SD 1.5 img2img on originals vs. protected images (GPU recommended)
python scripts/edit_check.py --orig data/images --prot runs/codec/eps8 --out runs/codec/edits
```

Place test images in `data/images/` (see `data/images/README.txt`).

```bash
# Live Fake-Media Detector (full setup and model downloads: detect/README.md)
python -m detect                                              # local service on ws://127.0.0.1:8765/ws
python scripts/run_detect_file.py clip.mp4 --raw              # offline per-second timeline for a recorded clip
python scripts/stream_clip_to_detector.py clip.mp4            # stream a clip to the service like a live call
python -m pytest tests/test_detect.py -q                      # detector tests (stub models, no downloads)
# then load extension/ in chrome://extensions (Developer mode -> Load unpacked) and click it on a call tab
```

---

## 12. Known Limitations & Roadmap

### Current Limitations

- **Visibility vs. Strength Trade-Off:** The **Invisible** mode offers noticeably lower latent disruption than **Maximum**; whether it consistently breaks real SD `img2img` edits across diverse prompts is still under verification.
- **Codec Precision:** The differentiable JPEG matches libjpeg to > 40 dB PSNR with mean error < 1/255; at low quality up to 0.25% of pixels on sharp edges differ by more than 12/255, because libjpeg rounds in an integer DCT. The tests bound exactly this.
- **Toy Encoder Scope:** Toy encoder runs validate pipeline wiring only; use `vae`/`clip` encoders and `edit_check.py` for empirical protection claims.

### Roadmap (Full Dual-Defense Platform)

- **Signed Provenance:** The owner-ID stamp is a keyed 32-bit ID checked against the local vault. Next: a public-key signature over the file hash (C2PA-style manifest) so anyone can verify authorship without the vault key.
- **Voice Shield Evidence:** Voice disruption is implemented (`synthid/disrupt.py`); next is measuring it against current zero-shot voice cloners, the way `scripts/edit_check.py` does for SD img2img.
- **Live Detector Hardening:** The MVP (`detect/`, `extension/`) alerts within ~2-3 s of a face swap in tests. Next: fine-tune both models on call-compressed audio/video, a stronger face detector than Haar, a faster first-stage voice model, and verify the cloned-voice branch end to end.

Further documentation: [ARCHITECTURE.md](ARCHITECTURE.md) | [SECURITY.md](SECURITY.md) | [CONTRIBUTING.md](CONTRIBUTING.md) | [protect/README.md](protect/README.md) | [eval/README.md](eval/README.md) | [detect/README.md](detect/README.md)
