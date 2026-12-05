# Synth-ID: compression-surviving protective watermarking

Embeds an imperceptible signal in **images, video and voice** that (1) makes AI editors,
deepfake and cloning tools produce junk, and (2) carries an error-corrected **owner ID** that can
be recovered after JPEG, H.264/H.265, MP3/AAC/Opus, resizing, cropping and re-uploads. One
pipeline ties together Person A's protection engine (`protect/`) and Person B's codec layer,
attack suite and demo (`eval/`, `demo/`).

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # GPU build first
pip install -r requirements.txt                                                    # + ffmpeg on PATH

python -m synthid protect photo.jpg clip.mp4 voice.mp3 --owner "your name"
python -m synthid verify photo.protected.jpg some_reupload.png
python -m synthid records list            # encrypted verification records
python -m synthid records delete --owner "your name"
python demo/app.py --share                # one-button app: upload, Protect, download (public link)
python demo/lab.py                        # lab: metrics, attacks, survival curves, AI-edit test, verify
```

`web/protect.html` is the same one-button flow running entirely in the browser (photos in any
browser, H.264/HEVC video in Chrome/Edge via WebCodecs). It returns the file at its original
resolution, format, frame rate, rotation and audio, with the owner watermark; the AI-disruption
layer and the audio watermark need the Python pipeline. Browser H.264 encoders need about 1.5x the
source bitrate to match its quality, so browser-protected video is ~30-45 % larger; the
Python/x264 path stays within 2-5 %.

Without PyTorch the pipeline still runs end to end in **watermark-only** mode and says so.

## How the workflow maps to the code

| Workflow step | Where | What it does |
|---|---|---|
| 1. Input and routing | `synthid/router.py` | Sniffs content (not the extension): image / video / audio + container and codec |
| 2. Preprocessing | `synthid/media_io.py`, `synthid/masks.py` | Images whole (PGD in 512 px tiles), video one GOP at a time through ffmpeg pipes, audio in 3 s PGD windows. Perceptual masks: luma texture + chroma + brightness for pixels, smoothed host spectral envelope for audio |
| 3. Protection | `synthid/disrupt.py` → `protect/` + `eval/codec.py` | **Image**: Person A's PGD toward a junk VAE latent, per-pixel budget `eps * mask`, low-frequency gradient smoothing, rate penalty, Person B's `CodecLayer` in the loop. **Video**: PGD on each GOP's I-frame, projected to luma and reused across the GOP (temporally consistent, strongest on I-frames). **Voice**: PGD against an ECAPA speaker encoder, 1-4 kHz only, below the host envelope, through a phone-band / mu-law / noise codec proxy (needs `speechbrain`) |
| 3. Redundancy layer | `synthid/payload.py`, `wm_image.py`, `wm_audio.py` | 32-bit owner tag + CRC-16 → rate-½ K=7 convolutional code (108 bits), soft Viterbi. Image/video: keyed 128 px tile of 4 px cells (mid-frequency), repeated over the frame, sync pattern for crop offsets, blind resize estimation. Audio: band-limited spread spectrum at 1-3.5 kHz, shaped by the host so it sits 18 dB under it per time-frequency cell |
| 4. Embedding | `synthid/pipeline.py` | Watermark first, then PGD on the watermarked pixels, inside one hard total L∞ cap (default 10/255 = 3 watermark + 7 disruption). JPEG sources are re-encoded on their **own quantisation tables** (codec-aware). Video gets the same owner ID in frames and audio (**cross-modal binding**) |
| 5. Output and storage | `synthid/pipeline.py`, `synthid/vault.py` | Writes only the protected file (no sidecar), self-verifies it, stores a ~500-byte AES-256-GCM record `{owner, owner_tag, file sha256, key id, seed, retention}`; `--delete-original`; scratch in an auto-deleted temp dir; records expire and can be deleted |
| Training / evaluation | `protect/`, `eval/`, `scripts/` | Unchanged Person A/B tooling: `scripts/run_protect.py`, `scripts/edit_check.py`, `python -m eval.run` survival curves |

Verification is blind: `verify` needs the watermark key (derived from the vault's master key,
or `SYNTHID_WM_KEY`), never the original. For video it reports whether frames and audio carry
the same owner ("match"), or only one of them (a sign of a face or voice swap).

## Measured results (this commit, CPU, watermark layer)

Real content: matplotlib's Grace Hopper photo (512×600), flite TTS speech (25 s), and a 12 s
640×480 pan over the photo with that speech as its AAC track. Watermark at 3/255.

| Medium | Imperceptibility / size | Owner ID survives | Fails |
|---|---|---|---|
| Image | PSNR 41.8 dB, SSIM 0.984, **+1.9 %** file size, L∞ 3 | JPEG Q30, WebP Q50/60, rescale 0.5/0.75, 3-hop re-upload (resize 0.8 → 0.9, Q85/80/70), 64 % crop + JPEG, blur σ 1, screenshot rescale, with a 5/255 PGD-sized perturbation on top | crop to 256×300 px at 3/255 (passes at 4/255) |
| Large photo (1536×1800, grid ×3) | PSNR 42.6 dB, +0.6 % (JPEG) / +3.6 % (PNG) | native size, and downscaled to 0.7 / 0.5 / 0.25 + JPEG Q75 (phone photo → social size) | |
| Voice | SNR 41 dB (mark 18 dB under the host, in band only), +0 % size | MP3 32/64/128k, AAC 96k, Opus 32k, Opus 16k VoIP, 8 kHz phone band, 7-8 s cut, resampling | very short clips (< ~5 s) on quiet hosts |
| Video | PSNR 41.7 dB, **+3.6 %** size | H.264 CRF 28/32, HEVC CRF 30, VP9 200 kbps, half-res + CRF 26, 75 % crop + 15 fps, WhatsApp-like 426 px / 250 kbps; audio/video swap detected | frames at CRF 35 (≈100 kbps); the audio track still identifies the owner then |

No false positives on any unprotected image, clip or recording. Reproduce with
`python -m pytest tests/test_synthid.py -q` (21 tests, no torch needed).

**Not measured here:** the AI-disruption strength (PGD). It needs PyTorch and the SD VAE,
which this commit's test machine did not have; `tests/test_disrupt.py` and
`tests/test_protect.py` cover it with mock encoders. Run `scripts/edit_check.py` and
`python -m eval.run --protect protect:protect` on a GPU to get the edit grids and survival curves.

## Settings (`configs/default.yaml`, `synthid:` section)

`eps_255` (total budget, default 10), `wm_strength_255` (3), `disrupt` (`auto` runs PGD for
images when torch is installed and for video only with CUDA), `preset`
(`configs/protect/pipeline.json` for GPU, `fast.json` for CPU), `video_crf`, `video_min_bpp`
(bitrate floor so the mark survives), `retention_days`, `delete_original`. PGD presets keep
Person A's loss choices and leave JPEG quality to Person B's codec so its full EoT chain runs.

## Layout

```
synthid/   integration: router, masks, payload (ECC), wm_image, wm_audio, disrupt, pipeline, vault, cli
protect/   Person A: PGD protector (now with per-pixel mask budget and rate penalty)
eval/      Person B: differentiable JPEG + EoT, real-codec attack suite, harness, plots
demo/      app.py: one-button Protect app; lab.py: metrics / attacks / survival / AI edit / verify
web/       protect.html: in-browser Protect (no install)
scripts/   Person A: run_protect.py sweeps, edit_check.py SD img2img ground truth
configs/   default.yaml (shared) + protect/*.json PGD presets
tests/     test_synthid (no torch), test_disrupt + test_protect (torch, mock encoders), test_codec/eval/demo
```

## Known limits

Stronger survival needs a stronger, more visible signal. Diffusion purification and new model
versions erode the disruption layer, so it needs retraining over time; the owner-ID mark is
more durable but is not cryptographic proof. Over-the-air audio and speed changes are not
handled. Treat this as one layer next to provenance metadata (C2PA), platform policy and legal
safeguards.
