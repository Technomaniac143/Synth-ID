# protect/: Person A, Protection Engine

PGD protector that pushes Stable Diffusion 1.5's VAE latent of an image toward a junk target
under a hard L∞ cap, with Person B's differentiable codec optionally in the loop.

## Interface (locked with Person B)

```python
from protect import protect, ProtectConfig

x_prot = protect(x, eps=8/255, codec=codec_layer)          # x: (B,3,H,W) or (3,H,W), [0,1]
x_prot, info = protect(x, 8/255, codec_layer, config=cfg, return_info=True, iters=100)
```

- `codec(x, quality=None) -> Tensor` in [0,1], differentiable. `protect()` defaults to `identity_codec`;
  `load_codec()` / `run_protect.py --codec auto` resolve to Person B's `eval.codec:codec_layer`
  (falling back to `identity_codec` if `eval` is not importable).
  If `quality_range` is set, `protect` samples q per iteration and calls `codec(x, quality=q)`;
  otherwise it calls `codec(x)`, leaving B's codec to randomize (random quality 30-95 **plus** its own
  crop/rescale/shift/blur/noise EoT). With B's codec and `quality_range=null`, `protect` therefore
  ignores its own `resize_range`/`max_shift` (with a warning) so gradients are not double-warped.
- If the codec crops or resizes, the target latent is resized to match (bilinear).
- Output: detached tensor with the same shape, `|x_prot - x|∞ ≤ eps`, values in [0,1].
- H and W should be multiples of 8 (`protect.io.load_image` handles this).
- For B's `evaluate(protect_fn, dataset)`: `eval.bind_protect(protect, 8/255, codec_layer, config=cfg)`.
- Device: everything follows `x.device`; the default SD VAE is loaded on the image's device.

## Config (`ProtectConfig`, JSON in `configs/`)

| key | default | meaning |
|---|---|---|
| eps | 8/255 | L∞ budget |
| iters | 200 | PGD iterations |
| step_size | eps/10 | initial step; decays per `step_schedule` (cosine) to `min_step_frac`×step |
| mode | target | `target` (junk latent), `shift` (away from original), `hybrid` |
| dist | l2 | `l2` or `cosine` |
| target | gray | `gray`, `pattern` (checkerboard), `noise` (structured), or an image path |
| quality_range | null | e.g. [30, 95]: sampled per iteration and passed to codec |
| eot_samples | 1 | gradient samples averaged per step (EoT) |
| resize_range / max_shift | null / 0 | A-side EoT: random rescale and circular shift |
| grad_smooth | 0 | odd box-blur on the gradient (low-frequency bias, helps JPEG survival) |
| texture_mask | 0 | per-pixel budget: smooth pixels get eps·(1−s), textured pixels up to eps (hides the change where eyes don't notice it) |
| luma_only | false | change brightness only (same delta on R, G, B), which avoids colour blotches |

`protect(..., callback=fn)` calls `fn(done_iters, total_iters)` after each iteration (used by the demo's progress bar).

Visibility vs. protection on a 1920×1080 portrait (codec_layer in the loop, 200 iters, protection = pull of the
editor's view, i.e. 512 px + JPEG-75, toward the junk latent):

| setting | PSNR | SSIM | pull toward junk | visible at 100%? |
|---|---|---|---|---|
| eps 8 (default) | ~32 dB | ~0.80 | ~36% | yes, camouflage-like pattern |
| eps 8 + luma_only + texture_mask 0.8 | 37.9 dB | 0.971 | 18.5% | faint patches on skin |
| eps 4 + luma_only + texture_mask 0.8 | 43.8 dB | 0.991 | 12.2% | no (demo's "Invisible" mode) |

Stronger protection is more visible; no setting found so far gives both.

- `configs/baseline.json`: no EoT; run with `--codec identity` for the no-compression baseline.
- `configs/codec_eot.json`: `codec_layer` in the loop called with `quality=None`, so B's codec owns all EoT
  (quality 30-95, crop, rescale, shift, ...); A-side `quality_range`/`resize_range`/`max_shift` are off;
  2 EoT samples per step and gradient smoothing.

## Running

```bash
python -m pytest tests -q                                   # fast, mock encoder, no download
python scripts/run_protect.py --input data/images --out runs/baseline --config configs/baseline.json --codec identity --eps 4 8 12
python scripts/run_protect.py --input data/images --out runs/codec --config configs/codec_eot.json   # --codec auto = codec_layer
python scripts/edit_check.py --orig data/images --prot runs/baseline/eps8 --out runs/baseline/edits
```

`run_protect.py` writes protected PNGs, `results.jsonl`, `summary.csv` (ε vs. disruption vs. PSNR/SSIM/LPIPS)
and a real-JPEG survival spot check (`jpeg{q}_shift_l2`, `jpeg{q}_target_l2`).
`edit_check.py` writes `[orig | orig edit | protected | protected edit]` grids, which give ground truth
because latent distance alone is not proof of disruption.

## Timing (CPU, measured)
On CPU the SD VAE runs at about 1.3 s per PGD iteration at 256×256, and roughly 4× that at 512×512.
200 iterations at 512 takes about 15-20 min per image on CPU, so use a GPU for sweeps.
The first VAE load downloads about 330 MB.
