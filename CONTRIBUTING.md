# Contributing to Synth-ID

## Set up

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -r requirements-dev.txt
```

## Before you push

```bash
ruff check .                              # lint, zero findings
pytest --cov                              # offline: stub models, no downloads
bandit -c pyproject.toml -r protect eval synthid detect demo scripts --severity-level medium
```

CI runs the same three jobs on every push and pull request (`.github/workflows/ci.yml`).

## Rules the code follows

| Rule | Enforced by |
| --- | --- |
| Cyclomatic complexity ≤ 10 per function | ruff `C90` |
| Imports sorted, no unused names, modern syntax | ruff `I`, `F`, `UP` |
| Likely bugs and security smells fail the build | ruff `B`, `S`; bandit |
| Every public function and class has a docstring | ruff `D101`, `D103` |
| Package layering (see ARCHITECTURE.md), modules ≤ 450 lines, pinned model downloads | `tests/test_architecture.py` |
| Model downloads pinned to a commit | `protect/hub.py` |
| Input from outside the process is validated before use | e.g. `detect/guard.py`, `synthid/router.py` |

Known debt: five long option pipelines (`protect.attack.protect`, `eval.harness.evaluate` and three CLI `main`s) carry a `noqa: C901` and should be split into small steps. The code base is not auto-formatted yet, so open branches merge cleanly; `ruff format` will follow once they land.

## Tests

Every change comes with tests. Unit tests use stub or toy encoders, so they run offline on CPU. Claims about real protection need `scripts/edit_check.py` (SD 1.5 img2img) on a GPU.

## Commits

Use small commits with imperative messages that say what changed and why. Never commit `.env`, `models/` or anything from `~/.synthid`.
