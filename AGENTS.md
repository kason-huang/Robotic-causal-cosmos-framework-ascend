# Repository Guidelines

## Project Structure & Module Organization

`cosmos_framework/` contains the Python implementation: `data/`, `model/`, `trainer/`, and `checkpoint/` support training; `inference/` contains batch inference and Ray serving. Keep training and inference dependencies separate. CLI entry points live in `cosmos_framework/scripts/`. Backend integrations live in `packages/`; LeRobot code lives in `lerobot/`. Experiment recipes and launchers are under `examples/`, sample inputs under `inputs/`, and reference documentation under `docs/`. Tests are colocated as `*_test.py`, with additional fixtures in `tests/data/`.

## Build, Test, and Development Commands

- `just`: list available recipes.
- `just install`: install Python and synchronize the selected CUDA training environment; `CUDA_NAME=cu130 just install` selects CUDA 13.0.
- `uv build`: build Python distributions using Hatchling.
- `just lint`: run pre-commit checks and automatic fixes; inspect the resulting diff.
- `uv run ruff check .` and `uv run ruff format --check .`: check Python style.
- `just test-list` and `just test-single <path>`: discover tests and run a selected test.
- `just test` / `just test-coverage`: run CPU/GPU smoke tests, optionally collecting coverage.
- `python -m cosmos_framework.scripts.train --sft-toml=examples/toml/sft_config/<recipe>.toml`: launch training in the configured environment.

The training entry point includes `torch_npu` adaptation, but installation recipes and GPU test discovery remain CUDA-oriented. Validate Ascend dependencies and device assumptions before running them; see `docs/setup.md`.

## Coding Style & Naming Conventions

Use four-space indentation, `snake_case` functions/modules, and `PascalCase` classes. Follow Ruff formatting, import sorting, and the configured 120-character line length. Preserve existing license headers and keep changes focused. After Markdown edits, run `pre-commit run rumdl-fmt --files AGENTS.md` (substitute the changed files) until clean.

## Testing Guidelines

Use pytest and name files `*_test.py`. Mark hardware requirements with `gpus(n)` and test tiers with `level(l)`; `manual` tests require explicit selection. Add regression tests for behavioral fixes. Test logs live in `outputs/pytest/`; coverage artifacts live in `outputs/coverage/`. No numeric coverage threshold is configured. Report hardware, commands, and skipped checks.

## Commit & Pull Request Guidelines

History uses descriptive imperative subjects, often `fix(action): ...` or `perf(action): ...`. Sign off every commit with `git commit -s`. Keep PRs draft until ready for review; describe the change, link relevant issues, and include validation results. All submissions require review.

## Configuration & Security

Keep secrets, datasets, checkpoints, and generated outputs out of commits. Preserve the exact uv pin in `pyproject.toml`; regenerate `uv.lock` with that version when dependencies change. Consult `.agents/skills/` for task-specific guidance and cite code or documentation locations when explaining repository behavior.
