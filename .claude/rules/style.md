# House style

Inferred from `packages/bioweave/src/bioweave/registry.py`, then confirmed with the user in task 0.2 (2026-12-15; answers in the STATUS.md Decisions log).

## Rules

- Python 3.13 syntax: built-in generics, PEP 695 type parameters (`class Registry[T]:`), `X | None`.
- `from __future__ import annotations` at the top of every module.
- Type hints on every public function and method, including return types.
- Docstrings on public classes and functions, with a short usage example where it helps.
- Ruff for linting and formatting.
- No code that runs at import time: scripts get a `main()` and an `if __name__ == "__main__":` guard.
- No hardcoded absolute paths; paths come from config objects or arguments.
- Use the `bioweave.Registry` pattern for things selected by name (datasets, modalities, backbones).
- Config: Hydra/OmegaConf, same as bfm-model, for all packages including new code.
- Logging: stdlib `logging` with `logger = logging.getLogger(__name__)` in library code. `print` is allowed only in `scripts/` and notebooks.
- CLI: scripts parse arguments with stdlib `argparse` inside `main()`. No typer.
- Docstrings: Google style (`Args:`, `Returns:`, `Raises:` sections).
- Line length: 88 (ruff default, nothing set in `pyproject.toml`).
- Tests: unit tests per package in `packages/*/tests`. The top-level `tests/` holds only golden and cross-package tests.
