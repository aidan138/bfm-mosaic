# House style

Inferred from `packages/atlas/src/atlas/registry.py`. Items under "Open questions" are unconfirmed: Claude asks about them in task 0.2, moves the answers into the rules list, and deletes the section.

## Rules

- Python 3.13 syntax: built-in generics, PEP 695 type parameters (`class Registry[T]:`), `X | None`.
- `from __future__ import annotations` at the top of every module.
- Type hints on every public function and method, including return types.
- Docstrings on public classes and functions, with a short usage example where it helps.
- Ruff for linting and formatting.
- No code that runs at import time: scripts get a `main()` and an `if __name__ == "__main__":` guard.
- No hardcoded absolute paths; paths come from config objects or arguments.
- Use the `atlas.Registry` pattern for things selected by name (datasets, modalities, backbones).

## Open questions (ask in 0.2)

- Config: dataclasses, pydantic, or Hydra/OmegaConf (bfm-model already uses Hydra)?
- Logging: stdlib `logging`, or something else? Should `print` be allowed in scripts?
- CLI: typer (used upstream), argparse, or none?
- Docstring format: Google, NumPy, or plain?
- Line length (upstream uses 130; ruff default is 88)?
- Test layout: per package (`packages/*/tests`) or top-level `tests/`?
