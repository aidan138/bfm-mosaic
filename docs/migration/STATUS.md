# Migration status

Claude updates this file at the end of every task. It is how a new session knows where things stand.

## Current

- Phase: 0
- Next task: 0.3
- Waiting on user: no

## Decisions log

Each answer the user gives to an ASK goes here, so it is never asked again.

| Date | Task | Question | Answer |
|---|---|---|---|
| 2026-12-15 | 0.1 | How to make `reference/` read-only on Windows/NTFS (chmod leaves dirs writable)? | `chmod -R a-w` plus `attrib +R /S /D`; no ACL deny. Edit(/reference/**) deny rule and CLAUDE.md guard against new files. |
| 2026-12-15 | 0.1 | pytest collects the forks' tests from `reference/`. How to stop it? | Root `pyproject.toml`: `[tool.pytest.ini_options]` `testpaths = ["tests", "packages"]` + `norecursedirs` including `reference`. 0.4 adds markers to the same table. |
| 2026-12-15 | 0.1 | ruff fails with 17 errors in `notebooks/biocube_bioanalyst_recreation.ipynb` (there before 0.1). What to do? | Add `notebooks` to ruff `extend-exclude` until task 3.4 rewrites the notebook. Don't edit the notebook. |
| 2026-12-15 | 0.2 | Config objects for new code? | Hydra/OmegaConf everywhere, same as bfm-model. |
| 2026-12-15 | 0.2 | Logging, and is `print` allowed? | stdlib `logging` in library code; `print` only in `scripts/` and notebooks. |
| 2026-12-15 | 0.2 | CLI library for scripts? | argparse (no typer). |
| 2026-12-15 | 0.2 | Docstring format? | Google style. |
| 2026-12-15 | 0.2 | Line length? | 88 (ruff default, no config). |
| 2026-12-15 | 0.2 | Test layout? | Per package `packages/*/tests`; top-level `tests/` only for golden/cross-package. |

## Gate results

| Date | Task | Gate | Result | Where run | Notes |
|---|---|---|---|---|---|
| 2026-12-15 | 0.1 | reference check | pass | local (Windows) | `bfm-data` HEAD `3a42c3c`, `bfm-model` HEAD `e8629b1`; upstream `bf7cac2` / `2aaf9cb` are ancestors; 0 of 270 files writable; `git check-ignore` matches `reference/`; git status clean apart from tracked edits. |
| 2026-12-15 | 0.1 | G-lint (sanity, phase gate is after 0.4) | ruff pass; pytest collects 0 tests (exit 5) | local (Windows) | No tests exist yet (added in 0.4). Rule set unchanged by the new `[tool.ruff]` table. |
| 2026-12-15 | 0.2 | ruff check + format --check (sanity; G-lint after 0.4) | pass | local (Windows) | No code changed; 8 files already formatted. |

## Task log

Newest first. One entry per finished task: what changed, commit hash, anything left open.

- **0.2** (2026-12-15): House style confirmed. `.claude/rules/style.md`: six answers moved into Rules, Open questions section deleted. No code or config change (line length stays at ruff's 88). Open: (a) ruff pydocstyle (`D`, convention google) and `T20` (print) rules are not enabled; turning them on would be a tooling change, so ask first. (b) `atlas/registry.py` declares `T = TypeVar("T")` and also uses PEP 695 `class Registry[T]`, so the TypeVar is redundant; left as is. Commit: see `git log --grep "migration 0.2"`.

- **0.1** (2026-12-15): `reference/` added to `.gitignore`. Cloned `aidan138/bfm-data` @ `3a42c3c` and `aidan138/bfm-model` @ `e8629b1` into `reference/` (detached HEAD), made read-only (chmod + attrib). Root `pyproject.toml`: pytest `testpaths`/`norecursedirs`, ruff `extend-exclude = ["notebooks"]`. Open: on clone, git-lfs warned that `test/test_bfm_alternate_version/data/AirQuality.xlsx` in a fork is committed as a full file, not an LFS pointer (harmless for reference use). Commit: see `git log --grep "migration 0.1"`.
