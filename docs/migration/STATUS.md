# Migration status

Claude updates this file at the end of every task. It is how a new session knows where things stand.

## Current

- Phase: 2 (Phase 1 done; still open from Phase 0, USER: tag `migration-reference` on both forks and push the tags)
- Next task: 2.2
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
| 2026-12-15 | 0.3 | Where to do the dry run? | Throwaway uv project in the session scratchpad (copy of root workspace + atlas), not a git branch. |
| 2026-12-15 | 0.3 | Which deps to check? | All 17 poetry main deps of bfm-model, fork version floors kept. |
| 2026-12-15 | 0.3 | How deep? | `uv lock` for linux x86_64 + win_amd64, then `uv sync` on Windows plus an import smoke test. |
| 2026-12-15 | 0.4 | When do `gpu` / `data` tests skip? | `gpu`: `$BFM_GOLDEN_DIR` unset or no CUDA (torch imported lazily). `data`: `$BIOCUBE_ROOT` or `$BFM_GOLDEN_DIR` unset. |
| 2026-12-15 | 0.4 | Empty suite makes pytest exit 5. How does G-lint pass? | Self-test `tests/test_conftest.py` with pytest's built-in pytester. |
| 2026-12-15 | 0.4 | Should the skips cover `packages/*/tests` too? | No: `tests/conftest.py` only, as the plan says. Decide later if a package test needs data. |
| 2026-12-15 | 0.4 | `--strict-markers`? | Yes, in root pytest `addopts`. |
| 2026-12-15 | 1.1 | Which months for the golden set? | `--start 2020-01-01 --end 2020-05-01`: 4 batch files (2020-01..04), 3 prediction samples (pretrain mode pairs file i with i+1). Script fails if no file has NaNs in Land/Agriculture/Forest. |
| 2026-12-15 | 1.1 | Fork's `trainer.predict` path zero-fills only land/agriculture/forest/vegetation, but CLAUDE.md says all groups. Which for golden predictions? | All groups: wrap the fork's collate with `nan_to_num` on every field except `batch_metadata` (notebook cell 44). |
| 2026-12-15 | 1.1 | Prediction file format? | Plain nested dicts/lists/tensors via `torch.save`, loadable with `weights_only=True` and without the fork (namedtuples become dicts with the same field names). |
| 2026-12-15 | 1.1 | Save the second determinism run? | Yes, `predictions_run2.pt` next to `predictions.pt`; diff stats also in the manifest. |
| 2026-12-16 | 1.2 | First Colab run: missing keys are 11 `encoder._latent_parameter_list.N` + 3 `backbone.encoder_layers.0.downsample.identity_*` (upstream `f695458`), not 14 latent keys. What now? | Correct PLAN.md and CLAUDE.md to that exact set; the script checks the exact set and hooks `identity_norm`/`identity_expansion`, exiting if they are called during prediction. |
| 2026-12-16 | 1.3 | Write the tolerance and fixture location into PLAN.md? | Yes: new rows in Fixed reference points (approved). |
| 2026-12-16 | 1.3 | G-model tolerance? | Two-tier: bitwise (NaN-equal) when torch/CUDA/GPU match the manifest; otherwise `allclose(rtol=1.6e-2, atol=1e-5)`, NaN-equal, max diff reported, and the gate result records which tier passed. |
| 2026-12-16 | 2.1 | Where does `batch_statistics/` go? | Package root `packages/bioanalyst/batch_statistics/` (fork layout, not shipped in the wheel, no code change). |
| 2026-12-16 | 2.1 | Ruff on the copied fork code (304 errors, 35 files to reformat)? | Exclude `packages/bioanalyst/src/bioanalyst` via ruff `extend-exclude` until Phase 5 restyles it. |
| 2026-12-16 | 2.1 | `pyproject.toml` for bioanalyst in 2.1? | Minimal: name `bioanalyst`, version 0.4.0, `requires-python >=3.13`, uv_build, `dependencies = []`; deps come in 2.2. |
| 2026-12-16 | 2.1 | pytest collects the fork's `bfm/test_lighting.py` from `packages/`. Fix? | Root `testpaths = ["tests", "packages/*/tests"]`. |
| 2026-12-16 | 1.3 | Where do the golden fixtures live? | Drive `MyDrive/bfm-golden-2026-12-16` is canonical; Colab `BFM_GOLDEN_DIR=/content/drive/MyDrive/bfm-golden-2026-12-16`. Never edited; checked against the manifest sha256. |

## Gate results

| Date | Task | Gate | Result | Where run | Notes |
|---|---|---|---|---|---|
| 2026-12-15 | 0.1 | reference check | pass | local (Windows) | `bfm-data` HEAD `3a42c3c`, `bfm-model` HEAD `e8629b1`; upstream `bf7cac2` / `2aaf9cb` are ancestors; 0 of 270 files writable; `git check-ignore` matches `reference/`; git status clean apart from tracked edits. |
| 2026-12-15 | 0.1 | G-lint (sanity, phase gate is after 0.4) | ruff pass; pytest collects 0 tests (exit 5) | local (Windows) | No tests exist yet (added in 0.4). Rule set unchanged by the new `[tool.ruff]` table. |
| 2026-12-15 | 0.2 | ruff check + format --check (sanity; G-lint after 0.4) | pass | local (Windows) | No code changed; 8 files already formatted. |
| 2026-12-15 | 0.4 | G-lint (Phase 0 gate) | pass | local (Windows) | `ruff check`, `ruff format --check` clean; `pytest -m "not gpu and not data"`: 5 passed. CUDA path of `test_runs_when_env_set` not exercised (CPU torch); it takes the no-CUDA branch. |
| 2026-12-15 | 1.1 | G-lint + `--help` smoke test | pass | local (Windows) | `ruff check`, `ruff format --check` clean; pytest 5 passed; `--help` runs (forks imported only in `main()`). Helpers (`ZeroFillCollate`, `to_plain`, `compare_runs`) checked on CPU with fake namedtuple batches and numpy added just for that check (`uv run --with numpy`). Real run is 1.2 (GPU + BioCube). |
| 2026-12-16 | 1.2 | Golden fixture run | pass (2nd attempt) | Colab, NVIDIA L4 | Attempt 1 stopped at the checkpoint check (11 latent + 3 `identity_*` missing keys; plan corrected, see Decisions). Attempt 2: 4 batch files, all with NaNs in Land/Agriculture/Forest; exact 14 missing keys; `identity_*` never called; 3 samples, 429 tensors; run 1 vs run 2 bitwise equal (max abs/rel diff 0, 0 NaN-mask mismatches). Colab: Python 3.12.13, torch 2.11.0+cu128, lightning 2.6.6, numpy 2.0.2. Output in Drive `MyDrive/bfm-golden-2026-12-16`; `manifest.json` copied to `tests/golden/`. |
| 2026-12-16 | 1.3 | Determinism + Phase 1 gate | pass | from `tests/golden/manifest.json` (Colab L4) | Run 1 vs run 2 bitwise equal on all 429 tensors (max abs/rel diff 0, 0 NaN-mask mismatches). Manifest committed in `f1fe668`; user confirmed fixture location. |
| 2026-12-16 | 2.1 | copy check + G-lint + uv lock/sync | pass | local (Windows) | Scratchpad script compared `packages/bioanalyst` with `git archive e8629b1` of the fork: 45 files + LICENSE.txt byte-identical after rewriting 58 `bfm_model` import lines; no `bfm_model` import left. `uv lock` adds `bioanalyst` 0.4.0 (no deps). `ruff check`, `ruff format --check` clean; pytest 5 passed (5 collected). Import smoke test not possible until 2.2 adds deps. |
| 2026-12-15 | 0.3 | 3.13 dependency dry run | pass | local (Windows), lock also for linux x86_64 | uv 0.8.2, CPython 3.13.5. 168 packages resolved. All 17 deps + atlas import; `bfm_model.bfm.{model,train_lighting,test_lighting,dataloader_monthly,rollout_finetuning}` import from `reference/`; CPU bf16 autocast works. No GPU/CUDA check (Windows has CPU torch). |

## Task log

Newest first. One entry per finished task: what changed, commit hash, anything left open.

- **2.1** (2026-12-16): New `packages/bioanalyst`: `src/bioanalyst/` = fork `bfm_model/` at `e8629b1` (from `git archive`, so LF and no caches), including `bfm/configs/train_config.yaml`; `batch_statistics/` (stats JSON, `statistics.json`, `europe_Land_2020_grid.pkl`); `LICENSE.txt` (MIT, TNO); new `NOTICE` (upstream/fork URLs and commits, what changed); minimal `pyproject.toml`. Only change to the code: `from/import bfm_model` -> `bioanalyst` on 58 lines, one of them the usage example in the `bfm/eval_plots.py` docstring. The variable `bfm_model` in `bfm/test_lighting.py` and the function `setup_bfm_model` are unchanged. Root `pyproject.toml`: ruff `extend-exclude` adds the copy; pytest `testpaths` now `["tests", "packages/*/tests"]`. Notes: (a) plain `uv sync` installs only the root's (empty) deps and removed torch from the venv; use `uv sync --all-packages` (CLAUDE.md says `uv sync`; worth updating). (b) `land_mask_path` in the config stays relative (`batch_statistics/...`), so it resolves only when cwd is `packages/bioanalyst`; it only affects the loss. Commit: see `git log --grep "migration 2.1"`.

- **1.3** (2026-12-16): No new run: the determinism result came from the committed manifest (bitwise equal). Tolerance agreed as two-tier, because G-model may run on a newer torch than the golden run (workspace floor 2.15 vs Colab 2.11). PLAN.md Fixed reference points: new G-model tolerance row; Golden fixtures row now names the Drive location. Phase 1 done. Open: 2.3 must read torch/CUDA/GPU from the manifest to choose the tier. Commit: see `git log --grep "migration 1.3"`.

- **1.2** (2026-12-16): User ran the script in Colab twice. First run failed the checkpoint check: the 14 missing keys are 11 latent aliases + 3 `backbone.encoder_layers.0.downsample.identity_*` (upstream `f695458`). With approval, PLAN.md and CLAUDE.md now list that exact set, and the script checks it and hooks the `identity_*` modules (exits if called). Second run passed; `tests/golden/manifest.json` added (unchanged from Colab). Notes: (a) `predictions.pt` and `predictions_run2.pt` have different sha256 although every tensor is bitwise equal, so G-model must compare tensors, not file hashes. (b) Scan found 0 red-list files (same download patterns as the notebook), so golden batches have empty `redlist_variables`. (c) Colab ran torch 2.11 / numpy 2.0.2; the workspace resolves torch 2.15 / numpy 2.5 (0.3), so G-model in 2.3 will be the first cross-version check. (d) `tee` into Drive failed on attempt 1; attempt 2 logged to `/content` and copied to `MyDrive/bfm-golden-2026-12-16.log`. Open for the Phase 1 gate: user confirms the fixtures' permanent location (`$BFM_GOLDEN_DIR`). Commit: see `git log --grep "migration 1.2"`.

- **1.1** (2026-12-15): New `scripts/make_golden_fixtures.py` (Colab, argparse). Checks fork HEADs (`3a42c3c`, `e8629b1`) and that `bfm_data`/`bfm_model` import from the given clones; runs `build_report` + `build_batches(fill_nan=False)` (notebook cells 31/33); writes `nan_report.json`; loads the HF checkpoint with the cell-36 overrides and exits unless the missing keys are exactly the 14 alias keys; runs `trainer.predict` (bf16-mixed) twice through the fork dataloader with an all-groups zero-fill collate wrapper; saves `predictions.pt`, `predictions_run2.pt`, `checkpoint_keys.json` (key, shape, dtype), `catalog_report.parquet`, `build_batches_args.json`, and `manifest.json` (sha256 of every file, fork commits, checkpoint sha256, versions, GPU, determinism stats). Notes: (a) `land_mask_path` stays relative as in the notebook; it only affects the loss, not predictions. (b) numpy is not a workspace dependency; the script only needs it on Colab. (c) The catalog report stores paths under `--biocube-root`; G-batch must account for that. Commit: see `git log --grep "migration 1.1"`.

- **0.4** (2026-12-15): Root `pyproject.toml` pytest table: markers `gpu` and `data`, `addopts = ["--strict-markers", "-p", "pytester"]`. New `tests/conftest.py`: `golden_dir` / `biocube_root` session fixtures (skip if the env var is unset or not a directory) and a collection hook that skips `gpu`/`data` tests with a message naming what is missing and "A skipped gate is not a passed gate." New `tests/test_conftest.py` (5 pytester tests). Open: (a) USER step for Phase 0: tag `migration-reference` on both forks and push (Claude must not push). (b) The hook does not apply to `packages/*/tests`. Commit: see `git log --grep "migration 0.4"`.

- **0.3** (2026-12-15): bfm-model runtime deps resolve and install on Python 3.13, so no need to drop to 3.12 or re-pin. Dry run in a throwaway scratchpad project; nothing added to the repo. Resolved: torch 2.15.0 (atlas floor), torchvision 0.29.2, torchaudio 2.11.1, numpy 2.5.5, lightning 2.6.6, mlflow 3.18.1, hydra-core 1.3.8, omegaconf 2.3.1, fvcore 0.1.5.post20221221 (sdist builds fine), timm 1.0.32, einops 0.8.2, cartopy 0.26.0, plotly 7.2.0, typer 0.29.3, pynvml 13.0.1, psutil 7.2.2, nbformat 5.11.1. Notes for 2.2: (a) `torchaudio` is never imported in `bfm_model/`, so it can probably go (ASK then); (b) `typer` conflicts with the argparse rule but is only fork code; (c) the fork's code is copied against numpy 2.x / torch 2.15, which are newer than the fork was tested on. G-model will show any numeric drift. Open: Colab's CUDA torch build is not tested here; G-model in 2.3 covers it. Commit: see `git log --grep "migration 0.3"`.

- **0.2** (2026-12-15): House style confirmed. `.claude/rules/style.md`: six answers moved into Rules, Open questions section deleted. No code or config change (line length stays at ruff's 88). Open: (a) ruff pydocstyle (`D`, convention google) and `T20` (print) rules are not enabled; turning them on would be a tooling change, so ask first. (b) `atlas/registry.py` declares `T = TypeVar("T")` and also uses PEP 695 `class Registry[T]`, so the TypeVar is redundant; left as is. Commit: see `git log --grep "migration 0.2"`.

- **0.1** (2026-12-15): `reference/` added to `.gitignore`. Cloned `aidan138/bfm-data` @ `3a42c3c` and `aidan138/bfm-model` @ `e8629b1` into `reference/` (detached HEAD), made read-only (chmod + attrib). Root `pyproject.toml`: pytest `testpaths`/`norecursedirs`, ruff `extend-exclude = ["notebooks"]`. Open: on clone, git-lfs warned that `test/test_bfm_alternate_version/data/AirQuality.xlsx` in a fork is committed as a full file, not an LFS pointer (harmless for reference use). Commit: see `git log --grep "migration 0.1"`.
