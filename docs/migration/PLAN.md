# Migration plan: bfm-data + bfm-model forks -> bfm-mosaic

This is the plan Claude Code follows. Claude may change this file only when the user approves the change, and records the approval in STATUS.md.

Rationale: Biocube project doc `claude/repo_strategy.md` (2026-12-15).

## Fixed reference points

| Thing | Value |
|---|---|
| bfm-data fork | `aidan138/bfm-data` @ `3a42c3c` (upstream `BioDT/bfm-data` @ `bf7cac2`) |
| bfm-model fork | `aidan138/bfm-model` @ `e8629b1` (upstream `BioDT/bfm-model` @ `2aaf9cb`) |
| Read-only clones for Claude | `reference/bfm-data`, `reference/bfm-model` (gitignored, never edited) |
| Checkpoint | HF `BioDT/bfm-pretrained`, file `bfm-pretrained-small.safetensors` |
| Config that matches the checkpoint | `train_config.yaml` + overrides `model.embed_dim=256 model.depth=3 model.swin_backbone_size=medium model.num_heads=16` (notebook cell 36) |
| Known checkpoint mismatch | 14 missing keys: 11 `encoder._latent_parameter_list.0`-`10` (safetensors drops shared aliases) and 3 `backbone.encoder_layers.0.downsample.identity_norm.{weight,bias}`, `backbone.encoder_layers.0.downsample.identity_expansion.weight` (PatchMerging3D fallback added upstream in `f695458` after the checkpoint was saved; runs only when H or W <= 1, so unused at 160x280). Nothing else may differ. Corrected in 1.2 with user approval (see STATUS.md). |
| Inference behaviour to preserve | bf16 autocast; NaN zero-fill on all groups (known_issues #6); red-list bug #2 left unfixed |
| Golden fixtures | Outside git, in `$BFM_GOLDEN_DIR`. Only `tests/golden/manifest.json` (file names + sha256) is committed. Canonical copy: Google Drive `MyDrive/bfm-golden-2026-12-15` (on Colab `BFM_GOLDEN_DIR=/content/drive/MyDrive/bfm-golden-2026-12-15`); never edited, checked against the manifest sha256. |
| G-model tolerance | Two-tier, NaN-equal, compared tensor by tensor (not by file hash). Tier 1: bitwise equal when torch, CUDA and GPU name match the manifest (`2.11.0+cu128`, `12.8`, `NVIDIA L4`). Tier 2, any other environment: `torch.allclose(rtol=1.6e-2, atol=1e-5)` (torch.testing bf16 defaults), reporting the max abs/rel diff, and the gate result records which tier passed. Basis: two golden runs were bitwise identical (1.3). |

## Target layout

```
bfm-mosaic/
  packages/
    bioweave/     shared utilities (registry already exists)
    bioanalyst/   model: copied from bfm-model, restyled only in Phase 5
    biocube/      data: batch building + ingestion, rewritten in house style
  tests/
    golden/       equivalence tests against the forks' outputs
  scripts/        one-off scripts (fixture generation)
  notebooks/
  docs/migration/ PLAN.md, STATUS.md
  reference/      read-only fork clones (gitignored)
```

## Gates

Every task ends at a gate. A task is done only when its gate passes and the result is written in STATUS.md.

- **G-keys** (cheap, CPU): build the model with the checkpoint config and compare its `state_dict` keys and shapes to the checkpoint. Strict: the only allowed difference is the 14 known missing keys (see Fixed reference points).
- **G-model** (GPU, Colab): predictions on the golden batches match the golden predictions (`torch.allclose`, NaN-equal, tolerance agreed in Phase 1).
- **G-batch** (CPU, needs raw BioCube data): batches built by the new code equal the golden batches tensor by tensor, NaN-equal.
- **G-lint**: `uv run ruff check` and `uv run pytest -m "not gpu and not data"` pass.

Tests that need a GPU are marked `gpu`, tests that need raw data `data`. They skip with a clear message when `$BFM_GOLDEN_DIR` or `$BIOCUBE_ROOT` is unset. A skipped gate is not a passed gate: Claude asks the user to run it and report the output.

## Phase 0: Setup

- [x] 0.1 Add `reference/` to `.gitignore`; clone both forks into `reference/` at the commits above, then make them read-only with `chmod -R a-w reference/`.
- [x] 0.2 Confirm the house style in `.claude/rules/style.md` with the user (ASK, see the open questions in that file).
- [x] 0.3 Check that bfm-model's runtime dependencies resolve on Python 3.13 with uv (dry run in a scratch branch; do not add them yet). If they don't, ASK: drop to 3.12 or pin differently.
- [x] 0.4 Add pytest markers `gpu` and `data`, and a `tests/conftest.py` that reads `$BFM_GOLDEN_DIR` and `$BIOCUBE_ROOT` and skips with a message.
- Gate: G-lint.
- USER: tag `migration-reference` on both forks and push the tags (Claude must not push).

## Phase 1: Golden fixtures (before any code moves)

- [x] 1.1 Write `scripts/make_golden_fixtures.py` for Colab, using the forks exactly as the notebook does. It saves:
  - the golden batch files (ASK which months; default: 3 test months, including one with NaNs in Land/Agriculture/Forest);
  - predictions from `trainer.predict` on those batches (bf16, zero-fill as in the fork);
  - the checkpoint's key list and shapes;
  - the catalog report parquet and the arguments used for `build_batches`;
  - `manifest.json` with sha256 of every file, the fork commits, torch/lightning versions and GPU name.
- [x] 1.2 USER runs it in Colab and copies `manifest.json` into `tests/golden/`. Claude stops and waits.
- [x] 1.3 Determinism check: the script runs predictions twice; Claude proposes a tolerance from the observed difference. ASK to confirm it.
- Gate: manifest committed; the user has confirmed where the fixtures live.

## Phase 2: `packages/bioanalyst` (copy, don't restyle)

- [x] 2.1 Copy `reference/bfm-model/bfm_model` to `packages/bioanalyst/src/bioanalyst/` **unchanged** except the import prefix `bfm_model` -> `bioanalyst`. Copy LICENSE.txt and add NOTICE (upstream URL, fork URL, commits). Also copy `batch_statistics/` and the config.
- [x] 2.2 `pyproject.toml` with the runtime dependencies actually imported on the train/infer path. ASK before moving plotting deps (cartopy, plotly, matplotlib) to an optional extra.
- [x] 2.3 Write G-keys and G-model tests.
- Gate: G-keys, G-lint, then USER runs G-model in Colab.
- [x] 2.4 Remove dead modules, one commit each, with G-keys after each. Candidates (no import from the train/infer/finetune path): `prediction_viewer.py`, `rollout_viewer.py`, `rollouts.py`, `safetensors.py`, `perceiver_core/flexible_perceiver_io.py`, `perceiver_core/perceiver_original.py`. ASK once with the final list before deleting. `mvit/` is imported by `model.py` and `model_helpers.py`: removing it changes model code, so ASK separately.
- Gate: G-keys after each removal; G-model once at the end of the phase.

## Phase 3: `packages/biocube` batch path (rewrite in house style)

- [x] 3.1 Read `reference/bfm-data/bfm_data/dataset_creation/batch_creation/{scan_biocube,build_batches_monthly}.py` (901 lines; dependencies numpy, pandas, pyarrow, xarray, torch, tqdm). Write a short design note in STATUS.md: modules, public functions, config object replacing hardcoded paths (known_issues #4). ASK for approval before writing code.
- [x] 3.2 Implement. The batch dict format the model reads is a contract: same keys, dtypes, shapes, ordering. Any change to it is an ASK.
- [x] 3.3 G-batch test.
- Gate: G-batch (USER runs it if raw data is not local), G-lint.
- [x] 3.4 Switch the notebook and the bioanalyst dataloader tests to the new batch builder.

## Phase 4: Ingestion, one modality per sub-phase

Order is an ASK at the start of the phase. Candidates (only modalities BioAnalyst uses): ERA5, Copernicus NDVI, World Bank agriculture/land/forest, species occurrences, Red List (`data_ingestion/ingestion_scripts/red_list.py`, `data_preprocessing/indicators/red_list.py`). Audio, image, eDNA, text, xeno-canto and BOLD are out of scope.

Each modality has three steps:
1. Read the reference ingestion and preprocessing code; list what it downloads and writes.
2. ASK: reproduce the HF BioCube file as published, or fix a known issue (e.g. #3 bounding-box fill)? Fixing changes the data, so it can't pass an equality gate; it then gets its own comparison report instead.
3. Implement; compare output with the HF BioCube file (equality, or a documented diff if a fix was approved).

- [x] 4.0 ASK the modality order (2026-12-17: World Bank, Red List, Copernicus NDVI, species, ERA5).
- 4.1 World Bank (forest, land, agriculture)
  - [x] 4.1.1 Read
  - [ ] 4.1.2 ASK reproduce or fix
  - [ ] 4.1.3 Implement and compare
- 4.2 Red List
  - [ ] 4.2.1 Read
  - [ ] 4.2.2 ASK reproduce or fix
  - [ ] 4.2.3 Implement and compare
- 4.3 Copernicus NDVI
  - [ ] 4.3.1 Read
  - [ ] 4.3.2 ASK reproduce or fix
  - [ ] 4.3.3 Implement and compare
- 4.4 Species occurrences
  - [ ] 4.4.1 Read
  - [ ] 4.4.2 ASK reproduce or fix
  - [ ] 4.4.3 Implement and compare
- 4.5 ERA5
  - [ ] 4.5.1 Read
  - [ ] 4.5.2 ASK reproduce or fix
  - [ ] 4.5.3 Implement and compare

## Phase 5 (optional, later): restyle bioanalyst

Only with G-keys and G-model green. Keep parameter names, or add an explicit key remap applied on load and tested by G-keys. One module per task. Never fix known_issues #2 here: that belongs to a retraining branch.

Done early, with user approval (2026-12-22, see STATUS.md): the namedtuple `Batch` is now `EcologicalWindow` and `load_and_process_files` is now `load_window`. Collated data then got its own types: `EcologicalWindowBatch` and `WindowBatchMetadata`, next to `EcologicalWindow` and `WindowMetadata` (formerly `Metadata`) for one sample, and `custom_collate` has one path for all windows. Values on the train, predict and rollout paths, the on-disk batch dict format, the `batch_*.pt` file names and the model are unchanged.

## Out of scope for this migration

New modalities (satellite), retraining, fixing #2. They start after Phase 3 on top of the new layout.
