# bfm-mosaic

Monorepo for my BioCube / BioAnalyst work: a uv workspace with packages in `packages/*`, Python 3.13.

## Migration in progress

The repo is being migrated from my forks of bfm-data and bfm-model. Rules:

- At the start of every session, read @docs/migration/PLAN.md and @docs/migration/STATUS.md.
- Work only on the next unchecked task in STATUS.md. Do not skip ahead or batch several tasks together.
- `reference/` holds read-only clones of the forks. Read it freely; never edit it. Copy from it.
- Never change `tests/golden/manifest.json` or golden fixtures. If a gate fails, fix the code, not the expected output.
- Never push, tag, or touch the fork repos on GitHub. Tell me when a push is needed.
- Commit once per task with message `migration <task id>: <what>`. Never amend or rewrite history.

## When to stop and ask me

Use the AskUserQuestion tool (not a question buried in prose) and wait for my answer when:

1. The plan marks a step ASK or USER.
2. The plan is ambiguous, contradicts the code, or doesn't cover what you found.
3. You want to deviate from the plan in any way, including "small" improvements.
4. A change could alter model outputs or checkpoint compatibility: parameter names, module structure in `packages/bioanalyst`, the batch dict format, dtypes, NaN handling, normalisation.
5. You would delete code, add/remove a dependency, or change Python version or tooling.
6. A gate fails and the cause isn't obvious after one look, or a gate can't run here (no GPU, no data).
7. You are less than fairly sure what I would want.

How to ask: one decision per question, 2 to 4 concrete options, your recommendation first, and one line of context saying what you found. After I answer, write the answer in the Decisions log in STATUS.md so it is never asked again.

Don't ask about things the plan or the Decisions log already settles.

## When I have to run something

If a gate needs a GPU or the raw BioCube data, give me **one** script or cell to run, say what each possible result means in one line, and stop. Don't hand me several things to run at once.

## Things that must stay true

- Released checkpoint: HF `BioDT/bfm-pretrained`, `bfm-pretrained-small.safetensors`, loaded with the config overrides in PLAN.md. Only these 14 keys may be missing: `encoder._latent_parameter_list.0`-`10` (safetensors drops shared aliases) and `backbone.encoder_layers.0.downsample.identity_norm.{weight,bias}`, `...identity_expansion.weight` (added upstream in `f695458` after the checkpoint; used only when H or W <= 1).
- Inference uses bf16 autocast and zero-fills NaNs in every variable group.
- Do not fix the red-list encoder bug (encoder feeds `forest_variables` into the red-list embedding). It is part of the released model's behaviour.

## Commands

- Install: `uv sync`
- Fast tests: `uv run pytest -m "not gpu and not data"`
- Lint/format: `uv run ruff check --fix && uv run ruff format`

Code style: see `.claude/rules/style.md`.
