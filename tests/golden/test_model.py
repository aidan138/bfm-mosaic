"""G-model: bioanalyst predictions on the golden batches match the golden ones.

Needs a CUDA GPU and ``$BFM_GOLDEN_DIR``. Runs ``trainer.predict`` (bf16-mixed)
with NaNs zero-filled in every variable group, like the golden run, and compares
tensor by tensor with the two-tier rule in ``docs/migration/PLAN.md``:

- tier 1 (torch, CUDA and GPU match the manifest): bitwise equal, NaN-equal;
- tier 2 (anything else): allclose(rtol=1.6e-2, atol=1e-5), NaN-equal.

Run with ``--log-cli-level=INFO`` to see the tier and the max differences.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
from _helpers import (
    CHECKPOINT_FILE,
    CHECKPOINT_REPO,
    EXPECTED_MISSING,
    UNTRAINED_MODULES,
    ZeroFillCollate,
    compare,
    load_config,
    load_manifest,
    sha256,
    to_plain,
)

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.gpu


def _check_golden_files(golden_dir: Path, manifest: dict[str, Any]) -> None:
    """Fail unless the batches and predictions match the manifest's sha256."""
    names = [f"batches/{b}" for b in manifest["batch_files"]] + ["predictions.pt"]
    bad = [
        name for name in names if sha256(golden_dir / name) != manifest["files"][name]
    ]
    assert not bad, f"golden files differ from manifest.json: {bad}"


def _tier(manifest: dict[str, Any]) -> int:
    """Return 1 if torch, CUDA and GPU match the golden run, else 2."""
    import torch

    same = (
        torch.__version__ == manifest["versions"]["torch"]
        and torch.version.cuda == manifest["versions"]["cuda"]
        and torch.cuda.get_device_name(0) == manifest["gpu"]
    )
    return 1 if same else 2


def test_predictions_match_golden(golden_dir: Path) -> None:
    """Predictions on the golden batches match ``predictions.pt``."""
    import torch
    from bioanalyst.bfm.dataloader_helpers import get_val_dataloader
    from bioanalyst.bfm.model_helpers import get_trainer, setup_bfm_model
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from torch.utils.data import DataLoader

    manifest = load_manifest()
    _check_golden_files(golden_dir, manifest)

    cfg = load_config(manifest["config_overrides"])
    cfg.data.test_data_path = str(golden_dir / "batches")

    ckpt = Path(hf_hub_download(repo_id=CHECKPOINT_REPO, filename=CHECKPOINT_FILE))
    assert sha256(ckpt) == manifest["checkpoint"]["sha256"]

    model = setup_bfm_model(cfg, mode="test")
    missing, unexpected = model.load_state_dict(load_file(ckpt), strict=False)
    assert set(missing) == EXPECTED_MISSING
    assert not unexpected

    untrained_calls: list[str] = []
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] in UNTRAINED_MODULES:
            module.register_forward_pre_hook(
                lambda _m, _i, name=name: untrained_calls.append(name)
            )
    model.eval()
    model.to("cuda")

    base = get_val_dataloader(cfg, batch_size_override=cfg.evaluation.batch_size)
    loader = DataLoader(
        base.dataset,
        batch_size=base.batch_size,
        num_workers=base.num_workers,
        collate_fn=ZeroFillCollate(base.collate_fn),
        drop_last=base.drop_last,
        shuffle=False,
    )
    assert len(loader) == manifest["inference"]["n_samples"]

    trainer = get_trainer(cfg, mlflow_logger=False, callbacks=[])
    actual = to_plain(trainer.predict(model=model, dataloaders=loader))
    assert not untrained_calls, f"untrained modules called: {set(untrained_calls)}"

    golden = torch.load(golden_dir / "predictions.pt", weights_only=True)
    result = compare(actual, golden, tier=_tier(manifest))
    summary = (
        f"G-model tier {result.tier}: {result.n_leaves} leaves, "
        f"max abs diff {result.max_abs_diff:.3g}, max rel diff {result.max_rel_diff:.3g}; "
        f"env torch {torch.__version__}, cuda {torch.version.cuda}, "
        f"gpu {torch.cuda.get_device_name(0)}"
    )
    logger.info(summary)
    assert not result.failures, summary + "\n" + "\n".join(result.failures[:50])
