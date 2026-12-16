"""G-keys: the bioanalyst model matches the released checkpoint key for key.

Builds the model on CPU with the checkpoint config and compares its
``state_dict`` with the checkpoint header fetched from the Hugging Face Hub
(only the header, not the 780 MB file). Needs network access; fails offline.
"""

from __future__ import annotations

from typing import Any

import pytest
from _helpers import (
    CHECKPOINT_FILE,
    CHECKPOINT_REPO,
    EXPECTED_MISSING,
    load_config,
    load_manifest,
)

# safetensors dtype names -> torch dtype names, for the dtypes in the checkpoint.
_DTYPES = {"F32": "float32", "F16": "float16", "BF16": "bfloat16", "I64": "int64"}


@pytest.fixture(scope="module")
def model_state() -> dict[str, Any]:
    """Return the state_dict of the model built with the checkpoint config."""
    from bioanalyst.bfm.model_helpers import setup_bfm_model

    cfg = load_config(load_manifest()["config_overrides"])
    return setup_bfm_model(cfg, mode="test").state_dict()


@pytest.fixture(scope="module")
def checkpoint_tensors() -> dict[str, Any]:
    """Return the checkpoint's tensor infos (name -> dtype, shape) from its header."""
    from huggingface_hub import HfApi

    meta = HfApi().parse_safetensors_file_metadata(CHECKPOINT_REPO, CHECKPOINT_FILE)
    return dict(meta.tensors)


def test_checkpoint_file_is_the_golden_one() -> None:
    """The checkpoint on the Hub is the file the golden fixtures were made with."""
    from huggingface_hub import HfApi

    info = HfApi().get_paths_info(CHECKPOINT_REPO, [CHECKPOINT_FILE], expand=True)[0]
    assert info.lfs is not None
    assert info.lfs.sha256 == load_manifest()["checkpoint"]["sha256"]


def test_only_known_keys_missing(
    model_state: dict[str, Any], checkpoint_tensors: dict[str, Any]
) -> None:
    """Missing keys are exactly the 14 known ones; nothing is unexpected."""
    missing = set(model_state) - set(checkpoint_tensors)
    unexpected = set(checkpoint_tensors) - set(model_state)
    assert missing == EXPECTED_MISSING
    assert not unexpected
    assert sorted(missing) == load_manifest()["checkpoint"]["missing_keys"]


def test_shapes_and_dtypes_match(
    model_state: dict[str, Any], checkpoint_tensors: dict[str, Any]
) -> None:
    """Every shared key has the same shape and dtype in model and checkpoint."""
    diffs = []
    for key in sorted(set(model_state) & set(checkpoint_tensors)):
        ours, theirs = model_state[key], checkpoint_tensors[key]
        dtype = _DTYPES.get(theirs.dtype, theirs.dtype)
        if (
            list(ours.shape) != list(theirs.shape)
            or str(ours.dtype) != f"torch.{dtype}"
        ):
            diffs.append(
                f"{key}: {ours.dtype}{list(ours.shape)} vs {dtype}{theirs.shape}"
            )
    assert not diffs, "\n".join(diffs)
