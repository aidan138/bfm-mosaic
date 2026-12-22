"""Shared helpers for the golden gates (G-keys, G-model).

Constants mirror the Fixed reference points in ``docs/migration/PLAN.md``. The
zero-fill collate and the plain-dict conversion follow
``scripts/make_golden_fixtures.py``, which produced the golden predictions.

Example:
    >>> cfg = load_config(load_manifest()["config_overrides"])
    >>> cfg.model.embed_dim
    256
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from omegaconf import DictConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"
BIOANALYST_ROOT = REPO_ROOT / "packages" / "bioanalyst"
STATS_PATH = (
    BIOANALYST_ROOT
    / "batch_statistics"
    / "monthly_batches_stats_splitted_channels.json"
)

CHECKPOINT_REPO = "BioDT/bfm-pretrained"
CHECKPOINT_FILE = "bfm-pretrained-small.safetensors"

# The only keys the checkpoint may lack (PLAN.md, Fixed reference points).
EXPECTED_MISSING = frozenset(
    [f"encoder._latent_parameter_list.{i}" for i in range(11)]
    + [
        "backbone.encoder_layers.0.downsample.identity_norm.weight",
        "backbone.encoder_layers.0.downsample.identity_norm.bias",
        "backbone.encoder_layers.0.downsample.identity_expansion.weight",
    ]
)
# Modules whose weights are missing from the checkpoint; they must never run.
UNTRAINED_MODULES = ("identity_norm", "identity_expansion")

# G-model tier 2 tolerance (PLAN.md): torch.testing defaults for bf16.
TIER2_RTOL = 1.6e-2
TIER2_ATOL = 1e-5


def load_manifest() -> dict[str, Any]:
    """Return the committed golden manifest."""
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    """Return the hex sha256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config(overrides: list[str]) -> DictConfig:
    """Compose the bioanalyst ``train_config`` with the given overrides.

    Args:
        overrides: Hydra overrides, e.g. the manifest's ``config_overrides``.

    Returns:
        The composed config, with ``data.scaling.stats_path`` pointing at the
        package's ``batch_statistics``.
    """
    import bioanalyst
    from hydra import compose, initialize_config_dir

    config_dir = Path(bioanalyst.__file__).resolve().parent / "bfm" / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name="train_config", overrides=overrides)
    cfg.data.scaling.stats_path = str(STATS_PATH)
    return cfg


def zero_fill_batch(batch: Any) -> Any:
    """Replace NaNs with 0 in every variable group of an ``EcologicalWindow``.

    Every field except ``batch_metadata``, as in notebook cell 44.
    """
    import torch

    return batch._replace(
        **{
            f: {k: torch.nan_to_num(v) for k, v in getattr(batch, f).items()}
            for f in batch._fields
            if f != "batch_metadata"
        }
    )


class ZeroFillCollate:
    """Wrap a collate function so every ``EcologicalWindow`` it returns is zero-filled.

    Args:
        collate_fn: The dataloader's collate function.
    """

    def __init__(self, collate_fn: Any) -> None:
        self.collate_fn = collate_fn

    def __call__(self, samples: list[Any]) -> Any:
        out = self.collate_fn(samples)
        if isinstance(out, tuple) and hasattr(out, "_fields"):
            return zero_fill_batch(out)
        return type(out)(zero_fill_batch(b) for b in out)


def to_plain(obj: Any) -> Any:
    """Convert namedtuples, dicts and lists to plain containers of CPU tensors."""
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, tuple) and hasattr(obj, "_asdict"):
        return {k: to_plain(v) for k, v in obj._asdict().items()}
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_plain(v) for v in obj]
    return obj


def flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Map path strings to the leaves of a plain nested structure."""
    if isinstance(obj, dict):
        items = list(obj.items())
    elif isinstance(obj, list):
        items = list(enumerate(obj))
    else:
        return {prefix: obj}
    out: dict[str, Any] = {}
    for k, v in items:
        out.update(flatten(v, f"{prefix}/{k}" if prefix else str(k)))
    return out


@dataclass
class Comparison:
    """Result of comparing predictions with the golden ones.

    Attributes:
        tier: 1 (bitwise) or 2 (allclose), as chosen by the environment.
        n_leaves: Number of leaves compared.
        max_abs_diff: Largest absolute difference over non-NaN values.
        max_rel_diff: Largest relative difference over non-NaN values.
        failures: One line per leaf that does not meet the tier's rule.
    """

    tier: int
    n_leaves: int = 0
    max_abs_diff: float = 0.0
    max_rel_diff: float = 0.0
    failures: list[str] = field(default_factory=list)


def _tensor_failure(a: torch.Tensor, b: torch.Tensor, tier: int) -> str | None:
    """Return why ``a`` does not match golden ``b`` under ``tier``, or None."""
    import torch

    if a.dtype != b.dtype or a.shape != b.shape:
        return f"dtype/shape {a.dtype}{tuple(a.shape)} != {b.dtype}{tuple(b.shape)}"
    if not a.is_floating_point():
        return None if torch.equal(a, b) else "values differ"
    nan_a, nan_b = torch.isnan(a), torch.isnan(b)
    if not torch.equal(nan_a, nan_b):
        return f"NaN mask differs at {int((nan_a != nan_b).sum())} positions"
    if tier == 1:
        return None if torch.equal(a[~nan_a], b[~nan_b]) else "not bitwise equal"
    ok = torch.allclose(
        a.float(), b.float(), rtol=TIER2_RTOL, atol=TIER2_ATOL, equal_nan=True
    )
    return None if ok else f"not allclose(rtol={TIER2_RTOL}, atol={TIER2_ATOL})"


def compare(actual: Any, golden: Any, tier: int) -> Comparison:
    """Compare predictions with the golden ones, leaf by leaf, NaN-equal.

    Args:
        actual: New predictions, output of `to_plain`.
        golden: Golden predictions (``predictions.pt``).
        tier: 1 for bitwise equality, 2 for the bf16 tolerance.

    Returns:
        The comparison, with max differences reported for both tiers.
    """
    import torch

    a, b = flatten(actual), flatten(golden)
    result = Comparison(tier=tier, n_leaves=len(b))
    for key in sorted(a.keys() ^ b.keys()):
        result.failures.append(f"{key}: only in {'new' if key in a else 'golden'}")
    for key in sorted(a.keys() & b.keys()):
        x, y = a[key], b[key]
        if not isinstance(y, torch.Tensor):
            if x != y:
                result.failures.append(f"{key}: {x!r} != {y!r}")
            continue
        if not isinstance(x, torch.Tensor):
            result.failures.append(f"{key}: not a tensor")
            continue
        reason = _tensor_failure(x, y, tier)
        if reason:
            result.failures.append(f"{key}: {reason}")
        if x.is_floating_point() and x.shape == y.shape:
            ok = ~(torch.isnan(x) | torch.isnan(y))
            if ok.any():
                diff = (x[ok].float() - y[ok].float()).abs()
                rel = diff / y[ok].float().abs().clamp_min(1e-6)
                result.max_abs_diff = max(result.max_abs_diff, float(diff.max()))
                result.max_rel_diff = max(result.max_rel_diff, float(rel.max()))
    return result


def key_order_diffs(actual: Any, golden: Any, prefix: str = "") -> list[str]:
    """List the dicts whose key order differs (the batch contract fixes it).

    Missing keys and values are left to `compare`; this only checks order.
    """
    if not (isinstance(actual, dict) and isinstance(golden, dict)):
        return []
    out = []
    if list(actual) != list(golden):
        out.append(f"{prefix or '<root>'}: key order {list(actual)} != {list(golden)}")
    for k in actual.keys() & golden.keys():
        out.extend(key_order_diffs(actual[k], golden[k], f"{prefix}/{k}"))
    return sorted(out)


def _plain_cell(value: Any) -> Any:
    """Make a catalog cell comparable: arrays to lists, NaN/NA to None."""
    if hasattr(value, "tolist") and not isinstance(value, str):
        value = value.tolist()
    if isinstance(value, list):
        return [_plain_cell(v) for v in value]
    if value is None:
        return None
    try:
        import pandas as pd

        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def catalog_records(report: Any, root: str | Path) -> list[dict[str, Any]]:
    """Return a catalog report as plain row dicts with ``path`` relative to ``root``.

    Dtypes are ignored on purpose: the golden parquet was written by another
    pandas version, so only the values are compared.
    """
    root = Path(root)
    rows = []
    for rec in report.to_dict(orient="records"):
        row = {k: _plain_cell(v) for k, v in rec.items()}
        row["path"] = Path(row["path"]).relative_to(root).as_posix()
        rows.append(row)
    return rows
