"""Make the golden fixtures for the bfm-mosaic migration (task 1.1).

Runs the two forks exactly as `notebooks/biocube_bioanalyst_recreation.ipynb`
does (cells 31-40) and saves what the equivalence tests compare against:

- ``catalog_report.parquet`` and ``build_batches_args.json``
- ``batches/batch_*.pt``: raw batch files from ``build_batches`` (``fill_nan=False``)
- ``nan_report.json``: NaN count per batch file, group and variable
- ``checkpoint_keys.json``: every checkpoint key with its shape and dtype
- ``predictions.pt`` and ``predictions_run2.pt``: two ``trainer.predict`` runs
- ``manifest.json``: sha256 of every file above, fork commits, versions, GPU

Inference follows the released model's behaviour: bf16-mixed precision and
NaN -> 0 in every variable group (as in notebook cell 44), applied by wrapping
the fork's collate function. Batch metadata is left alone.

Predictions are saved as plain nested dicts/lists/tensors, so they load with
``torch.load(path, weights_only=True)`` and without the fork installed.

Meant for Colab with a GPU. Install the forks first (``pip install -e``) at the
commits in ``docs/migration/PLAN.md``; the script checks them.

Example:
    python make_golden_fixtures.py --bfm-data /content/bfm-data \\
        --bfm-model /content/bfm-model --biocube-root /content/BioCube \\
        --out-dir /content/drive/MyDrive/bfm-golden
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

FORK_COMMITS = {
    "bfm-data": {
        "fork": "aidan138/bfm-data",
        "commit": "3a42c3c",
        "upstream": "bf7cac2",
    },
    "bfm-model": {
        "fork": "aidan138/bfm-model",
        "commit": "e8629b1",
        "upstream": "2aaf9cb",
    },
}
CHECKPOINT_REPO = "BioDT/bfm-pretrained"
CHECKPOINT_FILE = "bfm-pretrained-small.safetensors"
CONFIG_OVERRIDES = [
    "model.embed_dim=256",
    "model.depth=3",
    "model.swin_backbone_size=medium",
    "model.num_heads=16",
    "training.devices=[0]",
]
STATS_FILE = "batch_statistics/monthly_batches_stats_splitted_channels.json"
# The only keys the checkpoint may lack (PLAN.md): 11 latent aliases that
# safetensors drops, and 3 PatchMerging3D identity weights added upstream in
# f695458 after the checkpoint was saved (used only when H or W <= 1).
EXPECTED_MISSING = frozenset(
    [f"encoder._latent_parameter_list.{i}" for i in range(11)]
    + [
        "backbone.encoder_layers.0.downsample.identity_norm.weight",
        "backbone.encoder_layers.0.downsample.identity_norm.bias",
        "backbone.encoder_layers.0.downsample.identity_expansion.weight",
    ]
)
UNTRAINED_MODULES = ("identity_norm", "identity_expansion")
NAN_CHECK_GROUPS = ("land_variables", "agriculture_variables", "forest_variables")
DEFAULT_START = "2020-01-01"
DEFAULT_END = "2020-05-01"


def sha256(path: Path) -> str:
    """Return the hex sha256 of a file.

    Args:
        path: File to hash.

    Returns:
        The hex digest.
    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_fork(name: str, path: Path) -> str:
    """Check that a fork clone is checked out at the pinned commit.

    Args:
        name: Key in ``FORK_COMMITS``.
        path: Root of the clone.

    Returns:
        The full commit hash of HEAD.

    Raises:
        SystemExit: If HEAD is not the pinned commit.
    """
    head = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    expected = FORK_COMMITS[name]["commit"]
    if not head.startswith(expected):
        sys.exit(f"{name} at {path} is at {head}, expected {expected}. Check it out.")
    return head


def check_imported_from(module: Any, root: Path) -> None:
    """Check that an imported module comes from the given clone.

    Args:
        module: The imported package.
        root: Root of the clone it should come from.

    Raises:
        SystemExit: If the module lives elsewhere.
    """
    module_path = Path(module.__file__).resolve()
    if not module_path.is_relative_to(root.resolve()):
        sys.exit(f"{module.__name__} is imported from {module_path}, not {root}.")


def to_plain(obj: Any) -> Any:
    """Convert fork output to nested dicts, lists, tensors and scalars.

    Namedtuples become dicts with the same field names; tensors are detached,
    moved to CPU and cloned. The result loads with ``weights_only=True``.

    Args:
        obj: A Batch/Metadata namedtuple, dict, list, tensor or scalar.

    Returns:
        The same data without fork types.
    """
    import numpy as np
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, tuple) and hasattr(obj, "_asdict"):
        return {k: to_plain(v) for k, v in obj._asdict().items()}
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj.copy())
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def zero_fill_batch(batch: Any) -> Any:
    """Replace NaNs with 0 in every variable group of a fork Batch.

    Same as notebook cell 44: every field except ``batch_metadata``.

    Args:
        batch: A fork ``Batch`` namedtuple.

    Returns:
        A new Batch with NaN-free variable tensors.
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
    """Wrap a collate function so every Batch it returns is zero-filled.

    A class (not a closure) so DataLoader workers can pickle it.

    Args:
        collate_fn: The fork's collate function.
    """

    def __init__(self, collate_fn: Any) -> None:
        self.collate_fn = collate_fn

    def __call__(self, samples: list[Any]) -> Any:
        out = self.collate_fn(samples)
        if isinstance(out, tuple) and hasattr(out, "_fields"):
            return zero_fill_batch(out)
        return type(out)(zero_fill_batch(b) for b in out)


def nan_report(batch_dir: Path) -> dict[str, dict[str, dict[str, int]]]:
    """Count NaNs per batch file, group and variable.

    Args:
        batch_dir: Directory with the raw ``batch_*.pt`` files.

    Returns:
        ``{file name: {group: {variable: nan count}}}``.
    """
    import torch

    report: dict[str, dict[str, dict[str, int]]] = {}
    for path in sorted(batch_dir.glob("*.pt")):
        data = torch.load(path, map_location="cpu", weights_only=False)
        report[path.name] = {
            group: {
                str(var): int(torch.isnan(t).sum())
                for var, t in values.items()
                if isinstance(t, torch.Tensor) and t.is_floating_point()
            }
            for group, values in data.items()
            if group != "batch_metadata" and isinstance(values, dict)
        }
    return report


def flatten_tensors(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Map path strings to the tensors inside a plain nested structure.

    Args:
        obj: Output of `to_plain`.
        prefix: Path so far.

    Returns:
        ``{"0/0/pred/surface_variables/t2m": tensor, ...}``.
    """
    import torch

    if isinstance(obj, torch.Tensor):
        return {prefix: obj}
    items: list[tuple[Any, Any]] = []
    if isinstance(obj, dict):
        items = list(obj.items())
    elif isinstance(obj, list):
        items = list(enumerate(obj))
    out: dict[str, Any] = {}
    for k, v in items:
        out.update(flatten_tensors(v, f"{prefix}/{k}" if prefix else str(k)))
    return out


def compare_runs(run1: Any, run2: Any) -> dict[str, Any]:
    """Compare two prediction runs tensor by tensor (NaN-equal).

    Args:
        run1: First run, output of `to_plain`.
        run2: Second run, same structure.

    Returns:
        Max absolute and relative difference, NaN-mask mismatches, and whether
        every tensor is bitwise equal.
    """
    import torch

    a, b = flatten_tensors(run1), flatten_tensors(run2)
    if a.keys() != b.keys():
        return {"same_structure": False}
    max_abs, max_rel, nan_mismatch, bitwise = 0.0, 0.0, 0, True
    for key in a:
        x, y = a[key], b[key]
        if not x.is_floating_point():
            bitwise &= torch.equal(x, y)
            continue
        x, y = x.float(), y.float()
        nan_x, nan_y = torch.isnan(x), torch.isnan(y)
        nan_mismatch += int((nan_x != nan_y).sum())
        bitwise &= torch.equal(x.nan_to_num(), y.nan_to_num()) and torch.equal(
            nan_x, nan_y
        )
        ok = ~(nan_x | nan_y)
        if ok.any():
            diff = (x[ok] - y[ok]).abs()
            max_abs = max(max_abs, float(diff.max()))
            rel = diff / x[ok].abs().clamp_min(1e-6)
            max_rel = max(max_rel, float(rel.max()))
    return {
        "same_structure": True,
        "n_tensors": len(a),
        "bitwise_equal": bitwise,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "nan_mask_mismatches": nan_mismatch,
    }


def checkpoint_keys(path: Path) -> dict[str, dict[str, Any]]:
    """List every key in a safetensors file with its shape and dtype.

    Args:
        path: The ``.safetensors`` file.

    Returns:
        ``{key: {"shape": [...], "dtype": "F32"}}``, sorted by key.
    """
    from safetensors import safe_open

    out: dict[str, dict[str, Any]] = {}
    with safe_open(str(path), framework="pt") as f:
        for key in sorted(f.keys()):
            sl = f.get_slice(key)
            out[key] = {"shape": list(sl.get_shape()), "dtype": sl.get_dtype()}
    return out


def write_json(path: Path, obj: Any) -> None:
    """Write JSON with sorted keys and a trailing newline."""
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    """Build the golden fixtures; see the module docstring."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bfm-data", type=Path, required=True, help="bfm-data clone")
    p.add_argument("--bfm-model", type=Path, required=True, help="bfm-model clone")
    p.add_argument("--biocube-root", type=Path, required=True, help="BioCube data")
    p.add_argument("--out-dir", type=Path, required=True, help="must be empty")
    p.add_argument("--start", default=DEFAULT_START, help="first batch month")
    p.add_argument("--end", default=DEFAULT_END, help="build_batches end date")
    args = p.parse_args()

    out: Path = args.out_dir
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty. Use a new directory.")
    batch_dir = out / "batches"
    batch_dir.mkdir(parents=True)

    commits = {
        "bfm-data": check_fork("bfm-data", args.bfm_data),
        "bfm-model": check_fork("bfm-model", args.bfm_model),
    }

    import bfm_data
    import bfm_model
    import hydra
    import lightning
    import numpy as np
    import torch
    from bfm_data.dataset_creation.batch_creation.build_batches_monthly import (
        build_batches,
    )
    from bfm_data.dataset_creation.batch_creation.scan_biocube import build_report
    from bfm_model.bfm.dataloader_helpers import get_val_dataloader
    from bfm_model.bfm.model_helpers import get_trainer, setup_bfm_model
    from huggingface_hub import hf_hub_download
    from hydra.core.global_hydra import GlobalHydra
    from safetensors.torch import load_file
    from torch.utils.data import DataLoader

    check_imported_from(bfm_data, args.bfm_data)
    check_imported_from(bfm_model, args.bfm_model)
    if not torch.cuda.is_available():
        sys.exit("No CUDA device. Run this on a GPU runtime.")

    # 1. Catalog report and batches (notebook cells 31 and 33).
    print("Scanning BioCube ...")
    report_path = out / "catalog_report.parquet"
    report_df = build_report(args.biocube_root)
    report_df.to_parquet(report_path, compression="zstd")
    print(f"Wrote {len(report_df)} records to {report_path}")

    build_args = {
        "start": args.start,
        "end": args.end,
        "max_batches": None,
        "fill_nan": False,
        "biocube_root": str(args.biocube_root),
    }
    write_json(out / "build_batches_args.json", build_args)
    build_batches(
        report_path=report_path,
        out_dir=batch_dir,
        start=args.start,
        end=args.end,
        max_batches=None,
        fill_nan=False,
    )
    batch_files = sorted(p.name for p in batch_dir.glob("*.pt"))
    print(f"Built {len(batch_files)} batch files: {batch_files}")
    if len(batch_files) < 2:
        sys.exit("Need at least 2 batch files (file i is paired with file i+1).")

    nans = nan_report(batch_dir)
    write_json(out / "nan_report.json", nans)
    nan_files = [
        name
        for name, groups in nans.items()
        if any(sum(groups.get(g, {}).values()) for g in NAN_CHECK_GROUPS)
    ]
    print(f"Files with NaNs in Land/Agriculture/Forest: {nan_files}")
    if not nan_files:
        sys.exit("No batch has NaNs in Land/Agriculture/Forest. Pick other months.")

    # 2. Config (notebook cells 36-37).
    GlobalHydra.instance().clear()
    hydra.initialize_config_dir(
        config_dir=str((args.bfm_model / "bfm_model" / "bfm" / "configs").resolve()),
        version_base=None,
    )
    cfg = hydra.compose(config_name="train_config", overrides=CONFIG_OVERRIDES)
    cfg.data.scaling.stats_path = str(args.bfm_model / STATS_FILE)
    cfg.data.test_data_path = str(batch_dir)

    # 3. Model and checkpoint (cells 28 and 38).
    ckpt_path = Path(hf_hub_download(repo_id=CHECKPOINT_REPO, filename=CHECKPOINT_FILE))
    write_json(out / "checkpoint_keys.json", checkpoint_keys(ckpt_path))

    model = setup_bfm_model(cfg, mode="test")
    missing, unexpected = model.load_state_dict(load_file(ckpt_path), strict=False)
    if set(missing) != EXPECTED_MISSING or unexpected:
        sys.exit(
            f"Checkpoint mismatch. missing={list(missing)} unexpected={list(unexpected)}"
        )
    # The identity_* weights are not in the checkpoint (random init). Record any
    # call to them so the run fails if they would affect the predictions.
    untrained_calls: list[str] = []
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] in UNTRAINED_MODULES:
            module.register_forward_pre_hook(
                lambda _m, _i, name=name: untrained_calls.append(name)
            )
    model.eval()
    model.to("cuda")

    # 4. Dataloader: the fork's, with every variable group zero-filled.
    fork_loader = get_val_dataloader(cfg, batch_size_override=cfg.evaluation.batch_size)
    loader = DataLoader(
        fork_loader.dataset,
        batch_size=fork_loader.batch_size,
        num_workers=fork_loader.num_workers,
        collate_fn=ZeroFillCollate(fork_loader.collate_fn),
        drop_last=fork_loader.drop_last,
        shuffle=False,
    )
    print(f"Prediction samples: {len(loader)}")

    trainer = get_trainer(cfg, mlflow_logger=False, callbacks=[])

    # 5. Predict twice (cell 40) for the determinism check in task 1.3.
    runs = []
    for i in (1, 2):
        print(f"Prediction run {i} ...")
        runs.append(to_plain(trainer.predict(model=model, dataloaders=loader)))
    if untrained_calls:
        sys.exit(f"Untrained modules were called: {sorted(set(untrained_calls))}")
    torch.save(runs[0], out / "predictions.pt")
    torch.save(runs[1], out / "predictions_run2.pt")
    determinism = compare_runs(runs[0], runs[1])
    print(f"Run 1 vs run 2: {determinism}")

    # 6. Manifest.
    files = {
        p.relative_to(out).as_posix(): sha256(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    manifest = {
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "files": files,
        "forks": {
            name: {**FORK_COMMITS[name], "head": commits[name]} for name in commits
        },
        "checkpoint": {
            "repo": CHECKPOINT_REPO,
            "file": CHECKPOINT_FILE,
            "sha256": sha256(ckpt_path),
            "missing_keys": sorted(missing),
            "untrained_modules_called": False,
        },
        "config_overrides": CONFIG_OVERRIDES,
        "build_batches_args": build_args,
        "batch_files": batch_files,
        "nan_files_land_agri_forest": nan_files,
        "inference": {
            "precision": cfg.training.precision,
            "nan_fill": "zero, every variable group (notebook cell 44)",
            "n_samples": len(loader),
        },
        "determinism": determinism,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "lightning": lightning.__version__,
            "numpy": np.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
        "gpu": torch.cuda.get_device_name(0),
    }
    write_json(out / "manifest.json", manifest)
    print(f"Done. Copy {out / 'manifest.json'} into tests/golden/ in bfm-mosaic.")


if __name__ == "__main__":
    main()
