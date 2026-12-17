"""Build monthly two-step batches (``batch_<t0>_to_<t1>.pt``) from a catalog.

Rewrite of ``_assemble_window`` and ``build_batches`` in bfm-data's
``build_batches_monthly.py`` (fork ``3a42c3c``). The batch dict is the contract
the BioAnalyst dataloader reads: same keys and key order, float32 tensors of
shape ``(2, H, W)`` or ``(2, C, H, W)``, variables in catalog order.

Example:
    >>> cfg = load_config(overrides=[
    ...     "batches.report_path=catalog_report.parquet",
    ...     "batches.out_dir=batches",
    ...     "batches.start=2020-01-01",
    ...     "batches.end=2020-05-01",
    ... ])
    >>> paths = build_batches(cfg)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from omegaconf import DictConfig
from tqdm import tqdm

from biocube.config import grid_lat, grid_lon
from biocube.loaders import DTYPE, LOADERS

logger = logging.getLogger(__name__)

# Top-level slots of a batch, in the order the fork writes them.
SLOTS = (
    "surface_variables",
    "single_variables",
    "atmospheric_variables",
    "edaphic_variables",
    "climate_variables",
    "misc_variables",
    "forest_variables",
    "land_variables",
    "vegetation_variables",
    "agriculture_variables",
    "redlist_variables",
    "species_variables",
)
# CSV modalities, in the order they are added to a batch.
_CSV_MODALITIES = ("forest", "agriculture", "land", "redlist", "vegetation")


def _maybe_fill_nan(t: torch.Tensor, fill_nan: bool) -> torch.Tensor:
    return torch.nan_to_num(t, nan=0.0) if fill_nan else t


def _keep(variable: str, slot: str, cfg: DictConfig) -> bool:
    """Apply the per-slot filter; an empty filter keeps everything."""
    allowed = cfg.batches.variables[slot]
    return not allowed or variable in allowed


def assemble_window(
    report: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp, cfg: DictConfig
) -> dict[str, Any]:
    """Assemble one batch for the months ``t0`` and ``t1``.

    Args:
        report: Catalog report as read back from its parquet file.
        t0: First month start.
        t1: Second month start.
        cfg: Config with ``grid`` and ``batches`` sections.

    Returns:
        The batch dict: ``batch_metadata`` (``latitudes``, ``longitudes``,
        ``timestamp``, ``pressure_levels``, ``species_list``) followed by one dict
        of ``{variable: tensor}`` per slot in ``SLOTS``.
    """
    fill_nan = cfg.batches.fill_nan
    batch: dict[str, Any] = {
        "batch_metadata": {
            "latitudes": grid_lat(cfg.grid).tolist(),
            "longitudes": grid_lon(cfg.grid).tolist(),
            "timestamp": [str(t0), str(t1)],
            "pressure_levels": None,
            "species_list": None,
        },
    }
    batch.update({slot: {} for slot in SLOTS})

    for _, row in report.query("modality=='copernicus'").iterrows():
        ds = LOADERS.get("copernicus")(Path(row.path), row.variables, t0, t1, cfg)
        slot = row.planned_slot
        for v in ds.data_vars:
            if not _keep(v, slot, cfg):
                continue
            ten = torch.from_numpy(ds[v].astype(DTYPE).values)
            batch[slot][v] = _maybe_fill_nan(ten, fill_nan)
            if "pressure_level" in ds[v].dims:
                batch["batch_metadata"]["pressure_levels"] = (
                    ds[v]["pressure_level"].values.astype(float).tolist()
                )

    for modality in _CSV_MODALITIES:
        for _, row in report[report.modality == modality].iterrows():
            ds = LOADERS.get(modality)(Path(row.path), row.variables, t0, t1, cfg)
            if ds is None:
                continue
            slot = row.planned_slot
            for v in ds.data_vars:
                if not _keep(v, slot, cfg):
                    continue
                ten = torch.from_numpy(ds[v].values.astype(DTYPE))
                batch[slot][v] = _maybe_fill_nan(ten, fill_nan)

    species = report.query("modality=='species'")
    if not species.empty:
        row = species.iloc[0]
        ds = LOADERS.get("species")(Path(row.path), row.variables, t0, t1, cfg)
        for v in ds.data_vars:
            ten = torch.from_numpy(ds[v].values.astype(DTYPE))
            batch[row.planned_slot][v] = _maybe_fill_nan(ten, fill_nan)
        batch["batch_metadata"]["species_list"] = list(ds.data_vars)

    return batch


def window_starts(cfg: DictConfig) -> list[pd.Timestamp]:
    """Return the window starts: month starts from ``start`` whose window ends
    on or before ``end``, cut to the first ``max_batches`` starts if set.
    """
    b = cfg.batches
    dates = pd.date_range(b.start, b.end, freq="MS")
    if b.max_batches:
        dates = dates[: b.max_batches]
    end = pd.Timestamp(b.end)
    starts = []
    for t0 in dates:
        if t0 + pd.DateOffset(months=1) > end:
            break
        starts.append(t0)
    return starts


def build_batches(cfg: DictConfig) -> list[Path]:
    """Write one ``batch_<t0>_to_<t1>.pt`` per window to ``cfg.batches.out_dir``.

    Args:
        cfg: Config with ``grid`` and ``batches`` sections; ``report_path`` and
            ``out_dir`` must be set.

    Returns:
        The written files, in time order.
    """
    out_dir = Path(cfg.batches.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = pd.read_parquet(cfg.batches.report_path)

    written = []
    for t0 in tqdm(window_starts(cfg), desc="Building Batches"):
        t1 = t0 + pd.DateOffset(months=1)
        batch = assemble_window(report, t0, t1, cfg)
        path = out_dir / f"batch_{t0:%Y-%m-%d}_to_{t1:%Y-%m-%d}.pt"
        torch.save(batch, path)
        logger.info("Wrote %s", path)
        written.append(path)
    return written
