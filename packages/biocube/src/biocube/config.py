"""Configuration for scanning BioCube and building monthly batches.

The defaults reproduce the hardcoded values of bfm-data's ``scan_biocube.py`` and
``build_batches_monthly.py`` (fork ``3a42c3c``), except the paths: ``root``,
``report_path`` and ``out_dir`` have no default and must be set (known_issues #4).
``conf/batches.yaml`` holds the same values as a template.

Example:
    >>> cfg = load_config(overrides=["catalog.root=/data/BioCube"])
    >>> grid_lat(cfg.grid).shape
    (161,)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from omegaconf import MISSING, DictConfig, OmegaConf

DEFAULT_YAML = Path(__file__).resolve().parent / "conf" / "batches.yaml"

# File patterns per modality, searched with ``Path.rglob`` under ``catalog.root``.
# The order is the scan order and therefore the row order of the catalog report.
_PATTERNS = {
    "forest": "**/Forest/Europe_forest_data.csv",
    "land": "**/Land/Europe_land_data.csv",
    "vegetation": "**/Land/Europe_ndvi_monthly_un_025.csv",
    "agriculture": "**/Agriculture/*.csv",
    "redlist": "**/RedList/Europe_red_list_index.csv",
    "species": "**/Species/europe_species.parquet",
    "copernicus": "**/Copernicus/ERA5-monthly/**/*.nc",
}

# Canonical ERA5 variable groups; a NetCDF goes to the slot it overlaps most (ties
# go to the earlier slot). Kept exactly as in the fork, including ``swvl2`` listed
# twice and ``swvl1`` absent from ``edaphic_variables``.
_SLOT_GROUPS = {
    "surface_variables": ["msl", "t2m", "u10", "v10"],
    "single_variables": ["stl", "z", "lsm"],
    "atmospheric_variables": ["t", "q", "u", "v", "z"],
    "edaphic_variables": ["stl1", "swvl2", "stl2", "swvl2"],
    "climate_variables": [
        "d2m",
        "tp",
        "avg_sdswrf",
        "avg_sdswrfcs",
        "avg_snlwrf",
        "avg_snswrf",
        "avg_tprate",
        "csfr",
        "sd",
        "smlt",
    ],
}

# Per-slot variable filter: an empty list keeps every variable of that slot.
_VARIABLES = {
    "surface_variables": [],
    "single_variables": [],
    "atmospheric_variables": [],
    "edaphic_variables": ["stl1", "stl2", "swvl1", "swvl2"],
    "climate_variables": [],
    "forest_variables": [],
    "agriculture_variables": ["Agriculture", "Arable", "Cropland"],
    "land_variables": [],
    "species_variables": [],
    "redlist_variables": [],
    "vegetation_variables": [],
    "misc_variables": [],
}

# Variables read from a combined agriculture CSV (``Variable`` column layout).
_AGRICULTURE_VARIABLES = ["Agriculture", "Agriculture_Irrigated", "Arable", "Cropland"]

# GBIF taxon keys rasterised into ``species_variables``, in this order.
_SPECIES = [
    "1340361",
    "1340503",
    "1536449",
    "1898286",
    "1920506",
    "2430567",
    "2431885",
    "2433433",
    "2434779",
    "2435240",
    "2435261",
    "2437394",
    "2441454",
    "2473958",
    "2491534",
    "2891770",
    "3034825",
    "4408498",
    "5218786",
    "5219073",
    "5219173",
    "5219219",
    "5844449",
    "8002952",
    "8077224",
    "8894817",
    "8909809",
    "9809229",
]


@dataclass
class GridConfig:
    """Regular lat/lon grid every modality is rasterised onto (inclusive bounds).

    Attributes:
        lat_start: Southern edge in degrees.
        lat_end: Northern edge in degrees.
        lon_start: Western edge in degrees.
        lon_end: Eastern edge in degrees.
        resolution: Cell size in degrees.
    """

    lat_start: float = 32.0
    lat_end: float = 72.0
    lon_start: float = -25.0
    lon_end: float = 45.0
    resolution: float = 0.25


@dataclass
class CatalogConfig:
    """Where BioCube lives and how its files are found and classified.

    Attributes:
        root: BioCube root directory (required).
        patterns: ``rglob`` pattern per modality, in scan order.
        slot_groups: ERA5 variable groups used to pick a NetCDF's batch slot.
        nc_engine: xarray engine for NetCDF files.
    """

    root: str = MISSING
    patterns: dict[str, str] = field(default_factory=lambda: dict(_PATTERNS))
    slot_groups: dict[str, list[str]] = field(
        default_factory=lambda: {k: list(v) for k, v in _SLOT_GROUPS.items()}
    )
    nc_engine: str = "h5netcdf"


@dataclass
class BatchConfig:
    """How monthly batches are built from a catalog report.

    Attributes:
        report_path: Catalog report parquet written by ``catalog.scan`` (required).
        out_dir: Directory for the ``batch_*.pt`` files (required).
        start: First window start (month start, ``YYYY-MM-DD``).
        end: Last allowed window end; windows ending after it are skipped.
        max_batches: Keep only the first N window starts; ``None`` or 0 keeps all.
        fill_nan: Replace NaN with 0 in every tensor.
        variables: Per-slot variable filter; an empty list keeps all.
        agriculture_variables: Variables read from a combined agriculture CSV.
        species: Species ids rasterised into ``species_variables``, in order.
        nc_engine: xarray engine for NetCDF files.
    """

    report_path: str = MISSING
    out_dir: str = MISSING
    start: str = "2000-01-01"
    end: str = "2020-06-01"
    max_batches: int | None = None
    fill_nan: bool = False
    variables: dict[str, list[str]] = field(
        default_factory=lambda: {k: list(v) for k, v in _VARIABLES.items()}
    )
    agriculture_variables: list[str] = field(
        default_factory=lambda: list(_AGRICULTURE_VARIABLES)
    )
    species: list[str] = field(default_factory=lambda: list(_SPECIES))
    nc_engine: str = "h5netcdf"


@dataclass
class BiocubeConfig:
    """Top-level config: ``grid``, ``catalog`` and ``batches`` sections."""

    grid: GridConfig = field(default_factory=GridConfig)
    catalog: CatalogConfig = field(default_factory=CatalogConfig)
    batches: BatchConfig = field(default_factory=BatchConfig)


def load_config(
    path: str | Path | None = None, overrides: list[str] | None = None
) -> DictConfig:
    """Build a typed config from the defaults, an optional YAML and overrides.

    Args:
        path: YAML file merged over the defaults (e.g. a copy of
            ``conf/batches.yaml``); ``None`` uses the defaults only.
        overrides: Dotlist overrides such as ``["catalog.root=/data"]``.

    Returns:
        A structured ``DictConfig`` with the ``BiocubeConfig`` schema.

    Example:
        >>> cfg = load_config(DEFAULT_YAML, ["batches.fill_nan=true"])
        >>> cfg.batches.fill_nan
        True
    """
    cfg = OmegaConf.structured(BiocubeConfig)
    if path is not None:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg


def grid_lat(grid: GridConfig | DictConfig) -> np.ndarray:
    """Return the grid latitudes, south to north, rounded to 3 decimals."""
    return np.round(np.arange(grid.lat_start, grid.lat_end + 1e-6, grid.resolution), 3)


def grid_lon(grid: GridConfig | DictConfig) -> np.ndarray:
    """Return the grid longitudes, west to east, rounded to 3 decimals."""
    return np.round(np.arange(grid.lon_start, grid.lon_end + 1e-6, grid.resolution), 3)
