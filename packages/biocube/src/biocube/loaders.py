"""Load one BioCube file as two monthly rasters on the batch grid.

Rewrite of the loaders in bfm-data's ``build_batches_monthly.py`` (fork
``3a42c3c``). Every loader returns an ``xr.Dataset`` with dims
``(time=2, latitude, longitude)`` (ERA5 pressure-level variables also have
``pressure_level``), float32 for the rasterised modalities. Cells without data
are 0; NaN values in the source stay NaN. Loaders are selected by modality
through ``LOADERS``.

Example:
    >>> ds = LOADERS.get("forest")(path, ["Forest"], t0, t1, cfg)
    >>> ds["Forest"].shape
    (2, 161, 281)
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from bioweave.registry import Registry
from omegaconf import DictConfig

from biocube.config import grid_lat, grid_lon

logger = logging.getLogger(__name__)

LOADERS: Registry[xr.Dataset | None] = Registry("loader")

DTYPE = np.float32
_YEAR_END_RE = re.compile(r"(\d{4})$")


def _grid_coords(t0: pd.Timestamp, t1: pd.Timestamp, cfg: DictConfig) -> dict:
    return {
        "time": [t0.to_numpy(), t1.to_numpy()],
        "latitude": grid_lat(cfg.grid),
        "longitude": grid_lon(cfg.grid),
    }


def _empty_grid(cfg: DictConfig) -> np.ndarray:
    return np.zeros((len(grid_lat(cfg.grid)), len(grid_lon(cfg.grid))), dtype=DTYPE)


def _wrap_lon(ds: xr.Dataset) -> xr.Dataset:
    """Map longitudes to [-180, 180), sort them and drop duplicates."""
    lon = (((ds.longitude + 180) % 360) - 180).astype(ds.longitude.dtype)
    ds = ds.assign_coords(longitude=lon).sortby("longitude")
    _, idx = np.unique(ds.longitude.values, return_index=True)
    return ds.isel(longitude=idx)


def _std_time(ds: xr.Dataset) -> xr.Dataset:
    return ds if "time" in ds.coords else ds.rename({"valid_time": "time"})


@LOADERS.register("copernicus")
def load_era5(
    path: Path,
    variables: list[str],
    t0: pd.Timestamp,
    t1: pd.Timestamp,
    cfg: DictConfig,
) -> xr.Dataset:
    """Load an ERA5 NetCDF for the months of ``t0`` and ``t1``.

    Keeps the first slice of each month, relabels time to ``[t0, t1]`` and selects
    the grid points exactly. All variables are returned; ``variables`` is unused
    (the slot filter is applied by the caller).

    Raises:
        ValueError: If the file does not have exactly one slice per month left.
    """
    t0, t1 = pd.Timestamp(t0), pd.Timestamp(t1)
    ds = xr.open_mfdataset(
        [path],
        engine=cfg.batches.nc_engine,
        combine="by_coords",
        chunks="auto",
        parallel=True,
    )
    ds = _wrap_lon(_std_time(ds))

    months = pd.PeriodIndex(pd.DatetimeIndex(ds.indexes["time"]), freq="M")
    wanted = months.isin([t0.to_period("M"), t1.to_period("M")])
    ds = ds.isel(time=np.flatnonzero(wanted))

    if ds.sizes["time"] > 2:
        months = pd.PeriodIndex(pd.DatetimeIndex(ds.indexes["time"]), freq="M")
        _, first_idx = np.unique(months, return_index=True)
        ds = ds.isel(time=np.sort(first_idx))

    ds = ds.assign_coords(time=[t0.to_numpy(), t1.to_numpy()])
    return ds.sel(latitude=grid_lat(cfg.grid), longitude=grid_lon(cfg.grid))


def _agriculture_indices(
    lat: np.ndarray, lon: np.ndarray, cfg: DictConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return nearest grid indices and an in-bounds mask for point coordinates."""
    grid = cfg.grid
    n_lat, n_lon = len(grid_lat(grid)), len(grid_lon(grid))
    li = np.rint((lat - grid.lat_start) / grid.resolution).astype(int)
    lj = np.rint((lon - grid.lon_start) / grid.resolution).astype(int)
    ok = (li >= 0) & (li < n_lat) & (lj >= 0) & (lj < n_lon)
    li[~ok] = lj[~ok] = -1
    return li, lj, ok


def load_agriculture(
    path: Path, t0: pd.Timestamp, t1: pd.Timestamp, cfg: DictConfig
) -> xr.Dataset | None:
    """Load a combined agriculture CSV (``Variable`` column, ``..YYYY`` columns).

    Each month gets its year's column; points snap to the nearest grid cell.
    Reads ``cfg.batches.agriculture_variables``; absent ones are skipped.

    Returns:
        The dataset, or ``None`` if none of the variables is present.
    """
    df = pd.read_csv(path)
    if df["Longitude"].max() > 180:
        df["Longitude"] = ((df["Longitude"] + 180) % 360) - 180

    year_cols = {
        int(m.group(1)): c for c in df.columns if (m := _YEAR_END_RE.search(c))
    }
    coords = _grid_coords(t0, t1, cfg)

    data_vars = {}
    for var in cfg.batches.agriculture_variables:
        sub = df[df["Variable"] == var]
        if sub.empty:
            continue
        li, lj, ok = _agriculture_indices(
            sub["Latitude"].to_numpy(), sub["Longitude"].to_numpy(), cfg
        )
        grids = []
        for ts in (t0, t1):
            grid = _empty_grid(cfg)
            if col := year_cols.get(ts.year):
                grid[li[ok], lj[ok]] = sub.loc[ok, col].astype(DTYPE).to_numpy()
            grids.append(grid)
        data_vars[var] = xr.DataArray(
            np.stack(grids, axis=0),
            coords=coords,
            dims=("time", "latitude", "longitude"),
        )
    return xr.Dataset(data_vars) if data_vars else None


def _is_combined_agriculture(path: Path) -> bool:
    if "agriculture" not in path.name.lower():
        return False
    with open(path) as f:
        return "Variable" in f.readline()


@LOADERS.register("forest")
@LOADERS.register("agriculture")
@LOADERS.register("land")
@LOADERS.register("redlist")
@LOADERS.register("vegetation")
def load_csv(
    path: Path,
    variables: list[str],
    t0: pd.Timestamp,
    t1: pd.Timestamp,
    cfg: DictConfig,
) -> xr.Dataset | None:
    """Load a ``<var>_YYYY`` / ``<var>_MM/YYYY`` CSV for the months ``t0``, ``t1``.

    A file named ``*agriculture*`` whose header has ``Variable`` goes to
    ``load_agriculture``. Otherwise coordinates are rounded to the grid
    resolution, the first row per cell is kept, and each month uses the
    ``<var>_MM/YYYY`` column, else ``<var>_YYYY``, else zeros.

    Returns:
        The dataset, or ``None`` if ``variables`` is empty.
    """
    df = pd.read_csv(path).rename(
        columns={"Latitude": "latitude", "Longitude": "longitude"}
    )
    if _is_combined_agriculture(path):
        return load_agriculture(path, t0, t1, cfg)
    if df["longitude"].max() > 180:
        df["longitude"] = ((df["longitude"] + 180) % 360) - 180
        logger.info("%s: wrapped longitudes to -180..180", path.name)

    res = cfg.grid.resolution
    df["latitude"] = np.round(df["latitude"] / res) * res
    df["longitude"] = np.round(df["longitude"] / res) * res
    df = df.drop_duplicates(subset=["latitude", "longitude"], keep="first")

    lat_idx = pd.Categorical(df["latitude"], categories=grid_lat(cfg.grid)).codes
    lon_idx = pd.Categorical(df["longitude"], categories=grid_lon(cfg.grid)).codes
    good = (lat_idx >= 0) & (lon_idx >= 0)

    rasters: dict[str, list[np.ndarray]] = {v: [] for v in variables}
    for ts in (t0, t1):
        month_tag = f"{ts.month:02d}/{ts.year}"
        for v in variables:
            if f"{v}_{month_tag}" in df.columns:
                col = f"{v}_{month_tag}"
            elif f"{v}_{ts.year}" in df.columns:
                col = f"{v}_{ts.year}"
            else:
                col = None
            grid = _empty_grid(cfg)
            if col is not None:
                grid[lat_idx[good], lon_idx[good]] = df.loc[good, col].astype(DTYPE)
            rasters[v].append(grid)

    coords = _grid_coords(t0, t1, cfg)
    data_vars = {
        v: xr.DataArray(
            np.stack(parts, axis=0),
            coords=coords,
            dims=("time", "latitude", "longitude"),
        )
        for v, parts in rasters.items()
    }
    return xr.Dataset(data_vars) if data_vars else None


@LOADERS.register("species")
def load_species(
    path: Path,
    variables: list[str],
    t0: pd.Timestamp,
    t1: pd.Timestamp,
    cfg: DictConfig,
) -> xr.Dataset:
    """Rasterise species ``Distribution`` per month for ``cfg.batches.species``.

    Points are placed only where their coordinates equal a grid value exactly.
    ``variables`` is unused: the species list comes from the config, in order.
    """
    cols = ["Species", "Latitude", "Longitude", "Timestamp", "Distribution"]
    df = pd.read_parquet(path, columns=cols)
    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"], utc=True, errors="coerce"
    ).dt.tz_convert(None)
    df["month_period"] = df["Timestamp"].dt.to_period("M")
    periods = [pd.Timestamp(t0).to_period("M"), pd.Timestamp(t1).to_period("M")]

    lat_map = {v: i for i, v in enumerate(grid_lat(cfg.grid))}
    lon_map = {v: j for j, v in enumerate(grid_lon(cfg.grid))}
    coords = _grid_coords(t0, t1, cfg)

    data_vars = {}
    for sp in cfg.batches.species:
        df_sp = df[df["Species"] == sp]
        grids = []
        for per in periods:
            sub = df_sp[df_sp["month_period"] == per]
            grid = _empty_grid(cfg)
            if not sub.empty:
                li = sub["Latitude"].map(lat_map).to_numpy(dtype=int, na_value=-1)
                lj = sub["Longitude"].map(lon_map).to_numpy(dtype=int, na_value=-1)
                ok = (li >= 0) & (lj >= 0)
                grid[li[ok], lj[ok]] = (
                    sub.loc[ok, "Distribution"].astype(DTYPE).to_numpy()
                )
            grids.append(grid)
        data_vars[sp] = xr.DataArray(
            np.stack(grids, axis=0),
            coords=coords,
            dims=("time", "latitude", "longitude"),
        )
    return xr.Dataset(data_vars)
