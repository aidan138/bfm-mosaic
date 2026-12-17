"""Test helpers: a small synthetic BioCube tree covering every modality and layout
the batch builder reads, and a NaN-aware batch comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import xarray as xr

SPECIES = ["1340361", "2435240", "9809229"]
START, END = "2020-01-01", "2020-03-01"  # two windows: Jan->Feb, Feb->Mar


def _era5_lon() -> np.ndarray:
    # 0..45 and 335..359.75 (ERA5 0..360 convention), wraps to -25..45.
    return np.concatenate([np.arange(0, 45.25, 0.25), np.arange(335, 360, 0.25)])


def _write_nc(
    path: Path,
    rng: np.random.Generator,
    variables: list[str],
    *,
    time_name: str,
    levels: list[float] | None = None,
) -> None:
    times = pd.to_datetime(
        ["2019-12-01", "2020-01-01", "2020-01-15", "2020-02-01", "2020-03-01"]
    )
    lat = np.arange(72, 31.99, -0.25)  # ERA5 order: north to south
    lon = _era5_lon()
    dims: tuple[str, ...] = (time_name, "latitude", "longitude")
    shape: tuple[int, ...] = (len(times), len(lat), len(lon))
    coords: dict[str, Any] = {time_name: times, "latitude": lat, "longitude": lon}
    if levels is not None:
        dims = (time_name, "pressure_level", "latitude", "longitude")
        shape = (len(times), len(levels), len(lat), len(lon))
        coords["pressure_level"] = np.array(levels)
    data_vars = {}
    for v in variables:
        arr = rng.normal(size=shape).astype(np.float32)
        arr.reshape(-1)[rng.choice(arr.size, 50, replace=False)] = np.nan
        data_vars[v] = (dims, arr)
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset(data_vars, coords=coords).to_netcdf(path, engine="h5netcdf")


def _points(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Grid points with jitter, corners (for the bounds check), a duplicate and
    an out-of-bounds point."""
    lat = rng.integers(0, 161, n) * 0.25 + 32 + rng.choice([0, 0.05, -0.05], n)
    lon = rng.integers(0, 281, n) * 0.25 - 25 + rng.choice([0, 0.05, -0.05], n)
    lat = np.concatenate([lat, [32.0, 72.0, lat[0], 10.0]])
    lon = np.concatenate([lon, [-25.0, 45.0, lon[0], 10.0]])
    return pd.DataFrame({"Latitude": lat, "Longitude": lon})


def _values(rng: np.random.Generator, n: int) -> np.ndarray:
    vals = rng.uniform(0, 100, n)
    vals[rng.choice(n, max(n // 10, 1), replace=False)] = np.nan
    return vals


def make_biocube(root: Path, seed: int = 0) -> Path:
    """Write the synthetic tree under ``root`` and return ``root``."""
    rng = np.random.default_rng(seed)
    era5 = root / "Copernicus" / "ERA5-monthly"
    _write_nc(
        era5 / "surface" / "era5_surface.nc",
        rng,
        ["t2m", "msl"],
        time_name="valid_time",
    )
    _write_nc(
        era5 / "atmos" / "era5_pl.nc",
        rng,
        ["t", "z"],
        time_name="time",
        levels=[1000.0, 500.0],
    )
    _write_nc(
        era5 / "soil" / "era5_soil.nc",
        rng,
        ["stl1", "stl2", "swvl1", "swvl2", "src"],
        time_name="valid_time",
    )

    n = 400
    forest = _points(rng, n)
    for col in ("Forest_2019", "Forest_2020"):
        forest[col] = _values(rng, len(forest))
    land = _points(rng, n)
    for col in ("Land_2020", "NDVI_2020"):
        land[col] = _values(rng, len(land))
    ndvi = _points(rng, n)
    for col in ("NDVI_12/2019", "NDVI_01/2020", "NDVI_02/2020", "NDVI_03/2020"):
        ndvi[col] = _values(rng, len(ndvi))
    redlist = _points(rng, n)
    redlist["RLI_2020"] = _values(rng, len(redlist))

    agri_parts = []
    for var in ("Agriculture", "Agriculture_Irrigated", "Arable", "Cropland"):
        part = _points(rng, n)
        part.insert(0, "Variable", var)
        for col in ("2019", "2020"):
            part[col] = _values(rng, len(part))
        agri_parts.append(part)
    agri = pd.concat(agri_parts, ignore_index=True)

    for rel, df in [
        ("Forest/Europe_forest_data.csv", forest),
        ("Land/Europe_land_data.csv", land),
        ("Land/Europe_ndvi_monthly_un_025.csv", ndvi),
        ("RedList/Europe_red_list_index.csv", redlist),
        ("Agriculture/Europe_combined_agriculture_data.csv", agri),
    ]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(root / rel, index=False)

    m = 600
    stamps = rng.choice(
        ["2020-01-03", "2020-01-20T10:00:00Z", "2020-02-11", "2020-03-02", "bad"], m
    )
    species = pd.DataFrame(
        {
            "Species": rng.choice(SPECIES, m),
            "Latitude": rng.integers(0, 161, m) * 0.25 + 32,
            "Longitude": rng.integers(0, 281, m) * 0.25 - 25,
            "Timestamp": stamps,
            "Distribution": rng.uniform(0, 1, m),
        }
    )
    species.loc[:5, "Latitude"] += 0.1  # off-grid: never placed
    (root / "Species").mkdir(parents=True, exist_ok=True)
    species.to_parquet(root / "Species" / "europe_species.parquet")
    return root


def assert_same(a: Any, b: Any, where: str = "batch") -> None:
    """Assert two batch structures are identical: same dict keys in the same
    order, tensors equal in dtype, shape and value (NaN equal to NaN)."""
    assert type(a) is type(b), f"{where}: {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        assert list(a) == list(b), f"{where}: keys {list(a)} != {list(b)}"
        for k in a:
            assert_same(a[k], b[k], f"{where}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"{where}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert_same(x, y, f"{where}[{i}]")
    elif isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape, (
            f"{where}: {a.dtype}{tuple(a.shape)} != {b.dtype}{tuple(b.shape)}"
        )
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True, msg=where)
    else:
        assert a == b, f"{where}: {a!r} != {b!r}"
