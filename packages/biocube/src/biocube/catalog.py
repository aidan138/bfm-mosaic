"""Scan a BioCube tree into a catalog report (one row per data file).

Rewrite of bfm-data's ``scan_biocube.py`` (fork ``3a42c3c``): same columns, same
row order and same values. Scanners are selected by file format through
``SCANNERS``.

Example:
    >>> cfg = load_config(overrides=["catalog.root=/data/BioCube"])
    >>> report = scan(cfg)
    >>> report.to_parquet("catalog_report.parquet", compression="zstd")
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import xarray as xr
from bioweave.registry import Registry
from omegaconf import DictConfig

logger = logging.getLogger(__name__)

SCANNERS: Registry[DataReport] = Registry("scanner")

# File format of each modality; modalities not listed are CSV.
_FORMATS = {"copernicus": "nc", "species": "parquet"}
_CSV_MODALITIES = {"forest", "redlist", "land", "vegetation", "agriculture"}
_CSV_KWARGS = {"low_memory": False, "dtype_backend": "pyarrow"}
_PARQUET_META = ("Latitude", "Longitude", "year", "month", "Species", "Timestamp")

_HEADER_RE = re.compile(r"^(?P<var>.+?)_(?:(?P<Y>\d{4})|(?P<m>\d{1,2})/(?P<Y2>\d{4}))$")
_YEAR_RE = re.compile(r"^(?P<Y>\d{4})$")
_MONTH_YEAR_RE = re.compile(r"^(?P<m>\d{1,2})/(?P<Y>\d{4})$")


@dataclass
class DataReport:
    """Catalog entry for one data file.

    Attributes:
        path: File path as found under the BioCube root.
        modality: Modality name (key of ``catalog.patterns``).
        variables: Variables in the file.
        dtype: dtype of the first data variable or column, as a string.
        time_min: First timestamp or year covered.
        time_max: Last timestamp or year covered.
        lon_min: Smallest longitude.
        lon_max: Largest longitude.
        lat_min: Smallest latitude.
        lat_max: Largest latitude.
        planned_slot: Batch slot the file's variables go to.
        pressure_levels: Pressure levels of a NetCDF, if any.
        species_list: Species in a species parquet, if any.
    """

    path: str
    modality: str
    variables: list[str]
    dtype: str
    time_min: str | None
    time_max: str | None
    lon_min: float | None
    lon_max: float | None
    lat_min: float | None
    lat_max: float | None
    planned_slot: str
    pressure_levels: list[float] | None = None
    species_list: list[str] | None = None

    def to_json(self) -> str:
        """Return the entry as a JSON string."""
        return json.dumps(asdict(self), default=str)


def infer_slot(variables: list[str], slot_groups: dict[str, list[str]]) -> str:
    """Return the slot whose group overlaps ``variables`` most.

    Ties go to the slot listed first; no overlap gives ``misc_variables``.

    Example:
        >>> infer_slot(["z", "t"], {"single_variables": ["z"], "atmos": ["t", "z"]})
        'atmos'
    """
    vset = set(variables)
    best_slot, best_score = "misc_variables", 0
    for slot, group in slot_groups.items():
        score = len(vset & set(group))
        if score > best_score:
            best_slot, best_score = slot, score
    return best_slot


def discover_files(cfg: DictConfig) -> dict[str, list[Path]]:
    """Return ``{modality: [files]}`` found under ``cfg.catalog.root``."""
    root = Path(cfg.catalog.root)
    out: dict[str, list[Path]] = {}
    for modality, pattern in cfg.catalog.patterns.items():
        out[modality] = list(root.rglob(pattern))
        logger.info("Found %d %s files", len(out[modality]), modality)
    return out


@SCANNERS.register("nc")
def scan_netcdf(path: Path, modality: str, catalog: DictConfig) -> DataReport:
    """Scan a NetCDF: variables, bounds, dtype, time span, pressure levels.

    The time coordinate is ``time`` or ``valid_time``, whichever is longer.

    Raises:
        ValueError: If the file has neither time coordinate.
    """
    with xr.open_dataset(
        path, engine=catalog.nc_engine, chunks={}, decode_times=True
    ) as ds:
        variables = list(ds.data_vars)
        available = [c for c in ("time", "valid_time") if c in ds.coords]
        if not available:
            raise ValueError(f"{path!r} has no 'time' or 'valid_time' coords")
        lengths = {c: ds[c].size for c in available}
        t_coord = max(lengths, key=lengths.get)
        t0 = pd.to_datetime(ds[t_coord].min().values).date()
        t1 = pd.to_datetime(ds[t_coord].max().values).date()

        pressure_levels = None
        if "pressure_level" in ds.coords:
            levels = ds["pressure_level"].values
            pressure_levels = [float(x) for x in levels.flatten()]

        return DataReport(
            path=str(path),
            modality=modality,
            variables=variables,
            dtype=str(ds[variables[0]].dtype),
            time_min=str(t0),
            time_max=str(t1),
            lon_min=float(ds.longitude.min()),
            lon_max=float(ds.longitude.max()),
            lat_min=float(ds.latitude.min()),
            lat_max=float(ds.latitude.max()),
            planned_slot=infer_slot(variables, catalog.slot_groups),
            pressure_levels=pressure_levels,
        )


@SCANNERS.register("csv")
def scan_csv(path: Path, modality: str, catalog: DictConfig) -> DataReport:
    """Scan a CSV in either BioCube layout.

    Variables come from the ``Variable`` column if there is one, else from
    ``<var>_YYYY`` / ``<var>_MM/YYYY`` headers. Years come from any header of the
    form ``YYYY``, ``MM/YYYY``, ``<var>_YYYY`` or ``<var>_MM/YYYY``. Bounds come
    from the first 10,000 rows.

    Raises:
        ValueError: If no variable or no date column is found.
    """
    cols = pd.read_csv(path, nrows=0, **_CSV_KWARGS).columns.tolist()

    variables: set[str] = set()
    if "Variable" in cols:
        vcol = pd.read_csv(path, usecols=["Variable"], dtype_backend="pyarrow")
        variables.update(vcol["Variable"].dropna().astype(str).str.strip().unique())
    else:
        for col in cols:
            if m := _HEADER_RE.match(col):
                variables.add(m.group("var"))
    if not variables:
        raise ValueError(f"No variables discovered in {path.name}")

    years: list[int] = []
    for col in cols:
        if m := _HEADER_RE.match(col):
            years.append(int(m.group("Y") or m.group("Y2")))
        elif (m := _YEAR_RE.match(col)) or (m := _MONTH_YEAR_RE.match(col)):
            years.append(int(m.group("Y")))
    if not years:
        raise ValueError(f"No date columns (YYYY or var_YYYY) in {path.name}")

    data_cols = [c for c in cols if re.search(r"\d", c)]
    dtype = "float64"
    if data_cols:
        first = pd.read_csv(path, nrows=1, usecols=[data_cols[0]], **_CSV_KWARGS)
        dtype = str(first.dtypes[data_cols[0]])

    sample = pd.read_csv(path, nrows=10_000, **_CSV_KWARGS)
    return DataReport(
        path=str(path),
        modality=modality,
        variables=sorted(variables),
        dtype=dtype,
        time_min=f"{min(years)}-01-01",
        time_max=f"{max(years)}-01-01",
        lon_min=float(sample["Longitude"].min()),
        lon_max=float(sample["Longitude"].max()),
        lat_min=float(sample["Latitude"].min()),
        lat_max=float(sample["Latitude"].max()),
        planned_slot=f"{modality}_variables",
    )


@SCANNERS.register("parquet")
def scan_parquet(path: Path, modality: str, catalog: DictConfig) -> DataReport:
    """Scan a species parquet; rows with an invalid ``Timestamp`` are ignored.

    The data variables are the columns other than coordinates, time and species.
    """
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    data_cols = [n for n in schema.names if n not in _PARQUET_META]
    dtype = str(schema.field(data_cols[0]).type)

    cols = ["Latitude", "Longitude", "Timestamp"]
    if "Species" in pf.schema.names:
        cols.append("Species")
    df = pd.read_parquet(path, columns=cols, engine="pyarrow")
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce", utc=True)
    n_total = len(df)
    df = df.dropna(subset=["Timestamp"])
    if n_dropped := n_total - len(df):
        logger.warning(
            "%r: dropped %d/%d rows with invalid Timestamps",
            path.name,
            n_dropped,
            n_total,
        )

    species_list = None
    if "Species" in df.columns:
        species_list = df["Species"].dropna().unique().tolist()

    return DataReport(
        path=str(path),
        modality=modality,
        variables=data_cols,
        dtype=dtype,
        time_min=df["Timestamp"].min().isoformat(),
        time_max=df["Timestamp"].max().isoformat(),
        lon_min=float(df["Longitude"].min()),
        lon_max=float(df["Longitude"].max()),
        lat_min=float(df["Latitude"].min()),
        lat_max=float(df["Latitude"].max()),
        planned_slot=f"{modality}_variables",
        pressure_levels=None,
        species_list=species_list,
    )


def file_format(modality: str) -> str:
    """Return the scanner name for a modality.

    Raises:
        ValueError: If the modality is not one BioCube defines.
    """
    if modality in _FORMATS:
        return _FORMATS[modality]
    if modality in _CSV_MODALITIES:
        return "csv"
    raise ValueError(f"Unknown modality {modality!r}; no scanner for it")


def scan(cfg: DictConfig) -> pd.DataFrame:
    """Scan every file under ``cfg.catalog.root`` into a catalog report.

    Args:
        cfg: Config with ``catalog`` and ``grid`` sections.

    Returns:
        One row per file (``DataReport`` fields as columns), in pattern order.

    Raises:
        ValueError: If the files together do not cover the grid's bounds.
    """
    rows: list[DataReport] = []
    for modality, paths in discover_files(cfg).items():
        scanner = SCANNERS.get(file_format(modality))
        rows.extend(scanner(p, modality, cfg.catalog) for p in paths)

    report = pd.DataFrame([asdict(r) for r in rows])
    grid = cfg.grid
    if not (
        report.lon_min.min() <= grid.lon_start and report.lon_max.max() >= grid.lon_end
    ):
        raise ValueError("lon range mismatch: files do not cover the grid")
    if not (
        report.lat_min.min() <= grid.lat_start and report.lat_max.max() >= grid.lat_end
    ):
        raise ValueError("lat range mismatch: files do not cover the grid")
    return report
