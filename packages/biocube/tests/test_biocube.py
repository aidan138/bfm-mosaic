"""Unit tests for biocube on the synthetic BioCube tree."""

from __future__ import annotations

import pandas as pd
import pytest
import torch
from biocube.batches import SLOTS, build_batches, window_starts
from biocube.catalog import infer_slot, scan
from biocube.cli import main
from biocube.config import DEFAULT_YAML, grid_lat, grid_lon, load_config
from biocube_helpers import SPECIES
from omegaconf import OmegaConf
from omegaconf.errors import MissingMandatoryValue


def test_yaml_template_equals_defaults():
    assert OmegaConf.to_container(OmegaConf.load(DEFAULT_YAML)) == (
        OmegaConf.to_container(load_config())
    )


def test_paths_are_required():
    with pytest.raises(MissingMandatoryValue):
        _ = load_config().catalog.root


def test_grid_matches_fork():
    grid = load_config().grid
    lat, lon = grid_lat(grid), grid_lon(grid)
    assert (len(lat), len(lon)) == (161, 281)
    assert (lat[0], lat[-1], lon[0], lon[-1]) == (32.0, 72.0, -25.0, 45.0)


def test_infer_slot_ties_and_misc():
    groups = load_config().catalog.slot_groups
    assert infer_slot(["z"], groups) == "single_variables"  # tie: first slot wins
    assert infer_slot(["t", "z"], groups) == "atmospheric_variables"
    assert infer_slot(["stl1", "stl2", "swvl1", "swvl2"], groups) == "edaphic_variables"
    assert infer_slot(["foo"], groups) == "misc_variables"


def test_scan(cfg_factory):
    report = scan(cfg_factory())
    assert list(report.modality) == [
        "forest",
        "land",
        "vegetation",
        "agriculture",
        "redlist",
        "species",
        "copernicus",
        "copernicus",
        "copernicus",
    ]
    slots = dict(
        zip(
            report.path.map(lambda p: p.rsplit("era5_", 1)[-1]),
            report.planned_slot,
            strict=True,
        )
    )
    assert slots["surface.nc"] == "surface_variables"
    assert slots["pl.nc"] == "atmospheric_variables"
    assert slots["soil.nc"] == "edaphic_variables"
    species = report[report.modality == "species"].iloc[0]
    assert sorted(species.species_list) == sorted(SPECIES)


def test_scan_rejects_partial_coverage(cfg_factory, tmp_path):
    (tmp_path / "Forest").mkdir()
    pd.DataFrame(
        {"Latitude": [40.0], "Longitude": [10.0], "Forest_2020": [1.0]}
    ).to_csv(tmp_path / "Forest" / "Europe_forest_data.csv", index=False)
    with pytest.raises(ValueError, match="range mismatch"):
        scan(cfg_factory(f"catalog.root={tmp_path.as_posix()}"))


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ((), ["2020-01-01", "2020-02-01"]),
        (("batches.end=2020-02-15",), ["2020-01-01"]),
        (("batches.max_batches=1",), ["2020-01-01"]),
        (("batches.max_batches=0",), ["2020-01-01", "2020-02-01"]),
    ],
)
def test_window_starts(cfg_factory, overrides, expected):
    starts = window_starts(cfg_factory(*overrides))
    assert [f"{t:%Y-%m-%d}" for t in starts] == expected


@pytest.fixture
def built(cfg_factory):
    cfg = cfg_factory()
    scan(cfg).to_parquet(cfg.batches.report_path, compression="zstd")
    return cfg, build_batches(cfg)


def test_batch_contract(built):
    cfg, paths = built
    assert [p.name for p in paths] == [
        "batch_2020-01-01_to_2020-02-01.pt",
        "batch_2020-02-01_to_2020-03-01.pt",
    ]
    batch = torch.load(paths[0], weights_only=False)
    assert list(batch) == ["batch_metadata", *SLOTS]
    meta = batch["batch_metadata"]
    assert meta["timestamp"] == ["2020-01-01 00:00:00", "2020-02-01 00:00:00"]
    assert meta["pressure_levels"] == [1000.0, 500.0]
    assert meta["species_list"] == list(cfg.batches.species)
    assert len(meta["latitudes"]) == 161 and len(meta["longitudes"]) == 281

    for slot in SLOTS:
        for name, t in batch[slot].items():
            assert t.dtype == torch.float32, (slot, name)
            assert t.shape[0] == 2 and t.shape[-2:] == (161, 281), (slot, name)
    assert batch["atmospheric_variables"]["t"].shape == (2, 2, 161, 281)
    # Filters: edaphic keeps its 4 variables, agriculture drops Irrigated.
    assert list(batch["edaphic_variables"]) == ["stl1", "stl2", "swvl1", "swvl2"]
    assert list(batch["agriculture_variables"]) == ["Agriculture", "Arable", "Cropland"]
    # NaNs from the sources are kept.
    assert batch["forest_variables"]["Forest"].isnan().any()
    assert batch["surface_variables"]["t2m"].isnan().any()
    # Species absent from the data are all zeros; present ones are placed.
    assert batch["species_variables"]["1340503"].abs().sum() == 0
    assert batch["species_variables"][SPECIES[0]].abs().sum() > 0


def test_era5_uses_first_slice_of_month(built, biocube_tree):
    import xarray as xr

    _, paths = built
    batch = torch.load(paths[0], weights_only=False)
    with xr.open_dataset(
        biocube_tree / "Copernicus/ERA5-monthly/surface/era5_surface.nc",
        engine="h5netcdf",
    ) as ds:
        jan = ds["t2m"].sel(valid_time="2020-01-01")
        jan = jan.assign_coords(longitude=((jan.longitude + 180) % 360) - 180)
        jan = jan.sortby("longitude").sortby("latitude").values
    torch.testing.assert_close(
        batch["surface_variables"]["t2m"][0], torch.from_numpy(jan), equal_nan=True
    )


def test_fill_nan(cfg_factory):
    cfg = cfg_factory("batches.fill_nan=true")
    scan(cfg).to_parquet(cfg.batches.report_path, compression="zstd")
    batch = torch.load(build_batches(cfg)[0], weights_only=False)
    for slot in SLOTS:
        for t in batch[slot].values():
            assert not t.isnan().any()


def test_cli(biocube_tree, tmp_path):
    report = tmp_path / "report.parquet"
    main(["scan", f"catalog.root={biocube_tree.as_posix()}", "--out", str(report)])
    main(
        [
            "build",
            "--fill-nan",
            f"batches.report_path={report.as_posix()}",
            f"batches.out_dir={(tmp_path / 'out').as_posix()}",
            "batches.start=2020-01-01",
            "batches.end=2020-02-01",
        ]
    )
    files = sorted((tmp_path / "out").glob("*.pt"))
    assert [f.name for f in files] == ["batch_2020-01-01_to_2020-02-01.pt"]
    batch = torch.load(files[0], weights_only=False)
    assert not batch["forest_variables"]["Forest"].isnan().any()
