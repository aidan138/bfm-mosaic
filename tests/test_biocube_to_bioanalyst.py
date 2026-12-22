"""Batches built by biocube load through bioanalyst's dataloader (CPU, synthetic data).

Builds the synthetic BioCube tree from ``packages/biocube/tests/biocube_helpers.py``,
writes batches with biocube, and reads them with ``get_val_dataloader`` using the
checkpoint config (``tests/golden/manifest.json`` overrides) and the shipped
scaling statistics. Two settings differ from the checkpoint run, both forced by
the synthetic data: ``data.atmos_levels`` is the tree's ``[1000, 500]`` and
``land_variables`` keeps only ``Land`` (the synthetic land CSV also has an
``NDVI`` column, which has no land statistics).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_HELPERS = REPO_ROOT / "packages" / "biocube" / "tests" / "biocube_helpers.py"
_GOLDEN = REPO_ROOT / "tests" / "golden"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def loader(tmp_path_factory: pytest.TempPathFactory):
    """``get_val_dataloader`` over two biocube batches (one pretrain sample)."""
    from bioanalyst.bfm.dataloader_helpers import get_val_dataloader
    from biocube import build_batches, scan
    from biocube import load_config as biocube_config

    helpers = _load_module("biocube_helpers", _HELPERS)
    golden = _load_module("golden_helpers", _GOLDEN / "_helpers.py")

    tmp = tmp_path_factory.mktemp("biocube_to_bioanalyst")
    root = helpers.make_biocube(tmp / "biocube")
    cfg = biocube_config(
        overrides=[
            f"catalog.root={root.as_posix()}",
            f"batches.report_path={(tmp / 'catalog.parquet').as_posix()}",
            f"batches.out_dir={(tmp / 'batches').as_posix()}",
            f"batches.start={helpers.START}",
            f"batches.end={helpers.END}",
            "batches.variables.land_variables=[Land]",
        ]
    )
    scan(cfg).to_parquet(cfg.batches.report_path, compression="zstd")
    build_batches(cfg)

    model_cfg = golden.load_config(golden.load_manifest()["config_overrides"])
    model_cfg.data.test_data_path = cfg.batches.out_dir
    model_cfg.data.atmos_levels = [1000, 500]
    model_cfg.training.workers = 0
    return get_val_dataloader(model_cfg, batch_size_override=1), cfg


def test_dataloader_reads_biocube_batches(loader) -> None:
    import torch

    dl, cfg = loader
    assert len(dl) == 1
    x, y = next(iter(dl))
    assert type(x).__name__ == type(y).__name__ == "EcologicalWindowBatch"
    assert [type(w).__name__ for w in dl.dataset[0]] == ["EcologicalWindow"] * 2

    assert x.batch_metadata.timestamp == [
        ("2020-01-01 00:00:00",),
        ("2020-02-01 00:00:00",),
    ]
    assert y.batch_metadata.timestamp == [
        ("2020-02-01 00:00:00",),
        ("2020-03-01 00:00:00",),
    ]

    # 161 x 281 cropped to multiples of the patch size (4): 160 x 280.
    expected = {
        "surface_variables": ["t2m", "msl"],
        "edaphic_variables": ["stl1", "stl2", "swvl1", "swvl2"],
        "atmospheric_variables": ["t", "z"],
        "climate_variables": [],
        "species_variables": list(cfg.batches.species),
        "vegetation_variables": ["NDVI"],
        "land_variables": ["Land"],
        "agriculture_variables": ["Agriculture", "Arable", "Cropland"],
        "forest_variables": ["Forest"],
        "redlist_variables": ["RLI"],
        "misc_variables": [],
    }
    for group, names in expected.items():
        tensors = getattr(x, group)
        assert list(tensors) == names, group
        for name, t in tensors.items():
            assert t.dtype == torch.float32, (group, name)
            shape = (
                (1, 2, 2, 160, 280)
                if group == "atmospheric_variables"
                else (1, 2, 160, 280)
            )
            assert tuple(t.shape) == shape, (group, name)

    # The dataloader zero-fills NaNs only in land/agriculture/forest/vegetation.
    for group in (
        "land_variables",
        "agriculture_variables",
        "forest_variables",
        "vegetation_variables",
    ):
        assert not any(t.isnan().any() for t in getattr(x, group).values()), group
    assert x.surface_variables["t2m"].isnan().any()
