"""The rewrite against the fork's own code (``reference/bfm-data`` @ 3a42c3c) on
the synthetic BioCube tree: catalog and batches must be identical.

Skips when ``reference/bfm-data`` is absent (it is gitignored). This is not
G-batch: G-batch compares against the golden batches built from real BioCube.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Self

import pandas as pd
import pytest
import torch
from biocube.batches import build_batches
from biocube.catalog import scan
from biocube_helpers import assert_same

FORK = Path(__file__).resolve().parents[3] / "reference" / "bfm-data"
_PKG = "bfm_data.dataset_creation.batch_creation"


class _SerialPool:
    """Stand-in for ``multiprocessing.Pool``: the fork calls ``.get()`` right
    after each ``apply_async``, so running in-process gives the same order and
    avoids spawning workers that would re-import the test runner."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        return None

    def apply_async(self, fn, args):
        result = fn(*args)
        return type("Result", (), {"get": lambda self: result})()


@pytest.fixture
def fork(monkeypatch: pytest.MonkeyPatch):
    if not (FORK / "bfm_data").is_dir():
        pytest.skip(f"fork clone not found at {FORK} (task 0.1 sets it up)")
    monkeypatch.syspath_prepend(str(FORK))
    scan_mod = importlib.import_module(f"{_PKG}.scan_biocube")
    build_mod = importlib.import_module(f"{_PKG}.build_batches_monthly")
    monkeypatch.setattr(scan_mod.mp, "Pool", _SerialPool)
    return scan_mod, build_mod


def test_catalog_and_batches_match_fork(fork, cfg_factory, biocube_tree, tmp_path):
    scan_mod, build_mod = fork
    cfg = cfg_factory()

    fork_report = tmp_path / "fork" / "catalog_report.parquet"
    fork_report.parent.mkdir()
    scan_mod.build_report(biocube_tree).to_parquet(fork_report, compression="zstd")
    scan(cfg).to_parquet(cfg.batches.report_path, compression="zstd")
    pd.testing.assert_frame_equal(
        pd.read_parquet(cfg.batches.report_path), pd.read_parquet(fork_report)
    )

    fork_out = tmp_path / "fork" / "batches"
    build_mod.build_batches(
        report_path=fork_report,
        out_dir=fork_out,
        start=cfg.batches.start,
        end=cfg.batches.end,
        max_batches=None,
        fill_nan=False,
    )
    ours = build_batches(cfg)
    fork_files = sorted(p.name for p in fork_out.glob("*.pt"))
    assert [p.name for p in ours] == fork_files
    assert len(fork_files) == 2

    for path in ours:
        mine = torch.load(path, weights_only=False)
        theirs = torch.load(fork_out / path.name, weights_only=False)
        assert_same(mine, theirs, path.name)
        # Guard against a vacuous pass: every modality made it into the batch.
        for slot in (
            "surface_variables",
            "atmospheric_variables",
            "edaphic_variables",
            "forest_variables",
            "land_variables",
            "vegetation_variables",
            "agriculture_variables",
            "redlist_variables",
            "species_variables",
        ):
            assert mine[slot], f"{path.name}: {slot} is empty"
