"""Fixtures for the biocube tests (helpers live in ``biocube_helpers.py``)."""

from __future__ import annotations

from pathlib import Path

import pytest
from biocube.config import load_config
from biocube_helpers import END, START, make_biocube


@pytest.fixture(scope="session")
def biocube_tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Synthetic BioCube root, shared by the session (treat as read-only)."""
    return make_biocube(tmp_path_factory.mktemp("biocube"))


@pytest.fixture
def cfg_factory(biocube_tree: Path, tmp_path: Path):
    """Return a function building a config for the synthetic tree."""

    def make(*overrides: str):
        return load_config(
            overrides=[
                f"catalog.root={biocube_tree.as_posix()}",
                f"batches.report_path={(tmp_path / 'catalog_report.parquet').as_posix()}",
                f"batches.out_dir={(tmp_path / 'batches').as_posix()}",
                f"batches.start={START}",
                f"batches.end={END}",
                *overrides,
            ]
        )

    return make
