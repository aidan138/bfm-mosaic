"""BioCube batch building for BioAnalyst.

Example:
    >>> from biocube import build_batches, load_config, scan
    >>> cfg = load_config(overrides=["catalog.root=/data/BioCube"])
    >>> report = scan(cfg)
"""

from __future__ import annotations

from biocube.batches import assemble_window, build_batches
from biocube.catalog import scan
from biocube.config import BiocubeConfig, load_config

__all__ = ["BiocubeConfig", "assemble_window", "build_batches", "load_config", "scan"]
