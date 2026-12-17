"""G-batch: the biocube catalog and batches built from raw BioCube equal the golden ones.

Needs ``$BIOCUBE_ROOT`` (raw BioCube) and ``$BFM_GOLDEN_DIR``; CPU only. Scans
BioCube with ``biocube.catalog.scan``, builds batches with ``biocube.batches`` and
the manifest's ``build_batches_args``, then checks:

- the catalog has the same rows as ``catalog_report.parquet`` (values only, not
  dtypes; ``path`` relative to each run's BioCube root). Overall row order is not
  checked: it is the filesystem's ``rglob`` order, which varies between machines.
  Files that share a ``planned_slot`` must keep the golden order, because that
  order sets the variable order inside a batch slot;
- each batch equals the golden one: same keys in the same order, dtype, shape,
  bitwise-equal values, NaN equal to NaN.

Run with ``--log-cli-level=INFO`` to see what was compared.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
from _helpers import catalog_records, compare, key_order_diffs, load_manifest, sha256

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.data


def _check_golden_files(golden_dir: Path, manifest: dict[str, Any]) -> None:
    """Fail unless the golden batches and catalog match the manifest's sha256."""
    names = [f"batches/{b}" for b in manifest["batch_files"]]
    names += ["catalog_report.parquet", "build_batches_args.json"]
    bad = [n for n in names if sha256(golden_dir / n) != manifest["files"][n]]
    assert not bad, f"golden files differ from manifest.json: {bad}"


def _by_path(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda r: r["path"])


def _slot_order(rows: list[dict]) -> dict[str, list[str]]:
    """Map each planned slot to its files, in catalog order."""
    out: dict[str, list[str]] = {}
    for r in rows:
        out.setdefault(r["planned_slot"], []).append(r["path"])
    return out


def _catalog_message(new: list[dict], golden: list[dict]) -> str:
    """Describe how the rows of two catalogs differ (order ignored)."""
    new_paths, gold_paths = {r["path"] for r in new}, {r["path"] for r in golden}
    lines = [
        f"only new: {sorted(new_paths - gold_paths)}",
        f"only golden: {sorted(gold_paths - new_paths)}",
    ]
    by_path = {r["path"]: r for r in golden}
    for r in new:
        g = by_path.get(r["path"])
        if g is not None and g != r:
            cols = [c for c in r.keys() | g.keys() if r.get(c) != g.get(c)]
            lines.append(f"{r['path']}: differs in {sorted(cols)}")
    return "catalog differs: " + "; ".join(lines)


@pytest.fixture(scope="module")
def built(biocube_root: Path, golden_dir: Path, tmp_path_factory):
    """Scan BioCube and build the batches once for this module."""
    import pandas as pd
    from biocube.batches import build_batches
    from biocube.catalog import scan
    from biocube.config import load_config

    manifest = load_manifest()
    _check_golden_files(golden_dir, manifest)
    args = manifest["build_batches_args"]
    out = tmp_path_factory.mktemp("g_batch")
    cfg = load_config(
        overrides=[
            f"catalog.root={biocube_root.as_posix()}",
            f"batches.report_path={(out / 'catalog_report.parquet').as_posix()}",
            f"batches.out_dir={(out / 'batches').as_posix()}",
            f"batches.start={args['start']}",
            f"batches.end={args['end']}",
            f"batches.max_batches={'null' if args['max_batches'] is None else args['max_batches']}",
            f"batches.fill_nan={str(args['fill_nan']).lower()}",
        ]
    )
    scan(cfg).to_parquet(cfg.batches.report_path, compression="zstd")
    paths = build_batches(cfg)
    return {
        "manifest": manifest,
        "report": pd.read_parquet(cfg.batches.report_path),
        "golden_report": pd.read_parquet(golden_dir / "catalog_report.parquet"),
        "paths": paths,
    }


def test_catalog_matches_golden(built, biocube_root: Path) -> None:
    """Same rows as the golden catalog; same file order within each slot."""
    golden_root = built["manifest"]["build_batches_args"]["biocube_root"]
    new = catalog_records(built["report"], biocube_root)
    golden = catalog_records(built["golden_report"], golden_root)
    assert list(built["report"].columns) == list(built["golden_report"].columns)
    logger.info("catalog: %d rows (golden %d)", len(new), len(golden))
    assert _by_path(new) == _by_path(golden), _catalog_message(new, golden)
    if new != golden:
        logger.info(
            "catalog row order differs from golden (filesystem order): %s vs %s",
            [r["path"] for r in new],
            [r["path"] for r in golden],
        )
    new_slots, gold_slots = _slot_order(new), _slot_order(golden)
    bad = {
        s: (new_slots[s], gold_slots[s])
        for s in gold_slots
        if new_slots.get(s) != gold_slots[s]
    }
    assert not bad, f"file order within a slot differs (new, golden): {bad}"


def test_batches_match_golden(built, golden_dir: Path) -> None:
    """Every batch equals the golden one, tensor by tensor, NaN-equal."""
    import torch

    manifest = built["manifest"]
    assert [p.name for p in built["paths"]] == manifest["batch_files"]

    failures = []
    for path in built["paths"]:
        new = torch.load(path, weights_only=True)
        golden = torch.load(golden_dir / "batches" / path.name, weights_only=True)
        result = compare(new, golden, tier=1)
        order = key_order_diffs(new, golden)
        n_nan = sum(
            int(t.isnan().sum())
            for g, d in golden.items()
            if g != "batch_metadata"
            for t in d.values()
        )
        logger.info(
            "%s: %d leaves, %d golden NaNs, max abs diff %g, %d failures",
            path.name,
            result.n_leaves,
            n_nan,
            result.max_abs_diff,
            len(result.failures) + len(order),
        )
        failures += [f"{path.name}: {f}" for f in order + result.failures]
    assert not failures, "\n".join(failures[:50])
