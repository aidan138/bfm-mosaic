"""Command line for scanning BioCube and building batches.

Example::

    biocube scan catalog.root=/data/BioCube --out catalog_report.parquet
    biocube build batches.report_path=catalog_report.parquet \\
        batches.out_dir=batches batches.start=2020-01-01 batches.end=2020-05-01
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from biocube.batches import build_batches
from biocube.catalog import scan
from biocube.config import load_config


def main(argv: list[str] | None = None) -> None:
    """Run ``scan`` or ``build`` with an optional YAML and ``key=value`` overrides."""
    parser = argparse.ArgumentParser(prog="biocube", description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, help="YAML merged over the defaults")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="scan BioCube into a catalog report parquet")
    p_scan.add_argument("--out", type=Path, default=Path("catalog_report.parquet"))
    p_scan.add_argument("overrides", nargs="*", help="e.g. catalog.root=/data")

    p_build = sub.add_parser("build", help="build batch_*.pt files from a report")
    p_build.add_argument(
        "--fill-nan", action="store_true", help="replace NaN with 0 in every tensor"
    )
    p_build.add_argument("overrides", nargs="*", help="e.g. batches.out_dir=batches")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    cfg = load_config(args.config, args.overrides)

    if args.command == "scan":
        report = scan(cfg)
        report.to_parquet(args.out, compression="zstd")
        logging.getLogger(__name__).info(
            "Wrote %d records to %s", len(report), args.out
        )
    else:
        if args.fill_nan:
            cfg.batches.fill_nan = True
        build_batches(cfg)


if __name__ == "__main__":
    main()
