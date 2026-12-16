"""Shared pytest setup for golden and cross-package tests.

Tests marked ``gpu`` need a CUDA GPU and the golden fixtures (``$BFM_GOLDEN_DIR``).
Tests marked ``data`` need the raw BioCube data (``$BIOCUBE_ROOT``) and the golden
fixtures. When a requirement is missing the test is skipped with a message naming
it. A skipped gate is not a passed gate.

Example:
    >>> @pytest.mark.gpu
    ... def test_predictions(golden_dir: Path) -> None: ...
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

GOLDEN_ENV = "BFM_GOLDEN_DIR"
BIOCUBE_ENV = "BIOCUBE_ROOT"

_NOT_PASSED = "A skipped gate is not a passed gate."


def _env_dir(name: str) -> Path | None:
    """Return the directory named by an environment variable, or None if unset."""
    value = os.environ.get(name, "").strip()
    return Path(value) if value else None


def _cuda_available() -> bool:
    """Return True if torch is importable and sees a CUDA device."""
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def _missing(marker: str) -> list[str]:
    """List the unmet requirements for a marker, as human-readable reasons."""
    reasons = []
    if marker == "data" and _env_dir(BIOCUBE_ENV) is None:
        reasons.append(f"${BIOCUBE_ENV} is not set (raw BioCube data)")
    if _env_dir(GOLDEN_ENV) is None:
        reasons.append(f"${GOLDEN_ENV} is not set (golden fixtures)")
    if marker == "gpu" and not _cuda_available():
        reasons.append("no CUDA GPU available")
    return reasons


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip ``gpu`` and ``data`` tests whose requirements are not met."""
    cache: dict[str, list[str]] = {}
    for item in items:
        for marker in ("gpu", "data"):
            if item.get_closest_marker(marker) is None:
                continue
            if marker not in cache:
                cache[marker] = _missing(marker)
            if cache[marker]:
                reason = f"{marker} test: {'; '.join(cache[marker])}. {_NOT_PASSED}"
                item.add_marker(pytest.mark.skip(reason=reason))


def _require_dir(name: str, what: str) -> Path:
    """Return the directory in ``$name`` or skip the test if unset or missing."""
    path = _env_dir(name)
    if path is None:
        pytest.skip(f"${name} is not set ({what}). {_NOT_PASSED}")
    if not path.is_dir():
        pytest.skip(f"${name}={path} is not a directory ({what}). {_NOT_PASSED}")
    return path


@pytest.fixture(scope="session")
def golden_dir() -> Path:
    """Directory holding the golden fixtures, from ``$BFM_GOLDEN_DIR``."""
    return _require_dir(GOLDEN_ENV, "golden fixtures")


@pytest.fixture(scope="session")
def biocube_root() -> Path:
    """Root of the raw BioCube data, from ``$BIOCUBE_ROOT``."""
    return _require_dir(BIOCUBE_ENV, "raw BioCube data")
