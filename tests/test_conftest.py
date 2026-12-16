"""Checks that tests/conftest.py skips ``gpu``/``data`` tests with clear messages."""

from __future__ import annotations

from pathlib import Path

import pytest

CONFTEST = Path(__file__).with_name("conftest.py").read_text(encoding="utf-8")

PYPROJECT = """
[tool.pytest.ini_options]
addopts = ["--strict-markers"]
markers = ["gpu: gpu", "data: data"]
"""

TESTS = """
import pytest

@pytest.mark.gpu
def test_gpu(golden_dir):
    pass

@pytest.mark.data
def test_data(golden_dir, biocube_root):
    pass

def test_plain():
    pass
"""


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


@pytest.fixture
def suite(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> pytest.Pytester:
    """A throwaway test suite using a copy of the real conftest, with env vars unset."""
    monkeypatch.delenv("BFM_GOLDEN_DIR", raising=False)
    monkeypatch.delenv("BIOCUBE_ROOT", raising=False)
    pytester.makeconftest(CONFTEST)
    pytester.makepyprojecttoml(PYPROJECT)
    pytester.makepyfile(test_suite=TESTS)
    return pytester


def test_skips_when_env_unset(suite: pytest.Pytester) -> None:
    result = suite.runpytest("-rs")
    result.assert_outcomes(passed=1, skipped=2)
    result.stdout.fnmatch_lines(
        [
            "*gpu test: $BFM_GOLDEN_DIR is not set*A skipped gate is not a passed gate.*",
            "*data test: $BIOCUBE_ROOT is not set*$BFM_GOLDEN_DIR is not set*",
        ]
    )


def test_marker_deselection(suite: pytest.Pytester) -> None:
    result = suite.runpytest("-m", "not gpu and not data")
    result.assert_outcomes(passed=1, deselected=2)


def test_runs_when_env_set(
    suite: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("BFM_GOLDEN_DIR", str(tmp_path))
    monkeypatch.setenv("BIOCUBE_ROOT", str(tmp_path))
    result = suite.runpytest("-rs")
    if _cuda_available():
        result.assert_outcomes(passed=3)
    else:
        result.assert_outcomes(passed=2, skipped=1)
        result.stdout.fnmatch_lines(["*gpu test: no CUDA GPU available*"])


def test_fixture_skips_on_missing_dir(
    suite: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = tmp_path / "nope"
    monkeypatch.setenv("BFM_GOLDEN_DIR", str(tmp_path))
    monkeypatch.setenv("BIOCUBE_ROOT", str(missing))
    result = suite.runpytest("-rs", "-k", "test_data")
    result.assert_outcomes(skipped=1, deselected=2)
    result.stdout.fnmatch_lines(["*$BIOCUBE_ROOT=*nope is not a directory*"])


def test_unknown_marker_is_an_error(suite: pytest.Pytester) -> None:
    suite.makepyfile(
        test_typo="import pytest\n\n@pytest.mark.gpus\ndef test_x():\n    pass\n"
    )
    result = suite.runpytest()
    assert result.ret != 0
    result.stdout.fnmatch_lines(["*'gpus' not found in `markers`*"])
