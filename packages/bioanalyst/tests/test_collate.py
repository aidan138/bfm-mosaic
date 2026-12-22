"""``custom_collate`` turns windows into window batches (CPU, small tensors)."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from bioanalyst.bfm.batch_utils import build_new_batch_with_prediction
from bioanalyst.bfm.dataloader_monthly import (
    EcologicalWindow,
    EcologicalWindowBatch,
    WindowBatchMetadata,
    WindowMetadata,
    batch_to_device,
    custom_collate,
    detach_batch,
    detach_graph_batch,
    detach_output_dict,
)
from torch.utils.data import default_collate

T, L, H, W = 2, 3, 4, 8


def make_window(month: int) -> EcologicalWindow:
    """Return one window for ``month`` and ``month + 1`` of 2020."""
    empty = {f: {} for f in EcologicalWindow._fields}
    return EcologicalWindow(
        **empty
        | {
            "batch_metadata": WindowMetadata(
                latitudes=torch.arange(H) * 0.25 + 32,
                longitudes=torch.arange(W) * 0.25 - 25,
                timestamp=[f"2020-{m:02d}-01 00:00:00" for m in (month, month + 1)],
                lead_time=2,
                pressure_levels=[1000.0, 500.0, 50.0],
                species_list=["11", "22"],
            ),
            "surface_variables": {
                "t2m": torch.randn(T, H, W),
                "msl": torch.randn(T, H, W),
            },
            "atmospheric_variables": {"t": torch.randn(T, L, H, W)},
        }
    )


def assert_same(actual: Any, expected: Any) -> None:
    """Compare nested values, ignoring only the namedtuple type."""
    if isinstance(expected, torch.Tensor):
        assert actual.dtype == expected.dtype
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key in expected:
            assert_same(actual[key], expected[key])
    elif isinstance(expected, list | tuple):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected, strict=True):
            assert_same(a, e)
    else:
        assert actual == expected


def assert_batch(batch: Any, months: tuple[int, ...]) -> None:
    """Check types, shapes and metadata layout of a batch of ``months``."""
    b = len(months)
    assert type(batch) is EcologicalWindowBatch
    assert batch.surface_variables["t2m"].shape == (b, T, H, W)
    assert batch.atmospheric_variables["t"].shape == (b, T, L, H, W)
    assert batch.misc_variables == {}

    meta = batch.batch_metadata
    assert type(meta) is WindowBatchMetadata
    assert meta.latitudes.shape == (b, H)
    assert meta.longitudes.shape == (b, W)
    assert meta.timestamp == [
        tuple(f"2020-{m + k:02d}-01 00:00:00" for m in months) for k in (0, 1)
    ]
    assert meta.lead_time.tolist() == [2] * b


def test_pretrain_pairs() -> None:
    items = [(make_window(1), make_window(2)), (make_window(6), make_window(7))]
    out = custom_collate(items)
    assert isinstance(out, list)
    assert_batch(out[0], (1, 6))
    assert_batch(out[1], (2, 7))
    assert_same(out, default_collate(items))


def test_rollout_sequences() -> None:
    items = [[make_window(s + k) for k in range(4)] for s in (1, 5)]
    out = custom_collate(items)
    assert len(out) == 4
    for k, batch in enumerate(out):
        assert_batch(batch, (1 + k, 5 + k))
    assert_same(out, default_collate(items))


def test_single_windows() -> None:
    items = [make_window(1), make_window(4)]
    out = custom_collate(items)
    assert_batch(out, (1, 4))
    assert_same(out, default_collate(items))


def test_items_without_windows() -> None:
    assert custom_collate([]) == []
    assert torch.equal(custom_collate([1, 2]), torch.tensor([1, 2]))


def test_mismatched_shapes_raise() -> None:
    a, b = make_window(1), make_window(2)
    b.surface_variables["t2m"] = torch.zeros(T, H, W + 1)
    with pytest.raises(RuntimeError):
        custom_collate([a, b])


def test_helpers_keep_the_batch_type() -> None:
    batch = custom_collate([make_window(1)])
    prediction = {"surface_variables": {"t2m": torch.zeros(1, H, W)}}
    for out in (
        detach_batch(batch),
        detach_graph_batch(batch),
        batch_to_device(batch, torch.device("cpu")),
        detach_output_dict({"gt": batch})["gt"],
        build_new_batch_with_prediction(
            batch_to_device(batch, torch.device("cpu")), prediction
        ),
    ):
        assert type(out) is EcologicalWindowBatch
        assert type(out.batch_metadata) is WindowBatchMetadata
