"""
Copyright 2025 (C) TNO. Licensed under the MIT license.
"""

import os
from collections import namedtuple
from copy import deepcopy
from datetime import datetime, timedelta
from typing import Any, Dict, List, Literal, Union

import torch
from omegaconf.dictconfig import DictConfig
from torch.utils.data import DataLoader, Dataset, default_collate

from bioanalyst.bfm.dataset_basics import *
from bioanalyst.bfm.scaler import (
    _rescale_recursive,
    dimensions_to_keep_monthly,
    load_stats,
)
from bioanalyst.bfm.utils import DictObj

# One sample and a collated batch have the same fields but different shapes, so
# each stage has its own type.
_WINDOW_FIELDS = [
    "batch_metadata",
    "surface_variables",
    "edaphic_variables",
    "atmospheric_variables",
    "climate_variables",
    "species_variables",
    "vegetation_variables",
    "land_variables",
    "agriculture_variables",
    "forest_variables",
    "redlist_variables",
    "misc_variables",
]
_METADATA_FIELDS = [
    "latitudes",
    "longitudes",
    "timestamp",
    "lead_time",
    "pressure_levels",
    "species_list",
]

EcologicalWindow = namedtuple("EcologicalWindow", _WINDOW_FIELDS)
EcologicalWindow.__doc__ = """One sample: two consecutive months on the grid, no batch axis.

``LargeClimateDataset`` returns these; ``custom_collate`` stacks B of them into an
``EcologicalWindowBatch``.

Axes: T = 2 months, L = pressure levels, H, W = cropped grid (160 x 280 for the
161 x 281 BioCube grid with patch size 4).

Fields:
    batch_metadata: A ``WindowMetadata``.
    atmospheric_variables: ``{name: tensor}``, each (T, L, H, W).
    All other groups: ``{name: tensor}``, each (T, H, W).

A group without data is an empty dict. Variable order within a group matters:
the encoder stacks variables in dict order, while the decoder names its outputs
in config order.
"""

EcologicalWindowBatch = namedtuple("EcologicalWindowBatch", _WINDOW_FIELDS)
EcologicalWindowBatch.__doc__ = """B windows stacked along a leading batch axis.

This is what the dataloader yields and the model reads. It has the fields of
``EcologicalWindow``. B counts independent samples; it is not a time axis.

Fields:
    batch_metadata: A ``WindowBatchMetadata``.
    atmospheric_variables: ``{name: tensor}``, each (B, T, L, H, W).
    All other groups: ``{name: tensor}``, each (B, T, H, W).
"""

WindowMetadata = namedtuple("WindowMetadata", _METADATA_FIELDS)
WindowMetadata.__doc__ = """Coordinates and time information of one ``EcologicalWindow``.

Fields:
    latitudes: Tensor (H,).
    longitudes: Tensor (W,).
    timestamp: ``[t0, t1]``, strings like "2020-01-01 00:00:00". Each labels a
        month; they are not the start and end of one period.
    lead_time: Months covered by the window, counting both ends (2 for
        consecutive months). The model's forward pass uses its own
        ``self.lead_time`` instead.
    pressure_levels: All levels in the file, as floats, not only the selected
        ones.
    species_list: Species id strings.
"""

WindowBatchMetadata = namedtuple("WindowBatchMetadata", _METADATA_FIELDS)
WindowBatchMetadata.__doc__ = """Collated metadata of an ``EcologicalWindowBatch``.

Fields:
    latitudes: Tensor (B, H).
    longitudes: Tensor (B, W).
    timestamp: ``[(t0 of each sample), (t1 of each sample)]``.
    lead_time: int64 tensor (B,).
    pressure_levels: List with one (B,) tensor per level.
    species_list: List with one B-tuple of ids per species.

Rollout steps and ``detach_batch`` replace ``timestamp`` or ``lead_time`` with
simpler values.
"""


def normalize_keys(d: Dict[Union[int, str], torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Turn any int or mixed keys into strings.
    """
    return {str(k): v for k, v in d.items()}


def _collate_windows(windows: list[EcologicalWindow]) -> EcologicalWindowBatch:
    """Stack B windows into one ``EcologicalWindowBatch``."""
    # default_collate keeps the namedtuple type of its input, so rewrap the result.
    collated = default_collate(windows)
    metadata = WindowBatchMetadata(*collated.batch_metadata)
    return EcologicalWindowBatch(*collated._replace(batch_metadata=metadata))


def custom_collate(items: list) -> Any:
    """Combine B dataset items into batches with a leading B axis.

    What comes out depends on what the dataset returns per item:

    - ``(x, y)`` windows (``mode="pretrain"``: training, validation, prediction):
      ``[x_batch, y_batch]``.
    - List of K + 1 windows (``SequentialWindowDataset``: rollout finetuning): a
      list of K + 1 batches, one per position in the sequence.
    - A single window (``mode="finetune"`` without a wrapper): one batch.

    Args:
        items: The B items returned by the dataset's ``__getitem__``.

    Returns:
        An ``EcologicalWindowBatch`` or a list of them. An empty ``items`` is
        returned unchanged, and items that hold no windows go to PyTorch's
        ``default_collate``.
    """
    if not items:
        return items

    first = items[0]
    if isinstance(first, EcologicalWindow):
        return _collate_windows(items)
    if (
        isinstance(first, (tuple, list))
        and first
        and all(isinstance(window, EcologicalWindow) for window in first)
    ):
        # B items of K windows -> K groups of B windows.
        return [_collate_windows(list(group)) for group in zip(*items, strict=True)]
    return default_collate(items)


def crop_variables(
    variables, new_H, new_W, handle_nans=False, nan_mode="zero", fix_dim=False
):
    """
    Crop and clean variables to specified dimensions, handling NaN and Inf values.

    Args:
        variables (dict): Dictionary of variable tensors to process
        new_H (int): Target height dimension
        new_W (int): Target width dimension
        handle_nans (bool): Whether to handle NaN values at all
        nan_mode (str): Strategy for NaN handling.
            - "mean_clip": old logic (replace NaNs with mean, clip to mean ± 2*std)
            - "zero": replace all NaNs with 0.0, no extra clipping

    Returns:
        dict: Processed variables with cleaned and cropped tensors
    """
    processed_vars = {}
    for k, v in variables.items():
        # crop dimensions
        if fix_dim:
            cropped = v[:, :new_H, :new_W, :]
        else:
            cropped = v[..., :new_H, :new_W]
        # Handle infinities
        inf_mask = torch.isinf(cropped)
        inf_count = inf_mask.sum().item()
        if inf_count > 0:
            valid_values = cropped[~inf_mask & ~torch.isnan(cropped)]
            if len(valid_values) > 0:
                max_val = valid_values.max().item()
                min_val = valid_values.min().item()
                cropped = torch.clip(cropped, min_val, max_val)
            else:
                cropped = torch.clip(cropped, -1e6, 1e6)

        # Handle NaNs if requested
        if handle_nans:
            nan_mask = torch.isnan(cropped)
            nan_count = nan_mask.sum().item()
            if nan_count > 0:
                if nan_mode == "mean_clip":
                    valid_values = cropped[~nan_mask & ~torch.isinf(cropped)]
                    if len(valid_values) > 0:
                        mean_val = valid_values.mean().item()
                        std_val = valid_values.std().item()
                        clip_min = mean_val - 2 * std_val
                        clip_max = mean_val + 2 * std_val

                        # Replace NaNs with mean
                        cropped = torch.nan_to_num(cropped, nan=mean_val)
                        # Convert to float32 if needed
                        cropped = cropped.to(torch.float32)
                        # Clip
                        cropped = torch.clip(cropped, clip_min, clip_max)
                    else:
                        # If no valid values, just fill with 0 and do a small clip
                        cropped = torch.nan_to_num(cropped, nan=0.0)
                        cropped = torch.clip(cropped, -1.0, 1.0)

                elif nan_mode == "zero":
                    # Simply replace all NaNs with 0.0
                    cropped = torch.nan_to_num(cropped)
                    # cropped = cropped.to(torch.float32)

                else:
                    raise ValueError(f"Unknown nan_mode: {nan_mode}")
        # else: do nothing special for NaNs

        processed_vars[k] = cropped

    return processed_vars


class LargeClimateDataset(Dataset):
    """Dataset of two-month windows, one ``.pt`` file per window.

    Each file is a dict with ``batch_metadata`` (a dict) and one
    ``{variable: tensor}`` dict per group of ``EcologicalWindow``, with tensors of shape
    (T, H, W), or (T, L, H, W) for ``atmospheric_variables``. Files are sorted by
    name, so names must sort in time order.

    Loading a file scales the variables (if enabled), crops H and W to multiples
    of ``model_patch_size``, zero-fills NaNs in the land, agriculture, forest and
    vegetation groups only, and keeps only ``atmos_levels``.

    What ``dataset[i]`` returns depends on ``mode``:

    - "pretrain": the tuple ``(x, y)`` from files i and i + 1. With monthly
      windows x covers months (t0, t1) and y covers (t1, t2). The length is the
      number of files minus one.
    - Any other value ("finetune"): the single ``EcologicalWindow`` from file i.

    Args:
        data_dir: Directory with the ``.pt`` files.
        scaling_settings: Config with ``enabled``, ``stats_path`` and ``mode``.
            "normalize" is min-max scaling and "standardize" is mean/std.
        num_species: Stored but not used by this class.
        atmos_levels: Pressure levels to keep, in this order.
        mode: "pretrain" or "finetune", see above.
        model_patch_size: Patch size the grid is cropped to fit.
        max_files: If set, use only the first ``max_files`` files.
    """

    def __init__(
        self,
        data_dir: str,
        scaling_settings: DictConfig,
        num_species: int = 2,
        atmos_levels: list = [50],
        mode: str = "pretrain",
        model_patch_size: int = 4,
        max_files: int | None = None,
    ):
        self.data_dir = data_dir
        self.num_species = num_species
        self.atmos_levels = atmos_levels
        self.mode = mode
        self.files = [
            os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".pt")
        ]
        self.max_files = max_files
        self.files.sort()
        if self.max_files:
            self.files = self.files[: self.max_files]
        self.scaling_settings = scaling_settings
        self.scaling_statistics = load_stats(scaling_settings.stats_path)
        self.model_patch_size = model_patch_size
        print(
            f"We scale the dataset {scaling_settings.enabled} with {scaling_settings.mode}"
        )

    def __len__(self):
        if self.mode == "pretrain":
            return max(0, len(self.files) - 1)
        else:
            return len(self.files)

    def load_window(self, fpath: str) -> EcologicalWindow:
        """Load one ``.pt`` file as one ``EcologicalWindow``."""
        data = torch.load(fpath, map_location="cpu", weights_only=False)

        latitudes = data["batch_metadata"]["latitudes"]
        longitudes = data["batch_metadata"]["longitudes"]
        timestamps = data["batch_metadata"]["timestamp"]
        pressure_levels = data["batch_metadata"]["pressure_levels"]
        species_list = data["batch_metadata"]["species_list"]

        # Determine original spatial dimensions from metadata lists
        H = len(data["batch_metadata"]["latitudes"])
        W = len(data["batch_metadata"]["longitudes"])

        # crop dimensions to be divisible by patch size
        new_H = (H // self.model_patch_size) * self.model_patch_size
        new_W = (W // self.model_patch_size) * self.model_patch_size
        # normalize or standardize variables
        data = self.scale_batch(data, direction="scaled")

        surface_vars = crop_variables(data["surface_variables"], new_H, new_W)
        edaphic_vars = crop_variables(data["edaphic_variables"], new_H, new_W)
        atmospheric_vars = crop_variables(data["atmospheric_variables"], new_H, new_W)
        climate_vars = crop_variables(data["climate_variables"], new_H, new_W)
        species_vars = crop_variables(data["species_variables"], new_H, new_W)
        land_vars = crop_variables(
            data["land_variables"], new_H, new_W, handle_nans=True, nan_mode="zero"
        )
        agriculture_vars = crop_variables(
            data["agriculture_variables"],
            new_H,
            new_W,
            handle_nans=True,
            nan_mode="zero",
        )
        forest_vars = crop_variables(
            data["forest_variables"], new_H, new_W, handle_nans=True, nan_mode="zero"
        )
        # For NDVI Nans due to snow/clouds => putting 0 = Values close to zero (-0.1 to 0.1) generally correspond to barren areas of rock, sand, or snow
        vegetation_vars = crop_variables(
            data["vegetation_variables"],
            new_H,
            new_W,
            handle_nans=True,
            nan_mode="zero",
        )
        redlist_vars = crop_variables(data["redlist_variables"], new_H, new_W)
        misc_vars = crop_variables(data["misc_variables"], new_H, new_W)
        # crop metadata dimensions
        latitude_var = torch.tensor(latitudes[:new_H])
        longitude_var = torch.tensor(longitudes[:new_W])
        # Calculate lead time
        dt_format = "%Y-%m-%d %H:%M:%S"
        # Convert the two timestamps into datetime objects
        start = datetime.strptime(timestamps[0], dt_format)
        end = datetime.strptime(timestamps[1], dt_format)
        atmospheric_vars = extract_atmospheric_levels(
            atmospheric_vars, pressure_levels, self.atmos_levels, level_dim=1
        )
        # Compute lead time in hours
        # lead_time_hours = (end - start).total_seconds() / 86400.0 # Its days now
        # Compute lead time in months
        lead_months = (end.year - start.year) * 12 + (end.month - start.month) + 1

        metadata = WindowMetadata(
            latitudes=latitude_var,
            longitudes=longitude_var,
            timestamp=timestamps,
            lead_time=lead_months,
            pressure_levels=pressure_levels,
            species_list=species_list,
        )

        species_vars = normalize_keys(species_vars)

        return EcologicalWindow(
            batch_metadata=metadata,
            surface_variables=surface_vars,
            edaphic_variables=edaphic_vars,
            atmospheric_variables=atmospheric_vars,
            climate_variables=climate_vars,
            species_variables=species_vars,
            vegetation_variables=vegetation_vars,
            land_variables=land_vars,
            agriculture_variables=agriculture_vars,
            forest_variables=forest_vars,
            redlist_variables=redlist_vars,
            misc_variables=misc_vars,
        )

    def __getitem__(
        self, idx: int
    ) -> EcologicalWindow | tuple[EcologicalWindow, EcologicalWindow]:
        fpath_x = self.files[idx]
        if self.mode == "pretrain":
            fpath_y = self.files[idx + 1]
            x = self.load_window(fpath_x)
            y = self.load_window(fpath_y)
            return x, y
        else:  # finetune
            x = self.load_window(fpath_x)
            return x

    def scale_batch(
        self,
        batch: dict | EcologicalWindow | EcologicalWindowBatch,
        direction: Literal["original", "scaled"] = "scaled",
    ):
        """
        Scale a window or batch back or forward; returns the type it was given.
        """
        if not self.scaling_settings.enabled:
            return batch
        window_type = None
        if isinstance(batch, (EcologicalWindow, EcologicalWindowBatch)):
            # convert from NamedTuple to dict
            window_type = type(batch)
            batch = batch._asdict()
        _rescale_recursive(
            batch,
            self.scaling_statistics,
            dimensions_to_keep_by_key=dimensions_to_keep_monthly,
            mode=self.scaling_settings.mode,
            direction=direction,
        )
        if window_type is not None:
            # convert back to NamedTuple
            batch = window_type(**batch)
        return batch


def extract_atmospheric_levels(
    atmos_vars: Dict[str, torch.Tensor],
    all_levels: List[int],
    desired_levels: List[int],
    level_dim: int = 2,
) -> Dict[str, torch.Tensor]:
    """
    Given a dict mapping variable names → tensors that have a 'levels'
    axis at position `level_dim`, return a new dict where each tensor
    has been sliced to KEEP ONLY those levels in `desired_levels`.

    - atmos_vars: e.g. {"temperature": Tensor[B,C,D,H,W], "humidity": …}
    - all_levels: the full list of level values (length D)
    - desired_levels: the subset of levels you want to extract, e.g. [50, 60, 100]
    - level_dim: the tensor dimension index where levels live (default 2)

    Returns a new dict with the same keys, but each Tensor is now
    shape (..., len(desired_levels), ...).
    """
    # Map desired level values -> their integer indices in all_levels
    idxs: List[int] = []
    for lvl in desired_levels:
        try:
            idxs.append(all_levels.index(lvl))
        except ValueError:
            raise ValueError(
                f"Level {lvl!r} not found in available levels {all_levels}"
            )

    # Build a 1D index tensor on the same device our data
    device = next(iter(atmos_vars.values())).device
    idx_tensor = torch.tensor(idxs, dtype=torch.long, device=device)

    # Slice each variable via index_select
    filtered: Dict[str, torch.Tensor] = {}
    for name, tensor in atmos_vars.items():
        filtered[name] = tensor.index_select(dim=level_dim, index=idx_tensor)

    return filtered


def compute_variable_statistics(tensor: torch.Tensor) -> dict:
    """
    Compute basic statistics for a given tensor:
    - min, max, mean, std
    - nan_count, inf_count
    - optional: shape, dtype

    Args:
        tensor (torch.Tensor): The tensor to analyze

    Returns:
        dict: A dictionary of computed statistics
    """
    stats = {}
    t = tensor.float()

    stats["min"] = float(t.min().item())
    stats["max"] = float(t.max().item())
    stats["mean"] = float(t.mean().item())
    stats["std"] = float(t.std().item())

    # Count special values
    stats["nan_count"] = int(torch.isnan(t).sum().item())
    stats["inf_count"] = int(torch.isinf(t).sum().item())

    # Add shape and dtype for reference
    stats["shape"] = list(tensor.shape)
    stats["dtype"] = str(tensor.dtype)

    return stats


def compute_batch_statistics(batch: EcologicalWindowBatch) -> dict:
    """
    Compute statistics for each sub-dictionary in the batch object.
    The batch object has the following structure:
        "batch_metadata" {...},
        "surface_variables" {...},
        "edaphic_variables" {...},
        "atmospheric_variables" {...},
        "climate_variables" {...},
        "species_variables" {...},
        "vegetation_variables" {...},
        "land_variables" {...},
        "agriculture_variables" {...},
        "forest_variables" {...},
        "redlist_variables" {...}
        "misc_variables" {...},

    Each of those is a dict of name -> tensor, or a namedtuple for metadata.
    We skip metadata in this function and focus on actual variable tensors.

    Args:
        batch (EcologicalWindowBatch): A namedtuple containing sub-dicts of variables.

    Returns:
        dict: A nested dictionary of stats for each variable group.
    """
    stats_result = {}

    # We'll define a helper to process a sub-dictionary
    def process_var_dict(var_dict: dict, group_name: str):
        group_stats = {}
        for var_name, var_data in var_dict.items():
            if isinstance(var_data, torch.Tensor):
                # Compute stats
                group_stats[var_name] = compute_variable_statistics(var_data)
            else:
                # Non-tensor data (e.g. lists). Skip or handle differently if needed
                group_stats[var_name] = {"note": "Not a tensor, skipping stats."}
        return group_stats

    # For each field in the EcologicalWindowBatch namedtuple that is a dictionary, compute stats
    stats_result["surface_variables"] = process_var_dict(
        batch.surface_variables, "surface_variables"
    )
    stats_result["single_variables"] = process_var_dict(
        batch.single_variables, "single_variables"
    )
    stats_result["atmospheric_variables"] = process_var_dict(
        batch.atmospheric_variables, "atmospheric_variables"
    )
    stats_result["species_extinction_variables"] = process_var_dict(
        batch.species_extinction_variables, "species_extinction_variables"
    )
    stats_result["land_variables"] = process_var_dict(
        batch.land_variables, "land_variables"
    )
    stats_result["agriculture_variables"] = process_var_dict(
        batch.agriculture_variables, "agriculture_variables"
    )
    stats_result["forest_variables"] = process_var_dict(
        batch.forest_variables, "forest_variables"
    )
    stats_result["species_variables"] = process_var_dict(
        batch.species_variables, "species_variables"
    )

    return stats_result


scalling_dict = {
    "enabled": False,
    "stats_path": "/projects/prjs1134/data/projects/biodt/storage/monthly_batches/statistics/monthly_batches_stats_splitted_channels.json",
    "mode": "normalize",
}
scaling_object = DictObj(scalling_dict)


def test_dataset_and_dataloader(data_dir):
    """
    Test function to inspect correctness.
    Print distinctive info from a single batch.
    """
    dataset = LargeClimateDataset(
        data_dir,
        num_species=10,
        scaling_settings=scaling_object,
        example_model_patch_size=4,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=0,
        pin_memory=False,
        collate_fn=custom_collate,
        shuffle=False,
    )

    batch = next(iter(dataloader))
    # Now compute stats
    print(batch)
    stats = compute_batch_statistics(batch)
    print("=== Variable Statistics ===")
    for group_name, group_dict in stats.items():
        print(f"\nGroup: {group_name}")
        for var_name, var_stats in group_dict.items():
            if "min" in var_stats:
                print(
                    f"{var_name} => Min: {var_stats['min']}, Max: {var_stats['max']}, Mean: {var_stats['mean']}, Std: {var_stats['std']}"
                )
                print(
                    f"NaN: {var_stats['nan_count']}, Inf: {var_stats['inf_count']}, shape: {var_stats['shape']}, dtype: {var_stats['dtype']}"
                )
            else:
                print(f"{var_name} => {var_stats}")

    print("\nTest completed successfully.")


def detach_batch(batch: EcologicalWindowBatch) -> EcologicalWindowBatch:
    """
    Return a copy of batch where every torch. Tensor is
    detached, cloned, and moved to CPU, so it can be torch.save().
    """
    md = batch.batch_metadata
    # lead_time logic unchanged from before...
    lt = md.lead_time
    if isinstance(lt, torch.Tensor):
        arr = lt.detach().cpu().numpy()
        if arr.ndim == 0:
            new_lt = float(arr)
        else:
            new_lt = arr.tolist()
    elif isinstance(lt, list):
        new_lt = [float(x) for x in lt]
    elif isinstance(lt, timedelta):
        new_lt = arr.total_seconds() / 3600.0
    else:
        new_lt = float(lt)

    new_md = md._replace(lead_time=new_lt)

    def _detach_and_clone(grp):
        if grp is None:
            return None
        out = {}
        for k, v in grp.items():
            # detach from graph, clone, move to CPU
            t = v.detach().clone().cpu()
            out[k] = t
        return out

    return batch._replace(
        batch_metadata=new_md,
        surface_variables=_detach_and_clone(batch.surface_variables),
        edaphic_variables=_detach_and_clone(batch.edaphic_variables),
        atmospheric_variables=_detach_and_clone(batch.atmospheric_variables),
        climate_variables=_detach_and_clone(batch.climate_variables),
        species_variables=_detach_and_clone(batch.species_variables),
        vegetation_variables=_detach_and_clone(batch.vegetation_variables),
        land_variables=_detach_and_clone(batch.land_variables),
        agriculture_variables=_detach_and_clone(batch.agriculture_variables),
        forest_variables=_detach_and_clone(batch.forest_variables),
        redlist_variables=_detach_and_clone(batch.redlist_variables),
        misc_variables=_detach_and_clone(batch.misc_variables),
    )


def detach_preds(preds: dict) -> dict:
    """
    Detach, clone, cpu move every tensor in the prediction dict.
    """
    out = {}
    for g, vars_ in preds.items():
        out[g] = {v: t.detach().clone().cpu() for v, t in vars_.items()}
    return out


def detach_graph_batch(batch: EcologicalWindowBatch) -> EcologicalWindowBatch:
    """Detach every tensor in the EcologicalWindowBatch (break graph), but keep device."""
    md = batch.batch_metadata
    new_md = md  # timestamps/lead_time floats are unchanged

    def det_grp(grp):
        if grp is None:
            return None
        return {k: v.detach() for k, v in grp.items()}

    return batch._replace(
        batch_metadata=new_md,
        surface_variables=det_grp(batch.surface_variables),
        edaphic_variables=det_grp(batch.edaphic_variables),
        atmospheric_variables=det_grp(batch.atmospheric_variables),
        climate_variables=det_grp(batch.climate_variables),
        species_variables=det_grp(batch.species_variables),
        vegetation_variables=det_grp(batch.vegetation_variables),
        land_variables=det_grp(batch.land_variables),
        agriculture_variables=det_grp(batch.agriculture_variables),
        forest_variables=det_grp(batch.forest_variables),
        redlist_variables=det_grp(batch.redlist_variables),
        misc_variables=det_grp(batch.misc_variables),
    )


def batch_to_device(batch: EcologicalWindowBatch, device: torch.device) -> EcologicalWindowBatch:
    """
    Recursively move every tensor in the EcologicalWindowBatch to device.
    Nontensor fields (timestamps, lists, floats) are left unchanged.
    """
    md = batch.batch_metadata
    lat = md.latitudes.to(device)
    lon = md.longitudes.to(device)
    new_md = md._replace(latitudes=lat, longitudes=lon)

    def move_group(grp):
        if grp is None:
            return None
        return {k: v.to(device) for k, v in grp.items()}

    return batch._replace(
        batch_metadata=new_md,
        surface_variables=move_group(batch.surface_variables),
        edaphic_variables=move_group(batch.edaphic_variables),
        atmospheric_variables=move_group(batch.atmospheric_variables),
        climate_variables=move_group(batch.climate_variables),
        species_variables=move_group(batch.species_variables),
        vegetation_variables=move_group(batch.vegetation_variables),
        land_variables=move_group(batch.land_variables),
        agriculture_variables=move_group(batch.agriculture_variables),
        forest_variables=move_group(batch.forest_variables),
        redlist_variables=move_group(batch.redlist_variables),
        misc_variables=move_group(batch.misc_variables),
    )


def inspect_batch_nans(batch, tag: str = ""):
    """
    Print where NaN/Inf values live inside an EcologicalWindowBatch.
    Args
    ----
      batch : EcologicalWindowBatch named-tuple (pred or gt)
      tag : free-form label so you know which stage we are inspecting
    """
    print(f"=== NaN/Inf inspection {tag} ===")
    for group_name in [
        "surface_variables",
        "edaphic_variables",
        "atmospheric_variables",
        "climate_variables",
        "species_variables",
        "vegetation_variables",
        "land_variables",
        "agriculture_variables",
        "forest_variables",
        "redlist_variables",
        "misc_variables",
    ]:
        grp_dict = getattr(batch, group_name, None)
        if not grp_dict:
            continue
        for var, tensor in grp_dict.items():
            data = tensor
            while data.dim() > 2:
                data = data[0]
            n_nan = torch.isnan(data).sum().item()
            n_inf = torch.isinf(data).sum().item()
            if n_nan or n_inf:
                total = data.numel()
                print(
                    f"  {group_name}:{var:20s}  NaN={n_nan}/{total}  Inf={n_inf}/{total}"
                )
    print("================================")


def debug_batch_devices(batch: EcologicalWindowBatch, prefix: str = ""):
    """
    Print out the set of devices present in this EcologicalWindowBatch.
    """
    devices = set()

    # metadata
    md = batch.batch_metadata
    for name in ("latitudes", "longitudes", "pressure_levels"):
        t = getattr(md, name)
        if isinstance(t, torch.Tensor):
            devices.add((f"{prefix}.batch_metadata.{name}", t.device))

    # variable groups
    for group_name in [
        "surface_variables",
        "edaphic_variables",
        "atmospheric_variables",
        "climate_variables",
        "species_variables",
        "vegetation_variables",
        "land_variables",
        "agriculture_variables",
        "forest_variables",
        "redlist_variables",
        "misc_variables",
    ]:
        grp = getattr(batch, group_name)
        if grp is None:
            continue
        for var_name, tensor in grp.items():
            devices.add((f"{prefix}.{group_name}.{var_name}", tensor.device))

    # lead_time (if it's still a tensor)
    lt = md.lead_time
    if isinstance(lt, torch.Tensor):
        devices.add((f"{prefix}.batch_metadata.lead_time", lt.device))

    print("==== Device check:", prefix, "====")
    for k, dev in sorted(devices):
        print(f"  {k:40s} → {dev}")
    print("======================================")


def detach_output_dict(d):
    """
    Recursively detach & clone any torch.Tensor, window or window batch found in a dict.
    Leaves other values (ints, floats, lists, etc.) untouched.
    Returns a new dict.
    """
    out = {}
    for k, v in d.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().clone().cpu()
        elif isinstance(v, (EcologicalWindow, EcologicalWindowBatch)):
            out[k] = detach_batch(v)
        elif isinstance(v, dict):
            out[k] = detach_output_dict(v)
        elif isinstance(v, (list, tuple)):
            proc = []
            for elem in v:
                if isinstance(elem, torch.Tensor):
                    proc.append(elem.detach().clone().cpu())
                elif isinstance(elem, (EcologicalWindow, EcologicalWindowBatch)):
                    proc.append(detach_batch(elem))
                elif isinstance(elem, dict):
                    proc.append(detach_output_dict(elem))
                else:
                    proc.append(deepcopy(elem))
            out[k] = type(v)(proc)
        else:
            # leave alone
            out[k] = deepcopy(v)
    return out


# V1> Works
def _convert(
    obj: Any, move_cpu: bool = True, target_dtype: torch.dtype = torch.float32
) -> Any:
    """Recursively convert to plain-Python containers; move tensors to CPU."""
    if isinstance(obj, torch.Tensor):
        t = obj.detach()
        if move_cpu:
            t = t.cpu()
        if t.dtype != target_dtype:
            t = t.to(dtype=target_dtype)
        return t

    if hasattr(obj, "_fields") or hasattr(obj, "__dict__"):
        attrs = obj._asdict() if hasattr(obj, "_asdict") else vars(obj)
        return {k: _convert(v, move_cpu) for k, v in attrs.items()}

    if isinstance(obj, dict):
        return {k: _convert(v, move_cpu) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return type(obj)(_convert(v, move_cpu) for v in obj)

    return obj


if __name__ == "__main__":
    data_path = (
        "/projects/prjs1134/data/projects/biodt/storage/final_dataset_monthly/train"
    )
    test_dataset_and_dataloader(data_path)
