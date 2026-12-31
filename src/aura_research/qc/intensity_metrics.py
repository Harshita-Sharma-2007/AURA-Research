"""Descriptive intensity metrics for 3D (and optional masked) MRI volumes.

All functions in this module:
- Validate input arrays and optional masks without mutating caller data.
- Explicitly detect and handle ``NaN`` and ``±Inf`` values.
- Clearly record whether non-finite voxels were excluded from a calculation.
- Return structured dictionaries suitable for downstream QC reporting.

No clinical thresholds, diagnostic decisions, or pass/fail labels are applied.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _validate_array(
    data: Any,
    allowed_ndims: tuple[int, ...] = (3,),
) -> np.ndarray:
    """Validate that ``data`` is a non-empty numeric array with an allowed dimensionality."""
    if not isinstance(data, np.ndarray):
        try:
            arr = np.asarray(data)
        except Exception as exc:  # pragma: no cover - defensive conversion error
            raise TypeError(f"Input data must be array-like: {exc}") from exc
    else:
        arr = data

    if arr.size == 0:
        raise ValueError("Input image array cannot be empty.")
    if arr.ndim not in allowed_ndims:
        allowed_str = ", ".join(f"{d}D" for d in allowed_ndims)
        raise ValueError(
            f"Expected a {allowed_str} array, got {arr.ndim}D array with shape {arr.shape}."
        )
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(
            f"Expected a numeric image array, got dtype '{arr.dtype}'."
        )
    return arr


def _validate_mask(mask: Any, expected_shape: tuple[int, ...]) -> np.ndarray:
    """Validate an optional boolean/binary mask matching ``expected_shape``."""
    mask_arr = np.asarray(mask)
    if mask_arr.shape != expected_shape:
        raise ValueError(
            f"Mask shape {mask_arr.shape} does not match image shape {expected_shape}."
        )
    if mask_arr.dtype == np.bool_:
        return mask_arr
    if not np.issubdtype(mask_arr.dtype, np.number):
        raise TypeError(
            f"Mask must be boolean or binary numeric, got dtype '{mask_arr.dtype}'."
        )
    if not np.all(np.isfinite(mask_arr)):
        raise ValueError("Mask cannot contain NaN or infinite values.")
    unique_vals = np.unique(mask_arr)
    if not np.all(np.isin(unique_vals, (0, 1))):
        raise ValueError(
            f"Numeric mask must contain only 0 and 1 values, got {unique_vals.tolist()}."
        )
    return mask_arr.astype(bool)


def _select_values(
    data: Any,
    mask: Any | None = None,
    allowed_ndims: tuple[int, ...] = (3,),
) -> tuple[np.ndarray, np.ndarray, bool, int]:
    """Validate input array/mask and return ``(all_selected, finite_selected, masked, nonfinite_count)``."""
    arr = _validate_array(data, allowed_ndims=allowed_ndims)
    if mask is not None:
        bool_mask = _validate_mask(mask, arr.shape)
        selected = np.asarray(arr[bool_mask], dtype=np.float64)
        masked = True
    else:
        selected = np.asarray(arr, dtype=np.float64).ravel()
        masked = False

    if selected.size == 0:
        raise ValueError("Selected region (mask) contains zero voxels.")

    finite_mask = np.isfinite(selected)
    finite_vals = selected[finite_mask]
    nonfinite_count = int(selected.size - finite_vals.size)
    return selected, finite_vals, masked, nonfinite_count


def calculate_nonfinite_voxel_count(
    data: Any,
    mask: Any | None = None,
) -> dict[str, Any]:
    """Count ``NaN``, ``+Inf``, and ``-Inf`` voxels in a 3D image (or mask)."""
    selected, _, masked, total_nonfinite = _select_values(
        data, mask=mask, allowed_ndims=(3,)
    )
    nan_count = int(np.isnan(selected).sum())
    pos_inf_count = int(np.isposinf(selected).sum())
    neg_inf_count = int(np.isneginf(selected).sum())
    total_voxels = int(selected.size)

    return {
        "metric": "nonfinite_voxel_count",
        "nan_count": nan_count,
        "pos_inf_count": pos_inf_count,
        "neg_inf_count": neg_inf_count,
        "total_nonfinite_count": total_nonfinite,
        "total_voxel_count": total_voxels,
        "nonfinite_fraction": float(total_nonfinite / total_voxels),
        "excludes_nonfinite": False,
        "masked": masked,
    }


def calculate_mean_intensity(
    data: Any,
    mask: Any | None = None,
) -> dict[str, Any]:
    """Compute arithmetic mean intensity over finite voxels."""
    _, finite_vals, masked, nonfinite_count = _select_values(
        data, mask=mask, allowed_ndims=(3,)
    )
    value = float(np.mean(finite_vals)) if finite_vals.size > 0 else None
    return {
        "metric": "mean_intensity",
        "value": value,
        "finite_voxel_count": int(finite_vals.size),
        "nonfinite_voxel_count": nonfinite_count,
        "excludes_nonfinite": True,
        "masked": masked,
    }


def calculate_std_intensity(
    data: Any,
    mask: Any | None = None,
    ddof: int = 0,
) -> dict[str, Any]:
    """Compute intensity standard deviation over finite voxels.

    Returns ``value = None`` if the number of finite voxels is ``<= ddof``.
    """
    if not isinstance(ddof, int) or isinstance(ddof, bool) or ddof < 0:
        raise ValueError(f"ddof must be a non-negative integer, got {ddof!r}.")

    _, finite_vals, masked, nonfinite_count = _select_values(
        data, mask=mask, allowed_ndims=(3,)
    )
    value = float(np.std(finite_vals, ddof=ddof)) if finite_vals.size > ddof else None
    return {
        "metric": "std_intensity",
        "value": value,
        "ddof": ddof,
        "finite_voxel_count": int(finite_vals.size),
        "nonfinite_voxel_count": nonfinite_count,
        "excludes_nonfinite": True,
        "masked": masked,
    }


def calculate_min_max_intensity(
    data: Any,
    mask: Any | None = None,
) -> dict[str, Any]:
    """Compute minimum and maximum intensities over finite voxels."""
    _, finite_vals, masked, nonfinite_count = _select_values(
        data, mask=mask, allowed_ndims=(3,)
    )
    if finite_vals.size > 0:
        min_val: float | None = float(np.min(finite_vals))
        max_val: float | None = float(np.max(finite_vals))
    else:
        min_val = None
        max_val = None
    return {
        "metric": "min_max_intensity",
        "min": min_val,
        "max": max_val,
        "finite_voxel_count": int(finite_vals.size),
        "nonfinite_voxel_count": nonfinite_count,
        "excludes_nonfinite": True,
        "masked": masked,
    }


def calculate_intensity_range(
    data: Any,
    mask: Any | None = None,
) -> dict[str, Any]:
    """Compute dynamic intensity range (``max - min``) over finite voxels."""
    extrema = calculate_min_max_intensity(data, mask=mask)
    if extrema["min"] is None or extrema["max"] is None:
        range_val: float | None = None
    else:
        range_val = float(extrema["max"] - extrema["min"])
    return {
        "metric": "intensity_range",
        "value": range_val,
        "min": extrema["min"],
        "max": extrema["max"],
        "finite_voxel_count": extrema["finite_voxel_count"],
        "nonfinite_voxel_count": extrema["nonfinite_voxel_count"],
        "excludes_nonfinite": True,
        "masked": extrema["masked"],
    }


def calculate_intensity_histogram(
    data: Any,
    bins: int | Sequence[float] = 32,
    value_range: tuple[float, float] | None = None,
    mask: Any | None = None,
) -> dict[str, Any]:
    """Compute intensity histogram counts and bin edges over finite voxels."""
    if isinstance(bins, int) and (isinstance(bins, bool) or bins <= 0):
        raise ValueError(f"bins must be a positive integer, got {bins!r}.")
    if value_range is not None:
        if len(value_range) != 2 or value_range[0] > value_range[1]:
            raise ValueError(
                f"value_range must be a (low, high) pair with low <= high, got {value_range}."
            )

    _, finite_vals, masked, nonfinite_count = _select_values(
        data, mask=mask, allowed_ndims=(3,)
    )
    if finite_vals.size == 0:
        return {
            "metric": "intensity_histogram",
            "counts": [],
            "bin_edges": [],
            "finite_voxel_count": 0,
            "nonfinite_voxel_count": nonfinite_count,
            "excludes_nonfinite": True,
            "masked": masked,
        }

    counts, bin_edges = np.histogram(finite_vals, bins=bins, range=value_range)
    return {
        "metric": "intensity_histogram",
        "counts": [int(c) for c in counts.tolist()],
        "bin_edges": [float(e) for e in bin_edges.tolist()],
        "finite_voxel_count": int(finite_vals.size),
        "nonfinite_voxel_count": nonfinite_count,
        "excludes_nonfinite": True,
        "masked": masked,
    }


def calculate_zero_voxel_fraction(
    data: Any,
    mask: Any | None = None,
    atol: float = 0.0,
) -> dict[str, Any]:
    """Compute the fraction of finite voxels equal to zero (within ``atol``)."""
    if atol < 0.0:
        raise ValueError(f"atol must be non-negative, got {atol}.")

    _, finite_vals, masked, nonfinite_count = _select_values(
        data, mask=mask, allowed_ndims=(3,)
    )
    if finite_vals.size == 0:
        zero_count = 0
        fraction: float | None = None
    else:
        zero_count = int(np.sum(np.abs(finite_vals) <= atol))
        fraction = float(zero_count / finite_vals.size)

    return {
        "metric": "zero_voxel_fraction",
        "fraction": fraction,
        "zero_voxel_count": zero_count,
        "finite_voxel_count": int(finite_vals.size),
        "nonfinite_voxel_count": nonfinite_count,
        "atol": float(atol),
        "excludes_nonfinite": True,
        "masked": masked,
    }


def calculate_nonzero_voxel_fraction(
    data: Any,
    mask: Any | None = None,
    atol: float = 0.0,
) -> dict[str, Any]:
    """Compute the fraction of finite voxels strictly different from zero (beyond ``atol``)."""
    zero_info = calculate_zero_voxel_fraction(data, mask=mask, atol=atol)
    if zero_info["fraction"] is None:
        nonzero_count = 0
        fraction: float | None = None
    else:
        nonzero_count = zero_info["finite_voxel_count"] - zero_info["zero_voxel_count"]
        fraction = float(nonzero_count / zero_info["finite_voxel_count"])

    return {
        "metric": "nonzero_voxel_fraction",
        "fraction": fraction,
        "nonzero_voxel_count": nonzero_count,
        "finite_voxel_count": zero_info["finite_voxel_count"],
        "nonfinite_voxel_count": zero_info["nonfinite_voxel_count"],
        "atol": float(atol),
        "excludes_nonfinite": True,
        "masked": zero_info["masked"],
    }
