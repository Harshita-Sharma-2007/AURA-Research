"""Descriptive motion-sensitive intensity indicators for 4D MRI time series.

IMPORTANT SCIENTIFIC LIMITATION:
These functions measure **intensity differences between adjacent volumes** only.
They are **motion-sensitive indicators**, NOT physical motion measurements, and
they do **NOT** estimate head displacement (translation/rotation in mm or degrees).
Actual head motion estimation requires image registration (for example, rigid-body
realignment), which is intentionally outside Phase 4 scope.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from aura_research.qc.intensity_metrics import _validate_mask
from aura_research.qc.temporal_metrics import (
    _prepare_4d_float,
    calculate_volume_intensity_variability,
    calculate_volume_mean_intensities,
)

MOTION_INDICATOR_DISCLAIMER = (
    "These are descriptive intensity-change indicators sensitive to motion, "
    "noise, contrast switching (e.g. ASL control/label), and scanner drift. "
    "They do NOT estimate physical head displacement; registration is required "
    "for true motion estimation."
)


def calculate_volume_mean_changes(
    data: Any,
    mask: Any | None = None,
) -> dict[str, Any]:
    """Compute signed and absolute changes in global mean intensity between adjacent volumes."""
    vol_info = calculate_volume_mean_intensities(data, mask=mask)
    means = vol_info["volume_means"]

    if len(means) < 2:
        raise ValueError(
            f"At least 2 volumes are required for adjacent changes, got {len(means)}."
        )

    signed_changes: list[float | None] = []
    abs_changes: list[float | None] = []
    for idx in range(1, len(means)):
        prev_val = means[idx - 1]
        curr_val = means[idx]
        if prev_val is None or curr_val is None:
            signed_changes.append(None)
            abs_changes.append(None)
        else:
            delta = float(curr_val - prev_val)
            signed_changes.append(delta)
            abs_changes.append(float(abs(delta)))

    valid_abs = np.array([v for v in abs_changes if v is not None], dtype=np.float64)
    return {
        "metric": "volume_mean_changes",
        "num_transitions": len(signed_changes),
        "signed_changes": signed_changes,
        "abs_changes": abs_changes,
        "mean_abs_change": float(np.mean(valid_abs)) if valid_abs.size > 0 else None,
        "max_abs_change": float(np.max(valid_abs)) if valid_abs.size > 0 else None,
        "is_physical_motion_estimate": False,
        "masked": vol_info["masked"],
        "disclaimer": MOTION_INDICATOR_DISCLAIMER,
    }


def calculate_volume_difference_summary(
    data: Any,
    mask: Any | None = None,
) -> dict[str, Any]:
    """Summarize voxel-wise absolute intensity differences between adjacent volumes."""
    working = _prepare_4d_float(data)
    if working.shape[-1] < 2:
        raise ValueError(
            f"At least 2 volumes are required for adjacent differences, got {working.shape[-1]}."
        )

    bool_mask = _validate_mask(mask, working.shape[:3]) if mask is not None else None
    transitions: list[dict[str, Any]] = []
    rmse_values: list[float] = []
    mean_abs_values: list[float] = []

    for idx in range(1, working.shape[-1]):
        diff = working[..., idx] - working[..., idx - 1]
        selected = diff[bool_mask] if bool_mask is not None else diff.ravel()
        finite_diff = selected[np.isfinite(selected)]

        if finite_diff.size == 0:
            transitions.append(
                {
                    "from_volume": idx - 1,
                    "to_volume": idx,
                    "mean_abs_diff": None,
                    "median_abs_diff": None,
                    "std_abs_diff": None,
                    "max_abs_diff": None,
                    "rmse_diff": None,
                    "finite_voxel_count": 0,
                }
            )
            continue

        abs_diff = np.abs(finite_diff)
        rmse = float(np.sqrt(np.mean(finite_diff * finite_diff)))
        mean_abs = float(np.mean(abs_diff))
        rmse_values.append(rmse)
        mean_abs_values.append(mean_abs)

        transitions.append(
            {
                "from_volume": idx - 1,
                "to_volume": idx,
                "mean_abs_diff": mean_abs,
                "median_abs_diff": float(np.median(abs_diff)),
                "std_abs_diff": float(np.std(abs_diff, ddof=0)),
                "max_abs_diff": float(np.max(abs_diff)),
                "rmse_diff": rmse,
                "finite_voxel_count": int(finite_diff.size),
            }
        )

    return {
        "metric": "volume_difference_summary",
        "num_transitions": len(transitions),
        "transitions": transitions,
        "overall_mean_abs_diff": (
            float(np.mean(mean_abs_values)) if mean_abs_values else None
        ),
        "overall_mean_rmse": float(np.mean(rmse_values)) if rmse_values else None,
        "max_rmse": float(np.max(rmse_values)) if rmse_values else None,
        "is_physical_motion_estimate": False,
        "excludes_nonfinite": True,
        "masked": bool_mask is not None,
        "disclaimer": MOTION_INDICATOR_DISCLAIMER,
    }


def calculate_temporal_intensity_changes(
    data: Any,
    mask: Any | None = None,
) -> dict[str, Any]:
    """Combine adjacent mean-intensity changes and voxel-wise difference summaries."""
    mean_changes = calculate_volume_mean_changes(data, mask=mask)
    diff_summary = calculate_volume_difference_summary(data, mask=mask)

    return {
        "metric": "temporal_intensity_changes",
        "num_transitions": mean_changes["num_transitions"],
        "volume_mean_changes": mean_changes,
        "volume_difference_summary": diff_summary,
        "is_physical_motion_estimate": False,
        "masked": mean_changes["masked"],
        "disclaimer": MOTION_INDICATOR_DISCLAIMER,
    }


def calculate_volume_variability(
    data: Any,
    mask: Any | None = None,
    ddof: int = 1,
) -> dict[str, Any]:
    """Compute per-volume spatial std/range alongside cross-volume mean variability."""
    working = _prepare_4d_float(data)
    bool_mask = _validate_mask(mask, working.shape[:3]) if mask is not None else None
    cross_vol = calculate_volume_intensity_variability(working, mask=mask, ddof=ddof)

    per_volume_std: list[float | None] = []
    per_volume_range: list[float | None] = []
    for idx in range(working.shape[-1]):
        vol = working[..., idx]
        selected = vol[bool_mask] if bool_mask is not None else vol.ravel()
        finite_vals = selected[np.isfinite(selected)]
        if finite_vals.size == 0:
            per_volume_std.append(None)
            per_volume_range.append(None)
        else:
            per_volume_std.append(float(np.std(finite_vals, ddof=0)))
            per_volume_range.append(float(np.max(finite_vals) - np.min(finite_vals)))

    return {
        "metric": "volume_variability",
        "num_volumes": int(working.shape[-1]),
        "per_volume_spatial_std": per_volume_std,
        "per_volume_spatial_range": per_volume_range,
        "cross_volume_mean_variability": cross_vol,
        "is_physical_motion_estimate": False,
        "excludes_nonfinite": True,
        "masked": bool_mask is not None,
        "disclaimer": MOTION_INDICATOR_DISCLAIMER,
    }
