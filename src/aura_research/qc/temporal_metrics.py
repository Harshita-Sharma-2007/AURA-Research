"""Descriptive temporal metrics for 4D MRI time series (last axis = volume/time).

Convention:
- Input arrays must be 4D with shape ``(nx, ny, nz, nt)``, where ``axis = -1``
  (index 3) represents image volumes / time points.
- Non-finite values (``NaN``, ``±Inf``) are replaced with ``NaN`` on a float64
  working copy so caller data is never mutated.
- Zero denominators are handled explicitly and never silently clamped.

Scientific caution:
- Temporal SNR (``mean / std``) is a general time-series stability indicator
  studied primarily in fMRI. It is **NOT** a universally valid measure of ASL
  perfusion quality because raw ASL time series mix control/label contrast,
  background suppression effects, and physiological fluctuations.
- No clinical thresholds or pass/fail labels are assigned here.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from aura_research.qc.intensity_metrics import _validate_array, _validate_mask

TSNR_LIMITATION_NOTE = (
    "tSNR is a descriptive temporal-stability indicator; it is NOT a universally "
    "valid measure of ASL perfusion quality, especially on unseparated "
    "control/label series where intentional modulation increases temporal std."
)


def _prepare_4d_float(data: Any) -> np.ndarray:
    """Validate a 4D array and return a float64 working copy with non-finite values as NaN."""
    raw = _validate_array(data, allowed_ndims=(4,))
    working = np.array(raw, dtype=np.float64, copy=True)
    working[~np.isfinite(working)] = np.nan
    return working


def _summarize_3d_map(
    volume_map: np.ndarray,
    mask: Any | None = None,
) -> dict[str, Any]:
    """Summarize finite voxel values inside a 3D metric map."""
    if mask is not None:
        bool_mask = _validate_mask(mask, volume_map.shape)
        values = volume_map[bool_mask]
    else:
        values = volume_map.ravel()

    finite_vals = values[np.isfinite(values)]
    if finite_vals.size == 0:
        return {
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "valid_voxel_count": 0,
            "total_voxel_count": int(values.size),
        }

    return {
        "mean": float(np.mean(finite_vals)),
        "median": float(np.median(finite_vals)),
        "std": float(np.std(finite_vals, ddof=0)),
        "min": float(np.min(finite_vals)),
        "max": float(np.max(finite_vals)),
        "valid_voxel_count": int(finite_vals.size),
        "total_voxel_count": int(values.size),
    }


def _compute_temporal_stats(
    working: np.ndarray,
    ddof: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute voxel-wise finite count, mean, and std along axis=-1 without warnings."""
    valid_mask = np.isfinite(working)
    count = np.sum(valid_mask, axis=-1)
    safe_vals = np.where(valid_mask, working, 0.0)
    total = np.sum(safe_vals, axis=-1)

    mean_map = np.full(count.shape, np.nan, dtype=np.float64)
    has_data = count > 0
    mean_map[has_data] = total[has_data] / count[has_data]

    centered = np.where(valid_mask, working - mean_map[..., np.newaxis], 0.0)
    ssq = np.sum(centered * centered, axis=-1)

    std_map = np.full(count.shape, np.nan, dtype=np.float64)
    can_std = count > ddof
    std_map[can_std] = np.sqrt(ssq[can_std] / (count[can_std] - ddof))
    return count, mean_map, std_map


def calculate_temporal_mean(
    data: Any,
    mask: Any | None = None,
) -> dict[str, Any]:
    """Compute the voxel-wise temporal mean map along ``axis=-1`` and scalar summary."""
    working = _prepare_4d_float(data)
    _, mean_map, _ = _compute_temporal_stats(working, ddof=0)
    return {
        "metric": "temporal_mean",
        "temporal_axis": -1,
        "num_volumes": int(working.shape[-1]),
        "map": mean_map,
        "summary": _summarize_3d_map(mean_map, mask=mask),
        "excludes_nonfinite": True,
        "masked": mask is not None,
    }


def calculate_temporal_std(
    data: Any,
    ddof: int = 1,
    mask: Any | None = None,
) -> dict[str, Any]:
    """Compute the voxel-wise temporal standard deviation map along ``axis=-1``."""
    if not isinstance(ddof, int) or isinstance(ddof, bool) or ddof < 0:
        raise ValueError(f"ddof must be a non-negative integer, got {ddof!r}.")

    working = _prepare_4d_float(data)
    _, _, std_map = _compute_temporal_stats(working, ddof=ddof)
    return {
        "metric": "temporal_std",
        "temporal_axis": -1,
        "num_volumes": int(working.shape[-1]),
        "ddof": ddof,
        "map": std_map,
        "summary": _summarize_3d_map(std_map, mask=mask),
        "excludes_nonfinite": True,
        "masked": mask is not None,
    }


def calculate_temporal_snr(
    data: Any,
    ddof: int = 1,
    mask: Any | None = None,
) -> dict[str, Any]:
    """Compute voxel-wise Temporal SNR (``temporal_mean / temporal_std``).

    Voxels where ``temporal_std == 0`` or where statistics are undefined are
    assigned ``NaN`` and counted in ``zero_denominator_count``.
    """
    if not isinstance(ddof, int) or isinstance(ddof, bool) or ddof < 0:
        raise ValueError(f"ddof must be a non-negative integer, got {ddof!r}.")

    working = _prepare_4d_float(data)
    _, mean_map, std_map = _compute_temporal_stats(working, ddof=ddof)

    valid_denom = np.isfinite(mean_map) & np.isfinite(std_map) & (std_map > 0.0)
    zero_denom_mask = np.isfinite(std_map) & (std_map == 0.0)

    tsnr_map = np.full(mean_map.shape, np.nan, dtype=np.float64)
    tsnr_map[valid_denom] = mean_map[valid_denom] / std_map[valid_denom]

    if mask is not None:
        bool_mask = _validate_mask(mask, mean_map.shape)
        zero_denom_count = int(np.sum(zero_denom_mask[bool_mask]))
    else:
        zero_denom_count = int(np.sum(zero_denom_mask))

    return {
        "metric": "temporal_snr",
        "formula": "temporal_mean / temporal_std",
        "temporal_axis": -1,
        "num_volumes": int(working.shape[-1]),
        "ddof": ddof,
        "map": tsnr_map,
        "summary": _summarize_3d_map(tsnr_map, mask=mask),
        "zero_denominator_count": zero_denom_count,
        "excludes_nonfinite": True,
        "masked": mask is not None,
        "note": TSNR_LIMITATION_NOTE,
    }


def calculate_coefficient_of_variation(
    data: Any,
    ddof: int = 1,
    mask: Any | None = None,
) -> dict[str, Any]:
    """Compute voxel-wise temporal Coefficient of Variation (``temporal_std / temporal_mean``).

    Voxels with ``temporal_mean == 0`` are assigned ``NaN`` and counted in
    ``zero_denominator_count``. Negative mean voxels are counted in
    ``negative_mean_count`` as a caution for interpretation.
    """
    if not isinstance(ddof, int) or isinstance(ddof, bool) or ddof < 0:
        raise ValueError(f"ddof must be a non-negative integer, got {ddof!r}.")

    working = _prepare_4d_float(data)
    _, mean_map, std_map = _compute_temporal_stats(working, ddof=ddof)

    valid_denom = np.isfinite(mean_map) & np.isfinite(std_map) & (mean_map != 0.0)
    zero_denom_mask = np.isfinite(mean_map) & (mean_map == 0.0)
    neg_mean_mask = np.isfinite(mean_map) & (mean_map < 0.0)

    cv_map = np.full(mean_map.shape, np.nan, dtype=np.float64)
    cv_map[valid_denom] = std_map[valid_denom] / mean_map[valid_denom]

    if mask is not None:
        bool_mask = _validate_mask(mask, mean_map.shape)
        zero_denom_count = int(np.sum(zero_denom_mask[bool_mask]))
        negative_mean_count = int(np.sum(neg_mean_mask[bool_mask]))
    else:
        zero_denom_count = int(np.sum(zero_denom_mask))
        negative_mean_count = int(np.sum(neg_mean_mask))

    return {
        "metric": "coefficient_of_variation",
        "formula": "temporal_std / temporal_mean",
        "temporal_axis": -1,
        "num_volumes": int(working.shape[-1]),
        "ddof": ddof,
        "map": cv_map,
        "summary": _summarize_3d_map(cv_map, mask=mask),
        "zero_denominator_count": zero_denom_count,
        "negative_mean_count": negative_mean_count,
        "excludes_nonfinite": True,
        "masked": mask is not None,
    }


def calculate_volume_mean_intensities(
    data: Any,
    mask: Any | None = None,
) -> dict[str, Any]:
    """Compute the mean finite intensity of each 3D volume along ``axis=-1``."""
    working = _prepare_4d_float(data)
    bool_mask = _validate_mask(mask, working.shape[:3]) if mask is not None else None

    volume_means: list[float | None] = []
    nonfinite_counts: list[int] = []
    for idx in range(working.shape[-1]):
        vol = working[..., idx]
        selected = vol[bool_mask] if bool_mask is not None else vol.ravel()
        finite_vals = selected[np.isfinite(selected)]
        nonfinite_counts.append(int(selected.size - finite_vals.size))
        volume_means.append(
            float(np.mean(finite_vals)) if finite_vals.size > 0 else None
        )

    return {
        "metric": "volume_mean_intensities",
        "temporal_axis": -1,
        "num_volumes": int(working.shape[-1]),
        "volume_means": volume_means,
        "nonfinite_counts_per_volume": nonfinite_counts,
        "excludes_nonfinite": True,
        "masked": bool_mask is not None,
    }


def calculate_volume_intensity_variability(
    data: Any,
    mask: Any | None = None,
    ddof: int = 1,
) -> dict[str, Any]:
    """Summarize variability across the per-volume mean intensities."""
    if not isinstance(ddof, int) or isinstance(ddof, bool) or ddof < 0:
        raise ValueError(f"ddof must be a non-negative integer, got {ddof!r}.")

    vol_info = calculate_volume_mean_intensities(data, mask=mask)
    valid_means = np.array(
        [val for val in vol_info["volume_means"] if val is not None],
        dtype=np.float64,
    )

    if valid_means.size == 0:
        return {
            "metric": "volume_intensity_variability",
            "num_volumes": vol_info["num_volumes"],
            "valid_volume_count": 0,
            "mean_of_volume_means": None,
            "std_of_volume_means": None,
            "range_of_volume_means": None,
            "cv_of_volume_means": None,
            "excludes_nonfinite": True,
            "masked": vol_info["masked"],
        }

    mean_val = float(np.mean(valid_means))
    std_val = float(np.std(valid_means, ddof=ddof)) if valid_means.size > ddof else None
    range_val = float(np.max(valid_means) - np.min(valid_means))
    cv_val = (
        float(std_val / mean_val)
        if std_val is not None and mean_val != 0.0
        else None
    )

    return {
        "metric": "volume_intensity_variability",
        "num_volumes": vol_info["num_volumes"],
        "valid_volume_count": int(valid_means.size),
        "ddof": ddof,
        "mean_of_volume_means": mean_val,
        "std_of_volume_means": std_val,
        "range_of_volume_means": range_val,
        "cv_of_volume_means": cv_val,
        "excludes_nonfinite": True,
        "masked": vol_info["masked"],
    }
