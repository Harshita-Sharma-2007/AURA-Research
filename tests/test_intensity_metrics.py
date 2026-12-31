"""Unit tests for Phase 4 descriptive intensity QC metrics."""

from __future__ import annotations

import numpy as np
import pytest

from aura_research.qc import (
    calculate_intensity_histogram,
    calculate_intensity_range,
    calculate_mean_intensity,
    calculate_min_max_intensity,
    calculate_nonfinite_voxel_count,
    calculate_nonzero_voxel_fraction,
    calculate_std_intensity,
    calculate_zero_voxel_fraction,
)


def test_intensity_metrics_valid_3d_and_mask() -> None:
    """Verify exact intensity calculations on a deterministic 3D array with/without mask."""
    arr = np.array(
        [
            [[0.0, 2.0], [4.0, 6.0]],
            [[0.0, 2.0], [4.0, 6.0]],
        ],
        dtype=np.float64,
    )
    original_copy = arr.copy()

    assert calculate_mean_intensity(arr)["value"] == pytest.approx(3.0)
    assert calculate_std_intensity(arr, ddof=0)["value"] == pytest.approx(np.std(arr))
    minmax = calculate_min_max_intensity(arr)
    assert minmax["min"] == pytest.approx(0.0)
    assert minmax["max"] == pytest.approx(6.0)
    assert calculate_intensity_range(arr)["value"] == pytest.approx(6.0)

    hist = calculate_intensity_histogram(arr, bins=4, value_range=(0.0, 6.0))
    assert sum(hist["counts"]) == arr.size
    assert len(hist["bin_edges"]) == 5

    zero_frac = calculate_zero_voxel_fraction(arr)
    nonzero_frac = calculate_nonzero_voxel_fraction(arr)
    assert zero_frac["fraction"] == pytest.approx(0.25)
    assert nonzero_frac["fraction"] == pytest.approx(0.75)

    mask = arr > 0.0
    assert calculate_mean_intensity(arr, mask=mask)["value"] == pytest.approx(4.0)
    assert calculate_zero_voxel_fraction(arr, mask=mask)["fraction"] == pytest.approx(0.0)
    assert np.array_equal(arr, original_copy)


def test_intensity_metrics_nonfinite_handling() -> None:
    """NaN and ±Inf voxels must be counted explicitly and excluded from summaries."""
    arr = np.array([[[1.0, 3.0], [np.nan, np.inf]], [[-np.inf, 5.0], [0.0, 0.0]]])

    nf = calculate_nonfinite_voxel_count(arr)
    assert nf["nan_count"] == 1
    assert nf["pos_inf_count"] == 1
    assert nf["neg_inf_count"] == 1
    assert nf["total_nonfinite_count"] == 3
    assert nf["total_voxel_count"] == 8

    mean_res = calculate_mean_intensity(arr)
    assert mean_res["excludes_nonfinite"] is True
    assert mean_res["finite_voxel_count"] == 5
    assert mean_res["nonfinite_voxel_count"] == 3
    assert mean_res["value"] == pytest.approx(1.8)

    all_nan = np.full((2, 2, 2), np.nan)
    assert calculate_mean_intensity(all_nan)["value"] is None
    assert calculate_std_intensity(all_nan)["value"] is None
    assert calculate_min_max_intensity(all_nan)["min"] is None
    assert calculate_intensity_range(all_nan)["value"] is None
    assert calculate_intensity_histogram(all_nan)["counts"] == []
    assert calculate_zero_voxel_fraction(all_nan)["fraction"] is None
    assert calculate_nonzero_voxel_fraction(all_nan)["fraction"] is None


def test_intensity_metrics_invalid_inputs() -> None:
    """Empty arrays, wrong dims, non-numeric dtypes, and bad masks raise clearly."""
    with pytest.raises(ValueError, match="empty"):
        calculate_mean_intensity(np.array([]).reshape(0, 2, 2))

    with pytest.raises(ValueError, match="3D"):
        calculate_mean_intensity(np.zeros((4, 4)))

    with pytest.raises(ValueError, match="3D"):
        calculate_mean_intensity(np.zeros((2, 2, 2, 2)))

    with pytest.raises(TypeError, match="numeric"):
        calculate_mean_intensity(np.ones((2, 2, 2), dtype=bool))

    with pytest.raises(ValueError, match="Mask shape"):
        calculate_mean_intensity(np.ones((2, 2, 2)), mask=np.ones((2, 2), dtype=bool))

    with pytest.raises(ValueError, match="zero voxels"):
        calculate_mean_intensity(np.ones((2, 2, 2)), mask=np.zeros((2, 2, 2), dtype=bool))

    with pytest.raises(ValueError, match="only 0 and 1"):
        calculate_mean_intensity(np.ones((2, 2, 2)), mask=np.full((2, 2, 2), 2))
