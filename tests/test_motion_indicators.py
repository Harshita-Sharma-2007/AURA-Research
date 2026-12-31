"""Unit tests for Phase 4 descriptive motion-sensitive intensity indicators."""

from __future__ import annotations

import numpy as np
import pytest

from aura_research.qc import (
    calculate_temporal_intensity_changes,
    calculate_volume_difference_summary,
    calculate_volume_mean_changes,
    calculate_volume_variability,
)


def test_motion_indicators_valid_4d() -> None:
    """Verify adjacent mean changes, RMSE differences, and spatial variability."""
    arr = np.zeros((2, 2, 2, 3), dtype=np.float64)
    arr[..., 0] = 10.0
    arr[..., 1] = 12.0  # delta = +2 everywhere
    arr[..., 2] = 9.0   # delta = -3 everywhere

    mean_changes = calculate_volume_mean_changes(arr)
    assert mean_changes["is_physical_motion_estimate"] is False
    assert mean_changes["signed_changes"] == pytest.approx([2.0, -3.0])
    assert mean_changes["abs_changes"] == pytest.approx([2.0, 3.0])
    assert mean_changes["mean_abs_change"] == pytest.approx(2.5)
    assert mean_changes["max_abs_change"] == pytest.approx(3.0)

    diff_sum = calculate_volume_difference_summary(arr)
    assert diff_sum["num_transitions"] == 2
    assert diff_sum["transitions"][0]["rmse_diff"] == pytest.approx(2.0)
    assert diff_sum["transitions"][1]["rmse_diff"] == pytest.approx(3.0)
    assert diff_sum["max_rmse"] == pytest.approx(3.0)

    combined = calculate_temporal_intensity_changes(arr)
    assert combined["is_physical_motion_estimate"] is False
    assert "do NOT estimate physical head displacement" in combined["disclaimer"]

    var_info = calculate_volume_variability(arr)
    assert var_info["num_volumes"] == 3
    assert var_info["per_volume_spatial_std"] == pytest.approx([0.0, 0.0, 0.0])


def test_motion_indicators_invalid_and_nonfinite() -> None:
    """Single-volume 4D arrays raise; non-finite entries are excluded safely."""
    with pytest.raises(ValueError, match="At least 2 volumes"):
        calculate_volume_mean_changes(np.ones((2, 2, 2, 1)))

    with pytest.raises(ValueError, match="At least 2 volumes"):
        calculate_volume_difference_summary(np.ones((2, 2, 2, 1)))

    arr = np.full((2, 2, 2, 2), np.nan)
    diff_sum = calculate_volume_difference_summary(arr)
    assert diff_sum["overall_mean_rmse"] is None
    assert diff_sum["transitions"][0]["finite_voxel_count"] == 0
