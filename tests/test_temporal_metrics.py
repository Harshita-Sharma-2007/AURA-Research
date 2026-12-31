"""Unit tests for Phase 4 4D temporal QC metrics."""

from __future__ import annotations

import numpy as np
import pytest

from aura_research.qc import (
    calculate_coefficient_of_variation,
    calculate_temporal_mean,
    calculate_temporal_snr,
    calculate_temporal_std,
    calculate_volume_intensity_variability,
    calculate_volume_mean_intensities,
)


def test_temporal_metrics_valid_4d() -> None:
    """Verify temporal mean, std, tSNR, CV, and volume mean summaries on 4D data."""
    arr = np.zeros((2, 2, 1, 4), dtype=np.float64)
    arr[0, 0, 0, :] = [10.0, 12.0, 14.0, 16.0]  # mean=13, std(ddof=1)=sqrt(20/3)
    arr[0, 1, 0, :] = [5.0, 5.0, 5.0, 5.0]      # constant -> std=0 -> tSNR NaN
    arr[1, 0, 0, :] = [0.0, 0.0, 0.0, 0.0]      # zero mean -> CV NaN, tSNR NaN
    arr[1, 1, 0, :] = [-4.0, -2.0, -4.0, -2.0]  # negative mean

    tmean = calculate_temporal_mean(arr)
    assert tmean["map"].shape == (2, 2, 1)
    assert tmean["map"][0, 0, 0] == pytest.approx(13.0)

    tstd = calculate_temporal_std(arr, ddof=1)
    expected_std = np.std([10.0, 12.0, 14.0, 16.0], ddof=1)
    assert tstd["map"][0, 0, 0] == pytest.approx(expected_std)
    assert tstd["map"][0, 1, 0] == pytest.approx(0.0)

    tsnr = calculate_temporal_snr(arr, ddof=1)
    assert tsnr["map"][0, 0, 0] == pytest.approx(13.0 / expected_std)
    assert np.isnan(tsnr["map"][0, 1, 0])
    assert tsnr["zero_denominator_count"] == 2  # both constant voxels have std=0
    assert "NOT a universally valid" in tsnr["note"]

    cv = calculate_coefficient_of_variation(arr, ddof=1)
    assert cv["map"][0, 0, 0] == pytest.approx(expected_std / 13.0)
    assert np.isnan(cv["map"][1, 0, 0])
    assert cv["zero_denominator_count"] == 1
    assert cv["negative_mean_count"] == 1

    vol_means = calculate_volume_mean_intensities(arr)
    assert vol_means["num_volumes"] == 4
    assert vol_means["volume_means"][0] == pytest.approx((10.0 + 5.0 + 0.0 - 4.0) / 4.0)

    vol_var = calculate_volume_intensity_variability(arr)
    assert vol_var["valid_volume_count"] == 4
    assert vol_var["std_of_volume_means"] is not None


def test_temporal_metrics_nonfinite_and_invalid_inputs() -> None:
    """Non-finite values are excluded without mutating input; wrong dims raise."""
    arr = np.full((2, 2, 1, 3), 10.0, dtype=np.float64)
    arr[0, 0, 0, 1] = np.nan
    arr[0, 1, 0, :] = np.inf
    snapshot = arr.copy()

    tmean = calculate_temporal_mean(arr)
    assert tmean["map"][0, 0, 0] == pytest.approx(10.0)
    assert np.isnan(tmean["map"][0, 1, 0])
    assert np.array_equal(arr, snapshot, equal_nan=True)

    with pytest.raises(ValueError, match="4D"):
        calculate_temporal_mean(np.ones((4, 4, 4)))

    with pytest.raises(ValueError, match="empty"):
        calculate_temporal_snr(np.empty((2, 2, 1, 0)))

    with pytest.raises(ValueError, match="ddof"):
        calculate_temporal_std(arr, ddof=-1)
