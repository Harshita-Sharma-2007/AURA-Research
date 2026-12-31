"""Unit tests for Phase 4 ASL-specific QC metrics and synthetic 4D dataset."""

from __future__ import annotations

import numpy as np
import pytest

from aura_research.data_processing import read_asl_context
from aura_research.qc import (
    DIFFERENCE_SIGN_CONVENTION,
    calculate_asl_difference_variability,
    calculate_m0_summary,
    calculate_mean_asl_difference,
    calculate_pairwise_difference,
    calculate_pairwise_signal_stability,
    create_synthetic_4d_asl_dataset,
    extract_control_label_pairs,
    identify_control_volumes,
    identify_label_volumes,
)


def test_synthetic_4d_asl_metrics_with_phase3_context(tmp_path) -> None:
    """End-to-end ASL pairing and metrics using a Phase 3 parsed context dict."""
    synth = create_synthetic_4d_asl_dataset(shape=(10, 10, 8), num_pairs=3, seed=123)
    tsv_path = tmp_path / "sub-01_aslcontext.tsv"
    tsv_path.write_text(synth["asl_context_tsv"], encoding="utf-8")
    ctx_dict = read_asl_context(tsv_path)

    asl_data = synth["asl_img"].get_fdata()
    m0_data = synth["m0_img"].get_fdata()
    mask = synth["mask"]

    assert identify_control_volumes(ctx_dict) == [0, 2, 4]
    assert identify_label_volumes(ctx_dict) == [1, 3, 5]

    pw = calculate_pairwise_difference(asl_data, ctx_dict, mask=mask)
    assert pw["sign_convention"] == DIFFERENCE_SIGN_CONVENTION
    assert pw["num_pairs"] == 3
    assert pw["difference_map_4d"].shape == (10, 10, 8, 3)

    mean_diff = calculate_mean_asl_difference(asl_data, ctx_dict, mask=mask)
    assert mean_diff["summary"]["mean"] > 0.0

    var_diff = calculate_asl_difference_variability(asl_data, ctx_dict, mask=mask)
    assert var_diff["summary"]["mean"] >= 0.0

    stability = calculate_pairwise_signal_stability(asl_data, ctx_dict, mask=mask)
    assert stability["num_pairs"] == 3
    assert stability["cv_across_pairs"] is not None

    m0_sum = calculate_m0_summary(m0_data=m0_data, mask=mask)
    assert m0_sum["available"] is True
    assert m0_sum["source"] == "separate_m0_image"
    assert m0_sum["mean"] > 500.0


def test_non_alternating_order_and_non_pair_exclusion() -> None:
    """m0scan, cbf, and deltam volumes must never be paired as control/label."""
    labels = ["m0scan", "control", "control", "cbf", "label", "deltam", "label", "label"]
    arr = np.arange(8, dtype=np.float64).reshape(1, 1, 1, 8)
    arr = np.broadcast_to(arr, (2, 2, 2, 8)).copy()

    pair_info = extract_control_label_pairs(arr, labels)
    assert pair_info["control_indices"] == [1, 2]
    assert pair_info["label_indices"] == [4, 6, 7]
    assert pair_info["pairs"] == [(1, 4), (2, 6)]
    assert pair_info["unmatched_label_indices"] == [7]
    assert pair_info["ignored_non_pair_volumes"] == {0: "m0scan", 3: "cbf", 5: "deltam"}

    # control - label: (1-4) = -3, (2-6) = -4
    mean_diff = calculate_mean_asl_difference(arr, labels)
    assert mean_diff["summary"]["mean"] == pytest.approx(-3.5)

    # Embedded m0scan summary fallback
    m0_sum = calculate_m0_summary(asl_data=arr, context=labels)
    assert m0_sum["available"] is True
    assert m0_sum["source"] == "embedded_m0scan_in_asl"
    assert m0_sum["mean"] == pytest.approx(0.0)


def test_asl_metrics_error_handling() -> None:
    """Missing context, mismatched counts, and missing pairs raise clear errors."""
    arr = np.ones((2, 2, 2, 4), dtype=np.float64)

    with pytest.raises(ValueError, match="cannot be None"):
        extract_control_label_pairs(arr, None)

    with pytest.raises(ValueError, match="does not match"):
        extract_control_label_pairs(arr, ["control", "label"])

    with pytest.raises(ValueError, match="No matched control-label pairs"):
        calculate_pairwise_difference(arr, ["control", "control", "m0scan", "cbf"])

    missing_m0 = calculate_m0_summary(asl_data=arr, context=["control", "label", "control", "label"])
    assert missing_m0["available"] is False
