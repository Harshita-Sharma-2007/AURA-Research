"""Unit tests for Phase 4 structured JSON and text QC reporting."""

from __future__ import annotations

import json

import numpy as np
import pytest

from aura_research.qc import (
    build_qc_report,
    create_synthetic_4d_asl_dataset,
    generate_qc_json_report,
    generate_qc_text_report,
)


def test_build_and_serialize_complete_synthetic_qc_report() -> None:
    """Complete synthetic 4D ASL dataset produces valid JSON and text reports."""
    synth = create_synthetic_4d_asl_dataset(shape=(8, 8, 6), num_pairs=3, seed=5)
    report = build_qc_report(
        synth["asl_img"].get_fdata(),
        context=synth["volume_types"],
        m0_data=synth["m0_img"].get_fdata(),
        mask=synth["mask"],
        metadata=synth["metadata"],
        source_label="synthetic_4d_demo",
        is_synthetic=True,
    )

    calc = report["calculated_metrics"]
    assert "intensity_metrics" in calc
    assert "temporal_metrics" in calc
    assert "asl_metrics" in calc
    assert "m0_summary" in calc
    assert "motion_indicators" in calc
    assert report["metrics_requiring_additional_info"] == {}
    assert report["unavailable_metrics"] == {}
    assert any("synthetic" in w.lower() for w in report["warnings"])

    json_text = generate_qc_json_report(report)
    parsed = json.loads(json_text)
    assert parsed["report_type"] == "quantitative_asl_qc_report"

    text_report = generate_qc_text_report(report)
    assert "AURA-Research Quantitative ASL QC Report" in text_report
    assert "No clinical pass/fail verdict" in text_report
    assert "Motion-Sensitive Indicators" in text_report
    assert "Scientific Limitations" in text_report


def test_report_documents_missing_info_and_3d_input() -> None:
    """3D input and missing context/M0 must be listed transparently, not faked."""
    vol_3d = np.ones((4, 4, 4), dtype=np.float64)
    report_3d = build_qc_report(vol_3d, is_synthetic=True)

    assert "intensity_metrics" in report_3d["calculated_metrics"]
    assert "temporal_metrics" in report_3d["metrics_requiring_additional_info"]
    assert "asl_metrics" in report_3d["metrics_requiring_additional_info"]
    assert "m0_summary" in report_3d["metrics_requiring_additional_info"]

    vol_4d = np.ones((4, 4, 4, 4), dtype=np.float64)
    report_bad_ctx = build_qc_report(vol_4d, context=["control", "label"], is_synthetic=True)
    assert "asl_metrics" in report_bad_ctx["unavailable_metrics"]


def test_report_invalid_inputs() -> None:
    """Empty or non-numeric inputs raise ValueError/TypeError."""
    with pytest.raises(ValueError, match="3D or 4D"):
        build_qc_report(np.ones((4, 4)))

    with pytest.raises(TypeError, match="numeric"):
        build_qc_report(np.ones((2, 2, 2), dtype=bool))
