"""Unit tests for Phase 7 deterministic ASL MRI QC workflow agent."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from aura_research.agents import WORKFLOW_VERSION, run_asl_qc_workflow
from aura_research.data_processing import create_synthetic_nifti_volume, save_nifti
from aura_research.features import FEATURE_NAMES
from aura_research.qc import create_synthetic_4d_asl_dataset

REQUIRED_TOP_LEVEL_KEYS = {
    "workflow_version",
    "status",
    "disclaimer",
    "steps_completed",
    "input_summary",
    "metadata_validation",
    "qc_report",
    "extracted_features",
    "feature_interpretations",
    "warnings",
    "errors",
}


def _write_synthetic_bids_bundle(tmp_path: Path) -> dict[str, Path]:
    """Create a tiny temporary synthetic 4D ASL BIDS-like bundle for tests."""
    synth = create_synthetic_4d_asl_dataset(shape=(8, 8, 6), num_pairs=3, seed=7)
    perf_dir = tmp_path / "sub-synth01" / "perf"
    perf_dir.mkdir(parents=True, exist_ok=True)

    asl_nii = save_nifti(synth["asl_img"], perf_dir / "sub-synth01_asl.nii.gz")
    m0_nii = save_nifti(synth["m0_img"], perf_dir / "sub-synth01_m0scan.nii.gz")

    asl_json = perf_dir / "sub-synth01_asl.json"
    asl_json.write_text(json.dumps(synth["metadata"]), encoding="utf-8")

    asl_tsv = perf_dir / "sub-synth01_aslcontext.tsv"
    asl_tsv.write_text(synth["asl_context_tsv"], encoding="utf-8")

    m0_json = perf_dir / "sub-synth01_m0scan.json"
    m0_json.write_text(
        json.dumps({"RepetitionTimePreparation": 6.0, "MRAcquisitionType": "3D"}),
        encoding="utf-8",
    )

    return {
        "asl_nii": asl_nii,
        "m0_nii": m0_nii,
        "asl_json": asl_json,
        "asl_tsv": asl_tsv,
        "m0_json": m0_json,
        "mask": synth["mask"],
    }


def test_valid_synthetic_4d_workflow_and_determinism(tmp_path: Path) -> None:
    """Complete synthetic bundle runs end-to-end and yields deterministic output."""
    bundle = _write_synthetic_bids_bundle(tmp_path)

    res_1 = run_asl_qc_workflow(
        nifti_path=bundle["asl_nii"],
        metadata_json_path=bundle["asl_json"],
        asl_context_path=bundle["asl_tsv"],
        m0_nifti_path=bundle["m0_nii"],
        m0_json_path=bundle["m0_json"],
        mask=bundle["mask"],
        sample_id="synth-001",
        subject_id="sub-synth01",
        is_synthetic=True,
    )
    res_2 = run_asl_qc_workflow(
        nifti_path=bundle["asl_nii"],
        metadata_json_path=bundle["asl_json"],
        asl_context_path=bundle["asl_tsv"],
        m0_nifti_path=bundle["m0_nii"],
        m0_json_path=bundle["m0_json"],
        mask=bundle["mask"],
        sample_id="synth-001",
        subject_id="sub-synth01",
        is_synthetic=True,
    )

    assert REQUIRED_TOP_LEVEL_KEYS.issubset(res_1.keys())
    assert res_1["workflow_version"] == WORKFLOW_VERSION
    assert res_1["status"] == "completed_with_warnings"  # synthetic notice warning
    assert res_1["errors"] == []
    assert res_1["steps_completed"] == [
        "nifti_inspection",
        "m0_loading",
        "asl_context_loading",
        "metadata_validation",
        "qc_report_generation",
        "feature_extraction",
        "feature_interpretation_lookup",
    ]
    assert res_1["metadata_validation"]["is_structurally_valid"] is True
    assert res_1["extracted_features"]["missing_feature_count"] == 0
    assert set(res_1["feature_interpretations"].keys()) == set(FEATURE_NAMES)
    assert res_1["feature_interpretations"]["adj_vol_overall_mean_rmse"]["found"] is True
    assert "Does NOT provide clinical diagnosis" in res_1["disclaimer"]
    assert res_1 == res_2


def test_invalid_nifti_input_fails_explicitly(tmp_path: Path) -> None:
    """Missing or invalid primary NIfTI path returns status='failed' with error details."""
    result = run_asl_qc_workflow(tmp_path / "missing_file.nii.gz")

    assert REQUIRED_TOP_LEVEL_KEYS.issubset(result.keys())
    assert result["status"] == "failed"
    assert result["input_summary"] is None
    assert result["qc_report"] is None
    assert result["extracted_features"] is None
    assert result["feature_interpretations"] == {}
    assert len(result["errors"]) == 1
    assert result["errors"][0]["step"] == "nifti_inspection"
    assert result["errors"][0]["error_type"] == "FileNotFoundError"


def test_missing_optional_metadata_preserves_none_features(tmp_path: Path) -> None:
    """3D NIfTI without metadata/context/M0 succeeds with warnings and None values."""
    nii_path = save_nifti(
        create_synthetic_nifti_volume(shape=(8, 8, 6)),
        tmp_path / "demo_3d.nii.gz",
    )

    result = run_asl_qc_workflow(nii_path, is_synthetic=True)

    assert result["status"] == "completed_with_warnings"
    assert result["metadata_validation"] is None
    assert result["errors"] == []
    assert result["extracted_features"]["features"]["intensity_mean"]["available"] is True
    assert result["extracted_features"]["features"]["tsnr_mean"]["value"] is None
    assert result["extracted_features"]["features"]["tsnr_mean"]["available"] is False
    assert result["extracted_features"]["features"]["m0_mean"]["value"] is None
    assert result["extracted_features"]["features"]["asl_num_pairs"]["value"] is None


def test_qc_execution_failure_is_reported_not_hidden(tmp_path: Path) -> None:
    """Passing a mismatched mask triggers a visible QC step failure."""
    nii_path = save_nifti(
        create_synthetic_nifti_volume(shape=(8, 8, 6)),
        tmp_path / "demo_bad_mask.nii.gz",
    )
    bad_mask = np.ones((2, 2, 2), dtype=bool)

    result = run_asl_qc_workflow(nii_path, mask=bad_mask, is_synthetic=True)

    assert result["status"] == "failed"
    assert result["input_summary"] is not None
    assert result["qc_report"] is None
    assert result["extracted_features"] is None
    assert any(err["step"] == "qc_report_generation" for err in result["errors"])


def test_optional_sidecar_errors_are_recorded_explicitly(tmp_path: Path) -> None:
    """Malformed JSON or missing context TSV are logged in errors while workflow completes."""
    nii_path = save_nifti(
        create_synthetic_nifti_volume(shape=(8, 8, 6)),
        tmp_path / "demo_sidecar.nii.gz",
    )
    bad_json = tmp_path / "broken_asl.json"
    bad_json.write_text("{not valid json", encoding="utf-8")

    result = run_asl_qc_workflow(
        nii_path,
        metadata_json_path=bad_json,
        asl_context_path=tmp_path / "missing_aslcontext.tsv",
        is_synthetic=True,
    )

    assert result["status"] == "completed_with_warnings"
    error_steps = {err["step"] for err in result["errors"]}
    assert "metadata_validation" in error_steps
    assert "asl_context_loading" in error_steps
    assert result["qc_report"] is not None
    assert result["extracted_features"] is not None
