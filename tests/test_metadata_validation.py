"""Unit tests for Phase 3 ASL metadata structural validation and reporting."""

from __future__ import annotations

import json
from pathlib import Path

from aura_research.data_processing import (
    build_normalized_metadata_summary,
    build_synthetic_asl_examples,
    check_bids_file_pairing,
    create_synthetic_nifti_volume,
    generate_json_report,
    generate_text_report,
    read_asl_context,
    save_nifti,
    validate_asl_context,
    validate_asl_metadata,
)


def _create_synthetic_bids_perf(tmp_path: Path) -> dict[str, Path]:
    """Helper creating a tiny temporary synthetic BIDS ``sub-01/perf`` folder."""
    examples = build_synthetic_asl_examples()
    perf_dir = tmp_path / "sub-01" / "perf"
    perf_dir.mkdir(parents=True, exist_ok=True)

    asl_nii = save_nifti(
        create_synthetic_nifti_volume(shape=(8, 8, 6)),
        perf_dir / "sub-01_asl.nii.gz",
    )
    asl_json = perf_dir / "sub-01_asl.json"
    asl_json.write_text(json.dumps(examples["complete_metadata"]), encoding="utf-8")

    asl_tsv = perf_dir / "sub-01_aslcontext.tsv"
    asl_tsv.write_text(examples["valid_context_tsv"], encoding="utf-8")

    m0_nii = save_nifti(
        create_synthetic_nifti_volume(shape=(8, 8, 6)),
        perf_dir / "sub-01_m0scan.nii.gz",
    )
    m0_json = perf_dir / "sub-01_m0scan.json"
    m0_json.write_text(json.dumps(examples["m0_metadata"]), encoding="utf-8")

    return {
        "asl_nifti": asl_nii,
        "asl_json": asl_json,
        "asl_context": asl_tsv,
        "m0_nifti": m0_nii,
        "m0_json": m0_json,
    }


def test_complete_metadata_passes_structural_validation(tmp_path: Path) -> None:
    """Complete synthetic ASL metadata, context TSV, and paired files pass."""
    files = _create_synthetic_bids_perf(tmp_path)
    examples = build_synthetic_asl_examples()
    ctx = read_asl_context(files["asl_context"])

    result = validate_asl_metadata(
        examples["complete_metadata"],
        asl_context=ctx,
        asl_nifti_path=files["asl_nifti"],
        asl_json_path=files["asl_json"],
        asl_context_path=files["asl_context"],
        m0_nifti_path=files["m0_nifti"],
        m0_json_path=files["m0_json"],
        nifti_num_volumes=4,
    )

    assert result["is_structurally_valid"] is True
    assert result["missing_fields"] == []
    assert result["invalid_fields"] == {}
    assert "ArterialSpinLabelingType" in result["validated_fields"]
    assert "SyntheticDemoNotice" in result["unchecked_fields"]
    assert result["context_check"]["is_valid"] is True
    assert result["pairing_check"]["is_valid"] is True


def test_missing_required_and_conditional_fields() -> None:
    """Missing required fields fail, while missing optional/recommended fields only warn."""
    examples = build_synthetic_asl_examples()
    result = validate_asl_metadata(examples["missing_metadata"])

    assert result["is_structurally_valid"] is False
    assert "PostLabelingDelay" in result["missing_fields"]
    assert "LabelingDuration" in result["missing_fields"]
    assert "M0Type" in result["missing_fields"]
    assert "RepetitionTimePreparation" in result["missing_fields"]

    # Optional field absence must never be flagged as a missing error
    minimal_pasl = {
        "ArterialSpinLabelingType": "PASL",
        "PostLabelingDelay": 1.6,
        "M0Type": "Absent",
        "BackgroundSuppression": False,
        "RepetitionTimePreparation": 4.0,
        "TotalAcquiredPairs": 10,
    }
    pasl_result = validate_asl_metadata(minimal_pasl)
    assert pasl_result["is_structurally_valid"] is True
    assert "LabelingDuration" not in pasl_result["missing_fields"]
    assert any("MRAcquisitionType" in w for w in pasl_result["warnings"])


def test_invalid_types_and_enum_values() -> None:
    """Mistyped values and disallowed enum strings should appear in invalid_fields."""
    examples = build_synthetic_asl_examples()
    bad_meta = dict(examples["incorrect_types_metadata"])
    bad_meta["ArterialSpinLabelingType"] = "INVALID_MODE"

    result = validate_asl_metadata(bad_meta)
    assert result["is_structurally_valid"] is False
    assert "ArterialSpinLabelingType" in result["invalid_fields"]
    assert "PostLabelingDelay" in result["invalid_fields"]
    assert "BackgroundSuppression" in result["invalid_fields"]
    assert "TotalAcquiredPairs" in result["invalid_fields"]


def test_context_validation_detects_inconsistencies(tmp_path: Path) -> None:
    """Unbalanced control/label counts, unknown labels, and volume mismatches fail."""
    examples = build_synthetic_asl_examples()
    bad_tsv = tmp_path / "sub-01_aslcontext.tsv"
    bad_tsv.write_text(examples["inconsistent_context_tsv"], encoding="utf-8")
    ctx_info = read_asl_context(bad_tsv)

    check = validate_asl_context(
        ctx_info,
        expected_num_volumes=6,
        expected_pairs=2,
        m0_type="Included",
    )
    assert check["is_valid"] is False
    joined_errors = " ".join(check["errors"])
    assert "Unrecognized volume_type" in joined_errors
    assert "Unbalanced control/label" in joined_errors
    assert "does not match NIfTI volume count" in joined_errors
    assert "does not match context counts" in joined_errors
    assert "m0scan" in joined_errors


def test_file_pairing_checks(tmp_path: Path) -> None:
    """Mismatched stems or missing separate M0 files should fail pairing checks."""
    files = _create_synthetic_bids_perf(tmp_path)

    good = check_bids_file_pairing(
        asl_nifti=files["asl_nifti"],
        asl_json=files["asl_json"],
        asl_context=files["asl_context"],
        m0_nifti=files["m0_nifti"],
        m0_json=files["m0_json"],
        m0_type="Separate",
    )
    assert good["is_valid"] is True

    wrong_json = tmp_path / "sub-02_asl.json"
    wrong_json.write_text("{}", encoding="utf-8")
    bad = check_bids_file_pairing(
        asl_nifti=files["asl_nifti"],
        asl_json=wrong_json,
        m0_type="Separate",
    )
    assert bad["is_valid"] is False
    joined = " ".join(bad["errors"])
    assert "do not match" in joined
    assert "m0scan NIfTI" in joined


def test_report_generation_distinguishes_categories() -> None:
    """Both JSON and text reports should contain clear status sections and disclaimer."""
    examples = build_synthetic_asl_examples()
    summary = build_normalized_metadata_summary(
        examples["complete_metadata"],
        source_path="sub-01_asl.json",
    )
    result = validate_asl_metadata(examples["complete_metadata"])

    json_report = generate_json_report(result, metadata_summary=summary)
    parsed = json.loads(json_report)
    assert parsed["validation"]["is_structurally_valid"] is True
    assert "metadata_summary" in parsed

    text_report = generate_text_report(result, metadata_summary=summary)
    assert "PASS (structurally valid)" in text_report
    assert "Validated fields" in text_report
    assert "Missing required fields" in text_report
    assert "Invalid fields" in text_report
    assert "Unchecked fields" in text_report
    assert "Warnings" in text_report
    assert "does NOT guarantee" in text_report
