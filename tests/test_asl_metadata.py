"""Unit tests for Phase 3 ASL metadata parsing and extended header analysis."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aura_research.data_processing import (
    build_normalized_metadata_summary,
    build_synthetic_asl_examples,
    create_synthetic_nifti_volume,
    extract_asl_fields,
    find_missing_fields,
    find_unexpected_types,
    format_nifti_header_report,
    inspect_nifti_header,
    load_json_metadata,
    read_asl_context,
    validate_json_object,
)


def test_load_json_metadata_valid(tmp_path: Path) -> None:
    """Valid JSON object sidecar should load accurately without mutation."""
    examples = build_synthetic_asl_examples()
    json_path = tmp_path / "sub-01_asl.json"
    json_path.write_text(json.dumps(examples["complete_metadata"]), encoding="utf-8")

    loaded = load_json_metadata(json_path)
    assert loaded == examples["complete_metadata"]
    assert loaded["ArterialSpinLabelingType"] == "PCASL"


def test_load_json_invalid_and_missing_files(tmp_path: Path) -> None:
    """Malformed JSON, non-dict root JSON, wrong suffix, and missing files raise clearly."""
    with pytest.raises(FileNotFoundError):
        load_json_metadata(tmp_path / "missing.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text(build_synthetic_asl_examples()["invalid_json_text"], encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        load_json_metadata(bad_json)

    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="object \\(dict\\)"):
        load_json_metadata(list_json)

    wrong_ext = tmp_path / "notes.txt"
    wrong_ext.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match=".json"):
        load_json_metadata(wrong_ext)

    with pytest.raises(TypeError):
        load_json_metadata(None)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="object \\(dict\\)"):
        validate_json_object(["not", "a", "dict"])


def test_extract_fields_and_detect_missing() -> None:
    """Parsing should extract present fields without inventing missing values."""
    examples = build_synthetic_asl_examples()
    partial = examples["missing_metadata"]

    extracted = extract_asl_fields(partial)
    assert extracted["ArterialSpinLabelingType"] == "PCASL"
    assert "PostLabelingDelay" not in extracted
    assert "SyntheticDemoNotice" not in extracted

    missing = find_missing_fields(partial)
    assert "PostLabelingDelay" in missing
    assert "LabelingDuration" in missing
    assert "M0Type" in missing
    assert "RepetitionTimePreparation" in missing
    assert "ArterialSpinLabelingType" not in missing


def test_detect_unexpected_types_including_bool_vs_int() -> None:
    """Incorrect types (including bool supplied for int) should be flagged."""
    examples = build_synthetic_asl_examples()
    mismatches = find_unexpected_types(examples["incorrect_types_metadata"])

    assert set(mismatches) == {
        "PostLabelingDelay",
        "BackgroundSuppression",
        "TotalAcquiredPairs",
    }
    assert mismatches["PostLabelingDelay"]["actual_type"] == "str"
    assert mismatches["BackgroundSuppression"]["actual_type"] == "str"
    assert mismatches["TotalAcquiredPairs"]["actual_type"] == "bool"


def test_build_normalized_metadata_summary() -> None:
    """Normalized summary should distinguish present, missing, unexpected, and extra keys."""
    examples = build_synthetic_asl_examples()
    summary = build_normalized_metadata_summary(
        examples["complete_metadata"],
        source_path="sub-01_asl.json",
    )

    assert summary["source_path"] == "sub-01_asl.json"
    assert summary["present_asl_fields"]["M0Type"] == "Separate"
    assert "SyntheticDemoNotice" in summary["extra_fields"]
    assert summary["unexpected_types"] == {}
    assert "M0Estimate" in summary["missing_asl_fields"]


def test_read_asl_context_valid_and_inconsistent(tmp_path: Path) -> None:
    """TSV reader should count volume types and expose unknown labels transparently."""
    examples = build_synthetic_asl_examples()

    valid_tsv = tmp_path / "sub-01_aslcontext.tsv"
    valid_tsv.write_text(examples["valid_context_tsv"], encoding="utf-8")
    valid_info = read_asl_context(valid_tsv)
    assert valid_info["has_volume_type_column"] is True
    assert valid_info["num_volumes"] == 4
    assert valid_info["value_counts"] == {"control": 2, "label": 2}
    assert valid_info["unknown_volume_types"] == []

    bad_tsv = tmp_path / "bad_aslcontext.tsv"
    bad_tsv.write_text(examples["inconsistent_context_tsv"], encoding="utf-8")
    bad_info = read_asl_context(bad_tsv)
    assert bad_info["num_volumes"] == 4
    assert bad_info["unknown_volume_types"] == ["unknown_vol"]
    assert bad_info["value_counts"]["control"] == 2
    assert bad_info["value_counts"]["label"] == 1

    empty_tsv = tmp_path / "empty.tsv"
    empty_tsv.write_text("", encoding="utf-8")
    empty_info = read_asl_context(empty_tsv)
    assert empty_info["has_volume_type_column"] is False
    assert empty_info["num_volumes"] == 0


def test_inspect_nifti_header_reuses_phase2_metadata() -> None:
    """Extended header inspection should expose units, xform codes, scaling, and description."""
    img = create_synthetic_nifti_volume(shape=(16, 16, 12), voxel_spacing=(2.0, 2.0, 2.5))
    img.header.set_xyzt_units("mm", "sec")
    img.header["scl_slope"] = 1.5
    img.header["scl_inter"] = 0.25

    header_info = inspect_nifti_header(img)
    assert header_info["shape"] == (16, 16, 12)
    assert header_info["ndim"] == 3
    assert header_info["spatial_units"] == "mm"
    assert header_info["temporal_units"] == "sec"
    assert header_info["qform_code"] == 0
    assert header_info["qform_code_name"] == "unknown"
    assert header_info["sform_code"] == 2
    assert header_info["sform_code_name"] == "aligned_anat"
    assert header_info["scl_slope"] == pytest.approx(1.5)
    assert header_info["scl_inter"] == pytest.approx(0.25)
    assert "SYNTHETIC DEMO VOLUME" in header_info["description"]

    report_text = format_nifti_header_report(header_info)
    assert "NIfTI Header Analysis" in report_text
    assert "Temporal units   : sec" in report_text
