"""Unit tests for Phase 5A QC feature extraction and CSV export infrastructure."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from aura_research.features import (
    FEATURE_EXTRACTION_VERSION,
    FEATURE_NAMES,
    build_feature_table,
    export_feature_table_csv,
    extract_qc_features,
    extract_qc_features_from_data,
    feature_record_to_row,
    get_feature_table_columns,
)
from aura_research.qc import build_qc_report, create_synthetic_4d_asl_dataset


def test_extract_features_from_complete_synthetic_qc_report() -> None:
    """All canonical features should populate from a complete synthetic 4D ASL report."""
    synth = create_synthetic_4d_asl_dataset(shape=(8, 8, 6), num_pairs=3, seed=11)
    qc_report = build_qc_report(
        synth["asl_img"].get_fdata(),
        context=synth["volume_types"],
        m0_data=synth["m0_img"].get_fdata(),
        mask=synth["mask"],
        metadata=synth["metadata"],
        source_label="synthetic_4d_fixture",
        is_synthetic=True,
    )

    extracted = extract_qc_features(
        qc_report,
        sample_id="synth-001",
        subject_id="sub-synth-01",
    )

    assert extracted["extraction_version"] == FEATURE_EXTRACTION_VERSION
    assert extracted["sample_id"] == "synth-001"
    assert extracted["subject_id"] == "sub-synth-01"
    assert extracted["is_synthetic"] is True
    assert extracted["total_feature_count"] == len(FEATURE_NAMES)
    assert extracted["missing_feature_count"] == 0
    assert extracted["available_feature_count"] == len(FEATURE_NAMES)

    for name in FEATURE_NAMES:
        record = extracted["features"][name]
        assert record["name"] == name
        assert record["available"] is True
        assert record["value"] is not None
        assert record["extraction_version"] == FEATURE_EXTRACTION_VERSION
        assert "unit" in record

    # Verify motion-indicator features carry no physical displacement claim
    assert extracted["features"]["adj_vol_overall_mean_rmse"]["unit"] == "a.u."


def test_missing_metrics_represented_explicitly_never_zero() -> None:
    """3D input (missing temporal/ASL/M0/motion) must yield None and missing flags=1."""
    vol_3d = np.full((6, 6, 4), 25.0, dtype=np.float64)
    extracted = extract_qc_features_from_data(
        vol_3d,
        source_label="synthetic_3d_fixture",
        is_synthetic=True,
        sample_id="synth-3d-001",
    )

    assert extracted["features"]["intensity_mean"]["available"] is True
    assert extracted["features"]["intensity_mean"]["value"] == pytest.approx(25.0)

    for missing_name in ("tsnr_mean", "asl_num_pairs", "m0_mean", "adj_vol_overall_mean_rmse"):
        rec = extracted["features"][missing_name]
        assert rec["available"] is False
        assert rec["value"] is None
        assert rec["reason"] is not None

    row = feature_record_to_row(extracted, include_missingness_indicators=True)
    assert row["tsnr_mean"] is None
    assert row["tsnr_mean__is_missing"] == 1
    assert row["intensity_mean__is_missing"] == 0


def test_nonfinite_and_invalid_values_handled_explicitly() -> None:
    """Non-finite values (NaN, ±Inf) and booleans must become None (available=False)."""
    incomplete_report = {
        "input_characteristics": {"source_label": "synthetic_nonfinite", "is_synthetic": True},
        "calculated_metrics": {
            "intensity_metrics": {
                "mean": {"value": float("nan")},
                "std": {"value": float("inf")},
                "min_max": {"min": float("-inf"), "max": True},
                "range": {"value": 10.0},
            }
        },
        "metrics_requiring_additional_info": {"asl_metrics": "Missing context"},
        "unavailable_metrics": {"motion_indicators": "Needs >= 2 volumes"},
    }

    extracted = extract_qc_features(incomplete_report)
    assert extracted["features"]["intensity_mean"]["value"] is None
    assert extracted["features"]["intensity_mean"]["reason"] == "nonfinite_value"
    assert extracted["features"]["intensity_std"]["reason"] == "nonfinite_value"
    assert extracted["features"]["intensity_min"]["reason"] == "nonfinite_value"
    assert extracted["features"]["intensity_max"]["reason"] == "unexpected_bool_type"
    assert extracted["features"]["intensity_range"]["value"] == pytest.approx(10.0)
    assert "requires_additional_info" in extracted["features"]["asl_mean_diff_avg"]["reason"]
    assert "unavailable" in extracted["features"]["adj_vol_overall_mean_rmse"]["reason"]


def test_empty_report_and_type_validation() -> None:
    """Empty report dicts return all features as unavailable; non-dicts raise TypeError."""
    extracted = extract_qc_features({})
    assert extracted["available_feature_count"] == 0
    assert extracted["missing_feature_count"] == len(FEATURE_NAMES)
    assert all(rec["value"] is None for rec in extracted["features"].values())

    with pytest.raises(TypeError, match="dict"):
        extract_qc_features(["not", "a", "dict"])  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="sequence"):
        build_feature_table({"not": "a list"})  # type: ignore[arg-type]


def test_consistent_feature_names_and_csv_export(tmp_path: Path) -> None:
    """CSV export preserves fixed columns, empty cells for None, and is reproducible."""
    synth = create_synthetic_4d_asl_dataset(shape=(6, 6, 4), num_pairs=2, seed=3)
    rec_4d = extract_qc_features_from_data(
        synth["asl_img"].get_fdata(),
        context=synth["volume_types"],
        m0_data=synth["m0_img"].get_fdata(),
        mask=synth["mask"],
        sample_id="synth-4d",
        subject_id="sub-synth-01",
    )
    rec_3d = extract_qc_features_from_data(
        np.ones((6, 6, 4), dtype=np.float64),
        sample_id="synth-3d",
        subject_id="sub-synth-02",
    )

    table = build_feature_table([rec_4d, rec_3d], include_missingness_indicators=True)
    expected_cols = get_feature_table_columns(include_missingness_indicators=True)
    assert table["columns"] == expected_cols
    assert table["num_rows"] == 2
    assert list(table["rows"][0].keys()) == expected_cols
    assert list(table["rows"][1].keys()) == expected_cols

    csv_path_1 = export_feature_table_csv(table, tmp_path / "features_run1.csv")
    csv_path_2 = export_feature_table_csv([rec_4d, rec_3d], tmp_path / "features_run2.csv")

    assert csv_path_1.read_text(encoding="utf-8") == csv_path_2.read_text(encoding="utf-8")

    with csv_path_1.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == expected_cols
        rows = list(reader)

    assert len(rows) == 2
    assert rows[0]["sample_id"] == "synth-4d"
    assert rows[1]["sample_id"] == "synth-3d"
    # Missing value must be serialized as empty string "", never "0"
    assert rows[1]["tsnr_mean"] == ""
    assert rows[1]["tsnr_mean__is_missing"] == "1"
    assert rows[0]["tsnr_mean__is_missing"] == "0"

    with pytest.raises(ValueError, match=".csv"):
        export_feature_table_csv(table, tmp_path / "wrong_ext.txt")
