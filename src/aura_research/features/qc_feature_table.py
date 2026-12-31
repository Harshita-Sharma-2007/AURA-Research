"""Structured QC feature extraction and CSV export utilities (Phase 5A).

Reuses Phase 4's :func:`aura_research.qc.qc_reporting.build_qc_report` output
to convert descriptive ASL MRI QC metrics into a consistent, versioned feature
structure and optional flat CSV table.

IMPORTANT:
- This module is **data-engineering infrastructure only**.
- It does **NOT** train machine learning models, perform classification or
  prediction, assign clinical thresholds, or fabricate artifact labels.
- Unavailable or non-finite measurements are represented explicitly as ``None``
  (empty cell in CSV) alongside ``available=False`` and binary missingness
  indicators — they are **never** silently replaced with ``0``.
- Adjacent-volume intensity-change features are descriptive motion-sensitive
  indicators only; they do **NOT** measure physical head displacement.
- Uses only the Python standard library (``csv``, ``math``, ``pathlib``) so no
  additional dependencies are required.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from aura_research.qc.qc_reporting import build_qc_report

FEATURE_EXTRACTION_VERSION = "0.1.0"

# Canonical schema defining every extracted scalar QC feature.
# Field paths match the exact dictionary returned by build_qc_report().
FEATURE_SCHEMA: tuple[dict[str, Any], ...] = (
    # --- Intensity metrics (3D volume or 4D temporal mean map) ---
    {
        "name": "intensity_mean",
        "group": "intensity",
        "unit": "a.u.",
        "path": ("calculated_metrics", "intensity_metrics", "mean", "value"),
        "description": "Mean intensity over finite voxels.",
    },
    {
        "name": "intensity_std",
        "group": "intensity",
        "unit": "a.u.",
        "path": ("calculated_metrics", "intensity_metrics", "std", "value"),
        "description": "Standard deviation of intensity over finite voxels.",
    },
    {
        "name": "intensity_min",
        "group": "intensity",
        "unit": "a.u.",
        "path": ("calculated_metrics", "intensity_metrics", "min_max", "min"),
        "description": "Minimum intensity over finite voxels.",
    },
    {
        "name": "intensity_max",
        "group": "intensity",
        "unit": "a.u.",
        "path": ("calculated_metrics", "intensity_metrics", "min_max", "max"),
        "description": "Maximum intensity over finite voxels.",
    },
    {
        "name": "intensity_range",
        "group": "intensity",
        "unit": "a.u.",
        "path": ("calculated_metrics", "intensity_metrics", "range", "value"),
        "description": "Dynamic intensity range (max - min) over finite voxels.",
    },
    {
        "name": "intensity_nonfinite_count",
        "group": "intensity",
        "unit": "count",
        "path": (
            "calculated_metrics",
            "intensity_metrics",
            "nonfinite_voxel_count",
            "total_nonfinite_count",
        ),
        "description": "Total count of NaN and infinite voxels.",
    },
    {
        "name": "intensity_nonfinite_fraction",
        "group": "intensity",
        "unit": "fraction",
        "path": (
            "calculated_metrics",
            "intensity_metrics",
            "nonfinite_voxel_count",
            "nonfinite_fraction",
        ),
        "description": "Fraction of selected voxels that are non-finite.",
    },
    {
        "name": "intensity_zero_fraction",
        "group": "intensity",
        "unit": "fraction",
        "path": (
            "calculated_metrics",
            "intensity_metrics",
            "zero_voxel_fraction",
            "fraction",
        ),
        "description": "Fraction of finite voxels equal to zero (within atol).",
    },
    {
        "name": "intensity_nonzero_fraction",
        "group": "intensity",
        "unit": "fraction",
        "path": (
            "calculated_metrics",
            "intensity_metrics",
            "nonzero_voxel_fraction",
            "fraction",
        ),
        "description": "Fraction of finite voxels different from zero (beyond atol).",
    },
    # --- Temporal metrics (4D only; last axis = volume/time) ---
    {
        "name": "temporal_mean_avg",
        "group": "temporal",
        "unit": "a.u.",
        "path": ("calculated_metrics", "temporal_metrics", "temporal_mean", "summary", "mean"),
        "description": "Spatial mean of the voxel-wise temporal mean map.",
    },
    {
        "name": "temporal_mean_median",
        "group": "temporal",
        "unit": "a.u.",
        "path": ("calculated_metrics", "temporal_metrics", "temporal_mean", "summary", "median"),
        "description": "Spatial median of the voxel-wise temporal mean map.",
    },
    {
        "name": "temporal_std_avg",
        "group": "temporal",
        "unit": "a.u.",
        "path": ("calculated_metrics", "temporal_metrics", "temporal_std", "summary", "mean"),
        "description": "Spatial mean of the voxel-wise temporal standard deviation map.",
    },
    {
        "name": "temporal_std_median",
        "group": "temporal",
        "unit": "a.u.",
        "path": ("calculated_metrics", "temporal_metrics", "temporal_std", "summary", "median"),
        "description": "Spatial median of the voxel-wise temporal standard deviation map.",
    },
    {
        "name": "tsnr_mean",
        "group": "temporal",
        "unit": "ratio",
        "path": ("calculated_metrics", "temporal_metrics", "temporal_snr", "summary", "mean"),
        "description": (
            "Spatial mean of temporal SNR (mean/std). NOT a universally valid "
            "measure of ASL perfusion quality."
        ),
    },
    {
        "name": "tsnr_median",
        "group": "temporal",
        "unit": "ratio",
        "path": ("calculated_metrics", "temporal_metrics", "temporal_snr", "summary", "median"),
        "description": (
            "Spatial median of temporal SNR (mean/std). NOT a universally valid "
            "measure of ASL perfusion quality."
        ),
    },
    {
        "name": "tsnr_zero_denom_count",
        "group": "temporal",
        "unit": "count",
        "path": (
            "calculated_metrics",
            "temporal_metrics",
            "temporal_snr",
            "zero_denominator_count",
        ),
        "description": "Count of voxels with zero temporal std excluded from tSNR.",
    },
    {
        "name": "cv_mean",
        "group": "temporal",
        "unit": "ratio",
        "path": (
            "calculated_metrics",
            "temporal_metrics",
            "coefficient_of_variation",
            "summary",
            "mean",
        ),
        "description": "Spatial mean of voxel-wise temporal CV (std/mean).",
    },
    {
        "name": "cv_median",
        "group": "temporal",
        "unit": "ratio",
        "path": (
            "calculated_metrics",
            "temporal_metrics",
            "coefficient_of_variation",
            "summary",
            "median",
        ),
        "description": "Spatial median of voxel-wise temporal CV (std/mean).",
    },
    {
        "name": "cv_zero_denom_count",
        "group": "temporal",
        "unit": "count",
        "path": (
            "calculated_metrics",
            "temporal_metrics",
            "coefficient_of_variation",
            "zero_denominator_count",
        ),
        "description": "Count of voxels with zero temporal mean excluded from CV.",
    },
    {
        "name": "cv_negative_mean_count",
        "group": "temporal",
        "unit": "count",
        "path": (
            "calculated_metrics",
            "temporal_metrics",
            "coefficient_of_variation",
            "negative_mean_count",
        ),
        "description": "Count of voxels with negative temporal mean.",
    },
    {
        "name": "volume_mean_of_means",
        "group": "temporal",
        "unit": "a.u.",
        "path": (
            "calculated_metrics",
            "temporal_metrics",
            "volume_intensity_variability",
            "mean_of_volume_means",
        ),
        "description": "Mean across per-volume mean intensities.",
    },
    {
        "name": "volume_std_of_means",
        "group": "temporal",
        "unit": "a.u.",
        "path": (
            "calculated_metrics",
            "temporal_metrics",
            "volume_intensity_variability",
            "std_of_volume_means",
        ),
        "description": "Standard deviation across per-volume mean intensities.",
    },
    {
        "name": "volume_range_of_means",
        "group": "temporal",
        "unit": "a.u.",
        "path": (
            "calculated_metrics",
            "temporal_metrics",
            "volume_intensity_variability",
            "range_of_volume_means",
        ),
        "description": "Range across per-volume mean intensities.",
    },
    {
        "name": "volume_cv_of_means",
        "group": "temporal",
        "unit": "ratio",
        "path": (
            "calculated_metrics",
            "temporal_metrics",
            "volume_intensity_variability",
            "cv_of_volume_means",
        ),
        "description": "Coefficient of variation across per-volume mean intensities.",
    },
    # --- ASL paired metrics (control - label demonstration convention) ---
    {
        "name": "asl_num_pairs",
        "group": "asl",
        "unit": "pairs",
        "path": ("calculated_metrics", "asl_metrics", "mean_asl_difference", "num_pairs"),
        "description": "Number of matched control-label pairs from ASL context.",
    },
    {
        "name": "asl_mean_diff_avg",
        "group": "asl",
        "unit": "a.u.",
        "path": (
            "calculated_metrics",
            "asl_metrics",
            "mean_asl_difference",
            "summary",
            "mean",
        ),
        "description": "Spatial mean of mean paired (control - label) difference map.",
    },
    {
        "name": "asl_mean_diff_median",
        "group": "asl",
        "unit": "a.u.",
        "path": (
            "calculated_metrics",
            "asl_metrics",
            "mean_asl_difference",
            "summary",
            "median",
        ),
        "description": "Spatial median of mean paired (control - label) difference map.",
    },
    {
        "name": "asl_mean_diff_std",
        "group": "asl",
        "unit": "a.u.",
        "path": (
            "calculated_metrics",
            "asl_metrics",
            "mean_asl_difference",
            "summary",
            "std",
        ),
        "description": "Spatial std of mean paired (control - label) difference map.",
    },
    {
        "name": "asl_diff_variability_mean",
        "group": "asl",
        "unit": "a.u.",
        "path": (
            "calculated_metrics",
            "asl_metrics",
            "asl_difference_variability",
            "summary",
            "mean",
        ),
        "description": "Spatial mean of voxel-wise std across paired differences.",
    },
    {
        "name": "asl_pairwise_mean_across_pairs",
        "group": "asl",
        "unit": "a.u.",
        "path": (
            "calculated_metrics",
            "asl_metrics",
            "pairwise_signal_stability",
            "mean_across_pairs",
        ),
        "description": "Mean across per-pair mean (control - label) values.",
    },
    {
        "name": "asl_pairwise_std_across_pairs",
        "group": "asl",
        "unit": "a.u.",
        "path": (
            "calculated_metrics",
            "asl_metrics",
            "pairwise_signal_stability",
            "std_across_pairs",
        ),
        "description": "Std across per-pair mean (control - label) values.",
    },
    {
        "name": "asl_pairwise_cv_across_pairs",
        "group": "asl",
        "unit": "ratio",
        "path": (
            "calculated_metrics",
            "asl_metrics",
            "pairwise_signal_stability",
            "cv_across_pairs",
        ),
        "description": "CV across per-pair mean (control - label) values.",
    },
    {
        "name": "asl_pairwise_diff_snr",
        "group": "asl",
        "unit": "ratio",
        "path": (
            "calculated_metrics",
            "asl_metrics",
            "pairwise_signal_stability",
            "difference_snr_across_pairs",
        ),
        "description": "Mean/std ratio across per-pair mean (control - label) values.",
    },
    # --- M0 summary (optional calibration volume) ---
    {
        "name": "m0_num_volumes",
        "group": "m0",
        "unit": "volumes",
        "path": ("calculated_metrics", "m0_summary", "num_m0_volumes"),
        "description": "Number of M0 calibration volumes summarized.",
    },
    {
        "name": "m0_mean",
        "group": "m0",
        "unit": "a.u.",
        "path": ("calculated_metrics", "m0_summary", "mean"),
        "description": "Mean intensity of M0 calibration volume(s).",
    },
    {
        "name": "m0_std",
        "group": "m0",
        "unit": "a.u.",
        "path": ("calculated_metrics", "m0_summary", "std"),
        "description": "Standard deviation of M0 calibration volume(s).",
    },
    {
        "name": "m0_min",
        "group": "m0",
        "unit": "a.u.",
        "path": ("calculated_metrics", "m0_summary", "min"),
        "description": "Minimum intensity of M0 calibration volume(s).",
    },
    {
        "name": "m0_max",
        "group": "m0",
        "unit": "a.u.",
        "path": ("calculated_metrics", "m0_summary", "max"),
        "description": "Maximum intensity of M0 calibration volume(s).",
    },
    {
        "name": "m0_nonfinite_count",
        "group": "m0",
        "unit": "count",
        "path": ("calculated_metrics", "m0_summary", "nonfinite_voxel_count"),
        "description": "Count of non-finite voxels in M0 calibration volume(s).",
    },
    # --- Motion-sensitive intensity indicators (NOT physical displacement) ---
    {
        "name": "adj_vol_mean_abs_change",
        "group": "motion_indicator",
        "unit": "a.u.",
        "path": (
            "calculated_metrics",
            "motion_indicators",
            "temporal_intensity_changes",
            "volume_mean_changes",
            "mean_abs_change",
        ),
        "description": (
            "Mean absolute change in global volume mean between adjacent volumes "
            "(motion-sensitive intensity indicator only; NOT physical displacement)."
        ),
    },
    {
        "name": "adj_vol_max_abs_change",
        "group": "motion_indicator",
        "unit": "a.u.",
        "path": (
            "calculated_metrics",
            "motion_indicators",
            "temporal_intensity_changes",
            "volume_mean_changes",
            "max_abs_change",
        ),
        "description": (
            "Maximum absolute change in global volume mean between adjacent volumes "
            "(motion-sensitive intensity indicator only; NOT physical displacement)."
        ),
    },
    {
        "name": "adj_vol_overall_mean_abs_diff",
        "group": "motion_indicator",
        "unit": "a.u.",
        "path": (
            "calculated_metrics",
            "motion_indicators",
            "temporal_intensity_changes",
            "volume_difference_summary",
            "overall_mean_abs_diff",
        ),
        "description": (
            "Average voxel-wise absolute intensity difference between adjacent volumes "
            "(motion-sensitive intensity indicator only; NOT physical displacement)."
        ),
    },
    {
        "name": "adj_vol_overall_mean_rmse",
        "group": "motion_indicator",
        "unit": "a.u.",
        "path": (
            "calculated_metrics",
            "motion_indicators",
            "temporal_intensity_changes",
            "volume_difference_summary",
            "overall_mean_rmse",
        ),
        "description": (
            "Mean voxel-wise RMSE intensity difference between adjacent volumes "
            "(motion-sensitive intensity indicator only; NOT physical displacement)."
        ),
    },
    {
        "name": "adj_vol_max_rmse",
        "group": "motion_indicator",
        "unit": "a.u.",
        "path": (
            "calculated_metrics",
            "motion_indicators",
            "temporal_intensity_changes",
            "volume_difference_summary",
            "max_rmse",
        ),
        "description": (
            "Maximum voxel-wise RMSE intensity difference between adjacent volumes "
            "(motion-sensitive intensity indicator only; NOT physical displacement)."
        ),
    },
)

FEATURE_NAMES: tuple[str, ...] = tuple(spec["name"] for spec in FEATURE_SCHEMA)

PROVENANCE_COLUMNS: tuple[str, ...] = (
    "extraction_version",
    "sample_id",
    "subject_id",
    "source_label",
    "is_synthetic",
    "input_ndim",
    "input_masked",
)


def _lookup_nested(mapping: dict[str, Any], path: tuple[str, ...]) -> tuple[bool, Any]:
    """Traverse ``path`` inside nested dicts, returning ``(found, value)``."""
    current: Any = mapping
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return False, None
        current = current[key]
    return True, current


def _normalize_numeric_value(raw_value: Any) -> tuple[float | int | None, bool, str | None]:
    """Normalize a raw extracted value without inventing defaults for missing/non-finite."""
    if raw_value is None:
        return None, False, "value_is_none"
    if isinstance(raw_value, bool):
        return None, False, "unexpected_bool_type"
    if isinstance(raw_value, int):
        return int(raw_value), True, None
    if isinstance(raw_value, float):
        if not math.isfinite(raw_value):
            return None, False, "nonfinite_value"
        return float(raw_value), True, None
    return None, False, f"unexpected_type_{type(raw_value).__name__}"


def _section_unavailable_reason(qc_report: dict[str, Any], section_key: str) -> str:
    """Return a clear explanation for why a QC report section was not populated."""
    req_info = qc_report.get("metrics_requiring_additional_info", {})
    if isinstance(req_info, dict) and section_key in req_info:
        return f"requires_additional_info: {req_info[section_key]}"

    unavail = qc_report.get("unavailable_metrics", {})
    if isinstance(unavail, dict) and section_key in unavail:
        return f"unavailable: {unavail[section_key]}"

    return "section_not_present_in_report"


def extract_qc_features(
    qc_report: dict[str, Any],
    sample_id: str | None = None,
    subject_id: str | None = None,
) -> dict[str, Any]:
    """Extract versioned scalar QC features from a Phase 4 ``build_qc_report`` dict.

    Preserves feature name, value (``None`` if missing/non-finite), availability,
    unit, group, extraction version, and unavailability reason for every entry in
    :data:`FEATURE_SCHEMA`. Never silently replaces missing values with ``0``.
    """
    if not isinstance(qc_report, dict):
        raise TypeError(
            f"Expected qc_report to be a dict, got {type(qc_report).__name__}."
        )

    input_info = qc_report.get("input_characteristics", {})
    if not isinstance(input_info, dict):
        input_info = {}

    features: dict[str, dict[str, Any]] = {}
    missing_names: list[str] = []

    for spec in FEATURE_SCHEMA:
        name = spec["name"]
        path: tuple[str, ...] = spec["path"]
        found, raw_val = _lookup_nested(qc_report, path)

        if not found:
            section_key = path[1] if len(path) > 1 else path[0]
            value: float | int | None = None
            available = False
            reason: str | None = _section_unavailable_reason(qc_report, section_key)
        else:
            value, available, reason = _normalize_numeric_value(raw_val)

        if not available:
            missing_names.append(name)

        features[name] = {
            "name": name,
            "value": value,
            "available": available,
            "unit": spec["unit"],
            "group": spec["group"],
            "extraction_version": FEATURE_EXTRACTION_VERSION,
            "reason": reason,
        }

    total_count = len(FEATURE_SCHEMA)
    missing_count = len(missing_names)

    return {
        "extraction_version": FEATURE_EXTRACTION_VERSION,
        "sample_id": sample_id,
        "subject_id": subject_id,
        "source_label": input_info.get("source_label"),
        "is_synthetic": input_info.get("is_synthetic"),
        "input_ndim": input_info.get("ndim"),
        "input_masked": input_info.get("masked"),
        "features": features,
        "missing_feature_names": missing_names,
        "available_feature_count": total_count - missing_count,
        "missing_feature_count": missing_count,
        "total_feature_count": total_count,
    }


def extract_qc_features_from_data(
    data: Any,
    context: Any | None = None,
    m0_data: Any | None = None,
    mask: Any | None = None,
    metadata: dict[str, Any] | None = None,
    source_label: str = "in_memory_array",
    is_synthetic: bool = True,
    sample_id: str | None = None,
    subject_id: str | None = None,
) -> dict[str, Any]:
    """Run Phase 4 :func:`build_qc_report` and extract structured QC features."""
    qc_report = build_qc_report(
        data,
        context=context,
        m0_data=m0_data,
        mask=mask,
        metadata=metadata,
        source_label=source_label,
        is_synthetic=is_synthetic,
    )
    return extract_qc_features(
        qc_report,
        sample_id=sample_id,
        subject_id=subject_id,
    )


def get_feature_table_columns(include_missingness_indicators: bool = True) -> list[str]:
    """Return the canonical ordered column names for exported QC feature tables."""
    columns = list(PROVENANCE_COLUMNS)
    columns.extend(FEATURE_NAMES)
    if include_missingness_indicators:
        columns.extend(f"{name}__is_missing" for name in FEATURE_NAMES)
    return columns


def feature_record_to_row(
    extracted: dict[str, Any],
    include_missingness_indicators: bool = True,
) -> dict[str, Any]:
    """Flatten an :func:`extract_qc_features` result into one deterministic table row."""
    if not isinstance(extracted, dict) or "features" not in extracted:
        raise TypeError("Expected an extracted feature dictionary from extract_qc_features().")

    features = extracted["features"]
    row: dict[str, Any] = {
        "extraction_version": extracted.get("extraction_version", FEATURE_EXTRACTION_VERSION),
        "sample_id": extracted.get("sample_id"),
        "subject_id": extracted.get("subject_id"),
        "source_label": extracted.get("source_label"),
        "is_synthetic": extracted.get("is_synthetic"),
        "input_ndim": extracted.get("input_ndim"),
        "input_masked": extracted.get("input_masked"),
    }

    for name in FEATURE_NAMES:
        record = features.get(name)
        if record is None or not record.get("available", False):
            row[name] = None
        else:
            row[name] = record.get("value")

    if include_missingness_indicators:
        for name in FEATURE_NAMES:
            record = features.get(name)
            row[f"{name}__is_missing"] = (
                1 if record is None or not record.get("available", False) else 0
            )

    return row


def build_feature_table(
    extracted_records: Sequence[dict[str, Any]],
    include_missingness_indicators: bool = True,
) -> dict[str, Any]:
    """Build a consistent tabular dictionary from zero or more extracted feature records."""
    if isinstance(extracted_records, (str, bytes, dict)):
        raise TypeError("Expected a sequence of extracted feature dictionaries.")

    columns = get_feature_table_columns(
        include_missingness_indicators=include_missingness_indicators
    )
    rows = [
        feature_record_to_row(
            record,
            include_missingness_indicators=include_missingness_indicators,
        )
        for record in extracted_records
    ]

    return {
        "extraction_version": FEATURE_EXTRACTION_VERSION,
        "columns": columns,
        "rows": rows,
        "num_rows": len(rows),
        "num_columns": len(columns),
    }


def export_feature_table_csv(
    feature_table_or_records: dict[str, Any] | Sequence[dict[str, Any]],
    output_path: str | Path,
    include_missingness_indicators: bool = True,
) -> Path:
    """Export a structured QC feature table to a deterministic UTF-8 CSV file.

    Unavailable values (``None``) are written as empty CSV cells (``""``),
    never replaced with ``0``. Uses only the Python standard library ``csv``
    module.
    """
    if not isinstance(output_path, (str, Path)):
        raise TypeError(
            f"Expected output_path to be str or pathlib.Path, got {type(output_path).__name__}."
        )
    if not str(output_path).strip():
        raise ValueError("output_path cannot be empty.")

    path = Path(output_path)
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a '.csv' output path, got '{path.name}'.")

    if isinstance(feature_table_or_records, dict) and "columns" in feature_table_or_records:
        table = feature_table_or_records
    else:
        table = build_feature_table(
            feature_table_or_records,  # type: ignore[arg-type]
            include_missingness_indicators=include_missingness_indicators,
        )

    columns: list[str] = list(table["columns"])
    rows: list[dict[str, Any]] = list(table["rows"])

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            extrasaction="ignore",
            restval="",
        )
        writer.writeheader()
        for row in rows:
            serialized = {
                col: "" if row.get(col) is None else row.get(col)
                for col in columns
            }
            writer.writerow(serialized)

    return path
