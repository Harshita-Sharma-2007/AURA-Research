"""Deterministic ASL MRI QC workflow orchestrator (Phase 7).

Composes existing Phase 2–6 modules into a single reproducible pipeline without
duplicating QC math, calling external LLM APIs, training ML models, or making
clinical/diagnostic claims:

1. Input validation & NIfTI loading (Phase 2/3 ``data_processing.nifti_inspection``)
2. Optional M0 NIfTI loading (Phase 2/3)
3. Optional ASL JSON/TSV parsing & structural validation (Phase 3 ``asl_metadata`` & ``metadata_validation``)
4. Quantitative descriptive QC report generation (Phase 4 ``qc.qc_reporting``)
5. Versioned scalar feature extraction (Phase 5A ``features.qc_feature_table``)
6. Feature interpretation metadata lookup (Phase 6 ``explainability.feature_interpretation``)
7. Structured, deterministic report assembly

All errors are recorded explicitly under ``errors`` (never silently hidden), and
missing/unavailable measurements remain ``None`` (never replaced with ``0``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aura_research.data_processing.asl_metadata import (
    load_json_metadata,
    read_asl_context,
)
from aura_research.data_processing.metadata_validation import validate_asl_metadata
from aura_research.data_processing.nifti_inspection import (
    extract_image_data,
    inspect_nifti_header,
    load_nifti,
)
from aura_research.explainability.feature_interpretation import (
    get_feature_interpretation,
)
from aura_research.features.qc_feature_table import extract_qc_features
from aura_research.qc.qc_reporting import build_qc_report

WORKFLOW_VERSION = "0.1.0"

WORKFLOW_DISCLAIMER = (
    "Deterministic research QC workflow only. Does NOT provide clinical "
    "diagnosis, ML predictions, physical head-motion estimates (from "
    "adjacent-volume intensity indicators), or universal quality thresholds. "
    "No external LLM APIs or data uploads are used."
)


def _record_error(
    errors: list[dict[str, str]],
    step: str,
    exc: Exception,
) -> None:
    """Append a structured error record without hiding failure details."""
    errors.append(
        {
            "step": step,
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
    )


def _build_result(
    status: str,
    steps_completed: list[str],
    input_summary: dict[str, Any] | None,
    metadata_validation: dict[str, Any] | None,
    qc_report: dict[str, Any] | None,
    extracted_features: dict[str, Any] | None,
    feature_interpretations: dict[str, dict[str, Any]],
    warnings: list[str],
    errors: list[dict[str, str]],
) -> dict[str, Any]:
    """Assemble the canonical Phase 7 workflow result dictionary."""
    return {
        "workflow_version": WORKFLOW_VERSION,
        "status": status,
        "disclaimer": WORKFLOW_DISCLAIMER,
        "steps_completed": steps_completed,
        "input_summary": input_summary,
        "metadata_validation": metadata_validation,
        "qc_report": qc_report,
        "extracted_features": extracted_features,
        "feature_interpretations": feature_interpretations,
        "warnings": warnings,
        "errors": errors,
    }


def run_asl_qc_workflow(
    nifti_path: str | Path,
    metadata_json_path: str | Path | None = None,
    asl_context_path: str | Path | None = None,
    m0_nifti_path: str | Path | None = None,
    m0_json_path: str | Path | None = None,
    mask: Any | None = None,
    sample_id: str | None = None,
    subject_id: str | None = None,
    is_synthetic: bool = True,
) -> dict[str, Any]:
    """Execute the deterministic Phase 2–6 ASL MRI QC workflow on a local NIfTI file.

    Parameters
    ----------
    nifti_path:
        Path to a local 3D or 4D ``.nii`` / ``.nii.gz`` file.
    metadata_json_path:
        Optional path to a BIDS ``*_asl.json`` sidecar file.
    asl_context_path:
        Optional path to a BIDS ``*_aslcontext.tsv`` file.
    m0_nifti_path:
        Optional path to a separate M0 calibration NIfTI file.
    m0_json_path:
        Optional path to a paired M0 JSON sidecar file (for pairing checks).
    mask:
        Optional 3D boolean/binary mask array matching spatial dimensions.
    sample_id, subject_id:
        Optional provenance identifiers carried into extracted features.
    is_synthetic:
        Flag indicating whether the input represents synthetic demonstration data.

    Returns
    -------
    dict[str, Any]
        Structured workflow output containing status, input summary, metadata
        validation, QC report, extracted features, feature interpretations,
        warnings, errors, and workflow version.
    """
    steps_completed: list[str] = []
    warnings: list[str] = []
    errors: list[dict[str, str]] = []
    input_summary: dict[str, Any] | None = None
    metadata_validation: dict[str, Any] | None = None
    qc_report: dict[str, Any] | None = None
    extracted_features: dict[str, Any] | None = None
    feature_interpretations: dict[str, dict[str, Any]] = {}

    # Step 1: Validate & load primary NIfTI image + inspect header
    try:
        img = load_nifti(nifti_path)
        data = extract_image_data(img)
        header_info = inspect_nifti_header(img)
        source_path = str(nifti_path)
        input_summary = {
            "nifti_path": source_path,
            "metadata_json_path": str(metadata_json_path) if metadata_json_path is not None else None,
            "asl_context_path": str(asl_context_path) if asl_context_path is not None else None,
            "m0_nifti_path": str(m0_nifti_path) if m0_nifti_path is not None else None,
            "m0_json_path": str(m0_json_path) if m0_json_path is not None else None,
            "sample_id": sample_id,
            "subject_id": subject_id,
            "is_synthetic": is_synthetic,
            "shape": list(header_info["shape"]),
            "ndim": header_info["ndim"],
            "dtype": header_info["dtype"],
            "voxel_spacing": list(header_info["voxel_spacing"]),
            "spatial_units": header_info["spatial_units"],
            "temporal_units": header_info["temporal_units"],
            "orientation": list(header_info["orientation"]),
            "qform_code": header_info["qform_code"],
            "qform_code_name": header_info["qform_code_name"],
            "sform_code": header_info["sform_code"],
            "sform_code_name": header_info["sform_code_name"],
            "scl_slope": header_info["scl_slope"],
            "scl_inter": header_info["scl_inter"],
            "description": header_info["description"],
            "affine": header_info["affine"].tolist(),
        }
        steps_completed.append("nifti_inspection")
    except Exception as exc:
        _record_error(errors, "nifti_inspection", exc)
        return _build_result(
            status="failed",
            steps_completed=steps_completed,
            input_summary=None,
            metadata_validation=None,
            qc_report=None,
            extracted_features=None,
            feature_interpretations={},
            warnings=warnings,
            errors=errors,
        )

    # Step 2: Optional separate M0 NIfTI loading
    m0_data = None
    if m0_nifti_path is not None:
        try:
            m0_img = load_nifti(m0_nifti_path)
            m0_data = extract_image_data(m0_img)
            steps_completed.append("m0_loading")
        except Exception as exc:
            _record_error(errors, "m0_loading", exc)
            warnings.append(
                f"Optional M0 image could not be loaded; proceeding without separate M0: {exc}"
            )

    # Step 3: Optional ASL context TSV loading
    context_info: dict[str, Any] | None = None
    if asl_context_path is not None:
        try:
            context_info = read_asl_context(asl_context_path)
            steps_completed.append("asl_context_loading")
        except Exception as exc:
            _record_error(errors, "asl_context_loading", exc)
            warnings.append(
                f"Optional ASL context TSV could not be loaded; proceeding without context: {exc}"
            )
    else:
        warnings.append(
            "No ASL context TSV provided; paired ASL difference metrics will be unavailable."
        )

    # Step 4: Optional JSON metadata loading & structural validation
    metadata: dict[str, Any] | None = None
    if metadata_json_path is not None:
        try:
            metadata = load_json_metadata(metadata_json_path)
            nifti_num_volumes = int(data.shape[-1]) if data.ndim == 4 else None
            metadata_validation = validate_asl_metadata(
                metadata,
                asl_context=context_info,
                asl_nifti_path=nifti_path,
                asl_json_path=metadata_json_path,
                asl_context_path=asl_context_path,
                m0_nifti_path=m0_nifti_path,
                m0_json_path=m0_json_path,
                nifti_num_volumes=nifti_num_volumes,
            )
            warnings.extend(metadata_validation["warnings"])
            if not metadata_validation["is_structurally_valid"]:
                warnings.append(
                    "Metadata structural validation reported missing or invalid fields."
                )
            steps_completed.append("metadata_validation")
        except Exception as exc:
            _record_error(errors, "metadata_validation", exc)
            warnings.append(
                f"Optional metadata validation failed; proceeding without JSON metadata: {exc}"
            )
    else:
        warnings.append(
            "No ASL JSON metadata sidecar provided; metadata validation was skipped."
        )

    # Step 5: Quantitative QC report generation (Phase 4)
    try:
        qc_report = build_qc_report(
            data,
            context=context_info,
            m0_data=m0_data,
            mask=mask,
            metadata=metadata,
            source_label=Path(nifti_path).name,
            is_synthetic=is_synthetic,
        )
        warnings.extend(qc_report["warnings"])
        steps_completed.append("qc_report_generation")
    except Exception as exc:
        _record_error(errors, "qc_report_generation", exc)
        return _build_result(
            status="failed",
            steps_completed=steps_completed,
            input_summary=input_summary,
            metadata_validation=metadata_validation,
            qc_report=None,
            extracted_features=None,
            feature_interpretations={},
            warnings=warnings,
            errors=errors,
        )

    # Step 6: Feature extraction (Phase 5A)
    try:
        extracted_features = extract_qc_features(
            qc_report,
            sample_id=sample_id,
            subject_id=subject_id,
        )
        steps_completed.append("feature_extraction")
    except Exception as exc:
        _record_error(errors, "feature_extraction", exc)
        return _build_result(
            status="failed",
            steps_completed=steps_completed,
            input_summary=input_summary,
            metadata_validation=metadata_validation,
            qc_report=qc_report,
            extracted_features=None,
            feature_interpretations={},
            warnings=warnings,
            errors=errors,
        )

    # Step 7: Feature interpretation metadata lookup (Phase 6)
    for feature_name in extracted_features["features"]:
        feature_interpretations[feature_name] = get_feature_interpretation(feature_name)
    steps_completed.append("feature_interpretation_lookup")

    status = (
        "completed_with_warnings"
        if warnings or errors or extracted_features["missing_feature_count"] > 0
        else "completed"
    )

    return _build_result(
        status=status,
        steps_completed=steps_completed,
        input_summary=input_summary,
        metadata_validation=metadata_validation,
        qc_report=qc_report,
        extracted_features=extracted_features,
        feature_interpretations=feature_interpretations,
        warnings=warnings,
        errors=errors,
    )
