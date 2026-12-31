"""Structural validation and reporting for BIDS-style ASL MRI metadata.

Phase 3 scope:
- Structural checks against the reference schema in :mod:`asl_metadata`.
- ASL context TSV consistency checks (volume labels, control/label balance,
  volume count, and M0Type consistency).
- File pairing checks between ASL NIfTI, JSON sidecar, context TSV, and M0 files.
- Structured JSON and human-readable text report generation.

IMPORTANT:
This module performs **structural validation only**. It does NOT perform
clinical validation, medical diagnosis, QC scoring, or assert scientific
correctness of any acquisition protocol.

Distinction of finding categories:
- Missing metadata   : Expected field is absent, ``None``, or empty.
- Invalid metadata   : Present value has wrong type, disallowed enum value, or
                       violates a structural consistency rule.
- Incomplete metadata: Recommended/optional fields are absent (logged as warnings,
                       NOT treated as structural errors).
- Unchecked fields   : Present fields outside our structural schema that cannot
                       be automatically evaluated by this phase.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aura_research.data_processing.asl_metadata import (
    ASL_PARAMETER_SCHEMA,
    BIDS_SPEC_VERSION,
    VALID_ASL_CONTEXT_TYPES,
    matches_expected_type,
    validate_json_object,
)

STRUCTURAL_DISCLAIMER = (
    "Structural validation only; a passing result does NOT guarantee scientific, "
    "acquisition-protocol, or clinical correctness."
)


def _is_empty_value(value: Any) -> bool:
    """Return True if a value is ``None``, blank string, or empty list/dict."""
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    if isinstance(value, (list, dict)) and len(value) == 0:
        return True
    return False


def _strip_bids_suffix(path: Path, suffixes: tuple[str, ...]) -> str:
    """Remove the first matching trailing suffix to compare BIDS base stems."""
    name = path.name
    lower_name = name.lower()
    for suffix in suffixes:
        if lower_name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def validate_asl_context(
    context_info: dict[str, Any],
    expected_num_volumes: int | None = None,
    expected_pairs: int | None = None,
    m0_type: str | None = None,
) -> dict[str, Any]:
    """Validate structural consistency of a parsed ``*_aslcontext.tsv`` summary."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(context_info, dict):
        raise TypeError(
            f"Expected context_info dictionary, got {type(context_info).__name__}."
        )

    if not context_info.get("has_volume_type_column"):
        errors.append("Missing required 'volume_type' column in aslcontext.tsv.")

    volume_types = context_info.get("volume_types", [])
    num_volumes = int(context_info.get("num_volumes", len(volume_types)))
    counts = context_info.get("value_counts", {})
    unknown_labels = context_info.get("unknown_volume_types", [])

    if num_volumes == 0:
        errors.append("aslcontext.tsv contains no volume rows.")

    if unknown_labels:
        errors.append(
            f"Unrecognized volume_type labels: {unknown_labels}. "
            f"Expected values from {list(VALID_ASL_CONTEXT_TYPES)}."
        )

    n_control = int(counts.get("control", 0))
    n_label = int(counts.get("label", 0))
    n_m0 = int(counts.get("m0scan", 0))

    if (n_control > 0 or n_label > 0) and n_control != n_label:
        errors.append(
            f"Unbalanced control/label counts: control={n_control}, label={n_label}."
        )

    if expected_num_volumes is not None and num_volumes != expected_num_volumes:
        errors.append(
            f"Context row count ({num_volumes}) does not match NIfTI volume count "
            f"({expected_num_volumes})."
        )

    if expected_pairs is not None and (n_control > 0 or n_label > 0):
        if n_control != expected_pairs or n_label != expected_pairs:
            errors.append(
                f"TotalAcquiredPairs ({expected_pairs}) does not match context counts "
                f"(control={n_control}, label={n_label})."
            )

    if m0_type == "Included" and n_m0 == 0:
        errors.append(
            "M0Type is 'Included', but no 'm0scan' entry was found in aslcontext.tsv."
        )
    elif m0_type == "Separate" and n_m0 > 0:
        warnings.append(
            "M0Type is 'Separate', yet 'm0scan' entries also appear in aslcontext.tsv."
        )

    return {
        "is_valid": len(errors) == 0,
        "num_volumes": num_volumes,
        "value_counts": dict(counts),
        "errors": errors,
        "warnings": warnings,
    }


def check_bids_file_pairing(
    asl_nifti: str | Path | None = None,
    asl_json: str | Path | None = None,
    asl_context: str | Path | None = None,
    m0_nifti: str | Path | None = None,
    m0_json: str | Path | None = None,
    m0_type: str | None = None,
) -> dict[str, Any]:
    """Check existence and base-name pairing of BIDS ASL sidecar and image files."""
    errors: list[str] = []
    warnings: list[str] = []
    checked_files: dict[str, bool] = {}

    def _record_file(label: str, path_like: str | Path | None) -> Path | None:
        if path_like is None:
            return None
        path = Path(path_like)
        exists = path.exists() and path.is_file()
        checked_files[label] = exists
        if not exists:
            errors.append(f"Expected {label} file not found: {path}")
        return path

    p_asl_nii = _record_file("asl_nifti", asl_nifti)
    p_asl_json = _record_file("asl_json", asl_json)
    p_asl_tsv = _record_file("asl_context", asl_context)
    p_m0_nii = _record_file("m0_nifti", m0_nifti)
    p_m0_json = _record_file("m0_json", m0_json)

    # Compare base entity stems across ASL files (e.g. "sub-01")
    asl_stems: dict[str, str] = {}
    if p_asl_nii is not None:
        asl_stems["asl_nifti"] = _strip_bids_suffix(
            p_asl_nii, ("_asl.nii.gz", "_asl.nii", ".nii.gz", ".nii")
        )
    if p_asl_json is not None:
        asl_stems["asl_json"] = _strip_bids_suffix(
            p_asl_json, ("_asl.json", ".json")
        )
    if p_asl_tsv is not None:
        asl_stems["asl_context"] = _strip_bids_suffix(
            p_asl_tsv, ("_aslcontext.tsv", ".tsv")
        )

    if len(set(asl_stems.values())) > 1:
        errors.append(f"ASL file base names do not match: {asl_stems}")

    if p_asl_nii is not None and p_asl_json is None:
        errors.append("ASL NIfTI file provided without a paired JSON sidecar.")
    if p_asl_json is not None and p_asl_nii is None:
        warnings.append("ASL JSON sidecar provided without a paired NIfTI file.")

    # Separate M0 pairing rules
    if m0_type == "Separate":
        if p_m0_nii is None:
            errors.append("M0Type is 'Separate', but no m0scan NIfTI path was provided.")
        if p_m0_json is None:
            warnings.append("M0Type is 'Separate', and no m0scan JSON sidecar was provided.")

    if p_m0_nii is not None and p_m0_json is not None:
        m0_nii_stem = _strip_bids_suffix(
            p_m0_nii, ("_m0scan.nii.gz", "_m0scan.nii", ".nii.gz", ".nii")
        )
        m0_json_stem = _strip_bids_suffix(p_m0_json, ("_m0scan.json", ".json"))
        if m0_nii_stem != m0_json_stem:
            errors.append(
                f"M0 file base names do not match: "
                f"m0_nifti='{m0_nii_stem}', m0_json='{m0_json_stem}'."
            )

    return {
        "is_valid": len(errors) == 0,
        "checked_files": checked_files,
        "errors": errors,
        "warnings": warnings,
    }


def validate_asl_metadata(
    metadata: dict[str, Any],
    asl_context: dict[str, Any] | None = None,
    asl_nifti_path: str | Path | None = None,
    asl_json_path: str | Path | None = None,
    asl_context_path: str | Path | None = None,
    m0_nifti_path: str | Path | None = None,
    m0_json_path: str | Path | None = None,
    nifti_num_volumes: int | None = None,
) -> dict[str, Any]:
    """Run structural validation on parsed ASL JSON metadata and optional sidecars.

    Clearly separates ``validated_fields``, ``missing_fields``, ``invalid_fields``,
    ``unchecked_fields``, and ``warnings``. Missing optional or recommended fields
    are reported as warnings rather than errors.
    """
    validate_json_object(metadata)

    validated_fields: list[str] = []
    missing_fields: list[str] = []
    invalid_fields: dict[str, str] = {}
    unchecked_fields: list[str] = sorted(
        key for key in metadata if key not in ASL_PARAMETER_SCHEMA
    )
    warnings: list[str] = []

    asl_type = metadata.get("ArterialSpinLabelingType")
    m0_type = metadata.get("M0Type")

    for field_name, spec in ASL_PARAMETER_SCHEMA.items():
        requirement = spec["requirement"]
        is_conditionally_required = (
            (field_name == "LabelingDuration" and asl_type in ("CASL", "PCASL"))
            or (field_name == "M0Estimate" and m0_type == "Estimate")
        )
        is_mandatory = requirement == "required" or is_conditionally_required

        if field_name not in metadata or _is_empty_value(metadata[field_name]):
            if is_mandatory:
                missing_fields.append(field_name)
            elif requirement == "recommended":
                warnings.append(
                    f"Recommended field '{field_name}' is missing (incomplete metadata)."
                )
            continue

        value = metadata[field_name]
        expected_types = spec["expected_types"]
        if not matches_expected_type(value, expected_types):
            invalid_fields[field_name] = (
                f"Expected type {list(expected_types)}, got {type(value).__name__} "
                f"(value={value!r})."
            )
            continue

        allowed_values = spec["allowed_values"]
        if allowed_values is not None and value not in allowed_values:
            invalid_fields[field_name] = (
                f"Value {value!r} is not in allowed BIDS values {list(allowed_values)}."
            )
            continue

        validated_fields.append(field_name)

    if unchecked_fields:
        warnings.append(
            f"{len(unchecked_fields)} extra field(s) are not covered by the Phase 3 "
            "structural schema and were left unchecked."
        )

    context_check: dict[str, Any] | None = None
    if asl_context is not None:
        raw_pairs = metadata.get("TotalAcquiredPairs")
        expected_pairs = (
            raw_pairs
            if isinstance(raw_pairs, int) and not isinstance(raw_pairs, bool)
            else None
        )
        context_check = validate_asl_context(
            asl_context,
            expected_num_volumes=nifti_num_volumes,
            expected_pairs=expected_pairs,
            m0_type=m0_type if isinstance(m0_type, str) else None,
        )
        warnings.extend(context_check["warnings"])

    pairing_check: dict[str, Any] | None = None
    if any(
        item is not None
        for item in (asl_nifti_path, asl_json_path, asl_context_path, m0_nifti_path, m0_json_path)
    ):
        pairing_check = check_bids_file_pairing(
            asl_nifti=asl_nifti_path,
            asl_json=asl_json_path,
            asl_context=asl_context_path,
            m0_nifti=m0_nifti_path,
            m0_json=m0_json_path,
            m0_type=m0_type if isinstance(m0_type, str) else None,
        )
        warnings.extend(pairing_check["warnings"])

    context_ok = True if context_check is None else context_check["is_valid"]
    pairing_ok = True if pairing_check is None else pairing_check["is_valid"]
    is_structurally_valid = (
        len(missing_fields) == 0
        and len(invalid_fields) == 0
        and context_ok
        and pairing_ok
    )

    return {
        "spec_version": BIDS_SPEC_VERSION,
        "disclaimer": STRUCTURAL_DISCLAIMER,
        "is_structurally_valid": is_structurally_valid,
        "validated_fields": sorted(validated_fields),
        "missing_fields": sorted(missing_fields),
        "invalid_fields": invalid_fields,
        "unchecked_fields": unchecked_fields,
        "warnings": warnings,
        "context_check": context_check,
        "pairing_check": pairing_check,
    }


def generate_json_report(
    validation_result: dict[str, Any],
    metadata_summary: dict[str, Any] | None = None,
) -> str:
    """Serialize a validation result (and optional metadata summary) as JSON text."""
    payload: dict[str, Any] = {
        "validation": validation_result,
    }
    if metadata_summary is not None:
        payload["metadata_summary"] = metadata_summary
    return json.dumps(payload, indent=2)


def generate_text_report(
    validation_result: dict[str, Any],
    metadata_summary: dict[str, Any] | None = None,
) -> str:
    """Format a validation result into a beginner-friendly human-readable report."""
    status = (
        "PASS (structurally valid)"
        if validation_result["is_structurally_valid"]
        else "FAIL (structural issues found)"
    )

    lines = [
        "ASL Metadata Structural Validation Report",
        "=========================================",
        f"Specification  : {validation_result['spec_version']}",
        f"Overall status : {status}",
        f"Notice         : {validation_result['disclaimer']}",
    ]

    if metadata_summary is not None and metadata_summary.get("source_path"):
        lines.append(f"Source file    : {metadata_summary['source_path']}")

    lines.append("")
    lines.append(f"Validated fields ({len(validation_result['validated_fields'])}):")
    lines.extend(
        f"  - {name}" for name in validation_result["validated_fields"]
    ) if validation_result["validated_fields"] else lines.append("  (none)")

    lines.append("")
    lines.append(f"Missing required fields ({len(validation_result['missing_fields'])}):")
    lines.extend(
        f"  - {name}" for name in validation_result["missing_fields"]
    ) if validation_result["missing_fields"] else lines.append("  (none)")

    lines.append("")
    lines.append(f"Invalid fields ({len(validation_result['invalid_fields'])}):")
    if validation_result["invalid_fields"]:
        for name, reason in validation_result["invalid_fields"].items():
            lines.append(f"  - {name}: {reason}")
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append(f"Unchecked fields ({len(validation_result['unchecked_fields'])}):")
    lines.extend(
        f"  - {name}" for name in validation_result["unchecked_fields"]
    ) if validation_result["unchecked_fields"] else lines.append("  (none)")

    if validation_result.get("context_check") is not None:
        ctx = validation_result["context_check"]
        lines.append("")
        lines.append(
            f"ASL context check: {'PASS' if ctx['is_valid'] else 'FAIL'} "
            f"(volumes={ctx['num_volumes']}, counts={ctx['value_counts']})"
        )
        for err in ctx["errors"]:
            lines.append(f"  - ERROR: {err}")

    if validation_result.get("pairing_check") is not None:
        pair = validation_result["pairing_check"]
        lines.append("")
        lines.append(
            f"File pairing check: {'PASS' if pair['is_valid'] else 'FAIL'}"
        )
        for err in pair["errors"]:
            lines.append(f"  - ERROR: {err}")

    lines.append("")
    lines.append(f"Warnings ({len(validation_result['warnings'])}):")
    lines.extend(
        f"  - {warning}" for warning in validation_result["warnings"]
    ) if validation_result["warnings"] else lines.append("  (none)")

    return "\n".join(lines)
