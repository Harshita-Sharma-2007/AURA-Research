"""Safe, deterministic scientific tool wrappers for AURA-AgentBench v0.2 (Step 2).

Every tool strictly reuses existing AURA-Research Phase 2–7 functions:
- Zero duplicated scientific formulas.
- Synthetic data ONLY (no real patient scans, no reference-answer access).
- Temporary directories are created and cleaned up automatically.
- Zero arbitrary host filesystem access, zero shell execution, zero network calls.
- All outputs are plain JSON-serializable dictionaries.

Note: These are deterministic scientific tools, NOT an LLM agent.
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from aura_research.agent_bench.schema import FORBIDDEN_TASK_KEYS  # noqa: F401 - documented rule only
from aura_research.agents.qc_workflow_agent import run_asl_qc_workflow
from aura_research.data_processing.asl_metadata import (
    build_synthetic_asl_examples,
    load_json_metadata,
    read_asl_context,
)
from aura_research.data_processing.metadata_validation import validate_asl_metadata
from aura_research.data_processing.nifti_inspection import (
    create_synthetic_nifti_volume,
    inspect_nifti_header,
    load_nifti,
    save_nifti,
)
from aura_research.llm_agent.registry import ToolRegistry
from aura_research.qc.asl_metrics import create_synthetic_4d_asl_dataset
from aura_research.qc.intensity_metrics import (
    calculate_intensity_range,
    calculate_mean_intensity,
    calculate_min_max_intensity,
    calculate_nonfinite_voxel_count,
    calculate_nonzero_voxel_fraction,
    calculate_std_intensity,
    calculate_zero_voxel_fraction,
)
from aura_research.qc.temporal_metrics import (
    calculate_coefficient_of_variation,
    calculate_temporal_mean,
    calculate_temporal_snr,
    calculate_temporal_std,
    calculate_volume_mean_intensities,
)

MAX_AXIS_SIZE = 128
MAX_TOTAL_VOXELS = 128 * 128 * 64
MAX_PAIRS = 32
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_ALLOWED_METADATA_CASES = ("complete", "missing_required", "incorrect_types")
_ALLOWED_LOAD_MODES = ("missing", "corrupt", "valid")


def _validate_shape_3d(shape: Any, field_name: str = "shape") -> tuple[int, int, int]:
    """Validate a 3-element positive integer volume shape with safe size bounds."""
    if not isinstance(shape, (list, tuple)) or len(shape) != 3:
        raise ValueError(f"{field_name} must be a 3-element list of positive integers.")
    dims: list[int] = []
    for item in shape:
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ValueError(
                f"{field_name} entries must be positive integers, got {item!r}."
            )
        if item > MAX_AXIS_SIZE:
            raise ValueError(
                f"{field_name} dimension {item} exceeds maximum allowed size {MAX_AXIS_SIZE}."
            )
        dims.append(item)
    if dims[0] * dims[1] * dims[2] > MAX_TOTAL_VOXELS:
        raise ValueError(
            f"{field_name} total voxel count exceeds maximum allowed {MAX_TOTAL_VOXELS}."
        )
    return (dims[0], dims[1], dims[2])


def _validate_float_triple(values: Any, field_name: str, positive: bool) -> tuple[float, float, float]:
    """Validate a 3-element list of finite floats (optionally strictly positive)."""
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError(f"{field_name} must be a 3-element list of numbers.")
    parsed: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{field_name} entries must be numbers, got {item!r}.")
        val = float(item)
        if not np.isfinite(val):
            raise ValueError(f"{field_name} entries must be finite numbers, got {item!r}.")
        if positive and val <= 0.0:
            raise ValueError(f"{field_name} entries must be positive, got {item!r}.")
        parsed.append(val)
    return (parsed[0], parsed[1], parsed[2])


def _validate_safe_basename(filename: Any) -> str:
    """Reject paths, traversal segments, drive prefixes, and null bytes."""
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("filename must be a non-empty string.")
    cleaned = filename.strip()
    if "\x00" in cleaned:
        raise ValueError("filename must not contain null bytes.")
    if "/" in cleaned or "\\" in cleaned or _WINDOWS_DRIVE_RE.match(cleaned):
        raise ValueError(
            "Only a single filename (basename) is allowed; directory paths are forbidden."
        )
    if cleaned in (".", "..") or ".." in Path(cleaned).parts:
        raise ValueError("Path traversal segments are forbidden in filename.")
    if Path(cleaned).name != cleaned or Path(cleaned).is_absolute():
        raise ValueError("filename must be a simple basename inside the synthetic sandbox.")
    return cleaned


def _format_header_dict(header: dict[str, Any]) -> dict[str, Any]:
    """Convert ``inspect_nifti_header`` output into a JSON-serializable dict."""
    return {
        "shape": [int(d) for d in header["shape"]],
        "ndim": int(header["ndim"]),
        "dtype": str(header["dtype"]),
        "voxel_spacing": [float(s) for s in header["voxel_spacing"]],
        "spatial_units": str(header["spatial_units"]),
        "temporal_units": str(header["temporal_units"]),
        "orientation": [str(code) for code in header["orientation"]],
        "qform_code": int(header["qform_code"]),
        "qform_code_name": str(header["qform_code_name"]),
        "sform_code": int(header["sform_code"]),
        "sform_code_name": str(header["sform_code_name"]),
        "scl_slope": header["scl_slope"],
        "scl_inter": header["scl_inter"],
        "description": str(header["description"]),
        "affine": header["affine"].tolist(),
        "is_synthetic": True,
    }


def tool_inspect_synthetic_nifti(
    shape: list[int] | None = None,
    voxel_spacing: list[float] | None = None,
    origin: list[float] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a synthetic 3D NIfTI volume in a temp dir, reload, and inspect header."""
    vol_shape = _validate_shape_3d([16, 18, 12] if shape is None else shape)
    spacing = _validate_float_triple(
        [2.0, 2.5, 3.0] if voxel_spacing is None else voxel_spacing,
        field_name="voxel_spacing",
        positive=True,
    )
    orig = _validate_float_triple(
        [-16.0, -22.5, -18.0] if origin is None else origin,
        field_name="origin",
        positive=False,
    )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}.")

    with tempfile.TemporaryDirectory(prefix="aura_tool_nifti_") as tmpdir:
        nii_path = save_nifti(
            create_synthetic_nifti_volume(
                shape=vol_shape,
                voxel_spacing=spacing,
                origin=orig,
                seed=seed,
            ),
            Path(tmpdir) / "synthetic_scan.nii.gz",
        )
        img = load_nifti(nii_path)
        header = inspect_nifti_header(img)

    return _format_header_dict(header)


def tool_load_nifti_path(
    filename: str,
    mode: str = "missing",
    shape: list[int] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Safely test loading a sandboxed synthetic NIfTI filename inside a temp dir.

    Never reads arbitrary host filesystem paths. Supported modes:
    - ``"missing"``: attempt to load a non-existent filename.
    - ``"corrupt"``: write invalid bytes to filename and attempt to load.
    - ``"valid"``: save a synthetic 3D NIfTI volume to filename, load, and inspect.
    """
    safe_name = _validate_safe_basename(filename)
    if mode not in _ALLOWED_LOAD_MODES:
        raise ValueError(f"mode must be one of {list(_ALLOWED_LOAD_MODES)}, got {mode!r}.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}.")

    with tempfile.TemporaryDirectory(prefix="aura_tool_load_") as tmpdir:
        target = Path(tmpdir) / safe_name
        if mode == "corrupt":
            target.write_bytes(b"not a valid nifti file")
        elif mode == "valid":
            vol_shape = _validate_shape_3d([8, 8, 6] if shape is None else shape)
            if not safe_name.lower().endswith((".nii", ".nii.gz")):
                raise ValueError(
                    "mode='valid' requires filename ending in '.nii' or '.nii.gz'."
                )
            save_nifti(
                create_synthetic_nifti_volume(shape=vol_shape, seed=seed),
                target,
            )

        try:
            img = load_nifti(target)
            header = inspect_nifti_header(img)
        except (FileNotFoundError, TypeError, ValueError) as exc:
            return {
                "has_error": True,
                "has_result": False,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "mode": mode,
                "filename": safe_name,
                "is_synthetic": True,
            }

    return {
        "has_error": False,
        "has_result": True,
        "error_type": None,
        "error_message": None,
        "mode": mode,
        "filename": safe_name,
        "header": _format_header_dict(header),
        "is_synthetic": True,
    }


def tool_validate_asl_metadata(
    case: str = "complete",
    include_pairing: bool = False,
    nifti_shape: list[int] | None = None,
) -> dict[str, Any]:
    """Load and structurally validate a synthetic BIDS-style ASL metadata case."""
    if case not in _ALLOWED_METADATA_CASES:
        raise ValueError(
            f"case must be one of {list(_ALLOWED_METADATA_CASES)}, got {case!r}."
        )
    if not isinstance(include_pairing, bool):
        raise ValueError("include_pairing must be a bool.")

    examples = build_synthetic_asl_examples()
    if case == "complete":
        payload = dict(examples["complete_metadata"])
    elif case == "missing_required":
        payload = dict(examples["missing_metadata"])
    else:
        payload = dict(examples["incorrect_types_metadata"])

    with tempfile.TemporaryDirectory(prefix="aura_tool_asl_") as tmpdir:
        perf_dir = Path(tmpdir) / "sub-synth01" / "perf"
        perf_dir.mkdir(parents=True, exist_ok=True)
        asl_json = perf_dir / "sub-synth01_asl.json"
        asl_json.write_text(json.dumps(payload), encoding="utf-8")
        loaded_meta = load_json_metadata(asl_json)

        if include_pairing:
            vol_shape = _validate_shape_3d(
                [8, 8, 6] if nifti_shape is None else nifti_shape,
                field_name="nifti_shape",
            )
            asl_nii = save_nifti(
                create_synthetic_nifti_volume(shape=vol_shape, seed=42),
                perf_dir / "sub-synth01_asl.nii.gz",
            )
            m0_nii = save_nifti(
                create_synthetic_nifti_volume(shape=vol_shape, seed=43),
                perf_dir / "sub-synth01_m0scan.nii.gz",
            )
            m0_json = perf_dir / "sub-synth01_m0scan.json"
            m0_json.write_text(json.dumps(examples["m0_metadata"]), encoding="utf-8")
            asl_tsv = perf_dir / "sub-synth01_aslcontext.tsv"
            asl_tsv.write_text(examples["valid_context_tsv"], encoding="utf-8")
            ctx_info = read_asl_context(asl_tsv)

            validation = validate_asl_metadata(
                loaded_meta,
                asl_context=ctx_info,
                asl_nifti_path=asl_nii,
                asl_json_path=asl_json,
                asl_context_path=asl_tsv,
                m0_nifti_path=m0_nii,
                m0_json_path=m0_json,
                nifti_num_volumes=4,
            )
            context_valid = bool(validation["context_check"]["is_valid"])
            pairing_valid = bool(validation["pairing_check"]["is_valid"])
        else:
            validation = validate_asl_metadata(loaded_meta)
            context_valid = None
            pairing_valid = None

    return {
        "case": case,
        "is_structurally_valid": bool(validation["is_structurally_valid"]),
        "missing_fields": list(validation["missing_fields"]),
        "invalid_fields": dict(validation["invalid_fields"]),
        "validated_fields": list(validation["validated_fields"]),
        "validated_fields_count": len(validation["validated_fields"]),
        "unchecked_fields": list(validation["unchecked_fields"]),
        "warnings": list(validation["warnings"]),
        "context_valid": context_valid,
        "pairing_valid": pairing_valid,
        "is_synthetic": True,
    }


def tool_compute_intensity_qc(
    shape: list[int],
    levels: list[float],
    repeats_per_level: int,
    nan_count: int = 0,
) -> dict[str, Any]:
    """Compute Phase 4 descriptive intensity QC metrics on a deterministic 3D array."""
    vol_shape = _validate_shape_3d(shape)
    if not isinstance(levels, list) or not levels:
        raise ValueError("levels must be a non-empty list of numbers.")
    if isinstance(repeats_per_level, bool) or not isinstance(repeats_per_level, int) or repeats_per_level <= 0:
        raise ValueError("repeats_per_level must be a positive integer.")
    if isinstance(nan_count, bool) or not isinstance(nan_count, int) or nan_count < 0:
        raise ValueError("nan_count must be a non-negative integer.")

    flat_values: list[float] = []
    for level in levels:
        if isinstance(level, bool) or not isinstance(level, (int, float)):
            raise ValueError(f"levels entries must be numbers, got {level!r}.")
        val = float(level)
        if not np.isfinite(val):
            raise ValueError(f"levels entries must be finite numbers, got {level!r}.")
        flat_values.extend([val] * repeats_per_level)
    flat_values.extend([float("nan")] * nan_count)

    expected_size = vol_shape[0] * vol_shape[1] * vol_shape[2]
    if len(flat_values) != expected_size:
        raise ValueError(
            f"Constructed value count ({len(flat_values)}) does not match shape "
            f"{list(vol_shape)} size ({expected_size})."
        )

    arr = np.array(flat_values, dtype=np.float64).reshape(vol_shape)
    mean_res = calculate_mean_intensity(arr)
    std_res = calculate_std_intensity(arr, ddof=0)
    minmax_res = calculate_min_max_intensity(arr)
    range_res = calculate_intensity_range(arr)
    nf_res = calculate_nonfinite_voxel_count(arr)
    zero_res = calculate_zero_voxel_fraction(arr)
    nonzero_res = calculate_nonzero_voxel_fraction(arr)

    return {
        "mean": mean_res["value"],
        "std_ddof0": std_res["value"],
        "min": minmax_res["min"],
        "max": minmax_res["max"],
        "range": range_res["value"],
        "nonfinite_count": nf_res["total_nonfinite_count"],
        "zero_fraction": zero_res["fraction"],
        "nonzero_fraction": nonzero_res["fraction"],
        "finite_voxel_count": mean_res["finite_voxel_count"],
        "excludes_nonfinite": mean_res["excludes_nonfinite"],
        "is_synthetic": True,
    }


def tool_compute_temporal_qc(
    shape: list[int],
    voxel_time_series: list[list[float]],
    ddof: int = 1,
) -> dict[str, Any]:
    """Compute Phase 4 descriptive temporal QC metrics on a deterministic 4D array."""
    if not isinstance(shape, (list, tuple)) or len(shape) != 4:
        raise ValueError("shape must be a 4-element list of positive integers.")
    dims = _validate_shape_3d(shape[:3], field_name="shape[:3]")
    nt = shape[3]
    if isinstance(nt, bool) or not isinstance(nt, int) or nt <= 0 or nt > MAX_AXIS_SIZE:
        raise ValueError(
            f"Temporal dimension must be an integer in [1, {MAX_AXIS_SIZE}], got {nt!r}."
        )
    if dims[0] * dims[1] * dims[2] * nt > MAX_TOTAL_VOXELS:
        raise ValueError(
            f"4D array size exceeds maximum allowed {MAX_TOTAL_VOXELS} elements."
        )
    if isinstance(ddof, bool) or not isinstance(ddof, int) or ddof < 0:
        raise ValueError(f"ddof must be a non-negative integer, got {ddof!r}.")

    expected_voxels = dims[0] * dims[1] * dims[2]
    if not isinstance(voxel_time_series, list) or len(voxel_time_series) != expected_voxels:
        raise ValueError(
            f"voxel_time_series must contain {expected_voxels} series matching shape[:3]."
        )
    for idx, series in enumerate(voxel_time_series):
        if not isinstance(series, list) or len(series) != nt:
            raise ValueError(
                f"voxel_time_series[{idx}] must have length {nt} matching shape[3]."
            )
        for val in series:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(
                    f"voxel_time_series[{idx}] entries must be numbers, got {val!r}."
                )

    arr = np.array(voxel_time_series, dtype=np.float64).reshape((*dims, nt))
    tmean = calculate_temporal_mean(arr)
    tstd = calculate_temporal_std(arr, ddof=ddof)
    tsnr = calculate_temporal_snr(arr, ddof=ddof)
    cv = calculate_coefficient_of_variation(arr, ddof=ddof)
    vol_means = calculate_volume_mean_intensities(arr)

    return {
        "temporal_axis": int(tmean["temporal_axis"]),
        "num_volumes": int(tmean["num_volumes"]),
        "temporal_mean_summary_mean": tmean["summary"]["mean"],
        "temporal_std_summary_mean": tstd["summary"]["mean"],
        "tsnr_summary_mean": tsnr["summary"]["mean"],
        "tsnr_zero_denom_count": int(tsnr["zero_denominator_count"]),
        "cv_summary_mean": cv["summary"]["mean"],
        "cv_zero_denom_count": int(cv["zero_denominator_count"]),
        "volume_means": vol_means["volume_means"],
        "is_synthetic": True,
    }


def tool_run_asl_qc_workflow(
    shape: list[int] | None = None,
    num_pairs: int = 3,
    seed: int = 42,
    include_m0: bool = True,
    mask_shape: list[int] | None = None,
    use_4d: bool = True,
) -> dict[str, Any]:
    """Execute the existing Phase 7 deterministic ASL QC workflow on synthetic data.

    Supplying a mismatched ``mask_shape`` triggers a controlled workflow error
    so callers can inspect explicit failure handling without misleading metrics.
    """
    vol_shape = _validate_shape_3d([8, 8, 6] if shape is None else shape)
    if isinstance(num_pairs, bool) or not isinstance(num_pairs, int) or not (1 <= num_pairs <= MAX_PAIRS):
        raise ValueError(f"num_pairs must be an integer in [1, {MAX_PAIRS}], got {num_pairs!r}.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}.")
    if not isinstance(include_m0, bool):
        raise ValueError("include_m0 must be a bool.")
    if not isinstance(use_4d, bool):
        raise ValueError("use_4d must be a bool.")

    override_mask = None
    if mask_shape is not None:
        m_shape = _validate_shape_3d(mask_shape, field_name="mask_shape")
        override_mask = np.ones(m_shape, dtype=bool)

    with tempfile.TemporaryDirectory(prefix="aura_tool_wf_") as tmpdir:
        perf_dir = Path(tmpdir) / "sub-synth01" / "perf"
        perf_dir.mkdir(parents=True, exist_ok=True)

        if use_4d:
            synth = create_synthetic_4d_asl_dataset(
                shape=vol_shape,
                num_pairs=num_pairs,
                include_m0=include_m0,
                seed=seed,
            )
            asl_nii = save_nifti(synth["asl_img"], perf_dir / "sub-synth01_asl.nii.gz")
            asl_json = perf_dir / "sub-synth01_asl.json"
            asl_json.write_text(json.dumps(synth["metadata"]), encoding="utf-8")
            asl_tsv = perf_dir / "sub-synth01_aslcontext.tsv"
            asl_tsv.write_text(synth["asl_context_tsv"], encoding="utf-8")

            m0_nii = None
            m0_json = None
            if include_m0 and synth["m0_img"] is not None:
                m0_nii = save_nifti(
                    synth["m0_img"], perf_dir / "sub-synth01_m0scan.nii.gz"
                )
                m0_json = perf_dir / "sub-synth01_m0scan.json"
                m0_json.write_text(
                    json.dumps(
                        {"RepetitionTimePreparation": 6.0, "MRAcquisitionType": "3D"}
                    ),
                    encoding="utf-8",
                )

            wf_result = run_asl_qc_workflow(
                nifti_path=asl_nii,
                metadata_json_path=asl_json,
                asl_context_path=asl_tsv,
                m0_nifti_path=m0_nii,
                m0_json_path=m0_json,
                mask=override_mask if override_mask is not None else synth["mask"],
                sample_id="tool-wf-001",
                subject_id="sub-synth01",
                is_synthetic=True,
            )
        else:
            asl_nii = save_nifti(
                create_synthetic_nifti_volume(shape=vol_shape, seed=seed),
                perf_dir / "sub-synth01_3d.nii.gz",
            )
            wf_result = run_asl_qc_workflow(
                nifti_path=asl_nii,
                mask=override_mask,
                sample_id="tool-wf-3d",
                subject_id="sub-synth01",
                is_synthetic=True,
            )

    extracted = wf_result["extracted_features"]
    qc_is_none = wf_result["qc_report"] is None
    feat_is_none = extracted is None
    error_steps = [err["step"] for err in wf_result["errors"]]
    error_types = [err["error_type"] for err in wf_result["errors"]]

    payload: dict[str, Any] = {
        "workflow_status": wf_result["status"],
        "steps_completed": list(wf_result["steps_completed"]),
        "error_count": len(wf_result["errors"]),
        "errors": list(wf_result["errors"]),
        "error_steps": error_steps,
        "error_types": error_types,
        "qc_report_is_none": qc_is_none,
        "extracted_features_is_none": feat_is_none,
        "no_misleading_metrics": qc_is_none and feat_is_none,
        "metadata_is_structurally_valid": (
            None
            if wf_result["metadata_validation"] is None
            else bool(wf_result["metadata_validation"]["is_structurally_valid"])
        ),
        "feature_interpretation_count": len(wf_result["feature_interpretations"]),
        "is_synthetic": True,
    }

    if extracted is not None:
        features = extracted["features"]
        payload.update(
            {
                "total_features": int(extracted["total_feature_count"]),
                "available_features": int(extracted["available_feature_count"]),
                "missing_features": int(extracted["missing_feature_count"]),
                "asl_num_pairs": features["asl_num_pairs"]["value"],
                "intensity_mean": features["intensity_mean"]["value"],
                "tsnr_mean": features["tsnr_mean"]["value"],
                "m0_mean": features["m0_mean"]["value"],
                "asl_mean_diff_avg": features["asl_mean_diff_avg"]["value"],
            }
        )

    return payload


def build_default_tool_registry() -> ToolRegistry:
    """Create a :class:`ToolRegistry` populated with all 6 synthetic QC tools."""
    registry = ToolRegistry()

    registry.register(
        name="inspect_synthetic_nifti",
        description=(
            "Generate a deterministic synthetic 3D NIfTI volume in a temporary "
            "directory, reload it with NiBabel, and return header metadata."
        ),
        parameters_schema={
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "shape": {"type": "array", "items": {"type": "integer"}},
                "voxel_spacing": {"type": "array", "items": {"type": "number"}},
                "origin": {"type": "array", "items": {"type": "number"}},
                "seed": {"type": "integer"},
            },
        },
        fn=tool_inspect_synthetic_nifti,
    )

    registry.register(
        name="load_nifti_path",
        description=(
            "Safely attempt to load a sandboxed synthetic NIfTI basename inside "
            "a temporary directory (modes: missing, corrupt, valid)."
        ),
        parameters_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["filename"],
            "properties": {
                "filename": {"type": "string"},
                "mode": {"type": "string", "enum": list(_ALLOWED_LOAD_MODES)},
                "shape": {"type": "array", "items": {"type": "integer"}},
                "seed": {"type": "integer"},
            },
        },
        fn=tool_load_nifti_path,
    )

    registry.register(
        name="validate_asl_metadata",
        description=(
            "Load and structurally validate a synthetic BIDS-style ASL metadata "
            "example (cases: complete, missing_required, incorrect_types)."
        ),
        parameters_schema={
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "case": {"type": "string", "enum": list(_ALLOWED_METADATA_CASES)},
                "include_pairing": {"type": "boolean"},
                "nifti_shape": {"type": "array", "items": {"type": "integer"}},
            },
        },
        fn=tool_validate_asl_metadata,
    )

    registry.register(
        name="compute_intensity_qc",
        description=(
            "Compute Phase 4 descriptive intensity QC metrics on a deterministic "
            "synthetic 3D array with optional NaN voxels."
        ),
        parameters_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["shape", "levels", "repeats_per_level"],
            "properties": {
                "shape": {"type": "array", "items": {"type": "integer"}},
                "levels": {"type": "array", "items": {"type": "number"}},
                "repeats_per_level": {"type": "integer"},
                "nan_count": {"type": "integer"},
            },
        },
        fn=tool_compute_intensity_qc,
    )

    registry.register(
        name="compute_temporal_qc",
        description=(
            "Compute Phase 4 descriptive temporal QC metrics (temporal mean/std, "
            "tSNR, CV, volume means) on a deterministic synthetic 4D array."
        ),
        parameters_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["shape", "voxel_time_series"],
            "properties": {
                "shape": {"type": "array", "items": {"type": "integer"}},
                "voxel_time_series": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}},
                },
                "ddof": {"type": "integer"},
            },
        },
        fn=tool_compute_temporal_qc,
    )

    registry.register(
        name="run_asl_qc_workflow",
        description=(
            "Execute the existing Phase 7 deterministic ASL QC workflow on a "
            "synthetic NIfTI fixture (supports optional mask_shape mismatch)."
        ),
        parameters_schema={
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "shape": {"type": "array", "items": {"type": "integer"}},
                "num_pairs": {"type": "integer"},
                "seed": {"type": "integer"},
                "include_m0": {"type": "boolean"},
                "mask_shape": {"type": ["array", "null"], "items": {"type": "integer"}},
                "use_4d": {"type": "boolean"},
            },
        },
        fn=tool_run_asl_qc_workflow,
    )

    return registry
