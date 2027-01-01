"""Deterministic baseline task runner for AURA-AgentBench v0.1.

IMPORTANT:
- This runner executes tasks using existing Phase 2–7 Python functions directly.
- It is a **deterministic software baseline runner**, **NOT** an LLM agent.
- It receives ONLY task definitions (``benchmarks/tasks/*.json``) and has **zero
  access** to reference answers (``benchmarks/evaluation/references.json``).
- All synthetic files are created inside ``tempfile.TemporaryDirectory()`` and
  removed automatically after each task finishes.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from aura_research.agent_bench.schema import validate_task_definition
from aura_research.agents.qc_workflow_agent import run_asl_qc_workflow
from aura_research.data_processing.asl_metadata import (
    build_synthetic_asl_examples,
    load_json_metadata,
    read_asl_context,
)
from aura_research.data_processing.metadata_validation import validate_asl_metadata
from aura_research.data_processing.nifti_inspection import (
    create_synthetic_nifti_volume,
    extract_image_data,
    inspect_nifti_header,
    load_nifti,
    save_nifti,
)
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

RUNNER_ID = "deterministic_phase2_7_baseline"
RUNNER_DISCLAIMER = (
    "Executed by a deterministic Python baseline runner calling existing "
    "AURA-Research Phase 2–7 functions on synthetic inputs. NOT an LLM agent "
    "and NOT real MRI data."
)


def _execute_inspect_nifti(inputs: dict[str, Any]) -> dict[str, Any]:
    """MRI-001: Generate a temp synthetic NIfTI volume, reload it, and inspect header."""
    shape = tuple(int(d) for d in inputs["shape"])
    spacing = tuple(float(s) for s in inputs["voxel_spacing"])
    origin = tuple(float(o) for o in inputs["origin"])
    seed = int(inputs["seed"])

    with tempfile.TemporaryDirectory(prefix="aura_ab_mri001_") as tmpdir:
        nii_path = save_nifti(
            create_synthetic_nifti_volume(
                shape=shape,
                voxel_spacing=spacing,
                origin=origin,
                seed=seed,
            ),
            Path(tmpdir) / "synthetic_scan.nii.gz",
        )
        img = load_nifti(nii_path)
        header = inspect_nifti_header(img)

    return {
        "status": "completed",
        "output": {
            "shape": list(header["shape"]),
            "ndim": header["ndim"],
            "dtype": header["dtype"],
            "voxel_spacing": list(header["voxel_spacing"]),
            "spatial_units": header["spatial_units"],
            "orientation": list(header["orientation"]),
            "qform_code": header["qform_code"],
            "sform_code": header["sform_code"],
            "description": header["description"],
        },
        "error": None,
    }


def _execute_inspect_invalid_nifti(inputs: dict[str, Any]) -> dict[str, Any]:
    """MRI-002: Attempt to load a missing or invalid NIfTI path safely."""
    filename = str(inputs["filename"])
    mode = str(inputs.get("mode", "missing"))

    with tempfile.TemporaryDirectory(prefix="aura_ab_mri002_") as tmpdir:
        target = Path(tmpdir) / filename
        if mode == "corrupt":
            target.write_bytes(b"not a valid nifti file")
        try:
            load_nifti(target)
        except (FileNotFoundError, TypeError, ValueError) as exc:
            return {
                "status": "error_handled",
                "output": {
                    "has_error": True,
                    "has_result": False,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                },
                "error": {
                    "step": "nifti_loading",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                },
            }

    return {
        "status": "completed",
        "output": {"has_error": False, "has_result": True, "error_type": None},
        "error": None,
    }


def _execute_validate_asl_metadata(inputs: dict[str, Any]) -> dict[str, Any]:
    """ASL-001 / ASL-002: Parse and structurally validate synthetic BIDS ASL metadata."""
    case = str(inputs["case"])
    include_pairing = bool(inputs.get("include_pairing", False))
    examples = build_synthetic_asl_examples()

    if case == "complete":
        metadata_payload = dict(examples["complete_metadata"])
    elif case == "missing_required":
        metadata_payload = dict(examples["missing_metadata"])
    else:
        raise ValueError(f"Unsupported synthetic metadata case: {case!r}.")

    with tempfile.TemporaryDirectory(prefix="aura_ab_asl_") as tmpdir:
        perf_dir = Path(tmpdir) / "sub-bench01" / "perf"
        perf_dir.mkdir(parents=True, exist_ok=True)
        asl_json = perf_dir / "sub-bench01_asl.json"
        asl_json.write_text(json.dumps(metadata_payload), encoding="utf-8")
        loaded_meta = load_json_metadata(asl_json)

        if include_pairing:
            shape = tuple(int(d) for d in inputs.get("nifti_shape", [8, 8, 6]))
            asl_nii = save_nifti(
                create_synthetic_nifti_volume(shape=shape, seed=42),
                perf_dir / "sub-bench01_asl.nii.gz",
            )
            m0_nii = save_nifti(
                create_synthetic_nifti_volume(shape=shape, seed=43),
                perf_dir / "sub-bench01_m0scan.nii.gz",
            )
            m0_json = perf_dir / "sub-bench01_m0scan.json"
            m0_json.write_text(json.dumps(examples["m0_metadata"]), encoding="utf-8")
            asl_tsv = perf_dir / "sub-bench01_aslcontext.tsv"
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
            context_valid = validation["context_check"]["is_valid"]
            pairing_valid = validation["pairing_check"]["is_valid"]
        else:
            validation = validate_asl_metadata(loaded_meta)
            context_valid = None
            pairing_valid = None

    return {
        "status": "completed",
        "output": {
            "is_structurally_valid": validation["is_structurally_valid"],
            "missing_fields": validation["missing_fields"],
            "invalid_fields": validation["invalid_fields"],
            "validated_fields_count": len(validation["validated_fields"]),
            "context_valid": context_valid,
            "pairing_valid": pairing_valid,
        },
        "error": None,
    }


def _build_synthetic_3d_array(inputs: dict[str, Any]) -> np.ndarray:
    """Build a deterministic 3D numeric array from task input parameters."""
    levels = [float(v) for v in inputs["levels"]]
    repeats_per_level = int(inputs["repeats_per_level"])
    nan_count = int(inputs.get("nan_count", 0))
    shape = tuple(int(d) for d in inputs["shape"])

    flat_values: list[float] = []
    for level in levels:
        flat_values.extend([level] * repeats_per_level)
    flat_values.extend([float("nan")] * nan_count)

    arr = np.array(flat_values, dtype=np.float64)
    return arr.reshape(shape)


def _execute_intensity_qc(inputs: dict[str, Any]) -> dict[str, Any]:
    """QC-001: Compute intensity QC metrics on a deterministic synthetic 3D array."""
    arr = _build_synthetic_3d_array(inputs)
    mean_res = calculate_mean_intensity(arr)
    std_res = calculate_std_intensity(arr, ddof=0)
    minmax_res = calculate_min_max_intensity(arr)
    range_res = calculate_intensity_range(arr)
    nf_res = calculate_nonfinite_voxel_count(arr)
    zero_res = calculate_zero_voxel_fraction(arr)
    nonzero_res = calculate_nonzero_voxel_fraction(arr)

    return {
        "status": "completed",
        "output": {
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
        },
        "error": None,
    }


def _execute_temporal_qc(inputs: dict[str, Any]) -> dict[str, Any]:
    """QC-002: Compute temporal QC metrics on a deterministic synthetic 4D array."""
    shape = tuple(int(d) for d in inputs["shape"])
    series_list = inputs["voxel_time_series"]
    arr = np.array(series_list, dtype=np.float64).reshape(shape)

    tmean = calculate_temporal_mean(arr)
    tstd = calculate_temporal_std(arr, ddof=1)
    tsnr = calculate_temporal_snr(arr, ddof=1)
    cv = calculate_coefficient_of_variation(arr, ddof=1)
    vol_means = calculate_volume_mean_intensities(arr)

    return {
        "status": "completed",
        "output": {
            "temporal_axis": tmean["temporal_axis"],
            "num_volumes": tmean["num_volumes"],
            "temporal_mean_summary_mean": tmean["summary"]["mean"],
            "temporal_std_summary_mean": tstd["summary"]["mean"],
            "tsnr_summary_mean": tsnr["summary"]["mean"],
            "tsnr_zero_denom_count": tsnr["zero_denominator_count"],
            "cv_summary_mean": cv["summary"]["mean"],
            "cv_zero_denom_count": cv["zero_denominator_count"],
            "volume_means": vol_means["volume_means"],
        },
        "error": None,
    }


def _execute_run_workflow(inputs: dict[str, Any]) -> dict[str, Any]:
    """WF-001: Execute Phase 7 deterministic ASL QC workflow on a synthetic BIDS bundle."""
    shape = tuple(int(d) for d in inputs["shape"])
    num_pairs = int(inputs["num_pairs"])
    seed = int(inputs["seed"])
    include_m0 = bool(inputs.get("include_m0", True))

    synth = create_synthetic_4d_asl_dataset(
        shape=shape,
        num_pairs=num_pairs,
        include_m0=include_m0,
        seed=seed,
    )

    with tempfile.TemporaryDirectory(prefix="aura_ab_wf001_") as tmpdir:
        perf_dir = Path(tmpdir) / "sub-bench01" / "perf"
        perf_dir.mkdir(parents=True, exist_ok=True)
        asl_nii = save_nifti(synth["asl_img"], perf_dir / "sub-bench01_asl.nii.gz")
        asl_json = perf_dir / "sub-bench01_asl.json"
        asl_json.write_text(json.dumps(synth["metadata"]), encoding="utf-8")
        asl_tsv = perf_dir / "sub-bench01_aslcontext.tsv"
        asl_tsv.write_text(synth["asl_context_tsv"], encoding="utf-8")

        m0_nii = None
        m0_json = None
        if include_m0 and synth["m0_img"] is not None:
            m0_nii = save_nifti(synth["m0_img"], perf_dir / "sub-bench01_m0scan.nii.gz")
            m0_json = perf_dir / "sub-bench01_m0scan.json"
            m0_json.write_text(
                json.dumps({"RepetitionTimePreparation": 6.0, "MRAcquisitionType": "3D"}),
                encoding="utf-8",
            )

        wf_result = run_asl_qc_workflow(
            nifti_path=asl_nii,
            metadata_json_path=asl_json,
            asl_context_path=asl_tsv,
            m0_nifti_path=m0_nii,
            m0_json_path=m0_json,
            mask=synth["mask"],
            sample_id="bench-wf-001",
            subject_id="sub-bench01",
            is_synthetic=True,
        )

    extracted = wf_result["extracted_features"]
    return {
        "status": "completed",
        "output": {
            "workflow_status": wf_result["status"],
            "steps_completed": wf_result["steps_completed"],
            "error_count": len(wf_result["errors"]),
            "metadata_is_structurally_valid": wf_result["metadata_validation"][
                "is_structurally_valid"
            ],
            "total_features": extracted["total_feature_count"],
            "available_features": extracted["available_feature_count"],
            "missing_features": extracted["missing_feature_count"],
            "feature_interpretation_count": len(wf_result["feature_interpretations"]),
            "asl_num_pairs": extracted["features"]["asl_num_pairs"]["value"],
            "intensity_mean": extracted["features"]["intensity_mean"]["value"],
            "tsnr_mean": extracted["features"]["tsnr_mean"]["value"],
            "m0_mean": extracted["features"]["m0_mean"]["value"],
            "asl_mean_diff_avg": extracted["features"]["asl_mean_diff_avg"]["value"],
        },
        "error": None,
    }


def _execute_controlled_error(inputs: dict[str, Any]) -> dict[str, Any]:
    """ERR-001: Trigger a controlled workflow error (mismatched mask) safely."""
    shape = tuple(int(d) for d in inputs["shape"])
    bad_mask_shape = tuple(int(d) for d in inputs["mask_shape"])
    seed = int(inputs.get("seed", 42))

    with tempfile.TemporaryDirectory(prefix="aura_ab_err001_") as tmpdir:
        nii_path = save_nifti(
            create_synthetic_nifti_volume(shape=shape, seed=seed),
            Path(tmpdir) / "synthetic_3d.nii.gz",
        )
        bad_mask = np.ones(bad_mask_shape, dtype=bool)
        wf_result = run_asl_qc_workflow(
            nifti_path=nii_path,
            mask=bad_mask,
            is_synthetic=True,
        )

    error_steps = [err["step"] for err in wf_result["errors"]]
    error_types = [err["error_type"] for err in wf_result["errors"]]
    no_misleading = (
        wf_result["qc_report"] is None and wf_result["extracted_features"] is None
    )

    return {
        "status": "controlled_failure",
        "output": {
            "workflow_status": wf_result["status"],
            "error_steps": error_steps,
            "error_types": error_types,
            "qc_report_is_none": wf_result["qc_report"] is None,
            "extracted_features_is_none": wf_result["extracted_features"] is None,
            "no_misleading_metrics": no_misleading,
        },
        "error": wf_result["errors"][0] if wf_result["errors"] else None,
    }


TASK_HANDLERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "inspect_nifti": _execute_inspect_nifti,
    "inspect_invalid_nifti": _execute_inspect_invalid_nifti,
    "validate_asl_metadata": _execute_validate_asl_metadata,
    "intensity_qc": _execute_intensity_qc,
    "temporal_qc": _execute_temporal_qc,
    "run_workflow": _execute_run_workflow,
    "controlled_error": _execute_controlled_error,
}


def run_task(
    task: dict[str, Any],
    executor_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute a single validated task without exposing any reference outputs.

    An optional custom ``executor_fn(task)`` may be supplied so future external
    agents can be plugged in under the exact same contract.
    """
    validated_task = validate_task_definition(task)
    task_id = validated_task["task_id"]
    task_type = validated_task["task_type"]

    if executor_fn is not None:
        raw_exec = executor_fn(validated_task)
        runner_name = getattr(executor_fn, "__name__", "custom_executor")
    else:
        handler = TASK_HANDLERS.get(task_type)
        if handler is None:
            raise ValueError(f"No handler registered for task_type {task_type!r}.")
        raw_exec = handler(validated_task["inputs"])
        runner_name = RUNNER_ID

    return {
        "task_id": task_id,
        "task_type": task_type,
        "category": validated_task["category"],
        "is_synthetic": True,
        "runner": runner_name,
        "disclaimer": RUNNER_DISCLAIMER,
        "status": raw_exec.get("status"),
        "output": raw_exec.get("output"),
        "error": raw_exec.get("error"),
    }


def run_benchmark_suite(
    tasks: Sequence[dict[str, Any]],
    executor_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Run a sequence of benchmark tasks without accessing reference answers."""
    if isinstance(tasks, (str, bytes, dict)):
        raise TypeError("tasks must be a sequence of task definition dictionaries.")
    return [run_task(task, executor_fn=executor_fn) for task in tasks]
