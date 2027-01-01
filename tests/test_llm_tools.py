"""Unit tests for AURA-AgentBench v0.2 scientific tool wrappers (Step 2)."""

from __future__ import annotations

import json
import math
import socket
import tempfile
from pathlib import Path

import pytest

from aura_research.llm_agent.tools import (
    build_default_tool_registry,
    tool_compute_intensity_qc,
    tool_compute_temporal_qc,
    tool_inspect_synthetic_nifti,
    tool_load_nifti_path,
    tool_run_asl_qc_workflow,
    tool_validate_asl_metadata,
)


def test_default_registry_contains_six_scientific_tools() -> None:
    """Default registry exposes exactly the 6 approved synthetic QC tools."""
    registry = build_default_tool_registry()
    names = [schema["name"] for schema in registry.schemas()]
    assert names == [
        "inspect_synthetic_nifti",
        "load_nifti_path",
        "validate_asl_metadata",
        "compute_intensity_qc",
        "compute_temporal_qc",
        "run_asl_qc_workflow",
    ]


def test_inspect_synthetic_nifti_tool_and_temp_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tool returns JSON-serializable header info and cleans up its temp directory."""
    created_dirs: list[Path] = []
    real_tempdir = tempfile.TemporaryDirectory

    def _tracking_tempdir(*args, **kwargs):
        ctx = real_tempdir(*args, **kwargs)
        created_dirs.append(Path(ctx.name))
        return ctx

    monkeypatch.setattr(tempfile, "TemporaryDirectory", _tracking_tempdir)

    result = tool_inspect_synthetic_nifti(
        shape=[16, 18, 12],
        voxel_spacing=[2.0, 2.5, 3.0],
        origin=[-16.0, -22.5, -18.0],
        seed=101,
    )
    assert result["shape"] == [16, 18, 12]
    assert result["ndim"] == 3
    assert result["voxel_spacing"] == [2.0, 2.5, 3.0]
    assert result["orientation"] == ["R", "A", "S"]
    assert result["is_synthetic"] is True
    assert json.loads(json.dumps(result)) == result
    assert created_dirs and all(not d.exists() for d in created_dirs)


def test_load_nifti_path_modes_and_filesystem_restrictions() -> None:
    """load_nifti_path handles missing/corrupt/valid modes and blocks path traversal."""
    missing = tool_load_nifti_path("missing_scan.nii.gz", mode="missing")
    assert missing["has_error"] is True
    assert missing["has_result"] is False
    assert missing["error_type"] == "FileNotFoundError"
    assert json.loads(json.dumps(missing)) == missing

    corrupt = tool_load_nifti_path("broken.nii", mode="corrupt")
    assert corrupt["has_error"] is True
    assert corrupt["error_type"] == "ValueError"

    valid = tool_load_nifti_path("demo.nii.gz", mode="valid", shape=[8, 8, 6], seed=7)
    assert valid["has_error"] is False
    assert valid["has_result"] is True
    assert valid["header"]["shape"] == [8, 8, 6]

    for unsafe in (
        "../references.json",
        "benchmarks/evaluation/references.json",
        "C:\\Windows\\System32\\config.nii",
        "/etc/passwd.nii",
        "sub/scan.nii.gz",
    ):
        with pytest.raises(ValueError):
            tool_load_nifti_path(unsafe, mode="missing")


def test_validate_asl_metadata_tool_cases() -> None:
    """Tool validates complete, missing_required, and incorrect_types cases."""
    ok = tool_validate_asl_metadata(case="complete", include_pairing=True, nifti_shape=[8, 8, 6])
    assert ok["is_structurally_valid"] is True
    assert ok["context_valid"] is True
    assert ok["pairing_valid"] is True
    assert ok["is_synthetic"] is True
    assert json.loads(json.dumps(ok)) == ok

    missing = tool_validate_asl_metadata(case="missing_required", include_pairing=False)
    assert missing["is_structurally_valid"] is False
    assert "PostLabelingDelay" in missing["missing_fields"]
    assert missing["context_valid"] is None

    mistyped = tool_validate_asl_metadata(case="incorrect_types")
    assert mistyped["is_structurally_valid"] is False
    assert "PostLabelingDelay" in mistyped["invalid_fields"]


def test_compute_intensity_and_temporal_qc_tools() -> None:
    """Intensity and temporal tools reproduce exact Phase 4 QC calculations."""
    ic = tool_compute_intensity_qc(
        shape=[5, 5, 1],
        levels=[0.0, 10.0, 20.0, 30.0],
        repeats_per_level=6,
        nan_count=1,
    )
    assert ic["mean"] == pytest.approx(15.0)
    assert ic["std_ddof0"] == pytest.approx(math.sqrt(125.0))
    assert ic["nonfinite_count"] == 1
    assert ic["zero_fraction"] == pytest.approx(0.25)
    assert ic["excludes_nonfinite"] is True
    assert json.loads(json.dumps(ic)) == ic

    tc = tool_compute_temporal_qc(
        shape=[2, 2, 1, 4],
        voxel_time_series=[
            [10.0, 12.0, 14.0, 16.0],
            [20.0, 20.0, 20.0, 20.0],
            [0.0, 0.0, 0.0, 0.0],
            [8.0, 10.0, 10.0, 12.0],
        ],
    )
    assert tc["temporal_axis"] == -1
    assert tc["num_volumes"] == 4
    assert tc["tsnr_zero_denom_count"] == 2
    assert tc["cv_zero_denom_count"] == 1
    assert tc["volume_means"] == pytest.approx([9.5, 10.5, 11.0, 12.0])
    assert json.loads(json.dumps(tc)) == tc

    with pytest.raises(ValueError, match="does not match"):
        tool_compute_intensity_qc(shape=[2, 2, 2], levels=[1.0], repeats_per_level=3)


def test_run_asl_qc_workflow_tool_and_controlled_error() -> None:
    """Workflow tool supports valid 4D execution and controlled mask-mismatch failure."""
    wf_ok = tool_run_asl_qc_workflow(shape=[8, 8, 6], num_pairs=3, seed=42, include_m0=True)
    assert wf_ok["workflow_status"] == "completed_with_warnings"
    assert wf_ok["error_count"] == 0
    assert wf_ok["total_features"] == 44
    assert wf_ok["available_features"] == 44
    assert json.loads(json.dumps(wf_ok)) == wf_ok

    wf_err = tool_run_asl_qc_workflow(
        shape=[8, 8, 6],
        mask_shape=[2, 2, 2],
        use_4d=False,
    )
    assert wf_err["workflow_status"] == "failed"
    assert wf_err["error_steps"] == ["qc_report_generation"]
    assert wf_err["error_types"] == ["ValueError"]
    assert wf_err["no_misleading_metrics"] is True


def test_tools_enforce_bounds_and_no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Oversized shapes fail cleanly; tools never touch the network."""

    def _forbid_network(*args, **kwargs):
        raise AssertionError("Network access forbidden in scientific tools!")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    monkeypatch.setattr(socket, "getaddrinfo", _forbid_network)

    with pytest.raises(ValueError, match="exceeds maximum"):
        tool_inspect_synthetic_nifti(shape=[256, 256, 256])

    res = tool_validate_asl_metadata("complete")
    assert res["is_structurally_valid"] is True
