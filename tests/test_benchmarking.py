"""Unit tests for Phase 8 reproducible benchmarking utilities."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aura_research.benchmarking import (
    BENCHMARK_VERSION,
    benchmark_callable,
    export_benchmark_json,
    get_environment_info,
    run_asl_qc_benchmark,
    summarize_timings,
)

EXPECTED_STAGES = [
    "nifti_loading_and_inspection",
    "metadata_validation",
    "qc_metric_generation",
    "feature_extraction",
    "complete_workflow_execution",
]


def test_summarize_timings_single_and_multiple() -> None:
    """Summary statistics should be exact for single and repeated durations."""
    single = summarize_timings([0.25])
    assert single["repeats"] == 1
    assert single["std_seconds"] == pytest.approx(0.0)
    assert single["mean_seconds"] == pytest.approx(0.25)

    multi = summarize_timings([1.0, 2.0, 3.0])
    assert multi["repeats"] == 3
    assert multi["min_seconds"] == pytest.approx(1.0)
    assert multi["max_seconds"] == pytest.approx(3.0)
    assert multi["mean_seconds"] == pytest.approx(2.0)
    assert multi["median_seconds"] == pytest.approx(2.0)
    assert multi["std_seconds"] == pytest.approx(1.0)
    assert multi["total_seconds"] == pytest.approx(6.0)


def test_benchmark_callable_success_and_failure() -> None:
    """Repeated execution counts and errors must be captured transparently."""
    calls = {"count": 0}

    def _ok() -> int:
        calls["count"] += 1
        return calls["count"]

    entry, last = benchmark_callable("test_ok", _ok, repeats=3, warmup=1)
    assert calls["count"] == 4
    assert last == 4
    assert entry["status"] == "passed"
    assert len(entry["durations_seconds"]) == 3
    assert entry["error"] is None

    def _boom() -> None:
        raise RuntimeError("synthetic failure")

    fail_entry, _ = benchmark_callable("test_fail", _boom, repeats=2)
    assert fail_entry["status"] == "failed"
    assert fail_entry["error"]["error_type"] == "RuntimeError"


def test_full_synthetic_benchmark_schema_and_json_export(tmp_path: Path) -> None:
    """Full synthetic benchmark runs all 5 stages and exports valid JSON."""
    res_1 = run_asl_qc_benchmark(
        shape=(8, 8, 6),
        num_pairs=2,
        repeats=2,
        warmup=0,
        seed=9,
        include_m0=True,
    )
    res_2 = run_asl_qc_benchmark(
        shape=(8, 8, 6),
        num_pairs=2,
        repeats=2,
        warmup=0,
        seed=9,
        include_m0=True,
    )

    assert res_1["benchmark_version"] == BENCHMARK_VERSION
    assert res_1["overall_status"] == "passed"
    assert res_1["is_synthetic"] is True
    assert "Synthetic software benchmark only" in res_1["disclaimer"]
    assert res_1["input_dimensions"] == [8, 8, 6, 4]
    assert [s["stage"] for s in res_1["stages"]] == EXPECTED_STAGES
    assert res_1["feature_summary"] == {
        "total_features": 44,
        "available_features": 44,
        "missing_features": 0,
    }
    assert res_1["configuration"] == res_2["configuration"]
    assert res_1["feature_summary"] == res_2["feature_summary"]

    env = get_environment_info()
    assert "python_version" in env
    assert "packages" in env

    json_path = export_benchmark_json(res_1, tmp_path / "bench_result.json")
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["overall_status"] == "passed"
    assert loaded["is_synthetic"] is True


def test_invalid_benchmark_inputs(tmp_path: Path) -> None:
    """Invalid parameters raise clear ValueError/TypeError exceptions."""
    with pytest.raises(ValueError, match="non-empty"):
        summarize_timings([])

    with pytest.raises(ValueError, match=">= 0"):
        summarize_timings([-0.1])

    with pytest.raises(TypeError, match="callable"):
        benchmark_callable("bad", "not_callable")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="positive integer"):
        run_asl_qc_benchmark(repeats=0)

    with pytest.raises(ValueError, match="non-negative"):
        run_asl_qc_benchmark(warmup=-1)

    with pytest.raises(ValueError, match="positive integers"):
        run_asl_qc_benchmark(shape=(0, 8, 6))

    with pytest.raises(ValueError, match=".json"):
        export_benchmark_json({}, tmp_path / "wrong.txt")
