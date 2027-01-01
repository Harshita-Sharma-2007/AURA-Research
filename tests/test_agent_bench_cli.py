"""Automated tests for AURA-AgentBench v0.1 CLI execution and JSON reporting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aura_research.agent_bench import (
    BENCHMARK_VERSION,
    RUNNER_ID,
    execute_and_report,
    main,
    write_evaluation_report,
)

REQUIRED_REPORT_KEYS = {
    "report_schema_version",
    "benchmark_name",
    "benchmark_version",
    "execution_timestamp",
    "runner_id",
    "runner_is_llm_agent",
    "runner_disclaimer",
    "is_synthetic",
    "synthetic_data_disclaimer",
    "execution_duration_seconds",
    "evaluation_duration_seconds",
    "total_duration_seconds",
    "total_tasks",
    "passed_tasks",
    "failed_tasks",
    "passed_task_ids",
    "failed_task_ids",
    "pass_rate",
    "mean_score",
    "tolerances",
    "category_breakdown",
    "task_results",
    "environment",
}


def test_execute_and_report_schema_and_values() -> None:
    """Running the full 8-task suite produces a complete transparent report."""
    report = execute_and_report()

    assert REQUIRED_REPORT_KEYS.issubset(report.keys())
    assert report["benchmark_version"] == BENCHMARK_VERSION
    assert report["runner_id"] == RUNNER_ID
    assert report["runner_is_llm_agent"] is False
    assert report["is_synthetic"] is True
    assert report["execution_duration_seconds"] >= 0.0
    assert report["total_duration_seconds"] >= report["execution_duration_seconds"]
    assert report["total_tasks"] == 8
    assert report["passed_tasks"] == 8
    assert report["failed_tasks"] == 0
    assert report["failed_task_ids"] == []
    assert len(report["passed_task_ids"]) == 8
    assert report["pass_rate"] == pytest.approx(1.0)
    assert report["mean_score"] == pytest.approx(1.0)
    assert "NOT LLM agent" in report["synthetic_data_disclaimer"]
    assert len(report["task_results"]) == 8

    for entry in report["task_results"]:
        assert {"task_id", "category", "passed", "score", "checks"}.issubset(entry.keys())
        assert entry["passed"] is True
        assert entry["checks_total"] == 5


def test_execute_and_report_does_not_hide_failures() -> None:
    """A failing custom executor must surface failed task IDs and non-1.0 scores."""
    seen_task_keys: set[str] = set()

    def failing_executor(task: dict) -> dict:
        seen_task_keys.update(task.keys())
        return {"status": "completed", "output": {}, "error": None}

    report = execute_and_report(executor_fn=failing_executor)

    assert "expected_output" not in seen_task_keys
    assert "ground_truth" not in seen_task_keys
    assert report["total_tasks"] == 8
    assert report["passed_tasks"] == 0
    assert report["failed_tasks"] == 8
    assert len(report["failed_task_ids"]) == 8
    assert report["passed_task_ids"] == []
    assert report["pass_rate"] == pytest.approx(0.0)


def test_cli_main_and_write_report(tmp_path: Path, capsys) -> None:
    """CLI writes valid JSON report to --output and prints a console summary."""
    out_path = tmp_path / "bench_report.json"
    exit_code = main(["--output", str(out_path)])

    assert exit_code == 0
    assert out_path.exists()

    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert REQUIRED_REPORT_KEYS.issubset(loaded.keys())
    assert loaded["passed_tasks"] == 8
    assert loaded["failed_tasks"] == 0

    stdout = capsys.readouterr().out
    assert "AURA-AgentBench v0.1.0" in stdout
    assert "LLM agent: False" in stdout
    assert "8/8 passed" in stdout


def test_write_evaluation_report_validation(tmp_path: Path) -> None:
    """Invalid report objects or non-.json output paths raise clear errors."""
    with pytest.raises(TypeError, match="dict"):
        write_evaluation_report(["bad"], tmp_path / "r.json")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=".json"):
        write_evaluation_report({}, tmp_path / "r.txt")
