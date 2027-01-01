"""Offline end-to-end tests for AURA-AgentBench v0.2 benchmark_runner and CLI (Step 6).

Uses ``MockLLMProvider`` ONLY. Zero network calls, zero API keys required.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path
from unittest.mock import patch

import pytest

from aura_research.agent_bench.loader import load_all_tasks
from aura_research.llm_agent.benchmark_runner import (
    BENCHMARK_V02_VERSION,
    run_agent_benchmark,
    write_v02_report,
)
from aura_research.llm_agent.cli import main as cli_main
from aura_research.llm_agent.interfaces import ProviderResponse, ToolCall
from aura_research.llm_agent.providers.mock import MockLLMProvider
from aura_research.llm_agent.tracing import FORBIDDEN_TRACE_DIR, load_trace


def test_single_task_execution_with_tool_call_and_evaluation(tmp_path: Path) -> None:
    provider = MockLLMProvider(
        scripted_responses=[
            ProviderResponse(
                text=None,
                tool_calls=(
                    ToolCall(
                        call_id="e2e-1",
                        name="inspect_synthetic_nifti",
                        arguments={
                            "shape": [16, 18, 12],
                            "voxel_spacing": [2.0, 2.5, 3.0],
                            "origin": [-16.0, -22.5, -18.0],
                            "seed": 101,
                        },
                    ),
                ),
                provider="mock",
                model_name="mock-e2e-v1",
                usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                stop_reason="tool_use",
            ),
            ProviderResponse(
                text=json.dumps(
                    {
                        "status": "completed",
                        "output": {
                            "shape": [16, 18, 12],
                            "ndim": 3,
                            "dtype": "float32",
                            "voxel_spacing": [2.0, 2.5, 3.0],
                            "spatial_units": "mm",
                            "orientation": ["R", "A", "S"],
                            "qform_code": 0,
                            "sform_code": 2,
                            "description": "SYNTHETIC DEMO VOLUME - NOT REAL MRI DATA",
                        },
                        "error": None,
                    }
                ),
                tool_calls=(),
                provider="mock",
                model_name="mock-e2e-v1",
                usage={"prompt_tokens": 140, "completion_tokens": 30, "total_tokens": 170},
                stop_reason="end_turn",
            ),
        ],
        provider_name="mock",
        model_name="mock-e2e-v1",
    )

    events: list[str] = []
    real_open = Path.open

    def _track_open(self: Path, *args, **kwargs):
        if "references.json" in str(self):
            events.append("references_opened")
        return real_open(self, *args, **kwargs)

    with (
        patch.object(socket, "create_connection", side_effect=AssertionError("No network")),
        patch.object(Path, "open", _track_open),
    ):
        report = run_agent_benchmark(
            provider,
            task_ids=["MRI-001"],
            evaluate=True,
            save_traces=True,
            trace_dir=tmp_path,
        )

    assert events == ["references_opened"]
    assert report["benchmark_version"] == BENCHMARK_V02_VERSION
    assert report["execution_mode"] == "mock_integration_verification"
    assert report["is_mock_provider"] is True
    assert report["is_synthetic"] is True
    assert report["task_ids"] == ["MRI-001"]
    assert report["total_tasks"] == 1
    assert report["completed_executions"] == 1
    assert report["failed_executions"] == 0
    assert report["total_usage"] == {
        "prompt_tokens": 240,
        "completion_tokens": 50,
        "total_tokens": 290,
    }
    assert report["evaluation"]["passed_tasks"] == 1
    assert len(report["trace_references"]) == 1

    loaded_trace = load_trace(report["trace_references"][0])
    assert loaded_trace["task_id"] == "MRI-001"
    assert loaded_trace["is_mock"] is True


def test_multiple_task_execution_preserves_deterministic_ordering() -> None:
    expected_order = [
        t["task_id"]
        for t in load_all_tasks()
        if t["task_id"] in {"QC-001", "ASL-001"}
    ]
    assert expected_order == ["ASL-001", "QC-001"]

    all_by_id = {t["task_id"]: t for t in load_all_tasks()}
    scripted = []
    for tid in expected_order:
        output = {f: "placeholder" for f in all_by_id[tid]["required_output_fields"]}
        scripted.append(
            ProviderResponse(
                text=json.dumps({"status": "completed", "output": output, "error": None}),
                tool_calls=(),
                provider="mock",
                model_name="mock-order-v1",
            )
        )

    provider = MockLLMProvider(scripted_responses=scripted, model_name="mock-order-v1")
    report = run_agent_benchmark(
        provider,
        task_ids=["QC-001", "ASL-001"],
        evaluate=False,
    )

    assert report["task_ids"] == ["ASL-001", "QC-001"]
    assert [item["task_id"] for item in report["task_executions"]] == ["ASL-001", "QC-001"]
    assert report["evaluation"] is None


def test_all_tasks_execution_and_failure_handling() -> None:
    all_tasks = load_all_tasks()
    assert len(all_tasks) == 8

    # Script 8 responses:
    # - Task 0 (ASL-001): malformed JSON -> failed execution
    # - Task 1 (ASL-002): failed tool call then valid error_handled response
    # - Remaining 6 tasks: completed/error_handled/controlled_failure
    responses: list[ProviderResponse] = [
        ProviderResponse(
            text="{malformed",
            tool_calls=(),
            provider="mock",
            model_name="mock-all-v1",
        ),
        ProviderResponse(
            text=None,
            tool_calls=(
                ToolCall(call_id="bad-tool", name="unknown_tool", arguments={}),
            ),
            provider="mock",
            model_name="mock-all-v1",
        ),
        ProviderResponse(
            text=json.dumps(
                {
                    "status": "error_handled",
                    "output": {
                        f: "val" for f in all_tasks[1]["required_output_fields"]
                    },
                    "error": {
                        "error_type": "UnknownToolError",
                        "message": "Handled unknown tool.",
                    },
                }
            ),
            tool_calls=(),
            provider="mock",
            model_name="mock-all-v1",
        ),
    ]
    for task in all_tasks[2:]:
        status = "completed"
        err = None
        if task["task_type"] == "inspect_invalid_nifti":
            status = "error_handled"
            err = {"error_type": "FileNotFoundError", "message": "Missing file."}
        elif task["task_type"] == "controlled_error":
            status = "controlled_failure"
            err = {"error_type": "ValueError", "message": "Mask mismatch."}
        responses.append(
            ProviderResponse(
                text=json.dumps(
                    {
                        "status": status,
                        "output": {f: "val" for f in task["required_output_fields"]},
                        "error": err,
                    }
                ),
                tool_calls=(),
                provider="mock",
                model_name="mock-all-v1",
            )
        )

    provider = MockLLMProvider(scripted_responses=responses, model_name="mock-all-v1")
    report = run_agent_benchmark(provider, evaluate=False)

    assert report["total_tasks"] == 8
    assert report["failed_executions"] == 1
    assert report["completed_executions"] == 7
    assert report["task_executions"][0]["status"] == "failed"
    assert report["task_executions"][1]["status"] == "error_handled"
    assert len(report["traces"]) == 8


def test_empty_and_invalid_task_selection_rejected() -> None:
    provider = MockLLMProvider(scripted_responses=[])

    with pytest.raises(ValueError, match="empty"):
        run_agent_benchmark(provider, task_ids=[])

    with pytest.raises(ValueError, match="Unknown task_id"):
        run_agent_benchmark(provider, task_ids=["DOES-NOT-EXIST"])

    with pytest.raises(ValueError, match="Duplicate task_id"):
        run_agent_benchmark(provider, task_ids=["MRI-001", "MRI-001"])


def test_cli_list_run_save_and_explicit_provider_guard(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert cli_main(["list"]) == 0
    list_out = capsys.readouterr().out
    assert "MRI-001" in list_out
    assert "WF-001" in list_out

    report_path = tmp_path / "v02_mock_report.json"
    trace_dir = tmp_path / "traces"
    rc = cli_main(
        [
            "run",
            "--all",
            "--save-traces",
            "--trace-dir",
            str(trace_dir),
            "--output",
            str(report_path),
        ]
    )
    assert rc == 0
    assert report_path.exists()
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_report["total_tasks"] == 8
    assert saved_report["completed_executions"] == 8
    assert saved_report["failed_executions"] == 0
    assert saved_report["is_mock_provider"] is True
    assert len(saved_report["trace_references"]) == 8

    # Writing reports into benchmarks/evaluation/ is forbidden.
    with pytest.raises(ValueError, match="benchmarks/evaluation"):
        write_v02_report(saved_report, FORBIDDEN_TRACE_DIR / "forbidden.json")

    # Requesting openai_compatible without explicit config fails cleanly offline.
    monkeypatch.delenv("AURA_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("AURA_LLM_MODEL", raising=False)
    with pytest.raises(ValueError, match="AURA_LLM_MODEL"):
        cli_main(["run", "--tasks", "MRI-001", "--provider", "openai_compatible"])
