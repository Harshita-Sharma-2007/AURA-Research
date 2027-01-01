"""Unit tests for the AURA-AgentBench v0.2 multi-step agent execution loop (Step 4)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from aura_research.llm_agent.interfaces import (
    AgentResponse,
    ProviderResponse,
    ToolCall,
)
from aura_research.llm_agent.loop import (
    HARD_MAX_STEPS,
    run_agent_on_task,
)
from aura_research.llm_agent.providers.mock import MockLLMProvider
from aura_research.llm_agent.tools import build_default_tool_registry


def _make_task(
    task_id: str = "MRI-001",
    required_output_fields: list[str] | None = None,
    inputs: dict[str, Any] | None = None,
    is_synthetic: bool = True,
) -> dict[str, Any]:
    return {
        "schema_version": "0.1.0",
        "task_id": task_id,
        "title": "Synthetic MRI/QC test task",
        "category": "mri_inspection",
        "task_type": "inspect_nifti",
        "description": "Offline synthetic test task for agent loop verification.",
        "is_synthetic": is_synthetic,
        "data_notice": "SYNTHETIC BENCHMARK DATA - NOT REAL MRI DATA",
        "inputs": (
            {"shape": [16, 18, 12], "voxel_spacing": [2.0, 2.5, 3.0], "seed": 101}
            if inputs is None
            else inputs
        ),
        "required_output_fields": (
            ["shape", "ndim"]
            if required_output_fields is None
            else required_output_fields
        ),
        "reused_modules": ["aura_research.data_processing.nifti_inspection"],
        "limitations": ["Synthetic unit-test fixture only."],
    }


def test_completion_without_tool_calls() -> None:
    task = _make_task(required_output_fields=["shape", "ndim"])
    registry = build_default_tool_registry()
    provider = MockLLMProvider(
        scripted_responses=[
            ProviderResponse(
                text=json.dumps(
                    {
                        "status": "completed",
                        "output": {"shape": [16, 18, 12], "ndim": 3},
                        "error": None,
                    }
                ),
                tool_calls=(),
                provider="mock",
                model_name="mock-scripted-v1",
                usage={"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
                stop_reason="end_turn",
            )
        ]
    )

    resp = run_agent_on_task(task, provider, registry)

    assert isinstance(resp, AgentResponse)
    assert resp.task_id == "MRI-001"
    assert resp.status == "completed"
    assert resp.output == {"shape": [16, 18, 12], "ndim": 3}
    assert resp.error is None
    assert resp.runner_is_llm_agent is True
    assert resp.is_synthetic is True
    assert resp.trace is not None
    assert resp.trace.is_mock is True
    assert resp.trace.usage == {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}
    assert len(resp.trace.steps) == 1
    assert len(provider.calls) == 1


def test_completion_after_one_tool_call() -> None:
    task = _make_task(required_output_fields=["shape", "ndim", "spatial_units"])
    registry = build_default_tool_registry()
    provider = MockLLMProvider(
        scripted_responses=[
            ProviderResponse(
                text=None,
                tool_calls=(
                    ToolCall(
                        call_id="call-1",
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
                model_name="mock-scripted-v1",
                usage={"prompt_tokens": 80, "completion_tokens": 15, "total_tokens": 95},
                stop_reason="tool_use",
            ),
            ProviderResponse(
                text=json.dumps(
                    {
                        "status": "completed",
                        "output": {
                            "shape": [16, 18, 12],
                            "ndim": 3,
                            "spatial_units": "mm",
                        },
                        "error": None,
                    }
                ),
                tool_calls=(),
                provider="mock",
                model_name="mock-scripted-v1",
                usage={"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145},
                stop_reason="end_turn",
            ),
        ]
    )

    resp = run_agent_on_task(task, provider, registry)

    assert resp.status == "completed"
    assert resp.output == {"shape": [16, 18, 12], "ndim": 3, "spatial_units": "mm"}
    assert resp.trace is not None
    assert len(resp.trace.steps) == 2
    assert resp.trace.steps[0].tool_results[0].ok is True
    assert resp.trace.steps[0].tool_results[0].result["shape"] == [16, 18, 12]
    assert resp.trace.usage == {
        "prompt_tokens": 200,
        "completion_tokens": 40,
        "total_tokens": 240,
    }
    # Second provider call must include the tool message with matching call_id.
    second_call_msgs = provider.calls[1]["messages"]
    tool_msgs = [m for m in second_call_msgs if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["tool_call_id"] == "call-1"
    tool_payload = json.loads(tool_msgs[0]["content"])
    assert tool_payload["ok"] is True
    assert tool_payload["result"]["shape"] == [16, 18, 12]


def test_completion_after_multiple_sequential_and_parallel_tool_calls() -> None:
    task = _make_task(
        task_id="QC-MULTI",
        required_output_fields=["mean", "is_structurally_valid"],
    )
    registry = build_default_tool_registry()
    provider = MockLLMProvider(
        scripted_responses=[
            # Turn 1: two tool calls in a single ProviderResponse.
            ProviderResponse(
                text=None,
                tool_calls=(
                    ToolCall(
                        call_id="call-a",
                        name="compute_intensity_qc",
                        arguments={
                            "shape": [2, 2, 2],
                            "levels": [10.0, 20.0],
                            "repeats_per_level": 4,
                        },
                    ),
                    ToolCall(
                        call_id="call-b",
                        name="validate_asl_metadata",
                        arguments={"case": "complete"},
                    ),
                ),
                provider="mock",
                model_name="mock-scripted-v1",
                stop_reason="tool_use",
            ),
            # Turn 2: another sequential tool call.
            ProviderResponse(
                text=None,
                tool_calls=(
                    ToolCall(
                        call_id="call-c",
                        name="inspect_synthetic_nifti",
                        arguments={"shape": [8, 8, 6]},
                    ),
                ),
                provider="mock",
                model_name="mock-scripted-v1",
                stop_reason="tool_use",
            ),
            # Turn 3: final parsed response.
            ProviderResponse(
                text=json.dumps(
                    {
                        "status": "completed",
                        "output": {"mean": 15.0, "is_structurally_valid": True},
                        "error": None,
                    }
                ),
                tool_calls=(),
                provider="mock",
                model_name="mock-scripted-v1",
                stop_reason="end_turn",
            ),
        ]
    )

    resp = run_agent_on_task(task, provider, registry)

    assert resp.status == "completed"
    assert resp.output == {"mean": 15.0, "is_structurally_valid": True}
    assert resp.trace is not None
    assert len(resp.trace.steps) == 3

    # Verify exact call_id matching for parallel tool calls in turn 1.
    step0_results = resp.trace.steps[0].tool_results
    assert [r.call_id for r in step0_results] == ["call-a", "call-b"]
    assert step0_results[0].name == "compute_intensity_qc"
    assert step0_results[0].result["mean"] == pytest.approx(15.0)
    assert step0_results[1].name == "validate_asl_metadata"
    assert step0_results[1].result["is_structurally_valid"] is True

    # Verify conversation contains all 3 tool messages in order.
    third_call_tool_msgs = [
        m for m in provider.calls[2]["messages"] if m.get("role") == "tool"
    ]
    assert [m["tool_call_id"] for m in third_call_tool_msgs] == [
        "call-a",
        "call-b",
        "call-c",
    ]


@pytest.mark.parametrize(
    "bad_call,expected_error_type",
    [
        (
            ToolCall(call_id="bad-1", name="run_shell_command", arguments={"cmd": "ls"}),
            "UnknownToolError",
        ),
        (
            ToolCall(
                call_id="bad-2",
                name="compute_intensity_qc",
                arguments={"shape": [2, 2, 2]},  # missing levels & repeats_per_level
            ),
            "ArgumentValidationError",
        ),
        (
            ToolCall(
                call_id="bad-3",
                name="compute_intensity_qc",
                arguments={
                    "shape": [2, 2, 2],
                    "levels": [10.0, 20.0],
                    "repeats_per_level": 1,  # 2 != 8 triggers ValueError inside tool
                },
            ),
            "ValueError",
        ),
    ],
)
def test_tool_errors_are_forwarded_and_handled(
    bad_call: ToolCall,
    expected_error_type: str,
) -> None:
    task = _make_task(
        task_id="ERR-TOOL",
        required_output_fields=["has_error", "error_type"],
    )
    registry = build_default_tool_registry()
    provider = MockLLMProvider(
        scripted_responses=[
            ProviderResponse(
                text=None,
                tool_calls=(bad_call,),
                provider="mock",
                model_name="mock-scripted-v1",
                stop_reason="tool_use",
            ),
            ProviderResponse(
                text=json.dumps(
                    {
                        "status": "error_handled",
                        "output": {"has_error": True, "error_type": expected_error_type},
                        "error": {
                            "step": "tool_dispatch",
                            "error_type": expected_error_type,
                            "message": "Tool call failed cleanly.",
                        },
                    }
                ),
                tool_calls=(),
                provider="mock",
                model_name="mock-scripted-v1",
                stop_reason="end_turn",
            ),
        ]
    )

    resp = run_agent_on_task(task, provider, registry)

    assert resp.status == "error_handled"
    assert resp.error is not None
    assert resp.error["error_type"] == expected_error_type
    assert resp.trace is not None
    tool_res = resp.trace.steps[0].tool_results[0]
    assert tool_res.ok is False
    assert tool_res.error is not None
    assert tool_res.error["error_type"] == expected_error_type


@pytest.mark.parametrize(
    "provider_response,expected_err_type",
    [
        (
            ProviderResponse(
                text="",
                tool_calls=(),
                provider="mock",
                model_name="mock-scripted-v1",
            ),
            "EmptyProviderResponseError",
        ),
        (
            ProviderResponse(
                text="{not valid json",
                tool_calls=(),
                provider="mock",
                model_name="mock-scripted-v1",
            ),
            "MalformedJSONError",
        ),
        (
            ProviderResponse(
                text=json.dumps({"status": "magic", "output": {"shape": [1], "ndim": 3}, "error": None}),
                tool_calls=(),
                provider="mock",
                model_name="mock-scripted-v1",
            ),
            "UnsupportedStatusError",
        ),
        (
            ProviderResponse(
                text=json.dumps({"status": "completed", "output": {"shape": [1]}, "error": None}),
                tool_calls=(),
                provider="mock",
                model_name="mock-scripted-v1",
            ),
            "MissingRequiredOutputFieldsError",
        ),
    ],
)
def test_empty_and_invalid_final_responses_fail_explicitly(
    provider_response: ProviderResponse,
    expected_err_type: str,
) -> None:
    task = _make_task(required_output_fields=["shape", "ndim"])
    registry = build_default_tool_registry()
    provider = MockLLMProvider(scripted_responses=[provider_response])

    resp = run_agent_on_task(task, provider, registry)

    assert resp.status == "failed"
    assert resp.output is None
    assert resp.error is not None
    assert resp.error["error_type"] == expected_err_type


def test_provider_exception_not_retried_and_returns_failed() -> None:
    class _FailingProvider:
        provider_name = "failing-mock"
        model_name = "fail-v1"

        def __init__(self) -> None:
            self.call_count = 0

        def generate(self, messages, tools, temperature=0.0):
            self.call_count += 1
            raise RuntimeError("Simulated provider outage")

    task = _make_task()
    registry = build_default_tool_registry()
    provider = _FailingProvider()

    resp = run_agent_on_task(task, provider, registry)

    assert provider.call_count == 1
    assert resp.status == "failed"
    assert resp.output is None
    assert resp.error is not None
    assert resp.error["error_type"] == "RuntimeError"
    assert resp.trace is not None
    assert resp.trace.stop_reason == "provider_error"
    assert resp.trace.is_mock is False


def test_max_steps_exhaustion_returns_controlled_failure() -> None:
    task = _make_task()
    registry = build_default_tool_registry()
    repeating_tool_turn = ProviderResponse(
        text=None,
        tool_calls=(
            ToolCall(
                call_id="loop-call",
                name="inspect_synthetic_nifti",
                arguments={"shape": [8, 8, 6]},
            ),
        ),
        provider="mock",
        model_name="mock-scripted-v1",
        stop_reason="tool_use",
    )
    provider = MockLLMProvider(scripted_responses=[repeating_tool_turn, repeating_tool_turn])

    resp = run_agent_on_task(task, provider, registry, max_steps=2)

    assert resp.status == "controlled_failure"
    assert resp.output is None
    assert resp.error is not None
    assert resp.error["error_type"] == "MaxStepsExceededError"
    assert resp.trace is not None
    assert resp.trace.stop_reason == "max_steps_reached"
    assert len(resp.trace.steps) == 2


@pytest.mark.parametrize(
    "bad_max_steps,expected_exc",
    [
        (0, ValueError),
        (-3, ValueError),
        (HARD_MAX_STEPS + 1, ValueError),
        (True, TypeError),
        (2.5, TypeError),
    ],
)
def test_invalid_max_steps_rejected(bad_max_steps: Any, expected_exc: type[Exception]) -> None:
    task = _make_task()
    registry = build_default_tool_registry()
    provider = MockLLMProvider(scripted_responses=[])

    with pytest.raises(expected_exc):
        run_agent_on_task(task, provider, registry, max_steps=bad_max_steps)


@pytest.mark.parametrize(
    "bad_temp,expected_exc",
    [
        (-0.1, ValueError),
        (2.1, ValueError),
        (float("nan"), ValueError),
        (True, TypeError),
        ("0.0", TypeError),
    ],
)
def test_invalid_temperature_rejected(bad_temp: Any, expected_exc: type[Exception]) -> None:
    task = _make_task()
    registry = build_default_tool_registry()
    provider = MockLLMProvider(scripted_responses=[])

    with pytest.raises(expected_exc):
        run_agent_on_task(task, provider, registry, temperature=bad_temp)
