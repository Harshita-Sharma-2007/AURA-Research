"""Unit tests for AURA-AgentBench v0.2 LLM agent dataclasses and contracts."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError

import pytest

from aura_research.llm_agent import (
    AgentResponse,
    AgentStep,
    AgentTrace,
    ProviderResponse,
    ToolCall,
    ToolResult,
)


def test_tool_call_construction_and_immutability() -> None:
    """ToolCall stores valid fields, serializes to dict, and is frozen."""
    call = ToolCall(
        call_id="call-1",
        name="inspect_nifti",
        arguments={"shape": [16, 18, 12]},
    )
    assert call.call_id == "call-1"
    assert call.name == "inspect_nifti"
    assert call.arguments == {"shape": [16, 18, 12]}
    assert json.loads(json.dumps(call.to_dict())) == call.to_dict()

    with pytest.raises(FrozenInstanceError):
        call.name = "other"  # type: ignore[misc]


def test_tool_call_validation() -> None:
    """ToolCall rejects empty identifiers and non-dict arguments."""
    with pytest.raises(ValueError, match="call_id"):
        ToolCall(call_id="  ", name="tool", arguments={})

    with pytest.raises(ValueError, match="name"):
        ToolCall(call_id="call-1", name="", arguments={})

    with pytest.raises(TypeError, match="arguments"):
        ToolCall(call_id="call-1", name="tool", arguments=["bad"])  # type: ignore[arg-type]


def test_tool_result_construction_and_validation() -> None:
    """ToolResult supports both success and error payloads with timing validation."""
    ok_res = ToolResult(
        call_id="call-1",
        name="compute_intensity_qc",
        ok=True,
        result={"mean": 15.0},
        error=None,
        duration_seconds=0.012,
    )
    assert ok_res.ok is True
    assert ok_res.result == {"mean": 15.0}
    assert ok_res.error is None
    assert json.loads(json.dumps(ok_res.to_dict())) == ok_res.to_dict()

    err_res = ToolResult(
        call_id="call-2",
        name="load_nifti",
        ok=False,
        result=None,
        error={"error_type": "FileNotFoundError", "message": "missing"},
        duration_seconds=0.0,
    )
    assert err_res.ok is False
    assert err_res.error == {"error_type": "FileNotFoundError", "message": "missing"}

    with pytest.raises(TypeError, match="ok"):
        ToolResult(call_id="c", name="t", ok="yes")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="duration_seconds"):
        ToolResult(call_id="c", name="t", ok=True, duration_seconds=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="duration_seconds"):
        ToolResult(call_id="c", name="t", ok=True, duration_seconds=-0.5)

    with pytest.raises(ValueError, match="duration_seconds"):
        ToolResult(call_id="c", name="t", ok=True, duration_seconds=float("nan"))


def test_provider_response_flags_and_validation() -> None:
    """ProviderResponse distinguishes text, tool calls, and empty responses."""
    call = ToolCall(call_id="c1", name="t1", arguments={})
    resp_tool = ProviderResponse(
        text=None,
        tool_calls=(call,),
        provider="mock",
        model_name="mock-v1",
        usage={"input_tokens": 10, "output_tokens": 5},
        stop_reason="tool_use",
    )
    assert resp_tool.has_tool_calls is True
    assert resp_tool.is_empty is False
    assert resp_tool.to_dict()["tool_calls"][0]["call_id"] == "c1"

    resp_empty_none = ProviderResponse(
        text=None,
        tool_calls=(),
        provider="mock",
        model_name="mock-v1",
    )
    assert resp_empty_none.is_empty is True
    assert resp_empty_none.has_tool_calls is False

    resp_empty_ws = ProviderResponse(
        text="   ",
        tool_calls=(),
        provider="mock",
        model_name="mock-v1",
    )
    assert resp_empty_ws.is_empty is True

    with pytest.raises(TypeError, match="tool_calls"):
        ProviderResponse(
            text="hi",
            tool_calls=[call],  # type: ignore[arg-type]
            provider="mock",
            model_name="mock-v1",
        )

    with pytest.raises(ValueError, match="Usage value"):
        ProviderResponse(
            text="hi",
            tool_calls=(),
            provider="mock",
            model_name="mock-v1",
            usage={"tokens": True},  # type: ignore[dict-item]
        )


def test_agent_step_trace_and_response_serialization() -> None:
    """AgentStep, AgentTrace, and AgentResponse compose and serialize cleanly."""
    call = ToolCall(call_id="call-1", name="qc_tool", arguments={"a": 1})
    resp = ProviderResponse(
        text='{"status": "completed"}',
        tool_calls=(call,),
        provider="mock",
        model_name="mock-scripted-v1",
        usage={"input_tokens": 20, "output_tokens": 10},
        stop_reason="stop",
    )
    tool_result = ToolResult(
        call_id="call-1",
        name="qc_tool",
        ok=True,
        result={"value": 42},
        duration_seconds=0.01,
    )
    step = AgentStep(step_index=0, response=resp, tool_results=(tool_result,))
    trace = AgentTrace(
        task_id="QC-001",
        provider="mock",
        model_name="mock-scripted-v1",
        timestamp="2027-01-01T00:00:00+00:00",
        temperature=0.0,
        max_steps=6,
        prompt_messages=({"role": "user", "content": "test"},),
        steps=(step,),
        stop_reason="stop",
        usage={"input_tokens": 20, "output_tokens": 10},
        is_synthetic=True,
        is_mock=True,
    )
    agent_resp = AgentResponse(
        task_id="QC-001",
        status="completed",
        output={"mean": 15.0},
        error=None,
        provider="mock",
        model_name="mock-scripted-v1",
        runner_is_llm_agent=False,
        is_synthetic=True,
        trace=trace,
    )

    serialized = agent_resp.to_dict()
    assert json.loads(json.dumps(serialized)) == serialized
    assert serialized["trace"]["steps"][0]["step_index"] == 0
    assert serialized["trace"]["is_mock"] is True
    assert serialized["runner_is_llm_agent"] is False

    with pytest.raises(ValueError, match="status"):
        AgentResponse(
            task_id="QC-001",
            status="clinical_pass",
            output={},
            error=None,
            provider="mock",
            model_name="mock-v1",
            runner_is_llm_agent=False,
        )

    with pytest.raises(ValueError, match="step_index"):
        AgentStep(step_index=-1, response=resp)

    with pytest.raises(ValueError, match="max_steps"):
        AgentTrace(
            task_id="QC-001",
            provider="mock",
            model_name="mock-v1",
            timestamp="2027-01-01T00:00:00+00:00",
            max_steps=0,
        )
