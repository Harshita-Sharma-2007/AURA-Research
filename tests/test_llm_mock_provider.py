"""Unit tests for the deterministic offline MockLLMProvider."""

from __future__ import annotations

import socket

import pytest

from aura_research.llm_agent import (
    MOCK_DISCLAIMER,
    LLMProvider,
    MockLLMProvider,
    ProviderResponse,
    ToolCall,
)


def test_mock_provider_implements_protocol() -> None:
    """MockLLMProvider satisfies the runtime-checkable LLMProvider protocol."""
    provider = MockLLMProvider([])
    assert isinstance(provider, LLMProvider)
    assert provider.provider_name == "mock"
    assert provider.model_name == "mock-scripted-v1"
    assert "NOT a real LLM" in MOCK_DISCLAIMER


def test_mock_provider_tool_call_then_final_response() -> None:
    """MockLLMProvider replays tool-call and final responses in exact order."""
    call = ToolCall(
        call_id="call-1",
        name="inspect_nifti",
        arguments={"shape": [16, 18, 12]},
    )
    first = ProviderResponse(
        text=None,
        tool_calls=(call,),
        provider="mock",
        model_name="mock-scripted-v1",
        stop_reason="tool_use",
    )
    second = ProviderResponse(
        text='{"status": "completed", "output": {"shape": [16, 18, 12]}}',
        tool_calls=(),
        provider="mock",
        model_name="mock-scripted-v1",
        stop_reason="stop",
    )

    provider = MockLLMProvider([first, second])
    assert provider.remaining == 2

    messages = [{"role": "user", "content": "Inspect synthetic volume"}]
    tools = [{"name": "inspect_nifti", "description": "Inspect synthetic NIfTI"}]

    out_1 = provider.generate(messages, tools, temperature=0.0)
    assert out_1.has_tool_calls is True
    assert out_1.tool_calls == (call,)
    assert provider.remaining == 1

    out_2 = provider.generate(messages, tools, temperature=0.0)
    assert out_2.has_tool_calls is False
    assert out_2.text == second.text
    assert provider.remaining == 0
    assert len(provider.calls) == 2

    # Reset restores cursor and clears recorded call history
    provider.reset()
    assert provider.remaining == 2
    assert provider.calls == []
    assert provider.generate(messages, tools) == first


def test_mock_provider_empty_response_and_exhaustion() -> None:
    """Empty scripted responses are returned verbatim; exhaustion raises IndexError."""
    empty_resp = ProviderResponse(
        text="",
        tool_calls=(),
        provider="mock",
        model_name="mock-scripted-v1",
    )
    provider = MockLLMProvider([empty_resp])

    result = provider.generate([], [])
    assert result.is_empty is True
    assert result.has_tool_calls is False

    with pytest.raises(IndexError, match="no more scripted responses"):
        provider.generate([], [])

    empty_script = MockLLMProvider([])
    with pytest.raises(IndexError, match="no more scripted responses"):
        empty_script.generate([], [])


def test_mock_provider_rejects_invalid_scripted_responses_and_args() -> None:
    """Invalid scripted items or invalid generate() arguments raise clear errors."""
    with pytest.raises(TypeError, match="sequence of ProviderResponse"):
        MockLLMProvider("not-a-sequence")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="scripted_responses\\[0\\]"):
        MockLLMProvider([{"text": "raw dict not allowed"}])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="provider_name"):
        MockLLMProvider([], provider_name="  ")

    provider = MockLLMProvider(
        [ProviderResponse(text="ok", tool_calls=(), provider="mock", model_name="mock-v1")]
    )
    with pytest.raises(TypeError, match="messages"):
        provider.generate("bad-messages", [])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="tools"):
        provider.generate([], {"bad": "tools"})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="temperature"):
        provider.generate([], [], temperature=-1.0)


def test_mock_provider_makes_no_network_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail immediately if MockLLMProvider attempts any socket connection."""

    def _forbid_network(*args, **kwargs):
        raise AssertionError("Network access is forbidden for MockLLMProvider!")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    monkeypatch.setattr(socket, "getaddrinfo", _forbid_network)

    provider = MockLLMProvider(
        [ProviderResponse(text="offline ok", tool_calls=(), provider="mock", model_name="mock-v1")]
    )
    response = provider.generate([{"role": "user", "content": "hi"}], [])
    assert response.text == "offline ok"
