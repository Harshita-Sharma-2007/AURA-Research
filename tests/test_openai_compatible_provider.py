"""Mocked unit and integration tests for OpenAICompatibleProvider (Step 5).

All tests use mocked ``urllib.request.urlopen`` responses ONLY.
Zero real network calls and zero API keys are required.
"""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import pytest

from aura_research.llm_agent.interfaces import ProviderResponse
from aura_research.llm_agent.loop import run_agent_on_task
from aura_research.llm_agent.providers.base import LLMProvider
from aura_research.llm_agent.providers.openai_compatible import (
    DEFAULT_TIMEOUT_SECONDS,
    OpenAICompatibleProvider,
    OpenAICompatibleProviderError,
    convert_messages_to_openai,
    convert_tools_to_openai,
)
from aura_research.llm_agent.tools import build_default_tool_registry
from aura_research.llm_agent.tracing import save_trace


class _MockHTTPResponse:
    """Minimal context-manager mock for ``urllib.request.urlopen``."""

    def __init__(self, payload: dict | bytes) -> None:
        self._data = (
            payload
            if isinstance(payload, bytes)
            else json.dumps(payload).encode("utf-8")
        )

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> "_MockHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def test_provider_initialization_and_protocol() -> None:
    provider = OpenAICompatibleProvider(
        model_name="local-qwen",
        base_url="http://localhost:11434/v1/",
        api_key="sk-local-secret-1234",
        timeout=15.0,
    )

    assert isinstance(provider, LLMProvider)
    assert provider.provider_name == "openai_compatible"
    assert provider.model_name == "local-qwen"
    assert provider.endpoint_url == "http://localhost:11434/v1/chat/completions"
    assert provider.timeout == 15.0
    assert "sk-local-secret-1234" not in repr(provider)
    assert "has_api_key=True" in repr(provider)

    # Full endpoint URL passed directly is preserved without duplicating suffix.
    direct = OpenAICompatibleProvider(
        model_name="m",
        base_url="http://localhost:8000/v1/chat/completions",
    )
    assert direct.endpoint_url == "http://localhost:8000/v1/chat/completions"


def test_environment_configuration_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AURA_LLM_BASE_URL", "http://127.0.0.1:8080/v1")
    monkeypatch.setenv("AURA_LLM_API_KEY", "env-key-98765432")
    monkeypatch.setenv("AURA_LLM_MODEL", "llama-local-8b")
    monkeypatch.setenv("AURA_LLM_TIMEOUT", "45.5")

    provider = OpenAICompatibleProvider()
    assert provider.model_name == "llama-local-8b"
    assert provider.endpoint_url == "http://127.0.0.1:8080/v1/chat/completions"
    assert provider.timeout == pytest.approx(45.5)
    assert "env-key-98765432" not in repr(provider)

    monkeypatch.delenv("AURA_LLM_TIMEOUT", raising=False)
    default_timeout_provider = OpenAICompatibleProvider()
    assert default_timeout_provider.timeout == DEFAULT_TIMEOUT_SECONDS

    monkeypatch.setenv("AURA_LLM_TIMEOUT", "not-a-number")
    with pytest.raises(ValueError, match="AURA_LLM_TIMEOUT"):
        OpenAICompatibleProvider()

    monkeypatch.delenv("AURA_LLM_MODEL", raising=False)
    with pytest.raises(ValueError, match="AURA_LLM_MODEL"):
        OpenAICompatibleProvider(base_url="http://localhost:8000/v1")

    monkeypatch.delenv("AURA_LLM_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="AURA_LLM_BASE_URL"):
        OpenAICompatibleProvider(model_name="local-model")


def test_missing_optional_api_key_omits_auth_header() -> None:
    provider = OpenAICompatibleProvider(
        model_name="local-model",
        base_url="http://localhost:11434/v1",
        api_key=None,
    )
    captured_requests: list[urllib.request.Request] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: float):
        captured_requests.append(req)
        return _MockHTTPResponse(
            {
                "model": "local-model",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"},
                    }
                ],
            }
        )

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        resp = provider.generate(
            messages=[{"role": "user", "content": "Hello"}],
            tools=[],
            temperature=0.0,
        )

    assert resp.text == "ok"
    assert len(captured_requests) == 1
    header_keys = {k.lower() for k in captured_requests[0].headers}
    assert "authorization" not in header_keys


def test_message_serialization_and_tool_schema_conversion() -> None:
    registry = build_default_tool_registry()
    converted_tools = convert_tools_to_openai(registry.schemas())
    assert len(converted_tools) == 6
    assert converted_tools[0]["type"] == "function"
    assert "name" in converted_tools[0]["function"]
    assert "parameters" in converted_tools[0]["function"]

    internal_messages = [
        {"role": "system", "content": "Synthetic only."},
        {"role": "user", "content": "Inspect volume."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "call_id": "call-1",
                    "name": "inspect_synthetic_nifti",
                    "arguments": {"shape": [8, 8, 6]},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "name": "inspect_synthetic_nifti",
            "content": '{"ok": true}',
        },
    ]
    openai_msgs = convert_messages_to_openai(internal_messages)
    assert openai_msgs[2]["tool_calls"][0]["id"] == "call-1"
    assert openai_msgs[2]["tool_calls"][0]["type"] == "function"
    assert json.loads(openai_msgs[2]["tool_calls"][0]["function"]["arguments"]) == {
        "shape": [8, 8, 6]
    }
    assert openai_msgs[3]["tool_call_id"] == "call-1"


def test_successful_text_and_multiple_tool_calls_with_usage() -> None:
    provider = OpenAICompatibleProvider(
        model_name="mock-remote-model",
        base_url="https://example.invalid/v1",
        api_key="test-key-xyz-9999",
    )

    text_payload = {
        "model": "mock-remote-model-v2",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": '{"status":"completed"}'},
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    }
    with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(text_payload)):
        text_resp = provider.generate([{"role": "user", "content": "hi"}], tools=[])

    assert isinstance(text_resp, ProviderResponse)
    assert text_resp.text == '{"status":"completed"}'
    assert text_resp.tool_calls == ()
    assert text_resp.model_name == "mock-remote-model-v2"
    assert text_resp.stop_reason == "stop"
    assert text_resp.usage == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
    }

    multi_call_payload = {
        "model": "mock-remote-model",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "tc-1",
                            "type": "function",
                            "function": {
                                "name": "inspect_synthetic_nifti",
                                "arguments": '{"shape": [8, 8, 6]}',
                            },
                        },
                        {
                            "id": "tc-2",
                            "type": "function",
                            "function": {
                                "name": "validate_asl_metadata",
                                "arguments": '{"case": "complete"}',
                            },
                        },
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 150, "completion_tokens": 35, "total_tokens": 185},
    }
    with patch(
        "urllib.request.urlopen", return_value=_MockHTTPResponse(multi_call_payload)
    ):
        tool_resp = provider.generate(
            [{"role": "user", "content": "run tools"}],
            tools=build_default_tool_registry().schemas(),
            temperature=0.2,
        )

    assert tool_resp.has_tool_calls is True
    assert len(tool_resp.tool_calls) == 2
    assert tool_resp.tool_calls[0].call_id == "tc-1"
    assert tool_resp.tool_calls[0].arguments == {"shape": [8, 8, 6]}
    assert tool_resp.tool_calls[1].call_id == "tc-2"
    assert tool_resp.tool_calls[1].name == "validate_asl_metadata"


@pytest.mark.parametrize(
    "bad_body",
    [
        b"not json",
        ["not", "an", "object"],
        {"error": {"message": "Rate limit exceeded"}},
        {"choices": []},
        {"choices": [{}]},
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "tc-bad-args",
                                "type": "function",
                                "function": {
                                    "name": "inspect_synthetic_nifti",
                                    "arguments": "{invalid json",
                                },
                            }
                        ],
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "inspect_synthetic_nifti", "arguments": "{}"},
                            }
                        ],
                    }
                }
            ]
        },
    ],
)
def test_invalid_json_args_and_malformed_responses_raise_cleanly(bad_body: object) -> None:
    provider = OpenAICompatibleProvider(
        model_name="m",
        base_url="http://localhost:8000/v1",
    )
    with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(bad_body)):
        with pytest.raises(OpenAICompatibleProviderError):
            provider.generate([{"role": "user", "content": "hi"}], tools=[])


def test_http_connection_timeout_errors_and_secret_redaction() -> None:
    secret = "SUPER_SECRET_API_KEY_12345"
    provider = OpenAICompatibleProvider(
        model_name="m",
        base_url="https://example.invalid/v1",
        api_key=secret,
        timeout=5.0,
    )

    http_err = urllib.error.HTTPError(
        url=provider.endpoint_url,
        code=401,
        msg="Unauthorized",
        hdrs=None,
        fp=io.BytesIO(f"Invalid Bearer {secret} token".encode("utf-8")),
    )
    with patch("urllib.request.urlopen", side_effect=http_err):
        with pytest.raises(OpenAICompatibleProviderError) as exc_info:
            provider.generate([{"role": "user", "content": "hi"}], tools=[])
    assert "401" in str(exc_info.value)
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)

    url_err = urllib.error.URLError(f"Failed connecting with {secret}")
    with patch("urllib.request.urlopen", side_effect=url_err):
        with pytest.raises(OpenAICompatibleProviderError) as conn_exc:
            provider.generate([{"role": "user", "content": "hi"}], tools=[])
    assert "Connection error" in str(conn_exc.value)
    assert secret not in str(conn_exc.value)

    with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
        with pytest.raises(OpenAICompatibleProviderError) as to_exc:
            provider.generate([{"role": "user", "content": "hi"}], tools=[])
    assert "timed out" in str(to_exc.value)


def test_integration_with_run_agent_on_task_and_trace_redaction(
    tmp_path: Path,
) -> None:
    secret = "LIVE_STYLE_TEST_SECRET_8888"
    provider = OpenAICompatibleProvider(
        model_name="mock-openai-model",
        base_url="http://localhost:11434/v1",
        api_key=secret,
    )
    registry = build_default_tool_registry()
    task = {
        "schema_version": "0.1.0",
        "task_id": "MRI-001",
        "title": "Synthetic integration check",
        "category": "mri_inspection",
        "task_type": "inspect_nifti",
        "description": "Inspect synthetic NIfTI volume via mocked HTTP provider.",
        "is_synthetic": True,
        "data_notice": "SYNTHETIC BENCHMARK DATA - NOT REAL MRI DATA",
        "inputs": {"shape": [8, 8, 6], "seed": 42},
        "required_output_fields": ["shape", "ndim"],
        "reused_modules": ["aura_research.data_processing.nifti_inspection"],
        "limitations": ["Mocked HTTP test only."],
    }

    responses = [
        _MockHTTPResponse(
            {
                "model": "mock-openai-model",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-int-1",
                                    "type": "function",
                                    "function": {
                                        "name": "inspect_synthetic_nifti",
                                        "arguments": '{"shape": [8, 8, 6], "seed": 42}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 90, "completion_tokens": 15, "total_tokens": 105},
            }
        ),
        _MockHTTPResponse(
            {
                "model": "mock-openai-model",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "status": "completed",
                                    "output": {"shape": [8, 8, 6], "ndim": 3},
                                    "error": None,
                                }
                            ),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 130, "completion_tokens": 25, "total_tokens": 155},
            }
        ),
    ]

    with patch("urllib.request.urlopen", side_effect=responses):
        result = run_agent_on_task(task, provider, registry)

    assert result.status == "completed"
    assert result.output == {"shape": [8, 8, 6], "ndim": 3}
    assert result.provider == "openai_compatible"
    assert result.trace is not None
    assert result.trace.is_mock is False
    assert result.trace.usage == {
        "prompt_tokens": 220,
        "completion_tokens": 40,
        "total_tokens": 260,
    }

    saved = save_trace(result.trace, filename="openai_compat_mock.json", base_dir=tmp_path)
    assert secret not in saved.read_text(encoding="utf-8")
