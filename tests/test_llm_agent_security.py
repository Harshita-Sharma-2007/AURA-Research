"""Security and research-integrity tests for AURA-AgentBench v0.2 loop (Step 4)."""

from __future__ import annotations

import json
import socket
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from aura_research.llm_agent.interfaces import ProviderResponse, ToolCall
from aura_research.llm_agent.loop import run_agent_on_task
from aura_research.llm_agent.providers.mock import MockLLMProvider
from aura_research.llm_agent.tools import build_default_tool_registry
from aura_research.llm_agent.tracing import load_trace, save_trace


def _make_task(*, is_synthetic: bool = True) -> dict:
    return {
        "schema_version": "0.1.0",
        "task_id": "SEC-001",
        "title": "Security verification task",
        "category": "mri_inspection",
        "task_type": "inspect_nifti",
        "description": "Synthetic task verifying isolation and trace redaction.",
        "is_synthetic": is_synthetic,
        "data_notice": "SYNTHETIC BENCHMARK DATA - NOT REAL MRI DATA",
        "inputs": {"shape": [8, 8, 6]},
        "required_output_fields": ["shape", "ndim"],
        "reused_modules": ["aura_research.data_processing.nifti_inspection"],
        "limitations": ["Synthetic security test only."],
    }


def test_secret_redaction_and_trace_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_val = "SECRET_TOKEN_DO_NOT_LEAK_999"
    monkeypatch.setenv("GEMINI_API_KEY", secret_val)

    class _SecretLeakingProvider:
        provider_name = "secret-test"
        model_name = "test-v1"

        def generate(self, messages, tools, temperature=0.0):
            raise RuntimeError(f"Auth failed with key={secret_val}")

    task = _make_task()
    registry = build_default_tool_registry()
    resp = run_agent_on_task(task, _SecretLeakingProvider(), registry)

    assert resp.status == "failed"
    assert resp.error is not None
    assert secret_val not in resp.error["message"]
    assert "[REDACTED]" in resp.error["message"]
    assert resp.trace is not None

    saved = save_trace(resp.trace, filename="sec_trace.json", base_dir=tmp_path)
    raw = saved.read_text(encoding="utf-8")
    assert secret_val not in raw

    loaded = load_trace(saved)
    parsed_dt = datetime.fromisoformat(loaded["timestamp"])
    assert parsed_dt.utcoffset() == timezone.utc.utcoffset(parsed_dt)
    assert loaded["is_synthetic"] is True
    assert loaded["is_mock"] is False


def test_trace_preserves_tool_calls_results_and_durations(tmp_path: Path) -> None:
    task = _make_task()
    registry = build_default_tool_registry()
    provider = MockLLMProvider(
        scripted_responses=[
            ProviderResponse(
                text=None,
                tool_calls=(
                    ToolCall(
                        call_id="c1",
                        name="inspect_synthetic_nifti",
                        arguments={"shape": [8, 8, 6]},
                    ),
                ),
                provider="mock",
                model_name="mock-scripted-v1",
                stop_reason="tool_use",
            ),
            ProviderResponse(
                text=json.dumps(
                    {
                        "status": "completed",
                        "output": {"shape": [8, 8, 6], "ndim": 3},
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
    assert resp.trace is not None
    saved = save_trace(resp.trace, filename="tool_trace.json", base_dir=tmp_path)
    loaded = load_trace(saved)

    assert loaded["steps"][0]["response"]["tool_calls"][0]["name"] == "inspect_synthetic_nifti"
    assert loaded["steps"][0]["tool_results"][0]["ok"] is True
    assert loaded["steps"][0]["tool_results"][0]["duration_seconds"] >= 0.0
    assert loaded["is_mock"] is True
    assert loaded["is_synthetic"] is True


def test_reference_isolation_no_network_no_shell_no_arbitrary_fs() -> None:
    loop_source = Path("src/aura_research/llm_agent/loop.py").read_text(encoding="utf-8")
    for forbidden in (
        "subprocess",
        "os.system",
        "popen",
        "eval(",
        "exec(",
        "urllib",
        "requests",
        "httpx",
        "socket",
        "load_references",
        "references.json",
    ):
        assert forbidden not in loop_source

    task = _make_task()
    registry = build_default_tool_registry()
    provider = MockLLMProvider(
        scripted_responses=[
            ProviderResponse(
                text=None,
                tool_calls=(
                    ToolCall(
                        call_id="fs-1",
                        name="load_nifti_path",
                        arguments={"filename": "../../etc/passwd", "mode": "valid"},
                    ),
                ),
                provider="mock",
                model_name="mock-scripted-v1",
                stop_reason="tool_use",
            ),
            ProviderResponse(
                text=json.dumps(
                    {
                        "status": "error_handled",
                        "output": {"shape": [0, 0, 0], "ndim": 0},
                        "error": {
                            "error_type": "ValueError",
                            "message": "Directory paths are forbidden.",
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

    real_open = Path.open

    def _guard_open(self: Path, *args, **kwargs):
        assert "references.json" not in str(self)
        return real_open(self, *args, **kwargs)

    with (
        patch.object(socket, "create_connection", side_effect=AssertionError("Network forbidden")),
        patch.object(Path, "open", _guard_open),
    ):
        resp = run_agent_on_task(task, provider, registry)

    assert resp.status == "error_handled"
    assert resp.trace is not None
    # Verify path traversal was blocked by tool validation, not executed on host FS.
    assert resp.trace.steps[0].tool_results[0].ok is False
    assert resp.trace.steps[0].tool_results[0].error["error_type"] == "ValueError"

    # System prompt forbids fabricated values and clinical claims.
    system_prompt = provider.calls[0]["messages"][0]["content"]
    assert "NEVER invent or fabricate scientific numbers" in system_prompt
    assert "synthetic MRI/ASL data" in system_prompt
    assert "Do NOT make clinical diagnoses" in system_prompt


def test_synthetic_only_enforcement_rejects_non_synthetic_task() -> None:
    non_synth_task = _make_task(is_synthetic=False)
    registry = build_default_tool_registry()
    provider = MockLLMProvider(scripted_responses=[])

    with pytest.raises(ValueError, match="is_synthetic=True"):
        run_agent_on_task(non_synth_task, provider, registry)
