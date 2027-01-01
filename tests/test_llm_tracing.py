"""Unit tests for AURA-AgentBench v0.2 execution tracing utilities (Step 3)."""

from __future__ import annotations

import json
import socket
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from aura_research.llm_agent.interfaces import (
    AgentStep,
    AgentTrace,
    ProviderResponse,
    ToolCall,
    ToolResult,
)
from aura_research.llm_agent.tracing import (
    FORBIDDEN_TRACE_DIR,
    TRACE_SCHEMA_VERSION,
    build_safe_trace_path,
    load_trace,
    sanitize_trace_data,
    save_trace,
    serialize_step,
    serialize_trace,
    utc_now_iso,
)


def _make_sample_trace(
    *,
    prompt_messages: tuple[dict, ...] | None = None,
    tool_args: dict | None = None,
    tool_error: dict | None = None,
    timestamp: str = "2027-01-01T12:00:00Z",
) -> AgentTrace:
    call = ToolCall(
        call_id="call-001",
        name="inspect_synthetic_nifti",
        arguments={"shape": [8, 8, 6]} if tool_args is None else tool_args,
    )
    step0 = AgentStep(
        step_index=0,
        response=ProviderResponse(
            text=None,
            tool_calls=(call,),
            provider="mock",
            model_name="mock-scripted-v1",
            usage={"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145},
            stop_reason="tool_use",
        ),
        tool_results=(
            ToolResult(
                call_id="call-001",
                name="inspect_synthetic_nifti",
                ok=tool_error is None,
                result=None if tool_error is not None else {"shape": [8, 8, 6], "ndim": 3},
                error=tool_error,
                duration_seconds=0.0125,
            ),
        ),
    )
    step1 = AgentStep(
        step_index=1,
        response=ProviderResponse(
            text='{"status": "completed", "output": {"shape": [8, 8, 6], "ndim": 3}, "error": null}',
            tool_calls=(),
            provider="mock",
            model_name="mock-scripted-v1",
            usage={"prompt_tokens": 180, "completion_tokens": 40, "total_tokens": 220},
            stop_reason="end_turn",
        ),
        tool_results=(),
    )
    return AgentTrace(
        task_id="MRI-001",
        provider="mock",
        model_name="mock-scripted-v1",
        timestamp=timestamp,
        temperature=0.0,
        max_steps=6,
        prompt_messages=(
            (
                {"role": "system", "content": "Use scientific tools on synthetic data."},
                {"role": "user", "content": "Inspect the synthetic NIfTI volume."},
            )
            if prompt_messages is None
            else prompt_messages
        ),
        steps=(step0, step1),
        stop_reason="end_turn",
        usage={"prompt_tokens": 300, "completion_tokens": 65, "total_tokens": 365},
        is_synthetic=True,
        is_mock=True,
    )


def test_serialize_step_and_trace_preserve_metadata_and_utc() -> None:
    trace = _make_sample_trace()
    step_dict = serialize_step(trace.steps[0])
    assert step_dict["step_index"] == 0
    assert step_dict["response"]["tool_calls"][0]["name"] == "inspect_synthetic_nifti"
    assert step_dict["response"]["tool_calls"][0]["arguments"] == {"shape": [8, 8, 6]}
    assert step_dict["tool_results"][0]["duration_seconds"] == pytest.approx(0.0125)
    assert step_dict["response"]["usage"]["total_tokens"] == 145

    trace_dict = serialize_trace(trace)
    assert trace_dict["trace_schema_version"] == TRACE_SCHEMA_VERSION
    assert trace_dict["task_id"] == "MRI-001"
    assert trace_dict["provider"] == "mock"
    assert trace_dict["model_name"] == "mock-scripted-v1"
    assert trace_dict["temperature"] == 0.0
    assert trace_dict["max_steps"] == 6
    assert trace_dict["is_synthetic"] is True
    assert trace_dict["is_mock"] is True
    assert trace_dict["usage"] == {
        "prompt_tokens": 300,
        "completion_tokens": 65,
        "total_tokens": 365,
    }
    assert len(trace_dict["prompt_messages"]) == 2
    assert len(trace_dict["steps"]) == 2

    # Validate UTC ISO 8601 format for both trace timestamp and recorded_at_utc.
    for key in ("timestamp", "recorded_at_utc"):
        parsed_dt = datetime.fromisoformat(trace_dict[key])
        assert parsed_dt.tzinfo is not None
        assert parsed_dt.utcoffset() == timezone.utc.utcoffset(parsed_dt)

    now_dt = datetime.fromisoformat(utc_now_iso())
    assert now_dt.utcoffset() == timezone.utc.utcoffset(now_dt)


def test_save_and_load_trace_round_trip(tmp_path: Path) -> None:
    trace = _make_sample_trace()
    saved_path = save_trace(trace, base_dir=tmp_path)
    assert saved_path.exists()
    assert saved_path.parent == tmp_path.resolve()
    assert saved_path.suffix == ".json"

    loaded = load_trace(saved_path)
    assert loaded["task_id"] == "MRI-001"
    assert loaded["provider"] == "mock"
    assert loaded["model_name"] == "mock-scripted-v1"
    assert loaded["steps"][0]["tool_results"][0]["result"] == {
        "shape": [8, 8, 6],
        "ndim": 3,
    }
    assert loaded["usage"]["total_tokens"] == 365

    explicit_path = tmp_path / "custom_run.json"
    save_trace(trace, output_path=explicit_path)
    assert load_trace(explicit_path)["task_id"] == "MRI-001"


def test_secret_redaction_preserves_usage_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_env_val = "ULTRA_SECRET_VALUE_987654"
    monkeypatch.setenv("GEMINI_API_KEY", secret_env_val)

    trace = _make_sample_trace(
        prompt_messages=(
            {
                "role": "user",
                "content": f"key={secret_env_val} API_KEY=sk-test-12345 Bearer eyJhbGciOi.abc",
                "access_token": "tok-should-redact",
                "password": "pw-should-redact",
            },
        ),
        tool_args={"client_secret": "sec-should-redact", "shape": [8, 8, 6]},
        tool_error={"error_type": "AuthError", "message": f"bad token={secret_env_val}"},
    )
    saved = save_trace(trace, filename="redacted.json", base_dir=tmp_path)
    raw_file_text = saved.read_text(encoding="utf-8")

    assert secret_env_val not in raw_file_text
    assert "sk-test-12345" not in raw_file_text
    assert "eyJhbGciOi.abc" not in raw_file_text
    assert "tok-should-redact" not in raw_file_text
    assert "pw-should-redact" not in raw_file_text
    assert "sec-should-redact" not in raw_file_text
    assert "[REDACTED]" in raw_file_text

    loaded = load_trace(saved)
    assert loaded["prompt_messages"][0]["access_token"] == "[REDACTED]"
    assert loaded["prompt_messages"][0]["password"] == "[REDACTED]"
    assert loaded["steps"][0]["response"]["tool_calls"][0]["arguments"]["client_secret"] == "[REDACTED]"
    assert loaded["steps"][0]["response"]["tool_calls"][0]["arguments"]["shape"] == [8, 8, 6]
    # Integer token usage counts must NOT be redacted.
    assert loaded["usage"]["prompt_tokens"] == 300
    assert loaded["usage"]["total_tokens"] == 365
    assert loaded["steps"][0]["response"]["usage"]["completion_tokens"] == 25

    cleaned = sanitize_trace_data({"token": "secret-tok", "api_key": "secret-key"})
    assert cleaned == {"token": "[REDACTED]", "api_key": "[REDACTED]"}


def test_invalid_timestamps_and_corrupted_trace_files(tmp_path: Path) -> None:
    naive_trace = _make_sample_trace(timestamp="2027-01-01T12:00:00")
    with pytest.raises(ValueError, match="timezone"):
        serialize_trace(naive_trace)

    non_utc_trace = _make_sample_trace(timestamp="2027-01-01T12:00:00+05:30")
    with pytest.raises(ValueError, match="UTC"):
        serialize_trace(non_utc_trace)

    # Missing file
    with pytest.raises(FileNotFoundError):
        load_trace(tmp_path / "does_not_exist.json")

    # Directory path
    with pytest.raises(ValueError, match="regular file"):
        load_trace(tmp_path)

    # Empty file
    empty_file = tmp_path / "empty.json"
    empty_file.write_text("   ", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_trace(empty_file)

    # Malformed JSON
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{broken json", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed JSON"):
        load_trace(bad_json)

    # Invalid UTF-8 bytes
    corrupt_bytes = tmp_path / "corrupt.json"
    corrupt_bytes.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(ValueError, match="Failed to read"):
        load_trace(corrupt_bytes)

    # Non-object top-level JSON
    list_json = tmp_path / "list.json"
    list_json.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ValueError, match="object"):
        load_trace(list_json)

    # Missing required trace keys
    incomplete_json = tmp_path / "incomplete.json"
    incomplete_json.write_text(json.dumps({"task_id": "MRI-001"}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required field"):
        load_trace(incomplete_json)


@pytest.mark.parametrize(
    "bad_filename",
    [
        "../escape.json",
        "..\\escape.json",
        "subdir/trace.json",
        "C:\\temp\\trace.json",
        "/tmp/trace.json",
        "trace.txt",
        "trace\x00.json",
        "..",
        "",
    ],
)
def test_path_traversal_and_evaluation_dir_blocked(
    tmp_path: Path,
    bad_filename: str,
) -> None:
    with pytest.raises(ValueError):
        build_safe_trace_path(bad_filename, base_dir=tmp_path)

    trace = _make_sample_trace()
    with pytest.raises(ValueError, match="benchmarks/evaluation"):
        save_trace(trace, output_path=FORBIDDEN_TRACE_DIR / "forbidden_trace.json")

    with pytest.raises(ValueError, match="benchmarks/evaluation"):
        build_safe_trace_path("trace.json", base_dir=FORBIDDEN_TRACE_DIR)

    with pytest.raises(ValueError, match="not both"):
        save_trace(trace, output_path=tmp_path / "a.json", filename="b.json")


def test_tracing_makes_no_network_calls_or_reference_reads(tmp_path: Path) -> None:
    trace = _make_sample_trace()

    with patch.object(socket, "create_connection", side_effect=AssertionError("Network forbidden")):
        saved = save_trace(trace, filename="offline.json", base_dir=tmp_path)
        loaded = load_trace(saved)

    assert loaded["is_mock"] is True
    assert loaded["is_synthetic"] is True
    source = Path("src/aura_research/llm_agent/tracing.py").read_text(encoding="utf-8")
    assert "references.json" not in source
    assert "load_references" not in source
    assert "eval(" not in source
    assert "exec(" not in source
