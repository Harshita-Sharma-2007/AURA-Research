"""Unit tests for the provider-independent ToolRegistry (Step 2)."""

from __future__ import annotations

import json

import pytest

from aura_research.llm_agent.interfaces import ToolCall
from aura_research.llm_agent.registry import ToolRegistry
from aura_research.llm_agent.tools import build_default_tool_registry


def test_registry_register_schemas_and_duplicate_rejection() -> None:
    """Registry stores tools, returns copied schemas, and rejects duplicates."""
    registry = ToolRegistry()
    registry.register(
        name="echo_num",
        description="Return the provided number.",
        parameters_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["value"],
            "properties": {"value": {"type": "number"}},
        },
        fn=lambda value: {"value": value},
    )

    schemas = registry.schemas()
    assert len(schemas) == 1
    assert schemas[0]["name"] == "echo_num"
    schemas[0]["description"] = "mutated"
    assert registry.schemas()[0]["description"] == "Return the provided number."

    with pytest.raises(ValueError, match="already registered"):
        registry.register(
            name="echo_num",
            description="dup",
            parameters_schema={"type": "object"},
            fn=lambda: {},
        )

    with pytest.raises(ValueError, match="type='object'"):
        registry.register(
            name="bad_schema",
            description="invalid",
            parameters_schema={"type": "array"},
            fn=lambda: {},
        )


def test_registry_dispatch_success_and_timing() -> None:
    """Dispatching a valid ToolCall returns a JSON-serializable ToolResult."""
    registry = build_default_tool_registry()
    call = ToolCall(
        call_id="c1",
        name="compute_intensity_qc",
        arguments={
            "shape": [2, 2, 1],
            "levels": [1.0, 3.0],
            "repeats_per_level": 2,
            "nan_count": 0,
        },
    )
    res = registry.dispatch(call)
    assert res.ok is True
    assert res.call_id == "c1"
    assert res.name == "compute_intensity_qc"
    assert res.result is not None
    assert res.result["mean"] == pytest.approx(2.0)
    assert res.error is None
    assert res.duration_seconds >= 0.0
    assert json.loads(json.dumps(res.to_dict())) == res.to_dict()


def test_registry_rejects_unknown_missing_unexpected_and_bad_types() -> None:
    """Registry converts invalid calls into structured ToolResult errors."""
    registry = build_default_tool_registry()

    unknown = registry.dispatch(
        ToolCall(call_id="c1", name="run_shell_command", arguments={"cmd": "dir"})
    )
    assert unknown.ok is False
    assert unknown.error is not None
    assert unknown.error["error_type"] == "UnknownToolError"

    missing = registry.dispatch(
        ToolCall(call_id="c2", name="compute_intensity_qc", arguments={"shape": [2, 2, 1]})
    )
    assert missing.ok is False
    assert missing.error is not None
    assert missing.error["error_type"] == "ArgumentValidationError"
    assert "Missing required" in missing.error["message"]

    extra = registry.dispatch(
        ToolCall(
            call_id="c3",
            name="inspect_synthetic_nifti",
            arguments={"unexpected_arg": 123},
        )
    )
    assert extra.ok is False
    assert extra.error["error_type"] == "ArgumentValidationError"
    assert "Unexpected argument" in extra.error["message"]

    bool_for_int = registry.dispatch(
        ToolCall(
            call_id="c4",
            name="inspect_synthetic_nifti",
            arguments={"seed": True},
        )
    )
    assert bool_for_int.ok is False
    assert bool_for_int.error["error_type"] == "ArgumentValidationError"

    bad_enum = registry.dispatch(
        ToolCall(
            call_id="c5",
            name="validate_asl_metadata",
            arguments={"case": "fabricated_case"},
        )
    )
    assert bad_enum.ok is False
    assert bad_enum.error["error_type"] == "ArgumentValidationError"

    with pytest.raises(TypeError, match="ToolCall"):
        registry.dispatch({"name": "inspect_synthetic_nifti"})  # type: ignore[arg-type]


def test_registry_catches_exceptions_and_redacts_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exceptions become structured errors without tracebacks or leaked env secrets."""
    fake_secret = "FAKE_TEST_API_KEY_123456"
    monkeypatch.setenv("GEMINI_API_KEY", fake_secret)

    registry = ToolRegistry()
    registry.register(
        name="failing_tool",
        description="Raises a controlled error.",
        parameters_schema={"type": "object", "properties": {}, "additionalProperties": False},
        fn=lambda: (_ for _ in ()).throw(RuntimeError(f"boom {fake_secret}")),
    )

    res = registry.dispatch(ToolCall(call_id="c1", name="failing_tool", arguments={}))
    assert res.ok is False
    assert res.error is not None
    assert res.error["error_type"] == "RuntimeError"
    assert fake_secret not in res.error["message"]
    assert "[REDACTED]" in res.error["message"]
    assert "Traceback" not in res.error["message"]
