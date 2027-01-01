"""Provider-independent tool registry and safe dispatcher for AURA-AgentBench v0.2."""

from __future__ import annotations

import copy
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from aura_research.llm_agent.interfaces import ToolCall, ToolResult

_SECRET_ENV_SUBSTRINGS = ("API_KEY", "SECRET", "TOKEN", "PASSWORD")


@dataclass(frozen=True)
class _RegisteredTool:
    """Internal entry describing one allowed scientific tool."""

    name: str
    description: str
    parameters_schema: dict[str, Any]
    fn: Callable[..., dict[str, Any]]


def _redact_env_secrets(message: str) -> str:
    """Scrub any active secret environment-variable values from error text."""
    sanitized = message
    for key, value in os.environ.items():
        if value and len(value) >= 8 and any(tag in key.upper() for tag in _SECRET_ENV_SUBSTRINGS):
            sanitized = sanitized.replace(value, "[REDACTED]")
    return sanitized


def _matches_json_type(value: Any, schema_type: str) -> bool:
    """Check one JSON Schema primitive type strictly (booleans never match numbers)."""
    if schema_type == "null":
        return value is None
    if schema_type == "boolean":
        return isinstance(value, bool)
    if schema_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if schema_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if schema_type == "string":
        return isinstance(value, str)
    if schema_type == "array":
        return isinstance(value, list)
    if schema_type == "object":
        return isinstance(value, dict)
    return False


def _validate_value_against_schema(
    value: Any,
    prop_schema: dict[str, Any],
    arg_path: str,
) -> str | None:
    """Return an error string if ``value`` violates ``prop_schema``, else ``None``."""
    expected_type = prop_schema.get("type")
    if expected_type is not None:
        allowed_types = (
            expected_type if isinstance(expected_type, list) else [expected_type]
        )
        if not any(_matches_json_type(value, t) for t in allowed_types):
            return (
                f"Argument '{arg_path}' expected type {allowed_types}, "
                f"got {type(value).__name__}."
            )

    if value is None:
        return None

    enum_values = prop_schema.get("enum")
    if enum_values is not None and value not in enum_values:
        return (
            f"Argument '{arg_path}' must be one of {enum_values}, got {value!r}."
        )

    item_schema = prop_schema.get("items")
    if isinstance(value, list) and isinstance(item_schema, dict):
        for idx, item in enumerate(value):
            item_err = _validate_value_against_schema(
                item, item_schema, f"{arg_path}[{idx}]"
            )
            if item_err is not None:
                return item_err

    return None


def _validate_arguments(
    arguments: dict[str, Any],
    parameters_schema: dict[str, Any],
) -> str | None:
    """Validate required keys, unexpected keys, and JSON Schema argument types."""
    properties: dict[str, Any] = parameters_schema.get("properties", {})
    required: list[str] = parameters_schema.get("required", [])
    allow_extra = bool(parameters_schema.get("additionalProperties", False))

    missing = [key for key in required if key not in arguments]
    if missing:
        return f"Missing required argument(s): {missing}."

    if not allow_extra:
        unexpected = sorted(key for key in arguments if key not in properties)
        if unexpected:
            return f"Unexpected argument(s): {unexpected}."

    for key, value in arguments.items():
        prop_schema = properties.get(key)
        if isinstance(prop_schema, dict):
            err = _validate_value_against_schema(value, prop_schema, key)
            if err is not None:
                return err

    return None


class ToolRegistry:
    """Allowlist-enforcing registry and dispatcher for structured tool calls."""

    def __init__(self) -> None:
        self._tools: dict[str, _RegisteredTool] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters_schema: dict[str, Any],
        fn: Callable[..., dict[str, Any]],
    ) -> None:
        """Register one tool definition, rejecting duplicates and invalid schemas."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Tool name must be a non-empty string.")
        if name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered.")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"Tool '{name}' description must be a non-empty string.")
        if not isinstance(parameters_schema, dict) or parameters_schema.get("type") != "object":
            raise ValueError(
                f"Tool '{name}' parameters_schema must be a dict with type='object'."
            )
        if not callable(fn):
            raise TypeError(f"Tool '{name}' fn must be callable.")

        self._tools[name] = _RegisteredTool(
            name=name,
            description=description,
            parameters_schema=copy.deepcopy(parameters_schema),
            fn=fn,
        )

    def schemas(self) -> list[dict[str, Any]]:
        """Return provider-independent JSON schemas for all registered tools."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": copy.deepcopy(tool.parameters_schema),
            }
            for tool in self._tools.values()
        ]

    def dispatch(self, call: ToolCall) -> ToolResult:
        """Validate and execute a :class:`ToolCall`, returning a :class:`ToolResult`."""
        if not isinstance(call, ToolCall):
            raise TypeError(
                f"Expected a ToolCall instance, got {type(call).__name__}."
            )

        start = time.perf_counter()
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                result=None,
                error={
                    "error_type": "UnknownToolError",
                    "message": _redact_env_secrets(
                        f"Tool '{call.name}' is not registered."
                    ),
                },
                duration_seconds=time.perf_counter() - start,
            )

        arg_error = _validate_arguments(call.arguments, tool.parameters_schema)
        if arg_error is not None:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                result=None,
                error={
                    "error_type": "ArgumentValidationError",
                    "message": _redact_env_secrets(arg_error),
                },
                duration_seconds=time.perf_counter() - start,
            )

        try:
            output = tool.fn(**call.arguments)
            if not isinstance(output, dict):
                raise TypeError(
                    f"Tool '{call.name}' must return a dict, got {type(output).__name__}."
                )
            json.dumps(output)
        except Exception as exc:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                result=None,
                error={
                    "error_type": type(exc).__name__,
                    "message": _redact_env_secrets(str(exc)),
                },
                duration_seconds=time.perf_counter() - start,
            )

        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            ok=True,
            result=output,
            error=None,
            duration_seconds=time.perf_counter() - start,
        )
