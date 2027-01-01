"""Typed data contracts for AURA-AgentBench v0.2 LLM agent components.

All dataclasses use the Python standard library only and validate basic field
types eagerly so invalid payloads fail loudly rather than propagating silently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

VALID_AGENT_STATUSES: tuple[str, ...] = (
    "completed",
    "error_handled",
    "controlled_failure",
    "failed",
)


def _require_non_empty_str(value: Any, field_name: str) -> str:
    """Validate that ``value`` is a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Field '{field_name}' must be a non-empty string.")
    return value


def _require_dict(value: Any, field_name: str) -> dict[str, Any]:
    """Validate that ``value`` is a dictionary."""
    if not isinstance(value, dict):
        raise TypeError(
            f"Field '{field_name}' must be a dict, got {type(value).__name__}."
        )
    return value


def _validate_usage(usage: Any) -> None:
    """Validate optional token-usage dictionary (str keys, non-bool int values)."""
    if usage is None:
        return
    if not isinstance(usage, dict):
        raise TypeError(f"Field 'usage' must be a dict or None, got {type(usage).__name__}.")
    for key, val in usage.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("All keys in 'usage' must be non-empty strings.")
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(
                f"Usage value for '{key}' must be a non-negative int, got {val!r}."
            )


@dataclass(frozen=True)
class ToolCall:
    """A single structured tool invocation requested by a model provider."""

    call_id: str
    name: str
    arguments: dict[str, Any]

    def __post_init__(self) -> None:
        _require_non_empty_str(self.call_id, "call_id")
        _require_non_empty_str(self.name, "name")
        _require_dict(self.arguments, "arguments")

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary copy suitable for JSON serialization."""
        return {
            "call_id": self.call_id,
            "name": self.name,
            "arguments": dict(self.arguments),
        }


@dataclass(frozen=True)
class ToolResult:
    """Structured result returned after dispatching a :class:`ToolCall`."""

    call_id: str
    name: str
    ok: bool
    result: dict[str, Any] | None = None
    error: dict[str, str] | None = None
    duration_seconds: float = 0.0

    def __post_init__(self) -> None:
        _require_non_empty_str(self.call_id, "call_id")
        _require_non_empty_str(self.name, "name")
        if not isinstance(self.ok, bool):
            raise TypeError(
                f"Field 'ok' must be a bool, got {type(self.ok).__name__}."
            )
        if self.result is not None:
            _require_dict(self.result, "result")
        if self.error is not None:
            _require_dict(self.error, "error")
        if isinstance(self.duration_seconds, bool) or not isinstance(
            self.duration_seconds, (int, float)
        ):
            raise TypeError(
                "Field 'duration_seconds' must be a number, "
                f"got {type(self.duration_seconds).__name__}."
            )
        if not math.isfinite(float(self.duration_seconds)) or self.duration_seconds < 0.0:
            raise ValueError(
                "Field 'duration_seconds' must be finite and >= 0, "
                f"got {self.duration_seconds!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary copy suitable for JSON serialization."""
        return {
            "call_id": self.call_id,
            "name": self.name,
            "ok": self.ok,
            "result": None if self.result is None else dict(self.result),
            "error": None if self.error is None else dict(self.error),
            "duration_seconds": float(self.duration_seconds),
        }


@dataclass(frozen=True)
class ProviderResponse:
    """Normalized response returned by any :class:`LLMProvider` adapter.

    Either ``text`` (a final answer) or ``tool_calls`` (one or more requested
    tools) may be populated; both may also be empty so callers can test and
    handle empty model responses explicitly.
    """

    text: str | None
    tool_calls: tuple[ToolCall, ...]
    provider: str
    model_name: str
    usage: dict[str, int] | None = None
    stop_reason: str | None = None

    def __post_init__(self) -> None:
        if self.text is not None and not isinstance(self.text, str):
            raise TypeError(
                f"Field 'text' must be a str or None, got {type(self.text).__name__}."
            )
        if not isinstance(self.tool_calls, tuple):
            raise TypeError(
                f"Field 'tool_calls' must be a tuple of ToolCall, got {type(self.tool_calls).__name__}."
            )
        for item in self.tool_calls:
            if not isinstance(item, ToolCall):
                raise TypeError(
                    "All items in 'tool_calls' must be ToolCall instances, "
                    f"got {type(item).__name__}."
                )
        _require_non_empty_str(self.provider, "provider")
        _require_non_empty_str(self.model_name, "model_name")
        _validate_usage(self.usage)
        if self.stop_reason is not None and not isinstance(self.stop_reason, str):
            raise TypeError(
                "Field 'stop_reason' must be a str or None, "
                f"got {type(self.stop_reason).__name__}."
            )

    @property
    def is_empty(self) -> bool:
        """Return True if neither text content nor tool calls were returned."""
        has_text = isinstance(self.text, str) and bool(self.text.strip())
        return not has_text and len(self.tool_calls) == 0

    @property
    def has_tool_calls(self) -> bool:
        """Return True if the provider requested at least one tool call."""
        return len(self.tool_calls) > 0

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary copy suitable for JSON serialization."""
        return {
            "text": self.text,
            "tool_calls": [call.to_dict() for call in self.tool_calls],
            "provider": self.provider,
            "model_name": self.model_name,
            "usage": None if self.usage is None else dict(self.usage),
            "stop_reason": self.stop_reason,
        }


@dataclass(frozen=True)
class AgentStep:
    """One turn of an agent execution loop (model response + tool results)."""

    step_index: int
    response: ProviderResponse
    tool_results: tuple[ToolResult, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.step_index, bool) or not isinstance(self.step_index, int):
            raise TypeError(
                f"Field 'step_index' must be an int, got {type(self.step_index).__name__}."
            )
        if self.step_index < 0:
            raise ValueError(
                f"Field 'step_index' must be >= 0, got {self.step_index!r}."
            )
        if not isinstance(self.response, ProviderResponse):
            raise TypeError(
                "Field 'response' must be a ProviderResponse, "
                f"got {type(self.response).__name__}."
            )
        if not isinstance(self.tool_results, tuple):
            raise TypeError(
                "Field 'tool_results' must be a tuple of ToolResult, "
                f"got {type(self.tool_results).__name__}."
            )
        for item in self.tool_results:
            if not isinstance(item, ToolResult):
                raise TypeError(
                    "All items in 'tool_results' must be ToolResult instances, "
                    f"got {type(item).__name__}."
                )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary copy suitable for JSON serialization."""
        return {
            "step_index": self.step_index,
            "response": self.response.to_dict(),
            "tool_results": [result.to_dict() for result in self.tool_results],
        }


@dataclass(frozen=True)
class AgentTrace:
    """Full audit record for one agent task execution (no secrets allowed)."""

    task_id: str
    provider: str
    model_name: str
    timestamp: str
    temperature: float = 0.0
    max_steps: int = 6
    prompt_messages: tuple[dict[str, Any], ...] = ()
    steps: tuple[AgentStep, ...] = ()
    stop_reason: str | None = None
    usage: dict[str, int] | None = None
    is_synthetic: bool = True
    is_mock: bool = False

    def __post_init__(self) -> None:
        _require_non_empty_str(self.task_id, "task_id")
        _require_non_empty_str(self.provider, "provider")
        _require_non_empty_str(self.model_name, "model_name")
        _require_non_empty_str(self.timestamp, "timestamp")
        if isinstance(self.temperature, bool) or not isinstance(
            self.temperature, (int, float)
        ):
            raise TypeError(
                f"Field 'temperature' must be a number, got {type(self.temperature).__name__}."
            )
        if not math.isfinite(float(self.temperature)) or self.temperature < 0.0:
            raise ValueError(
                f"Field 'temperature' must be finite and >= 0, got {self.temperature!r}."
            )
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int):
            raise TypeError(
                f"Field 'max_steps' must be an int, got {type(self.max_steps).__name__}."
            )
        if self.max_steps <= 0:
            raise ValueError(f"Field 'max_steps' must be > 0, got {self.max_steps!r}.")
        if not isinstance(self.prompt_messages, tuple):
            raise TypeError(
                "Field 'prompt_messages' must be a tuple of dicts, "
                f"got {type(self.prompt_messages).__name__}."
            )
        for msg in self.prompt_messages:
            _require_dict(msg, "prompt_messages[]")
        if not isinstance(self.steps, tuple):
            raise TypeError(
                f"Field 'steps' must be a tuple of AgentStep, got {type(self.steps).__name__}."
            )
        for step in self.steps:
            if not isinstance(step, AgentStep):
                raise TypeError(
                    "All items in 'steps' must be AgentStep instances, "
                    f"got {type(step).__name__}."
                )
        if self.stop_reason is not None and not isinstance(self.stop_reason, str):
            raise TypeError(
                "Field 'stop_reason' must be a str or None, "
                f"got {type(self.stop_reason).__name__}."
            )
        _validate_usage(self.usage)
        if not isinstance(self.is_synthetic, bool):
            raise TypeError("Field 'is_synthetic' must be a bool.")
        if not isinstance(self.is_mock, bool):
            raise TypeError("Field 'is_mock' must be a bool.")

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary copy suitable for JSON serialization."""
        return {
            "task_id": self.task_id,
            "provider": self.provider,
            "model_name": self.model_name,
            "timestamp": self.timestamp,
            "temperature": float(self.temperature),
            "max_steps": self.max_steps,
            "prompt_messages": [dict(msg) for msg in self.prompt_messages],
            "steps": [step.to_dict() for step in self.steps],
            "stop_reason": self.stop_reason,
            "usage": None if self.usage is None else dict(self.usage),
            "is_synthetic": self.is_synthetic,
            "is_mock": self.is_mock,
        }


@dataclass(frozen=True)
class AgentResponse:
    """Final structured outcome produced by an agent run for one benchmark task."""

    task_id: str
    status: str
    output: dict[str, Any] | None
    error: dict[str, str] | None
    provider: str
    model_name: str
    runner_is_llm_agent: bool
    is_synthetic: bool = True
    trace: AgentTrace | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.task_id, "task_id")
        if self.status not in VALID_AGENT_STATUSES:
            raise ValueError(
                f"Field 'status' must be one of {list(VALID_AGENT_STATUSES)}, "
                f"got {self.status!r}."
            )
        if self.output is not None:
            _require_dict(self.output, "output")
        if self.error is not None:
            _require_dict(self.error, "error")
        _require_non_empty_str(self.provider, "provider")
        _require_non_empty_str(self.model_name, "model_name")
        if not isinstance(self.runner_is_llm_agent, bool):
            raise TypeError("Field 'runner_is_llm_agent' must be a bool.")
        if not isinstance(self.is_synthetic, bool):
            raise TypeError("Field 'is_synthetic' must be a bool.")
        if self.trace is not None and not isinstance(self.trace, AgentTrace):
            raise TypeError(
                f"Field 'trace' must be an AgentTrace or None, got {type(self.trace).__name__}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary copy suitable for JSON serialization."""
        return {
            "task_id": self.task_id,
            "status": self.status,
            "output": None if self.output is None else dict(self.output),
            "error": None if self.error is None else dict(self.error),
            "provider": self.provider,
            "model_name": self.model_name,
            "runner_is_llm_agent": self.runner_is_llm_agent,
            "is_synthetic": self.is_synthetic,
            "trace": None if self.trace is None else self.trace.to_dict(),
        }
