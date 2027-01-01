"""Strict JSON output parser for AURA-AgentBench v0.2 final agent responses.

IMPORTANT:
- Validates raw model response text against the existing ``AgentResponse``
  status contract and the task's ``required_output_fields`` list.
- Enforces strict RFC 8259 JSON (rejects malformed JSON, ``NaN``, ``Infinity``).
- Never accesses ``benchmarks/evaluation/references.json`` or any expected answers.
- Never silently converts invalid output into a successful response.
- Does NOT expose raw stack traces and is NOT itself an AI agent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from aura_research.agent_bench.schema import validate_task_definition
from aura_research.llm_agent.interfaces import VALID_AGENT_STATUSES

ALLOWED_TOP_LEVEL_KEYS: frozenset[str] = frozenset({"status", "output", "error"})
ERROR_REQUIRED_STATUSES: frozenset[str] = frozenset(
    {"error_handled", "controlled_failure", "failed"}
)
REQUIRED_ERROR_KEYS: tuple[str, ...] = ("error_type", "message")


class OutputParseError(ValueError):
    """Structured parsing/validation error raised for invalid final model output."""

    def __init__(
        self,
        error_type: str,
        message: str,
        details: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.message = message
        self.details = list(details) if details else []

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation without tracebacks."""
        return {
            "error_type": self.error_type,
            "message": self.message,
            "details": list(self.details),
        }


@dataclass(frozen=True)
class ParsedFinalResponse:
    """Normalized outcome of parsing and validating one raw model response."""

    ok: bool
    status: str | None
    output: dict[str, Any] | None
    error: dict[str, str] | None
    raw_text: str
    parse_error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary copy suitable for JSON serialization."""
        return {
            "ok": self.ok,
            "status": self.status,
            "output": None if self.output is None else dict(self.output),
            "error": None if self.error is None else dict(self.error),
            "parse_error": None if self.parse_error is None else dict(self.parse_error),
        }


def _reject_non_standard_constant(token: str) -> Any:
    """Reject non-standard JSON constants such as ``NaN`` and ``Infinity``."""
    raise ValueError(f"Non-standard JSON constant is not allowed: {token!r}.")


def _failure(
    raw_text: str,
    error_type: str,
    message: str,
    details: list[str] | None = None,
) -> ParsedFinalResponse:
    """Build a structured failure :class:`ParsedFinalResponse`."""
    return ParsedFinalResponse(
        ok=False,
        status=None,
        output=None,
        error=None,
        raw_text=raw_text,
        parse_error=OutputParseError(
            error_type=error_type,
            message=message,
            details=details,
        ).to_dict(),
    )


def _validate_error_object(error_value: Any, status: str) -> tuple[dict[str, str] | None, str | None]:
    """Validate the ``error`` field consistently across all supported statuses."""
    if status == "completed":
        if error_value is not None:
            return (
                None,
                "Field 'error' must be null (or omitted) when status is 'completed'.",
            )
        return (None, None)

    if not isinstance(error_value, dict):
        return (
            None,
            f"Field 'error' must be a dict when status is {status!r}, "
            f"got {type(error_value).__name__}.",
        )

    missing_keys = [key for key in REQUIRED_ERROR_KEYS if key not in error_value]
    if missing_keys:
        return (
            None,
            f"Field 'error' is missing required key(s): {missing_keys}.",
        )

    normalized: dict[str, str] = {}
    for key, val in error_value.items():
        if not isinstance(key, str) or not key.strip():
            return (None, "All keys in 'error' must be non-empty strings.")
        if not isinstance(val, str):
            return (
                None,
                f"Field 'error.{key}' must be a string, got {type(val).__name__}.",
            )
        if key in REQUIRED_ERROR_KEYS and not val.strip():
            return (None, f"Field 'error.{key}' must be a non-empty string.")
        normalized[key] = val

    return (normalized, None)


def parse_final_response(
    raw_text: Any,
    task: dict[str, Any],
) -> ParsedFinalResponse:
    """Parse and strictly validate raw LLM final response text for ``task``.

    Expected JSON structure:

    .. code-block:: json

        {
          "status": "completed",
          "output": {},
          "error": null
        }

    Validation rules:
    - ``task`` is validated via ``validate_task_definition(task)`` (which also
      forbids answer-leakage keys and guarantees ``required_output_fields``).
    - ``raw_text`` must be a non-empty string containing strict JSON whose
      top-level value is an object (dict).
    - Unexpected top-level keys outside ``{"status", "output", "error"}`` are
      rejected.
    - ``status`` must be one of ``VALID_AGENT_STATUSES``.
    - ``output`` must always be present:
      - ``completed``, ``error_handled``, ``controlled_failure``: must be a
        dict containing all keys listed in ``task["required_output_fields"]``.
      - ``failed``: must be a dict or ``None``.
    - ``error`` must be ``null`` (or omitted) for ``completed`` and must be a
      ``dict[str, str]`` containing non-empty ``error_type`` and ``message``
      keys for ``error_handled``, ``controlled_failure``, and ``failed``.

    Returns a :class:`ParsedFinalResponse` without raising on invalid model
    output. Invalid ``task`` definitions still raise ``TypeError``/``ValueError``.
    """
    validated_task = validate_task_definition(task)

    if not isinstance(raw_text, str):
        return _failure(
            raw_text="",
            error_type="InvalidResponseTypeError",
            message=(
                "Raw model response must be a string, "
                f"got {type(raw_text).__name__}."
            ),
        )

    stripped = raw_text.strip()
    if not stripped:
        return _failure(
            raw_text=raw_text,
            error_type="EmptyResponseError",
            message="Raw model response is empty or whitespace-only.",
        )

    try:
        payload = json.loads(stripped, parse_constant=_reject_non_standard_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        return _failure(
            raw_text=raw_text,
            error_type="MalformedJSONError",
            message=f"Raw model response is not valid strict JSON: {exc}",
        )

    if not isinstance(payload, dict):
        return _failure(
            raw_text=raw_text,
            error_type="NonObjectJSONError",
            message=(
                "Top-level JSON response must be an object (dict), "
                f"got {type(payload).__name__}."
            ),
        )

    unexpected_keys = sorted(key for key in payload if key not in ALLOWED_TOP_LEVEL_KEYS)
    if unexpected_keys:
        return _failure(
            raw_text=raw_text,
            error_type="UnexpectedTopLevelKeysError",
            message=f"Response contains unexpected top-level key(s): {unexpected_keys}.",
            details=unexpected_keys,
        )

    if "status" not in payload:
        return _failure(
            raw_text=raw_text,
            error_type="MissingStatusError",
            message="Response is missing required top-level field 'status'.",
        )

    status = payload["status"]
    if not isinstance(status, str) or status not in VALID_AGENT_STATUSES:
        return _failure(
            raw_text=raw_text,
            error_type="UnsupportedStatusError",
            message=(
                f"Unsupported status {status!r}; expected one of "
                f"{list(VALID_AGENT_STATUSES)}."
            ),
        )

    if "output" not in payload:
        return _failure(
            raw_text=raw_text,
            error_type="MissingOutputError",
            message="Response is missing required top-level field 'output'.",
        )

    output = payload["output"]
    if status == "failed":
        if output is not None and not isinstance(output, dict):
            return _failure(
                raw_text=raw_text,
                error_type="InvalidOutputTypeError",
                message=(
                    "Field 'output' must be a dict or null when status is 'failed', "
                    f"got {type(output).__name__}."
                ),
            )
    else:
        if not isinstance(output, dict):
            return _failure(
                raw_text=raw_text,
                error_type="InvalidOutputTypeError",
                message=(
                    f"Field 'output' must be a dict when status is {status!r}, "
                    f"got {type(output).__name__}."
                ),
            )
        missing_fields = [
            field
            for field in validated_task["required_output_fields"]
            if field not in output
        ]
        if missing_fields:
            return _failure(
                raw_text=raw_text,
                error_type="MissingRequiredOutputFieldsError",
                message=(
                    "Field 'output' is missing required task field(s): "
                    f"{missing_fields}."
                ),
                details=missing_fields,
            )

    if status in ERROR_REQUIRED_STATUSES and "error" not in payload:
        return _failure(
            raw_text=raw_text,
            error_type="MissingErrorFieldError",
            message=(
                f"Response must include field 'error' when status is {status!r}."
            ),
        )

    normalized_error, error_validation_msg = _validate_error_object(
        payload.get("error"),
        status=status,
    )
    if error_validation_msg is not None:
        return _failure(
            raw_text=raw_text,
            error_type="InvalidErrorStructureError",
            message=error_validation_msg,
        )

    return ParsedFinalResponse(
        ok=True,
        status=status,
        output=None if output is None else dict(output),
        error=normalized_error,
        raw_text=raw_text,
        parse_error=None,
    )


def parse_final_response_or_raise(
    raw_text: Any,
    task: dict[str, Any],
) -> ParsedFinalResponse:
    """Same as :func:`parse_final_response`, raising :class:`OutputParseError` on failure."""
    parsed = parse_final_response(raw_text, task)
    if not parsed.ok:
        err = parsed.parse_error or {}
        raise OutputParseError(
            error_type=str(err.get("error_type", "OutputParseError")),
            message=str(err.get("message", "Failed to parse final model response.")),
            details=list(err.get("details", [])),
        )
    return parsed
