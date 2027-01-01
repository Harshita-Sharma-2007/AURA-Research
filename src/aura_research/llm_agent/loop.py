"""Multi-step AI agent execution loop for AURA-AgentBench v0.2 (Step 4).

IMPORTANT:
- Orchestrates structured tool-calling turns between an :class:`LLMProvider`
  and a :class:`ToolRegistry`, validates final output with ``output_parser.py``,
  and records sanitized execution traces via ``tracing.py``.
- Never accesses benchmark evaluation reference answers or reference loaders.
- Never performs arbitrary shell execution, arbitrary host filesystem reads,
  or direct network calls.
- Restricted strictly to synthetic MRI/ASL data and non-clinical outputs.
"""

from __future__ import annotations

import json
import math
from typing import Any

from aura_research.agent_bench.schema import validate_task_definition
from aura_research.llm_agent.interfaces import (
    AgentResponse,
    AgentStep,
    AgentTrace,
    ProviderResponse,
    ToolResult,
)
from aura_research.llm_agent.output_parser import parse_final_response
from aura_research.llm_agent.providers.base import LLMProvider
from aura_research.llm_agent.providers.mock import MockLLMProvider
from aura_research.llm_agent.registry import ToolRegistry
from aura_research.llm_agent.tracing import sanitize_trace_data, utc_now_iso

DEFAULT_MAX_STEPS = 6
HARD_MAX_STEPS = 20
MIN_TEMPERATURE = 0.0
MAX_TEMPERATURE = 2.0


def _validate_loop_parameters(
    provider: Any,
    registry: Any,
    max_steps: Any,
    temperature: Any,
) -> tuple[int, float]:
    """Validate provider, registry, ``max_steps``, and ``temperature`` strictly."""
    if not isinstance(provider, LLMProvider):
        raise TypeError(
            "provider must implement the LLMProvider protocol, "
            f"got {type(provider).__name__}."
        )
    if not isinstance(provider.provider_name, str) or not provider.provider_name.strip():
        raise ValueError("provider.provider_name must be a non-empty string.")
    if not isinstance(provider.model_name, str) or not provider.model_name.strip():
        raise ValueError("provider.model_name must be a non-empty string.")
    if not isinstance(registry, ToolRegistry):
        raise TypeError(
            f"registry must be a ToolRegistry instance, got {type(registry).__name__}."
        )

    if isinstance(max_steps, bool) or not isinstance(max_steps, int):
        raise TypeError(
            f"max_steps must be an int (not bool), got {type(max_steps).__name__}."
        )
    if max_steps <= 0:
        raise ValueError(f"max_steps must be > 0, got {max_steps!r}.")
    if max_steps > HARD_MAX_STEPS:
        raise ValueError(
            f"max_steps ({max_steps}) exceeds hard limit {HARD_MAX_STEPS}."
        )

    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError(
            f"temperature must be numeric (not bool), got {type(temperature).__name__}."
        )
    temp_float = float(temperature)
    if not math.isfinite(temp_float):
        raise ValueError(f"temperature must be finite, got {temperature!r}.")
    if temp_float < MIN_TEMPERATURE or temp_float > MAX_TEMPERATURE:
        raise ValueError(
            f"temperature must be within [{MIN_TEMPERATURE}, {MAX_TEMPERATURE}], "
            f"got {temp_float!r}."
        )

    return max_steps, temp_float


def build_system_prompt(
    task: dict[str, Any],
    tool_schemas: list[dict[str, Any]],
) -> str:
    """Build a scientific, synthetic-only system prompt listing allowed tools."""
    tools_json = json.dumps(tool_schemas, indent=2, ensure_ascii=False)
    required_fields = json.dumps(task["required_output_fields"])
    return (
        "You are executing a scientific MRI/ASL quality-control benchmark task in "
        "AURA-AgentBench v0.2.\n\n"
        "STRICT RULES:\n"
        "1. Work ONLY with synthetic MRI/ASL data. Never treat inputs as real patient scans.\n"
        "2. Do NOT make clinical diagnoses, clinical pass/fail claims, or medical recommendations.\n"
        "3. Use the registered tools below for all numerical calculations and inspections.\n"
        "4. NEVER invent or fabricate scientific numbers, metrics, or tool outputs.\n"
        "5. Report tool errors, missing values, and controlled failures honestly.\n"
        "6. Return your final answer strictly as a JSON object with this structure:\n"
        '   {"status": "completed|error_handled|controlled_failure|failed", '
        '"output": {...}, "error": null | {"error_type": "...", "message": "..."}}\n'
        f"7. When status is not 'failed', 'output' must include all required fields: {required_fields}.\n\n"
        "AVAILABLE TOOLS (JSON SCHEMAS):\n"
        f"{tools_json}"
    )


def build_user_prompt(task: dict[str, Any]) -> str:
    """Build the task-specific user message without any reference answers."""
    payload = {
        "task_id": task["task_id"],
        "title": task["title"],
        "category": task["category"],
        "task_type": task["task_type"],
        "description": task["description"],
        "is_synthetic": task["is_synthetic"],
        "data_notice": task["data_notice"],
        "inputs": task["inputs"],
        "required_output_fields": task["required_output_fields"],
        "limitations": task["limitations"],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _accumulate_usage(
    total: dict[str, int] | None,
    step_usage: dict[str, int] | None,
) -> dict[str, int] | None:
    """Sum integer token-usage counters across provider turns."""
    if step_usage is None:
        return total
    merged = {} if total is None else dict(total)
    for key, val in step_usage.items():
        merged[key] = merged.get(key, 0) + val
    return merged


def _build_trace(
    *,
    task_id: str,
    provider: LLMProvider,
    timestamp: str,
    temperature: float,
    max_steps: int,
    initial_messages: list[dict[str, Any]],
    steps: list[AgentStep],
    stop_reason: str,
    usage: dict[str, int] | None,
    is_mock: bool,
) -> AgentTrace:
    """Assemble a sanitized :class:`AgentTrace` for the completed/failed run."""
    sanitized_prompts = tuple(
        sanitize_trace_data(msg) for msg in initial_messages
    )
    return AgentTrace(
        task_id=task_id,
        provider=provider.provider_name,
        model_name=provider.model_name,
        timestamp=timestamp,
        temperature=temperature,
        max_steps=max_steps,
        prompt_messages=sanitized_prompts,
        steps=tuple(steps),
        stop_reason=stop_reason,
        usage=usage,
        is_synthetic=True,
        is_mock=is_mock,
    )


def _format_tool_result_message(result: ToolResult) -> dict[str, Any]:
    """Format a :class:`ToolResult` into a conversation message for the provider."""
    payload = {
        "tool_call_id": result.call_id,
        "name": result.name,
        "ok": result.ok,
        "result": result.result,
        "error": result.error,
        "duration_seconds": result.duration_seconds,
    }
    return {
        "role": "tool",
        "tool_call_id": result.call_id,
        "name": result.name,
        "content": json.dumps(payload, ensure_ascii=False),
    }


def run_agent_on_task(
    task: dict[str, Any],
    provider: LLMProvider,
    registry: ToolRegistry,
    max_steps: int = DEFAULT_MAX_STEPS,
    temperature: float = 0.0,
) -> AgentResponse:
    """Execute a bounded multi-step tool-calling loop for one synthetic task."""
    validated_task = validate_task_definition(task)
    valid_max_steps, valid_temp = _validate_loop_parameters(
        provider=provider,
        registry=registry,
        max_steps=max_steps,
        temperature=temperature,
    )

    task_id = validated_task["task_id"]
    is_mock = isinstance(provider, MockLLMProvider)
    run_timestamp = utc_now_iso()
    tool_schemas = registry.schemas()

    initial_messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt(validated_task, tool_schemas)},
        {"role": "user", "content": build_user_prompt(validated_task)},
    ]
    conversation: list[dict[str, Any]] = [dict(msg) for msg in initial_messages]
    steps: list[AgentStep] = []
    total_usage: dict[str, int] | None = None

    for step_index in range(valid_max_steps):
        try:
            response = provider.generate(
                messages=tuple(conversation),
                tools=tuple(tool_schemas),
                temperature=valid_temp,
            )
        except Exception as exc:
            safe_message = str(sanitize_trace_data(str(exc)))
            trace = _build_trace(
                task_id=task_id,
                provider=provider,
                timestamp=run_timestamp,
                temperature=valid_temp,
                max_steps=valid_max_steps,
                initial_messages=initial_messages,
                steps=steps,
                stop_reason="provider_error",
                usage=total_usage,
                is_mock=is_mock,
            )
            return AgentResponse(
                task_id=task_id,
                status="failed",
                output=None,
                error={
                    "step": "provider_generate",
                    "error_type": type(exc).__name__,
                    "message": safe_message,
                },
                provider=provider.provider_name,
                model_name=provider.model_name,
                runner_is_llm_agent=True,
                is_synthetic=True,
                trace=trace,
            )

        if not isinstance(response, ProviderResponse):
            trace = _build_trace(
                task_id=task_id,
                provider=provider,
                timestamp=run_timestamp,
                temperature=valid_temp,
                max_steps=valid_max_steps,
                initial_messages=initial_messages,
                steps=steps,
                stop_reason="invalid_provider_response",
                usage=total_usage,
                is_mock=is_mock,
            )
            return AgentResponse(
                task_id=task_id,
                status="failed",
                output=None,
                error={
                    "step": "provider_generate",
                    "error_type": "InvalidProviderResponseError",
                    "message": (
                        "Provider must return a ProviderResponse instance, "
                        f"got {type(response).__name__}."
                    ),
                },
                provider=provider.provider_name,
                model_name=provider.model_name,
                runner_is_llm_agent=True,
                is_synthetic=True,
                trace=trace,
            )

        total_usage = _accumulate_usage(total_usage, response.usage)

        if response.is_empty:
            steps.append(
                AgentStep(step_index=step_index, response=response, tool_results=())
            )
            trace = _build_trace(
                task_id=task_id,
                provider=provider,
                timestamp=run_timestamp,
                temperature=valid_temp,
                max_steps=valid_max_steps,
                initial_messages=initial_messages,
                steps=steps,
                stop_reason="empty_response",
                usage=total_usage,
                is_mock=is_mock,
            )
            return AgentResponse(
                task_id=task_id,
                status="failed",
                output=None,
                error={
                    "step": "provider_response",
                    "error_type": "EmptyProviderResponseError",
                    "message": (
                        "Provider returned an empty response with neither text "
                        "nor tool calls."
                    ),
                },
                provider=provider.provider_name,
                model_name=provider.model_name,
                runner_is_llm_agent=True,
                is_synthetic=True,
                trace=trace,
            )

        if response.has_tool_calls:
            conversation.append(
                {
                    "role": "assistant",
                    "content": response.text,
                    "tool_calls": [call.to_dict() for call in response.tool_calls],
                }
            )
            tool_results: list[ToolResult] = []
            for call in response.tool_calls:
                result = registry.dispatch(call)
                tool_results.append(result)
                conversation.append(_format_tool_result_message(result))

            steps.append(
                AgentStep(
                    step_index=step_index,
                    response=response,
                    tool_results=tuple(tool_results),
                )
            )
            continue

        steps.append(
            AgentStep(step_index=step_index, response=response, tool_results=())
        )
        parsed = parse_final_response(response.text, validated_task)
        if not parsed.ok:
            parse_err = parsed.parse_error or {}
            trace = _build_trace(
                task_id=task_id,
                provider=provider,
                timestamp=run_timestamp,
                temperature=valid_temp,
                max_steps=valid_max_steps,
                initial_messages=initial_messages,
                steps=steps,
                stop_reason="output_parse_error",
                usage=total_usage,
                is_mock=is_mock,
            )
            return AgentResponse(
                task_id=task_id,
                status="failed",
                output=None,
                error={
                    "step": "output_parsing",
                    "error_type": str(
                        parse_err.get("error_type", "OutputParseError")
                    ),
                    "message": str(
                        parse_err.get(
                            "message", "Failed to parse final model response."
                        )
                    ),
                },
                provider=provider.provider_name,
                model_name=provider.model_name,
                runner_is_llm_agent=True,
                is_synthetic=True,
                trace=trace,
            )

        trace = _build_trace(
            task_id=task_id,
            provider=provider,
            timestamp=run_timestamp,
            temperature=valid_temp,
            max_steps=valid_max_steps,
            initial_messages=initial_messages,
            steps=steps,
            stop_reason=response.stop_reason or str(parsed.status),
            usage=total_usage,
            is_mock=is_mock,
        )
        return AgentResponse(
            task_id=task_id,
            status=str(parsed.status),
            output=parsed.output,
            error=parsed.error,
            provider=provider.provider_name,
            model_name=provider.model_name,
            runner_is_llm_agent=True,
            is_synthetic=True,
            trace=trace,
        )

    trace = _build_trace(
        task_id=task_id,
        provider=provider,
        timestamp=run_timestamp,
        temperature=valid_temp,
        max_steps=valid_max_steps,
        initial_messages=initial_messages,
        steps=steps,
        stop_reason="max_steps_reached",
        usage=total_usage,
        is_mock=is_mock,
    )
    return AgentResponse(
        task_id=task_id,
        status="controlled_failure",
        output=None,
        error={
            "step": "agent_loop",
            "error_type": "MaxStepsExceededError",
            "message": (
                f"Agent reached max_steps={valid_max_steps} without returning "
                "a final response."
            ),
        },
        provider=provider.provider_name,
        model_name=provider.model_name,
        runner_is_llm_agent=True,
        is_synthetic=True,
        trace=trace,
    )
