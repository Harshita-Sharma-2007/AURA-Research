"""End-to-end benchmark execution layer for AURA-AgentBench v0.2 (Step 6).

Strict separation:
- Loads tasks via ``agent_bench.loader.load_all_tasks`` and executes them via
  ``llm_agent.loop.run_agent_on_task`` BEFORE any reference file is loaded.
- Reference answers are loaded ONLY after agent execution finishes and passed
  exclusively to ``agent_bench.evaluator.evaluate_benchmark_suite``.
- Never exposes API keys, secrets, or reference answers to providers or reports.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from aura_research.agent_bench.evaluator import (
    DEFAULT_ABS_TOL,
    DEFAULT_REL_TOL,
    evaluate_benchmark_suite,
)
from aura_research.agent_bench.loader import load_all_tasks, load_references
from aura_research.llm_agent.interfaces import AgentResponse
from aura_research.llm_agent.loop import DEFAULT_MAX_STEPS, run_agent_on_task
from aura_research.llm_agent.providers.base import LLMProvider
from aura_research.llm_agent.providers.mock import MockLLMProvider
from aura_research.llm_agent.tools import build_default_tool_registry
from aura_research.llm_agent.tracing import (
    FORBIDDEN_TRACE_DIR,
    sanitize_trace_data,
    save_trace,
    serialize_trace,
    utc_now_iso,
)

BENCHMARK_V02_VERSION = "0.2.0"

MOCK_VERIFICATION_DISCLAIMER = (
    "Mock integration verification ONLY using deterministic scripted responses. "
    "Does NOT measure real LLM accuracy or clinical image quality; synthetic data only."
)
LLM_PROVIDER_DISCLAIMER = (
    "Executed on synthetic AURA-AgentBench tasks only. Results reflect synthetic "
    "benchmark behavior and do NOT represent clinical or real-patient MRI validation."
)


def select_tasks(
    tasks: Sequence[dict[str, Any]],
    task_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Return tasks in deterministic order, optionally filtered by ``task_ids``."""
    if not tasks:
        raise ValueError("No benchmark tasks are available.")

    if task_ids is None:
        return list(tasks)

    if isinstance(task_ids, (str, bytes)) or not isinstance(task_ids, Sequence):
        raise TypeError("task_ids must be a sequence of task ID strings or None.")
    if len(task_ids) == 0:
        raise ValueError("task_ids cannot be empty when explicitly provided.")

    requested: list[str] = []
    seen: set[str] = set()
    for raw_id in task_ids:
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError("Each task_id must be a non-empty string.")
        cleaned = raw_id.strip()
        if cleaned in seen:
            raise ValueError(f"Duplicate task_id requested: {cleaned!r}.")
        seen.add(cleaned)
        requested.append(cleaned)

    by_id = {task["task_id"]: task for task in tasks}
    unknown = [tid for tid in requested if tid not in by_id]
    if unknown:
        raise ValueError(f"Unknown task_id(s) requested: {unknown}.")

    # Preserve deterministic benchmark order from load_all_tasks().
    requested_set = set(requested)
    return [task for task in tasks if task["task_id"] in requested_set]


def _merge_usage(
    total: dict[str, int] | None,
    step_usage: dict[str, int] | None,
) -> dict[str, int] | None:
    """Sum integer token-usage dictionaries across tasks."""
    if step_usage is None:
        return total
    merged = {} if total is None else dict(total)
    for key, val in step_usage.items():
        merged[key] = merged.get(key, 0) + val
    return merged


def run_agent_benchmark(
    provider: LLMProvider,
    *,
    task_ids: Sequence[str] | None = None,
    tasks_dir: str | Path | None = None,
    references_path: str | Path | None = None,
    evaluate: bool = True,
    save_traces: bool = False,
    trace_dir: str | Path | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    temperature: float = 0.0,
    abs_tol: float = DEFAULT_ABS_TOL,
    rel_tol: float = DEFAULT_REL_TOL,
) -> dict[str, Any]:
    """Execute selected AURA-AgentBench tasks through ``run_agent_on_task()``.

    Reference answers are never loaded or accessed during task execution;
    independent evaluation runs only after all agent responses are collected.
    """
    if not isinstance(provider, LLMProvider):
        raise TypeError(
            "provider must implement LLMProvider, "
            f"got {type(provider).__name__}."
        )
    if not isinstance(evaluate, bool):
        raise TypeError("evaluate must be a bool.")
    if not isinstance(save_traces, bool):
        raise TypeError("save_traces must be a bool.")

    started_utc = utc_now_iso()
    total_start = time.perf_counter()

    # Phase A: Load tasks, initialize tool registry, and execute agent loop.
    all_tasks = load_all_tasks(tasks_dir=tasks_dir)
    selected_tasks = select_tasks(all_tasks, task_ids=task_ids)
    registry = build_default_tool_registry()

    is_mock = isinstance(provider, MockLLMProvider)
    responses: list[AgentResponse] = []
    task_executions: list[dict[str, Any]] = []
    serialized_traces: list[dict[str, Any]] = []
    trace_paths: list[str] = []
    total_usage: dict[str, int] | None = None

    exec_start = time.perf_counter()
    for task in selected_tasks:
        t_start = time.perf_counter()
        response = run_agent_on_task(
            task=task,
            provider=provider,
            registry=registry,
            max_steps=max_steps,
            temperature=temperature,
        )
        t_duration = time.perf_counter() - t_start
        responses.append(response)

        trace_dict: dict[str, Any] | None = None
        saved_trace_path: str | None = None
        if response.trace is not None:
            trace_dict = serialize_trace(response.trace)
            serialized_traces.append(trace_dict)
            total_usage = _merge_usage(total_usage, trace_dict.get("usage"))
            if save_traces:
                written = save_trace(
                    response.trace,
                    base_dir=None if trace_dir is None else Path(trace_dir),
                )
                saved_trace_path = str(written)
                trace_paths.append(saved_trace_path)

        task_executions.append(
            {
                "task_id": response.task_id,
                "category": task["category"],
                "status": response.status,
                "error": sanitize_trace_data(response.error),
                "duration_seconds": float(t_duration),
                "step_count": 0 if response.trace is None else len(response.trace.steps),
                "stop_reason": None if response.trace is None else response.trace.stop_reason,
                "usage": None if trace_dict is None else trace_dict.get("usage"),
                "trace_path": saved_trace_path,
            }
        )
    execution_duration = time.perf_counter() - exec_start

    # Phase B: Optional independent reference-based evaluation AFTER execution.
    evaluation_result: dict[str, Any] | None = None
    evaluation_duration = 0.0
    if evaluate:
        references = load_references(references_path=references_path)
        eval_start = time.perf_counter()
        evaluation_result = evaluate_benchmark_suite(
            tasks=selected_tasks,
            results=[resp.to_dict() for resp in responses],
            references=references,
            abs_tol=abs_tol,
            rel_tol=rel_tol,
        )
        evaluation_duration = time.perf_counter() - eval_start

    total_duration = time.perf_counter() - total_start
    failed_exec_count = sum(1 for r in responses if r.status == "failed")
    completed_exec_count = len(responses) - failed_exec_count

    return {
        "benchmark_version": BENCHMARK_V02_VERSION,
        "execution_timestamp": started_utc,
        "execution_mode": (
            "mock_integration_verification" if is_mock else "llm_provider_run"
        ),
        "provider_name": provider.provider_name,
        "model_name": provider.model_name,
        "is_mock_provider": is_mock,
        "is_synthetic": True,
        "disclaimer": (
            MOCK_VERIFICATION_DISCLAIMER if is_mock else LLM_PROVIDER_DISCLAIMER
        ),
        "max_steps": max_steps,
        "temperature": float(temperature),
        "task_ids": [t["task_id"] for t in selected_tasks],
        "total_tasks": len(selected_tasks),
        "completed_executions": completed_exec_count,
        "failed_executions": failed_exec_count,
        "execution_duration_seconds": float(execution_duration),
        "evaluation_duration_seconds": float(evaluation_duration),
        "total_duration_seconds": float(total_duration),
        "total_usage": total_usage,
        "task_executions": task_executions,
        "evaluation": evaluation_result,
        "trace_references": trace_paths,
        "traces": serialized_traces,
    }


def write_v02_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Write a sanitized v0.2 JSON benchmark report outside ``benchmarks/evaluation/``."""
    if not isinstance(report, dict):
        raise TypeError(f"report must be a dict, got {type(report).__name__}.")
    if not isinstance(output_path, (str, Path)) or not str(output_path).strip():
        raise ValueError("output_path must be a non-empty path.")

    resolved = Path(output_path).resolve()
    try:
        resolved.relative_to(FORBIDDEN_TRACE_DIR.resolve())
        raise ValueError(
            "v0.2 reports must not be written inside 'benchmarks/evaluation/'."
        )
    except ValueError as exc:
        if "benchmarks/evaluation" in str(exc):
            raise

    if resolved.suffix.lower() != ".json":
        raise ValueError(f"output_path must end with '.json', got {resolved.name!r}.")

    resolved.parent.mkdir(parents=True, exist_ok=True)
    # Preserve integer token counts in top-level total_usage while sanitizing everything else.
    preserved_total_usage = report.get("total_usage")
    sanitized = sanitize_trace_data(report)
    if isinstance(preserved_total_usage, dict):
        sanitized["total_usage"] = {
            k: v
            for k, v in preserved_total_usage.items()
            if isinstance(k, str) and not isinstance(v, bool) and isinstance(v, int)
        }
    resolved.write_text(
        json.dumps(sanitized, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return resolved
