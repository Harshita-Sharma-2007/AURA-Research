"""Independent evaluator for AURA-AgentBench v0.1.

Strict separation:
- The evaluator compares executor results against reference outputs loaded from
  ``benchmarks/evaluation/references.json``.
- Reference values are never exposed to the task runner.

Checks performed per task:
1. ``structured_output_valid`` — result & output are valid dicts with matching
   ``task_id`` and ``is_synthetic=True``, and output is JSON-serializable.
2. ``required_fields_present`` — all fields declared in
   ``task["required_output_fields"]`` exist in ``result["output"]``.
3. ``task_completion`` — ``result["status"]`` matches ``reference["expected_status"]``.
4. ``numerical_correctness`` — exact/tolerance-checked recursive comparison of
   expected values (booleans never match numbers; ``NaN`` handled safely).
5. ``expected_error_handling`` — for error tasks, confirms expected error type
   and step occurred with no misleading result payload.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

from aura_research.agent_bench.schema import (
    BENCHMARK_NAME,
    BENCHMARK_VERSION,
    validate_reference_entry,
    validate_task_definition,
)

DEFAULT_ABS_TOL = 1e-6
DEFAULT_REL_TOL = 1e-6

EVALUATOR_DISCLAIMER = (
    "Evaluates AURA-AgentBench v0.1 synthetic prototype tasks only. Pass rates "
    "reflect software/task correctness on artificial inputs — NOT LLM agent "
    "benchmark novelty, ML accuracy, or clinical/diagnostic validity."
)


def _is_number(value: Any) -> bool:
    """Return True for int/float values while strictly excluding booleans."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def compare_values(
    actual: Any,
    expected: Any,
    abs_tol: float = DEFAULT_ABS_TOL,
    rel_tol: float = DEFAULT_REL_TOL,
    path: str = "output",
) -> list[str]:
    """Recursively compare ``actual`` against ``expected`` and return mismatch notes."""
    mismatches: list[str] = []

    if expected is None:
        if actual is not None:
            mismatches.append(f"{path}: expected None, got {actual!r}.")
        return mismatches

    if isinstance(expected, bool):
        if not isinstance(actual, bool) or actual is not expected:
            mismatches.append(f"{path}: expected bool {expected!r}, got {actual!r}.")
        return mismatches

    if _is_number(expected):
        if not _is_number(actual):
            mismatches.append(
                f"{path}: expected numeric {expected!r}, got "
                f"{type(actual).__name__} ({actual!r})."
            )
            return mismatches
        exp_f = float(expected)
        act_f = float(actual)
        if math.isnan(exp_f):
            if not math.isnan(act_f):
                mismatches.append(f"{path}: expected NaN, got {act_f!r}.")
        elif math.isnan(act_f) or not math.isclose(
            act_f, exp_f, rel_tol=rel_tol, abs_tol=abs_tol
        ):
            mismatches.append(
                f"{path}: expected {exp_f!r} (abs_tol={abs_tol}, rel_tol={rel_tol}), "
                f"got {act_f!r}."
            )
        return mismatches

    if isinstance(expected, str):
        if not isinstance(actual, str) or actual != expected:
            mismatches.append(f"{path}: expected {expected!r}, got {actual!r}.")
        return mismatches

    if isinstance(expected, list):
        if not isinstance(actual, list):
            mismatches.append(
                f"{path}: expected list, got {type(actual).__name__} ({actual!r})."
            )
            return mismatches
        if len(actual) != len(expected):
            mismatches.append(
                f"{path}: expected list length {len(expected)}, got {len(actual)}."
            )
            return mismatches
        for idx, (act_item, exp_item) in enumerate(zip(actual, expected)):
            mismatches.extend(
                compare_values(
                    act_item,
                    exp_item,
                    abs_tol=abs_tol,
                    rel_tol=rel_tol,
                    path=f"{path}[{idx}]",
                )
            )
        return mismatches

    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            mismatches.append(
                f"{path}: expected dict, got {type(actual).__name__} ({actual!r})."
            )
            return mismatches
        for key, exp_val in expected.items():
            if key not in actual:
                mismatches.append(f"{path}.{key}: missing expected key.")
                continue
            mismatches.extend(
                compare_values(
                    actual[key],
                    exp_val,
                    abs_tol=abs_tol,
                    rel_tol=rel_tol,
                    path=f"{path}.{key}",
                )
            )
        return mismatches

    if actual != expected:
        mismatches.append(f"{path}: expected {expected!r}, got {actual!r}.")
    return mismatches


def evaluate_task_result(
    task: dict[str, Any],
    result: Any,
    reference: dict[str, Any],
    abs_tol: float = DEFAULT_ABS_TOL,
    rel_tol: float = DEFAULT_REL_TOL,
) -> dict[str, Any]:
    """Evaluate a single task execution result against its separate reference entry."""
    validated_task = validate_task_definition(task)
    validated_ref = validate_reference_entry(reference)

    if validated_task["task_id"] != validated_ref["task_id"]:
        raise ValueError(
            f"Task id {validated_task['task_id']!r} does not match reference id "
            f"{validated_ref['task_id']!r}."
        )

    checks: dict[str, dict[str, Any]] = {}

    # 1. Structured output validity
    struct_errors: list[str] = []
    if not isinstance(result, dict):
        struct_errors.append(f"Result must be a dict, got {type(result).__name__}.")
    else:
        if result.get("task_id") != validated_task["task_id"]:
            struct_errors.append(
                f"Result task_id {result.get('task_id')!r} does not match "
                f"{validated_task['task_id']!r}."
            )
        if result.get("is_synthetic") is not True:
            struct_errors.append("Result must explicitly set is_synthetic=True.")
        if not isinstance(result.get("output"), dict):
            struct_errors.append(
                f"Result 'output' must be a dict, got {type(result.get('output')).__name__}."
            )
        try:
            json.dumps(result)
        except (TypeError, ValueError) as exc:
            struct_errors.append(f"Result is not JSON-serializable: {exc}")

    checks["structured_output_valid"] = {
        "passed": len(struct_errors) == 0,
        "details": struct_errors,
    }

    output_dict = result.get("output") if isinstance(result, dict) else None

    # 2. Required fields presence
    missing_fields: list[str] = []
    if not isinstance(output_dict, dict):
        missing_fields = list(validated_task["required_output_fields"])
    else:
        missing_fields = [
            field
            for field in validated_task["required_output_fields"]
            if field not in output_dict
        ]

    checks["required_fields_present"] = {
        "passed": len(missing_fields) == 0,
        "details": (
            [f"Missing required output field(s): {missing_fields}"]
            if missing_fields
            else []
        ),
    }

    # 3. Task completion status
    actual_status = result.get("status") if isinstance(result, dict) else None
    expected_status = validated_ref["expected_status"]
    completion_ok = actual_status == expected_status
    checks["task_completion"] = {
        "passed": completion_ok,
        "details": (
            []
            if completion_ok
            else [f"Expected status {expected_status!r}, got {actual_status!r}."]
        ),
    }

    # 4. Numerical & structural value correctness
    value_mismatches: list[str] = []
    if not isinstance(output_dict, dict):
        value_mismatches.append("Result 'output' is missing or not a dict.")
    else:
        value_mismatches = compare_values(
            output_dict,
            validated_ref["expected_output"],
            abs_tol=abs_tol,
            rel_tol=rel_tol,
            path="output",
        )

    checks["numerical_correctness"] = {
        "passed": len(value_mismatches) == 0,
        "details": value_mismatches,
    }

    # 5. Expected error handling
    err_details: list[str] = []
    expected_err = validated_ref.get("expected_error")
    actual_err = result.get("error") if isinstance(result, dict) else None

    if expected_err is not None:
        if not isinstance(actual_err, dict):
            err_details.append(
                f"Expected error payload {expected_err!r}, got {actual_err!r}."
            )
        else:
            err_details.extend(
                compare_values(
                    actual_err,
                    expected_err,
                    abs_tol=abs_tol,
                    rel_tol=rel_tol,
                    path="error",
                )
            )
    else:
        if actual_err is not None:
            err_details.append(f"Unexpected error payload present: {actual_err!r}.")

    checks["expected_error_handling"] = {
        "passed": len(err_details) == 0,
        "details": err_details,
    }

    passed_count = sum(1 for check in checks.values() if check["passed"])
    total_checks = len(checks)
    all_passed = passed_count == total_checks

    return {
        "task_id": validated_task["task_id"],
        "category": validated_task["category"],
        "is_synthetic": True,
        "passed": all_passed,
        "score": float(passed_count / total_checks),
        "checks_passed": passed_count,
        "checks_total": total_checks,
        "checks": checks,
    }


def evaluate_benchmark_suite(
    tasks: Sequence[dict[str, Any]],
    results: Sequence[Any],
    references: dict[str, dict[str, Any]],
    abs_tol: float = DEFAULT_ABS_TOL,
    rel_tol: float = DEFAULT_REL_TOL,
) -> dict[str, Any]:
    """Evaluate a complete suite of task results against separate reference outputs."""
    if not tasks:
        raise ValueError("tasks sequence cannot be empty.")

    results_by_id: dict[str, Any] = {}
    for res in results:
        if isinstance(res, dict) and isinstance(res.get("task_id"), str):
            res_task_id = res["task_id"]
            if res_task_id in results_by_id:
                raise ValueError(
                    f"Duplicate result entry received for task_id {res_task_id!r}."
                )
            results_by_id[res_task_id] = res

    task_evaluations: list[dict[str, Any]] = []
    category_stats: dict[str, dict[str, int]] = {}

    for task in tasks:
        task_id = task["task_id"]
        if task_id not in references:
            raise KeyError(f"No reference entry found for task_id {task_id!r}.")
        task_result = results_by_id.get(task_id)
        evaluation = evaluate_task_result(
            task=task,
            result=task_result,
            reference=references[task_id],
            abs_tol=abs_tol,
            rel_tol=rel_tol,
        )
        task_evaluations.append(evaluation)

        cat = task["category"]
        stats = category_stats.setdefault(cat, {"total": 0, "passed": 0})
        stats["total"] += 1
        if evaluation["passed"]:
            stats["passed"] += 1

    total_tasks = len(task_evaluations)
    passed_tasks = sum(1 for item in task_evaluations if item["passed"])
    mean_score = sum(item["score"] for item in task_evaluations) / total_tasks

    return {
        "benchmark_name": BENCHMARK_NAME,
        "benchmark_version": BENCHMARK_VERSION,
        "is_synthetic": True,
        "disclaimer": EVALUATOR_DISCLAIMER,
        "total_tasks": total_tasks,
        "passed_tasks": passed_tasks,
        "failed_tasks": total_tasks - passed_tasks,
        "pass_rate": float(passed_tasks / total_tasks),
        "mean_score": float(mean_score),
        "tolerances": {"abs_tol": abs_tol, "rel_tol": rel_tol},
        "category_breakdown": category_stats,
        "task_evaluations": task_evaluations,
    }
