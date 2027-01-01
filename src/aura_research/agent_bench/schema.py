"""Machine-readable schema validation for AURA-AgentBench v0.1 tasks and references.

Strict separation principle:
- Task definitions (``benchmarks/tasks/*.json``) MUST NOT contain reference
  answers, expected metric values, or expected error outputs.
- Reference outputs (``benchmarks/evaluation/references.json``) are stored and
  validated separately so the task executor never sees ground-truth answers.
"""

from __future__ import annotations

from typing import Any

TASK_SCHEMA_VERSION = "0.1.0"
BENCHMARK_NAME = "AURA-AgentBench"
BENCHMARK_VERSION = "0.1.0"

ALLOWED_CATEGORIES: tuple[str, ...] = (
    "mri_inspection",
    "asl_metadata",
    "qc_metrics",
    "workflow",
    "error_handling",
)

ALLOWED_TASK_TYPES: tuple[str, ...] = (
    "inspect_nifti",
    "inspect_invalid_nifti",
    "validate_asl_metadata",
    "intensity_qc",
    "temporal_qc",
    "run_workflow",
    "controlled_error",
)

REQUIRED_TASK_FIELDS: tuple[str, ...] = (
    "schema_version",
    "task_id",
    "title",
    "category",
    "task_type",
    "description",
    "is_synthetic",
    "data_notice",
    "inputs",
    "required_output_fields",
    "reused_modules",
    "limitations",
)

# Keys explicitly forbidden inside task definitions to prevent answer leakage.
FORBIDDEN_TASK_KEYS: frozenset[str] = frozenset(
    {
        "expected",
        "expected_output",
        "expected_outputs",
        "expected_error",
        "expected_status",
        "reference",
        "reference_output",
        "ground_truth",
        "answer",
        "answers",
    }
)

REQUIRED_REFERENCE_FIELDS: tuple[str, ...] = (
    "schema_version",
    "task_id",
    "expected_status",
    "reference_source",
    "is_synthetic",
    "expected_output",
)

ALLOWED_EXPECTED_STATUSES: tuple[str, ...] = (
    "completed",
    "error_handled",
    "controlled_failure",
)


def _find_forbidden_keys(obj: Any, prefix: str = "") -> list[str]:
    """Recursively check a task JSON object for answer-leakage keys."""
    found: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            full_key = f"{prefix}.{key}" if prefix else str(key)
            if str(key).lower() in FORBIDDEN_TASK_KEYS:
                found.append(full_key)
            found.extend(_find_forbidden_keys(value, full_key))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found.extend(_find_forbidden_keys(item, f"{prefix}[{idx}]"))
    return found


def validate_task_definition(task: Any) -> dict[str, Any]:
    """Validate a single AURA-AgentBench v0.1 task definition dictionary.

    Raises ``ValueError`` (or ``TypeError``) if required fields are missing,
    have invalid types, or contain forbidden reference-answer keys.
    """
    if not isinstance(task, dict):
        raise TypeError(f"Task definition must be a dict, got {type(task).__name__}.")

    missing = [field for field in REQUIRED_TASK_FIELDS if field not in task]
    if missing:
        raise ValueError(f"Task definition is missing required field(s): {missing}.")

    leaked_keys = _find_forbidden_keys(task)
    if leaked_keys:
        raise ValueError(
            "Task definition must not contain reference/answer field(s): "
            f"{leaked_keys}."
        )

    if task["schema_version"] != TASK_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported task schema_version {task['schema_version']!r}; "
            f"expected {TASK_SCHEMA_VERSION!r}."
        )

    for str_field in ("task_id", "title", "description", "data_notice"):
        value = task[str_field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Task field '{str_field}' must be a non-empty string.")

    if task["category"] not in ALLOWED_CATEGORIES:
        raise ValueError(
            f"Task '{task['task_id']}' has invalid category {task['category']!r}; "
            f"expected one of {list(ALLOWED_CATEGORIES)}."
        )

    if task["task_type"] not in ALLOWED_TASK_TYPES:
        raise ValueError(
            f"Task '{task['task_id']}' has invalid task_type {task['task_type']!r}; "
            f"expected one of {list(ALLOWED_TASK_TYPES)}."
        )

    if not isinstance(task["is_synthetic"], bool) or task["is_synthetic"] is not True:
        raise ValueError(
            f"Task '{task['task_id']}' must explicitly set is_synthetic=True in v0.1."
        )

    if not isinstance(task["inputs"], dict):
        raise ValueError(f"Task '{task['task_id']}' field 'inputs' must be a dict.")

    req_fields = task["required_output_fields"]
    if (
        not isinstance(req_fields, list)
        or not req_fields
        or not all(isinstance(item, str) and item.strip() for item in req_fields)
    ):
        raise ValueError(
            f"Task '{task['task_id']}' field 'required_output_fields' must be a "
            "non-empty list of non-empty strings."
        )

    for list_field in ("reused_modules", "limitations"):
        items = task[list_field]
        if (
            not isinstance(items, list)
            or not items
            or not all(isinstance(item, str) and item.strip() for item in items)
        ):
            raise ValueError(
                f"Task '{task['task_id']}' field '{list_field}' must be a "
                "non-empty list of non-empty strings."
            )

    return task


def validate_reference_entry(ref: Any) -> dict[str, Any]:
    """Validate a single reference specification stored separately from tasks."""
    if not isinstance(ref, dict):
        raise TypeError(f"Reference entry must be a dict, got {type(ref).__name__}.")

    missing = [field for field in REQUIRED_REFERENCE_FIELDS if field not in ref]
    if missing:
        raise ValueError(f"Reference entry is missing required field(s): {missing}.")

    if ref["schema_version"] != TASK_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported reference schema_version {ref['schema_version']!r}; "
            f"expected {TASK_SCHEMA_VERSION!r}."
        )

    if not isinstance(ref["task_id"], str) or not ref["task_id"].strip():
        raise ValueError("Reference field 'task_id' must be a non-empty string.")

    if ref["expected_status"] not in ALLOWED_EXPECTED_STATUSES:
        raise ValueError(
            f"Reference '{ref['task_id']}' has invalid expected_status "
            f"{ref['expected_status']!r}; expected one of {list(ALLOWED_EXPECTED_STATUSES)}."
        )

    if not isinstance(ref["reference_source"], str) or not ref["reference_source"].strip():
        raise ValueError(
            f"Reference '{ref['task_id']}' field 'reference_source' must be a non-empty string."
        )

    if not isinstance(ref["is_synthetic"], bool) or ref["is_synthetic"] is not True:
        raise ValueError(
            f"Reference '{ref['task_id']}' must explicitly set is_synthetic=True in v0.1."
        )

    if not isinstance(ref["expected_output"], dict):
        raise ValueError(
            f"Reference '{ref['task_id']}' field 'expected_output' must be a dict."
        )

    if "expected_error" in ref and ref["expected_error"] is not None:
        if not isinstance(ref["expected_error"], dict):
            raise ValueError(
                f"Reference '{ref['task_id']}' field 'expected_error' must be a dict or None."
            )

    return ref
