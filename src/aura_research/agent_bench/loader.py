"""Task and reference loaders for AURA-AgentBench v0.1.

Strict separation:
- ``load_task`` / ``load_all_tasks`` read ONLY from ``benchmarks/tasks/``.
- ``load_references`` reads ONLY from ``benchmarks/evaluation/references.json``.
- The task runner never imports or calls ``load_references``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aura_research.agent_bench.schema import (
    validate_reference_entry,
    validate_task_definition,
)

# Repository root derived from src/aura_research/agent_bench/loader.py
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TASKS_DIR = REPO_ROOT / "benchmarks" / "tasks"
DEFAULT_REFERENCES_PATH = REPO_ROOT / "benchmarks" / "evaluation" / "references.json"
IGNORED_TASK_FILENAMES = frozenset({"task_schema.json"})


def _load_json_dict(path: Path, label: str) -> dict[str, Any]:
    """Read a UTF-8 JSON file and confirm its root value is a dict."""
    if not path.exists():
        raise FileNotFoundError(f"{label} file not found: {path}")
    if not path.is_file():
        raise ValueError(f"{label} path is not a file: {path}")
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {label} file '{path}': {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(
            f"Expected JSON object (dict) in {label} file '{path}', "
            f"got {type(parsed).__name__}."
        )
    return parsed


def load_task(task_path: str | Path) -> dict[str, Any]:
    """Load and validate a single benchmark task definition JSON file."""
    path = Path(task_path)
    if path.suffix.lower() != ".json":
        raise ValueError(f"Expected a '.json' task file, got '{path.name}'.")
    raw = _load_json_dict(path, label="Task")
    return validate_task_definition(raw)


def load_all_tasks(tasks_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Load and validate all task definition JSON files in deterministic order.

    Schema specification files (``task_schema.json``) are skipped automatically.
    Raises ``ValueError`` if no tasks are found or if duplicate ``task_id`` values exist.
    """
    directory = Path(tasks_dir) if tasks_dir is not None else DEFAULT_TASKS_DIR
    if not directory.exists():
        raise FileNotFoundError(f"Tasks directory not found: {directory}")
    if not directory.is_dir():
        raise ValueError(f"Tasks path is not a directory: {directory}")

    task_files = sorted(
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() == ".json"
        and path.name not in IGNORED_TASK_FILENAMES
    )
    if not task_files:
        raise ValueError(f"No benchmark task JSON files found in: {directory}")

    tasks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for path in task_files:
        task = load_task(path)
        task_id = task["task_id"]
        if task_id in seen_ids:
            raise ValueError(f"Duplicate task_id {task_id!r} found in '{path}'.")
        seen_ids.add(task_id)
        tasks.append(task)

    return tasks


def load_references(references_path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load and validate reference outputs from the evaluation directory.

    Intended strictly for the evaluator — never passed into the task runner.
    """
    path = (
        Path(references_path) if references_path is not None else DEFAULT_REFERENCES_PATH
    )
    raw = _load_json_dict(path, label="References")
    entries = raw.get("references")
    if not isinstance(entries, dict) or not entries:
        raise ValueError(
            f"References file '{path}' must contain a non-empty 'references' dict."
        )

    validated: dict[str, dict[str, Any]] = {}
    for key, entry in entries.items():
        ref = validate_reference_entry(entry)
        if key != ref["task_id"]:
            raise ValueError(
                f"Reference key {key!r} does not match nested task_id {ref['task_id']!r}."
            )
        validated[key] = ref

    return validated
