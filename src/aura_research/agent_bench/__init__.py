"""AURA-AgentBench v0.1 prototype package.

Provides strict separation between:
- Task definitions (``benchmarks/tasks/*.json``; no reference answers)
- Deterministic baseline task runner (:mod:`aura_research.agent_bench.runner`)
- Separate reference outputs (``benchmarks/evaluation/references.json``)
- Independent evaluator (:mod:`aura_research.agent_bench.evaluator`)

Note: The built-in runner calls existing Phase 2–7 Python functions directly.
It is **NOT** an LLM agent, and all v0.1 tasks use **synthetic data only**.
"""

from aura_research.agent_bench.cli import (
    DEFAULT_REPORT_PATH,
    REPORT_SCHEMA_VERSION,
    execute_and_report,
    main,
    write_evaluation_report,
)
from aura_research.agent_bench.evaluator import (
    DEFAULT_ABS_TOL,
    DEFAULT_REL_TOL,
    EVALUATOR_DISCLAIMER,
    compare_values,
    evaluate_benchmark_suite,
    evaluate_task_result,
)
from aura_research.agent_bench.loader import (
    DEFAULT_REFERENCES_PATH,
    DEFAULT_TASKS_DIR,
    load_all_tasks,
    load_references,
    load_task,
)
from aura_research.agent_bench.runner import (
    RUNNER_DISCLAIMER,
    RUNNER_ID,
    run_benchmark_suite,
    run_task,
)
from aura_research.agent_bench.schema import (
    ALLOWED_CATEGORIES,
    ALLOWED_EXPECTED_STATUSES,
    ALLOWED_TASK_TYPES,
    BENCHMARK_NAME,
    BENCHMARK_VERSION,
    FORBIDDEN_TASK_KEYS,
    REQUIRED_REFERENCE_FIELDS,
    REQUIRED_TASK_FIELDS,
    TASK_SCHEMA_VERSION,
    validate_reference_entry,
    validate_task_definition,
)

__all__ = [
    "ALLOWED_CATEGORIES",
    "ALLOWED_EXPECTED_STATUSES",
    "ALLOWED_TASK_TYPES",
    "BENCHMARK_NAME",
    "BENCHMARK_VERSION",
    "DEFAULT_ABS_TOL",
    "DEFAULT_REFERENCES_PATH",
    "DEFAULT_REL_TOL",
    "DEFAULT_REPORT_PATH",
    "DEFAULT_TASKS_DIR",
    "EVALUATOR_DISCLAIMER",
    "FORBIDDEN_TASK_KEYS",
    "REPORT_SCHEMA_VERSION",
    "REQUIRED_REFERENCE_FIELDS",
    "REQUIRED_TASK_FIELDS",
    "RUNNER_DISCLAIMER",
    "RUNNER_ID",
    "TASK_SCHEMA_VERSION",
    "compare_values",
    "evaluate_benchmark_suite",
    "evaluate_task_result",
    "execute_and_report",
    "load_all_tasks",
    "load_references",
    "load_task",
    "main",
    "run_benchmark_suite",
    "run_task",
    "validate_reference_entry",
    "validate_task_definition",
    "write_evaluation_report",
]
