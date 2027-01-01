"""Reproducible execution and JSON reporting CLI for AURA-AgentBench v0.1.

Strict separation:
- Tasks are loaded from ``benchmarks/tasks/`` and executed via
  :func:`aura_research.agent_bench.runner.run_benchmark_suite` BEFORE
  references are loaded.
- References are loaded separately via
  :func:`aura_research.agent_bench.loader.load_references` and passed strictly
  to :func:`aura_research.agent_bench.evaluator.evaluate_benchmark_suite`.

NOTE:
The default runner (``deterministic_phase2_7_baseline``) executes existing
Phase 2–7 Python functions directly. It is **NOT** an LLM agent, and all v0.1
tasks operate exclusively on **synthetic data**.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aura_research.agent_bench.evaluator import (
    DEFAULT_ABS_TOL,
    DEFAULT_REL_TOL,
    EVALUATOR_DISCLAIMER,
    evaluate_benchmark_suite,
)
from aura_research.agent_bench.loader import (
    DEFAULT_REFERENCES_PATH,
    DEFAULT_TASKS_DIR,
    load_all_tasks,
    load_references,
)
from aura_research.agent_bench.runner import (
    RUNNER_DISCLAIMER,
    RUNNER_ID,
    run_benchmark_suite,
)
from aura_research.agent_bench.schema import BENCHMARK_NAME, BENCHMARK_VERSION
from aura_research.benchmarking import get_environment_info

REPORT_SCHEMA_VERSION = "0.1.0"
DEFAULT_REPORT_PATH = (
    DEFAULT_REFERENCES_PATH.parent / "sample_baseline_report.json"
)


def execute_and_report(
    tasks_dir: str | Path | None = None,
    references_path: str | Path | None = None,
    executor_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    abs_tol: float = DEFAULT_ABS_TOL,
    rel_tol: float = DEFAULT_REL_TOL,
) -> dict[str, Any]:
    """Execute all benchmark tasks, evaluate independently, and assemble a report.

    The task executor runs strictly before reference outputs are loaded so
    reference answers are never exposed to task execution.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    total_start = time.perf_counter()

    # Phase A: Load and execute tasks with NO access to reference answers.
    tasks = load_all_tasks(tasks_dir=tasks_dir)
    exec_start = time.perf_counter()
    results = run_benchmark_suite(tasks, executor_fn=executor_fn)
    execution_duration = time.perf_counter() - exec_start

    # Phase B: Load references separately and evaluate results independently.
    references = load_references(references_path=references_path)
    eval_start = time.perf_counter()
    suite_eval = evaluate_benchmark_suite(
        tasks=tasks,
        results=results,
        references=references,
        abs_tol=abs_tol,
        rel_tol=rel_tol,
    )
    evaluation_duration = time.perf_counter() - eval_start
    total_duration = time.perf_counter() - total_start

    task_evals = suite_eval["task_evaluations"]
    passed_task_ids = [item["task_id"] for item in task_evals if item["passed"]]
    failed_task_ids = [item["task_id"] for item in task_evals if not item["passed"]]
    runner_name = (
        getattr(executor_fn, "__name__", "custom_executor")
        if executor_fn is not None
        else RUNNER_ID
    )

    return {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "benchmark_name": BENCHMARK_NAME,
        "benchmark_version": BENCHMARK_VERSION,
        "execution_timestamp": timestamp,
        "runner_id": runner_name,
        "runner_is_llm_agent": False,
        "runner_disclaimer": RUNNER_DISCLAIMER,
        "is_synthetic": True,
        "synthetic_data_disclaimer": EVALUATOR_DISCLAIMER,
        "execution_duration_seconds": float(execution_duration),
        "evaluation_duration_seconds": float(evaluation_duration),
        "total_duration_seconds": float(total_duration),
        "total_tasks": suite_eval["total_tasks"],
        "passed_tasks": suite_eval["passed_tasks"],
        "failed_tasks": suite_eval["failed_tasks"],
        "passed_task_ids": passed_task_ids,
        "failed_task_ids": failed_task_ids,
        "pass_rate": suite_eval["pass_rate"],
        "mean_score": suite_eval["mean_score"],
        "tolerances": suite_eval["tolerances"],
        "category_breakdown": suite_eval["category_breakdown"],
        "task_results": task_evals,
        "environment": get_environment_info(),
    }


def write_evaluation_report(
    report: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Write an evaluation report dictionary to a UTF-8 JSON file."""
    if not isinstance(report, dict):
        raise TypeError(f"Expected report dict, got {type(report).__name__}.")
    if not isinstance(output_path, (str, Path)):
        raise TypeError(
            f"Expected output_path str or Path, got {type(output_path).__name__}."
        )
    if not str(output_path).strip():
        raise ValueError("output_path cannot be empty.")

    path = Path(output_path)
    if path.suffix.lower() != ".json":
        raise ValueError(f"Expected a '.json' output path, got '{path.name}'.")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def _build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for AURA-AgentBench v0.1."""
    parser = argparse.ArgumentParser(
        prog="python -m aura_research.agent_bench",
        description=(
            "Run AURA-AgentBench v0.1 using the deterministic Phase 2-7 "
            "baseline runner (NOT an LLM agent) on synthetic tasks and write "
            "an independent JSON evaluation report."
        ),
    )
    parser.add_argument(
        "--tasks-dir",
        type=Path,
        default=DEFAULT_TASKS_DIR,
        help="Directory containing task definition JSON files (default: benchmarks/tasks).",
    )
    parser.add_argument(
        "--references",
        type=Path,
        default=DEFAULT_REFERENCES_PATH,
        help=(
            "Path to isolated reference outputs JSON "
            "(default: benchmarks/evaluation/references.json)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=(
            "Destination path for the JSON evaluation report "
            "(default: benchmarks/evaluation/sample_baseline_report.json)."
        ),
    )
    parser.add_argument(
        "--abs-tol",
        type=float,
        default=DEFAULT_ABS_TOL,
        help=f"Absolute tolerance for numerical comparison (default: {DEFAULT_ABS_TOL}).",
    )
    parser.add_argument(
        "--rel-tol",
        type=float,
        default=DEFAULT_REL_TOL,
        help=f"Relative tolerance for numerical comparison (default: {DEFAULT_REL_TOL}).",
    )
    return parser


def _print_console_summary(report: dict[str, Any], report_path: Path) -> None:
    """Print a concise, transparent summary of the benchmark run."""
    print(f"{report['benchmark_name']} v{report['benchmark_version']} — Evaluation Summary")
    print("=" * 60)
    print(f"Runner       : {report['runner_id']} (LLM agent: {report['runner_is_llm_agent']})")
    print(f"Timestamp    : {report['execution_timestamp']}")
    print(f"Synthetic    : {report['is_synthetic']}")
    print(f"Tasks        : {report['passed_tasks']}/{report['total_tasks']} passed "
          f"(failed={report['failed_tasks']})")
    print(f"Pass rate    : {report['pass_rate']:.2%}")
    print(f"Mean score   : {report['mean_score']:.4f}")
    print(f"Exec time    : {report['execution_duration_seconds']:.4f} s")
    print(f"Report saved : {report_path}")
    print("-" * 60)
    for item in report["task_results"]:
        status = "PASS" if item["passed"] else "FAIL"
        print(
            f"  {item['task_id']:<8} | {item['category']:<14} | "
            f"{status} | score={item['score']:.2f} "
            f"({item['checks_passed']}/{item['checks_total']})"
        )
    if report["failed_task_ids"]:
        print(f"Failed tasks : {report['failed_task_ids']}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 if all tasks pass and 1 if any task fails."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    report = execute_and_report(
        tasks_dir=args.tasks_dir,
        references_path=args.references,
        abs_tol=args.abs_tol,
        rel_tol=args.rel_tol,
    )
    output_path = write_evaluation_report(report, args.output)
    _print_console_summary(report, output_path)
    return 0 if report["failed_tasks"] == 0 else 1
