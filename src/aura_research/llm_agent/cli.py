"""Separate CLI entry point for AURA-AgentBench v0.2 (Step 6).

IMPORTANT:
- Does NOT modify or replace the v0.1 CLI (``python -m aura_research.agent_bench``).
- Defaults to ``MockLLMProvider`` (zero network calls, zero API keys).
- Using ``--provider openai_compatible`` requires explicit configuration via
  arguments or environment variables (``AURA_LLM_BASE_URL``, ``AURA_LLM_MODEL``).
- Never accesses ``benchmarks/evaluation/references.json`` during agent runs.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from aura_research.agent_bench.loader import DEFAULT_TASKS_DIR, load_all_tasks
from aura_research.llm_agent.benchmark_runner import (
    run_agent_benchmark,
    select_tasks,
    write_v02_report,
)
from aura_research.llm_agent.interfaces import ProviderResponse, ToolCall
from aura_research.llm_agent.loop import DEFAULT_MAX_STEPS
from aura_research.llm_agent.providers.mock import MockLLMProvider
from aura_research.llm_agent.providers.openai_compatible import (
    OpenAICompatibleProvider,
)


def _build_mock_demo_provider(tasks: Sequence[dict[str, Any]]) -> MockLLMProvider:
    """Create a scripted offline MockLLMProvider for smoke-testing selected tasks."""
    scripted: list[ProviderResponse] = []
    for idx, task in enumerate(tasks):
        task_type = task["task_type"]
        inputs = task["inputs"]
        call_id = f"mock-cli-{idx}"

        if task_type == "inspect_nifti":
            call = ToolCall(
                call_id=call_id,
                name="inspect_synthetic_nifti",
                arguments={
                    "shape": inputs.get("shape", [8, 8, 6]),
                    "voxel_spacing": inputs.get("voxel_spacing", [2.0, 2.0, 2.0]),
                    "origin": inputs.get("origin", [-8.0, -8.0, -6.0]),
                    "seed": inputs.get("seed", 42),
                },
            )
            final_status = "completed"
            final_err = None
        elif task_type == "inspect_invalid_nifti":
            call = ToolCall(
                call_id=call_id,
                name="load_nifti_path",
                arguments={
                    "filename": inputs.get("filename", "missing_scan.nii.gz"),
                    "mode": inputs.get("mode", "missing"),
                },
            )
            final_status = "error_handled"
            final_err = {
                "step": "nifti_loading",
                "error_type": "FileNotFoundError",
                "message": "Mock handled missing synthetic NIfTI file.",
            }
        elif task_type == "validate_asl_metadata":
            call = ToolCall(
                call_id=call_id,
                name="validate_asl_metadata",
                arguments={"case": inputs.get("case", "complete")},
            )
            final_status = "completed"
            final_err = None
        elif task_type == "intensity_qc":
            call = ToolCall(
                call_id=call_id,
                name="compute_intensity_qc",
                arguments={
                    "shape": inputs.get("shape", [2, 2, 2]),
                    "levels": inputs.get("levels", [10.0, 20.0]),
                    "repeats_per_level": inputs.get("repeats_per_level", 4),
                    "nan_count": inputs.get("nan_count", 0),
                },
            )
            final_status = "completed"
            final_err = None
        elif task_type == "temporal_qc":
            call = ToolCall(
                call_id=call_id,
                name="compute_temporal_qc",
                arguments={
                    "shape": inputs.get("shape", [1, 1, 1, 4]),
                    "voxel_time_series": inputs.get("voxel_time_series", [[10.0, 10.0, 10.0, 10.0]]),
                    "ddof": inputs.get("ddof", 1),
                },
            )
            final_status = "completed"
            final_err = None
        elif task_type == "controlled_error":
            call = ToolCall(
                call_id=call_id,
                name="run_asl_qc_workflow",
                arguments={
                    "shape": inputs.get("shape", [8, 8, 6]),
                    "mask_shape": inputs.get("mask_shape", [2, 2, 2]),
                    "seed": inputs.get("seed", 42),
                    "use_4d": False,
                },
            )
            final_status = "controlled_failure"
            final_err = {
                "step": "qc_execution",
                "error_type": "ValueError",
                "message": "Mock controlled mask shape mismatch.",
            }
        else:
            call = ToolCall(
                call_id=call_id,
                name="run_asl_qc_workflow",
                arguments={
                    "shape": inputs.get("shape", [8, 8, 6]),
                    "num_pairs": inputs.get("num_pairs", 3),
                    "seed": inputs.get("seed", 42),
                    "include_m0": inputs.get("include_m0", True),
                },
            )
            final_status = "completed"
            final_err = None

        scripted.append(
            ProviderResponse(
                text=None,
                tool_calls=(call,),
                provider="mock",
                model_name="mock-demo-v1",
                usage={"prompt_tokens": 60, "completion_tokens": 15, "total_tokens": 75},
                stop_reason="tool_use",
            )
        )
        demo_output = {
            field: f"mock_demo_{field}" for field in task["required_output_fields"]
        }
        scripted.append(
            ProviderResponse(
                text=json.dumps(
                    {
                        "status": final_status,
                        "output": demo_output,
                        "error": final_err,
                    }
                ),
                tool_calls=(),
                provider="mock",
                model_name="mock-demo-v1",
                usage={"prompt_tokens": 90, "completion_tokens": 25, "total_tokens": 115},
                stop_reason="end_turn",
            )
        )
    return MockLLMProvider(
        scripted_responses=scripted,
        provider_name="mock",
        model_name="mock-demo-v1",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m aura_research.llm_agent.cli",
        description=(
            "AURA-AgentBench v0.2 CLI (defaults to offline MockLLMProvider; "
            "synthetic data only)."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List available benchmark tasks.")
    list_parser.add_argument(
        "--tasks-dir",
        type=Path,
        default=DEFAULT_TASKS_DIR,
        help="Directory containing task JSON files.",
    )

    run_parser = subparsers.add_parser("run", help="Execute selected or all benchmark tasks.")
    run_parser.add_argument(
        "--tasks-dir",
        type=Path,
        default=DEFAULT_TASKS_DIR,
        help="Directory containing task JSON files.",
    )
    run_parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help="One or more task IDs to execute (e.g. MRI-001 QC-001).",
    )
    run_parser.add_argument(
        "--all",
        action="store_true",
        help="Execute all available benchmark tasks.",
    )
    run_parser.add_argument(
        "--provider",
        choices=("mock", "openai_compatible"),
        default="mock",
        help="Provider backend to use (default: mock).",
    )
    run_parser.add_argument(
        "--base-url",
        default=None,
        help="Explicit OpenAI-compatible base URL (or AURA_LLM_BASE_URL).",
    )
    run_parser.add_argument(
        "--model",
        default=None,
        help="Explicit OpenAI-compatible model name (or AURA_LLM_MODEL).",
    )
    run_parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help=f"Maximum agent turns per task (default: {DEFAULT_MAX_STEPS}).",
    )
    run_parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature in [0.0, 2.0] (default: 0.0).",
    )
    run_parser.add_argument(
        "--eval",
        dest="evaluate",
        action="store_true",
        help="Run reference-based evaluation after execution.",
    )
    run_parser.add_argument(
        "--save-traces",
        action="store_true",
        help="Save sanitized trace JSON files.",
    )
    run_parser.add_argument(
        "--trace-dir",
        type=Path,
        default=None,
        help="Directory for saved traces (default: experiments/agent_runs/).",
    )
    run_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON path to save the structured v0.2 benchmark report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for AURA-AgentBench v0.2."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    all_tasks = load_all_tasks(tasks_dir=args.tasks_dir)

    if args.command == "list":
        for task in all_tasks:
            print(f"{task['task_id']:<8} | {task['category']:<14} | {task['title']}")
        return 0

    if args.tasks is not None and args.all:
        parser.error("Specify either --tasks or --all, not both.")
    selected_ids = None if (args.all or args.tasks is None) else args.tasks
    selected_tasks = select_tasks(all_tasks, task_ids=selected_ids)

    if args.provider == "mock":
        provider = _build_mock_demo_provider(selected_tasks)
    else:
        provider = OpenAICompatibleProvider(
            model_name=args.model,
            base_url=args.base_url,
        )

    report = run_agent_benchmark(
        provider,
        task_ids=[t["task_id"] for t in selected_tasks],
        tasks_dir=args.tasks_dir,
        evaluate=bool(args.evaluate),
        save_traces=bool(args.save_traces),
        trace_dir=args.trace_dir,
        max_steps=args.max_steps,
        temperature=args.temperature,
    )

    if args.output is not None:
        saved_path = write_v02_report(report, args.output)
        print(f"Report saved : {saved_path}")

    print(
        f"AURA-AgentBench v{report['benchmark_version']} | "
        f"mode={report['execution_mode']} | "
        f"tasks={report['completed_executions']}/{report['total_tasks']} completed | "
        f"failed={report['failed_executions']}"
    )
    return 0 if report["failed_executions"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
