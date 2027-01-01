"""Automated tests for AURA-AgentBench v0.1 prototype."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from aura_research.agent_bench import (
    DEFAULT_REFERENCES_PATH,
    DEFAULT_TASKS_DIR,
    TASK_SCHEMA_VERSION,
    compare_values,
    evaluate_benchmark_suite,
    evaluate_task_result,
    load_all_tasks,
    load_references,
    load_task,
    run_benchmark_suite,
    run_task,
    validate_reference_entry,
    validate_task_definition,
)

EXPECTED_TASK_IDS = [
    "ASL-001",
    "ASL-002",
    "ERR-001",
    "MRI-001",
    "MRI-002",
    "QC-001",
    "QC-002",
    "WF-001",
]


def test_task_loading_and_strict_separation() -> None:
    """Exactly 8 valid synthetic tasks load with zero leaked answer keys."""
    tasks = load_all_tasks(DEFAULT_TASKS_DIR)
    assert len(tasks) == 8
    assert sorted(t["task_id"] for t in tasks) == EXPECTED_TASK_IDS

    for task in tasks:
        assert task["schema_version"] == TASK_SCHEMA_VERSION
        assert task["is_synthetic"] is True
        assert "SYNTHETIC" in task["data_notice"]

    references = load_references(DEFAULT_REFERENCES_PATH)
    assert sorted(references.keys()) == EXPECTED_TASK_IDS


def test_task_schema_rejects_missing_fields_and_answer_leakage() -> None:
    """Schema validator catches missing fields, non-synthetic flags, and answer keys."""
    valid_task = load_task(DEFAULT_TASKS_DIR / "MRI-001.json")

    missing = copy.deepcopy(valid_task)
    del missing["inputs"]
    with pytest.raises(ValueError, match="missing required field"):
        validate_task_definition(missing)

    leaked = copy.deepcopy(valid_task)
    leaked["expected_output"] = {"shape": [16, 18, 12]}
    with pytest.raises(ValueError, match="reference/answer field"):
        validate_task_definition(leaked)

    nested_leaked = copy.deepcopy(valid_task)
    nested_leaked["inputs"]["ground_truth"] = 123
    with pytest.raises(ValueError, match="reference/answer field"):
        validate_task_definition(nested_leaked)

    not_synthetic = copy.deepcopy(valid_task)
    not_synthetic["is_synthetic"] = False
    with pytest.raises(ValueError, match="is_synthetic=True"):
        validate_task_definition(not_synthetic)

    with pytest.raises(ValueError, match="invalid category"):
        bad_cat = copy.deepcopy(valid_task)
        bad_cat["category"] = "clinical_diagnosis"
        validate_task_definition(bad_cat)

    with pytest.raises(TypeError, match="dict"):
        validate_task_definition(["not", "a", "dict"])


def test_task_and_reference_loader_error_handling(tmp_path: Path) -> None:
    """Loader handles missing dirs, wrong extensions, duplicates, and malformed JSON."""
    with pytest.raises(FileNotFoundError):
        load_all_tasks(tmp_path / "missing_dir")

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No benchmark task JSON"):
        load_all_tasks(empty_dir)

    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        load_task(bad_json)

    wrong_ext = tmp_path / "task.txt"
    wrong_ext.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match=".json"):
        load_task(wrong_ext)

    valid_task = load_task(DEFAULT_TASKS_DIR / "MRI-001.json")
    dup_dir = tmp_path / "dup"
    dup_dir.mkdir()
    (dup_dir / "a.json").write_text(json.dumps(valid_task), encoding="utf-8")
    (dup_dir / "b.json").write_text(json.dumps(valid_task), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate task_id"):
        load_all_tasks(dup_dir)

    bad_ref = {
        "schema_version": TASK_SCHEMA_VERSION,
        "task_id": "MRI-001",
        "expected_status": "unknown_status",
        "reference_source": "test",
        "is_synthetic": True,
        "expected_output": {},
    }
    with pytest.raises(ValueError, match="invalid expected_status"):
        validate_reference_entry(bad_ref)

    tasks = load_all_tasks()
    references = load_references()
    dup_results = [
        {"task_id": "MRI-001", "is_synthetic": True, "status": "failed", "output": {}, "error": None},
        {"task_id": "MRI-001", "is_synthetic": True, "status": "completed", "output": {}, "error": None},
    ]
    with pytest.raises(ValueError, match="Duplicate result entry"):
        evaluate_benchmark_suite(tasks, dup_results, references)


def test_full_suite_execution_and_independent_evaluation() -> None:
    """Deterministic baseline runner passes all 8 tasks against isolated references."""
    tasks = load_all_tasks()
    results = run_benchmark_suite(tasks)
    references = load_references()

    report = evaluate_benchmark_suite(tasks, results, references)

    assert report["is_synthetic"] is True
    assert report["total_tasks"] == 8
    assert report["passed_tasks"] == 8
    assert report["failed_tasks"] == 0
    assert report["pass_rate"] == pytest.approx(1.0)
    assert report["mean_score"] == pytest.approx(1.0)
    assert "NOT LLM agent" in report["disclaimer"]

    for item in report["task_evaluations"]:
        assert item["passed"] is True, f"Task {item['task_id']} failed: {item['checks']}"
        assert item["checks_passed"] == 5
        assert item["checks_total"] == 5


def test_runner_does_not_receive_reference_answers() -> None:
    """Custom executor confirms runner passes only task definition without answer keys."""
    seen_keys: set[str] = set()
    task = load_task(DEFAULT_TASKS_DIR / "QC-001.json")

    def fake_executor(received_task: dict) -> dict:
        seen_keys.update(received_task.keys())
        return {"status": "completed", "output": {}, "error": None}

    result = run_task(task, executor_fn=fake_executor)
    assert "expected_output" not in seen_keys
    assert "expected_status" not in seen_keys
    assert "reference" not in seen_keys
    assert result["runner"] == "fake_executor"


def test_evaluator_detects_incorrect_and_missing_outputs() -> None:
    """Evaluator must catch wrong values, missing fields, wrong status, and bad errors."""
    tasks = {t["task_id"]: t for t in load_all_tasks()}
    references = load_references()

    # Incorrect numerical output on QC-001
    wrong_qc = {
        "task_id": "QC-001",
        "is_synthetic": True,
        "status": "completed",
        "output": {
            "mean": 999.0,  # wrong
            "std_ddof0": math.sqrt(125.0),
            "min": 0.0,
            "max": 30.0,
            "range": 30.0,
            "nonfinite_count": 1,
            "zero_fraction": 0.25,
            "nonzero_fraction": 0.75,
            "finite_voxel_count": 24,
            "excludes_nonfinite": True,
        },
        "error": None,
    }
    eval_wrong = evaluate_task_result(tasks["QC-001"], wrong_qc, references["QC-001"])
    assert eval_wrong["passed"] is False
    assert eval_wrong["checks"]["numerical_correctness"]["passed"] is False
    assert eval_wrong["checks"]["required_fields_present"]["passed"] is True

    # Missing output fields on MRI-001
    missing_fields = {
        "task_id": "MRI-001",
        "is_synthetic": True,
        "status": "completed",
        "output": {"shape": [16, 18, 12]},
        "error": None,
    }
    eval_missing = evaluate_task_result(
        tasks["MRI-001"], missing_fields, references["MRI-001"]
    )
    assert eval_missing["passed"] is False
    assert eval_missing["checks"]["required_fields_present"]["passed"] is False

    # Missing result entirely (None)
    eval_none = evaluate_task_result(tasks["MRI-001"], None, references["MRI-001"])
    assert eval_none["passed"] is False
    assert eval_none["checks"]["structured_output_valid"]["passed"] is False

    # Error-handling task claiming success instead of controlled failure
    bad_err = {
        "task_id": "ERR-001",
        "is_synthetic": True,
        "status": "completed",
        "output": {
            "workflow_status": "completed",
            "error_steps": [],
            "error_types": [],
            "qc_report_is_none": False,
            "extracted_features_is_none": False,
            "no_misleading_metrics": False,
        },
        "error": None,
    }
    eval_bad_err = evaluate_task_result(tasks["ERR-001"], bad_err, references["ERR-001"])
    assert eval_bad_err["passed"] is False
    assert eval_bad_err["checks"]["task_completion"]["passed"] is False
    assert eval_bad_err["checks"]["expected_error_handling"]["passed"] is False
    assert eval_bad_err["checks"]["numerical_correctness"]["passed"] is False


def test_numerical_comparison_tolerance_and_type_strictness() -> None:
    """compare_values enforces tolerances, rejects bool-as-int, and handles NaN."""
    assert compare_values(1.0000001, 1.0, abs_tol=1e-6, rel_tol=1e-6) == []
    assert compare_values(1.01, 1.0, abs_tol=1e-6, rel_tol=1e-6) != []
    assert compare_values(True, 1) != []
    assert compare_values(1, True) != []
    assert compare_values(float("nan"), float("nan")) == []
    assert compare_values(0.0, float("nan")) != []
    assert compare_values([1.0, 2.0], [1.0, 2.0, 3.0]) != []
    assert compare_values({"a": 1}, {"a": 1, "b": 2}) != []
    assert compare_values(None, 0) != []


def test_qc_references_match_independent_analytical_values() -> None:
    """Double-check QC-001 and QC-002 reference outputs against hand-derived math."""
    refs = load_references()

    qc1 = refs["QC-001"]["expected_output"]
    assert qc1["mean"] == pytest.approx(15.0)
    assert qc1["std_ddof0"] == pytest.approx(math.sqrt(125.0))
    assert qc1["zero_fraction"] == pytest.approx(0.25)
    assert qc1["nonzero_fraction"] == pytest.approx(0.75)
    assert qc1["nonfinite_count"] == 1
    assert qc1["finite_voxel_count"] == 24

    s1 = math.sqrt(20.0 / 3.0)
    s4 = math.sqrt(8.0 / 3.0)
    qc2 = refs["QC-002"]["expected_output"]
    assert qc2["temporal_mean_summary_mean"] == pytest.approx((13.0 + 20.0 + 0.0 + 10.0) / 4.0)
    assert qc2["temporal_std_summary_mean"] == pytest.approx((s1 + 0.0 + 0.0 + s4) / 4.0)
    assert qc2["tsnr_summary_mean"] == pytest.approx((13.0 / s1 + 10.0 / s4) / 2.0)
    assert qc2["cv_summary_mean"] == pytest.approx((s1 / 13.0 + 0.0 + s4 / 10.0) / 3.0)
    assert qc2["tsnr_zero_denom_count"] == 2
    assert qc2["cv_zero_denom_count"] == 1
