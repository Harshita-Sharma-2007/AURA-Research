# AURA-AgentBench v0.1

> **Prototype Notice:** AURA-AgentBench v0.1 is a small, **synthetic-data** prototype benchmark inside `AURA-Research` containing **8 deterministic tasks**. The built-in runner is a **deterministic Python baseline runner** calling existing Phase 2–7 functions directly — it is **NOT** an LLM agent. No clinical validation, real MRI measurements, ML accuracy scores, or benchmark novelty claims are made.

---

## 1. Purpose

AURA-AgentBench v0.1 provides a modular, reproducible scaffold for evaluating task-execution pipelines (and, in future work, external AI agents) on multi-step ASL MRI quality-control tasks built on top of existing `AURA-Research` modules.

Key architectural property: **strict separation between task execution and evaluation.**

```text
benchmarks/tasks/*.json  ──► loader.load_all_tasks() ──► runner.run_benchmark_suite()
   (NO reference answers)                                    │ (results)
                                                             ▼
benchmarks/evaluation/references.json ──► loader.load_references() ──► evaluator.evaluate_benchmark_suite()
   (isolated ground-truth references)                                  │
                                                                       ▼
                                                        Per-task & suite evaluation report
```

- `benchmarks/tasks/*.json` are validated by `schema.validate_task_definition()`, which explicitly **rejects forbidden answer-leakage keys** (`expected`, `expected_output`, `reference`, `ground_truth`, `answer`, etc.).
- `src/aura_research/agent_bench/runner.py` never imports `load_references` and never receives reference answers.
- `run_task(task, executor_fn=...)` supports plugging in future external agents under the same contract.

---

## 2. Module Overview

| File | Purpose |
| :--- | :--- |
| `src/aura_research/agent_bench/schema.py` | Task & reference schema validation (`TASK_SCHEMA_VERSION = "0.1.0"`) and forbidden answer-key leakage checks. |
| `src/aura_research/agent_bench/loader.py` | `load_task()`, `load_all_tasks()` (reads `benchmarks/tasks/` only) and `load_references()` (reads `benchmarks/evaluation/references.json` only). |
| `src/aura_research/agent_bench/runner.py` | Deterministic baseline runner (`deterministic_phase2_7_baseline`) executing tasks via existing Phase 2–7 functions inside auto-cleaned temp directories. |
| `src/aura_research/agent_bench/evaluator.py` | Independent evaluator performing 5 checks per task with tolerance-aware recursive numerical comparison. |
| `benchmarks/tasks/task_schema.json` | Machine-readable JSON Schema (Draft 2020-12) for task definitions. |
| `benchmarks/tasks/*.json` | Exactly 8 synthetic task definitions (no reference answers). |
| `benchmarks/evaluation/references.json` | Separate machine-readable reference outputs with documented provenance (`reference_source`). |
| `tests/test_agent_bench.py` | Automated tests covering schema validation, leakage prevention, loading, execution, incorrect/missing outputs, numerical comparison, and error handling. |

---

## 3. Initial Benchmark Tasks (8 Tasks)

| Task ID | Category | Reused Existing Modules | Description | Reference Verification Method |
| :--- | :--- | :--- | :--- | :--- |
| **`MRI-001`** | `mri_inspection` | `data_processing.nifti_inspection` | Generate a synthetic 3D NIfTI volume `(16, 18, 12)`, reload it, and inspect header metadata. | Exact constructor geometry/header spec cross-checked with `inspect_nifti_header()`. |
| **`MRI-002`** | `mri_inspection` | `data_processing.nifti_inspection` | Attempt to load missing `missing_scan.nii.gz` safely without fabricating metadata. | Verified `FileNotFoundError` from `load_nifti()`. |
| **`ASL-001`** | `asl_metadata` | `data_processing.{asl_metadata,metadata_validation,nifti_inspection}` | Validate a complete synthetic BIDS ASL JSON sidecar with paired context TSV and M0 files. | Verified via `validate_asl_metadata()` against Phase 3 schema rules. |
| **`ASL-002`** | `asl_metadata` | `data_processing.{asl_metadata,metadata_validation}` | Detect missing required fields in a synthetic ASL JSON sidecar without inventing defaults. | Verified via `validate_asl_metadata()` against Phase 3 required/conditional rules. |
| **`QC-001`** | `qc_metrics` | `qc.intensity_metrics` | Compute intensity QC stats on a 25-voxel deterministic 3D array (6×0, 6×10, 6×20, 6×30, 1×NaN). | Independently derived analytically (mean = `15.0`, std = `sqrt(125)`, zero = `0.25`, nonfinite = `1`) and cross-checked with Phase 4 functions. |
| **`QC-002`** | `qc_metrics` | `qc.temporal_metrics` | Compute temporal QC stats on a `(2, 2, 1, 4)` synthetic 4D array with zero-std and zero-mean voxels. | Independently derived analytically (`ddof=1`, zero-denom counts `2` and `1`) and cross-checked with Phase 4 functions. |
| **`WF-001`** | `workflow` | `agents.qc_workflow_agent`, `qc.asl_metrics`, `data_processing.nifti_inspection` | Execute the Phase 7 deterministic QC workflow end to end on a synthetic 4D ASL BIDS bundle (`seed=42`, 3 pairs, M0 included). | Regression reference captured from actual `run_asl_qc_workflow()` execution on deterministic seeded fixture. |
| **`ERR-001`** | `error_handling` | `agents.qc_workflow_agent`, `data_processing.nifti_inspection` | Run Phase 7 workflow with a valid 3D `(8, 8, 6)` NIfTI and mismatched `(2, 2, 2)` mask. | Verified controlled `ValueError` at `qc_report_generation` with `qc_report=None` and `extracted_features=None`. |

---

## 4. Evaluator Methodology

For every task, `evaluate_task_result()` runs **5 independent checks**:

1. **`structured_output_valid`** — Result and `output` are dicts, `task_id` matches, `is_synthetic=True`, and result is JSON-serializable.
2. **`required_fields_present`** — Every key listed in `task["required_output_fields"]` exists inside `result["output"]`.
3. **`task_completion`** — `result["status"]` matches `reference["expected_status"]` (`"completed"`, `"error_handled"`, or `"controlled_failure"`).
4. **`numerical_correctness`** — Recursive comparison of `output` against `expected_output` using `abs_tol = 1e-6` and `rel_tol = 1e-6`. Booleans never match `int`/`float`; `NaN` matches `NaN` only; lists require matching length and order.
5. **`expected_error_handling`** — Confirms error payload matches `expected_error` for error tasks, and ensures no unexpected error payload is present on normal tasks.

Each task receives `passed` (`True`/`False`) and `score` (`checks_passed / 5`). Suite evaluation aggregates `total_tasks`, `passed_tasks`, `failed_tasks`, `pass_rate`, `mean_score`, and `category_breakdown`.

---

## 5. Reproducible CLI Execution & JSON Reporting

From the repository root (using the project virtual environment):

**Windows (PowerShell):**
```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m aura_research.agent_bench --output benchmarks/evaluation/sample_baseline_report.json
```

**macOS / Linux:**
```bash
PYTHONPATH=src python -m aura_research.agent_bench --output benchmarks/evaluation/sample_baseline_report.json
```

*(If installed in editable mode with `pip install -e . --no-build-isolation`, `python -m aura_research.agent_bench` runs without setting `PYTHONPATH`.)*

### CLI Options
- `--tasks-dir` — Task definition directory (default: `benchmarks/tasks`)
- `--references` — Isolated reference JSON path (default: `benchmarks/evaluation/references.json`)
- `--output` — JSON evaluation report path (default: `benchmarks/evaluation/sample_baseline_report.json`)
- `--abs-tol` / `--rel-tol` — Numerical comparison tolerances (defaults: `1e-6`)

### Programmatic API

```python
from aura_research.agent_bench import execute_and_report, write_evaluation_report

# Runs tasks strictly before loading references, then evaluates independently
report = execute_and_report()
write_evaluation_report(report, "benchmarks/evaluation/sample_baseline_report.json")
print(f"{report['passed_tasks']}/{report['total_tasks']} passed (mean_score={report['mean_score']:.2f})")
```

### Report Fields
The generated JSON report includes: `report_schema_version`, `benchmark_name`, `benchmark_version`, `execution_timestamp` (UTC ISO-8601), `runner_id` (`"deterministic_phase2_7_baseline"`), `runner_is_llm_agent` (`false`), `runner_disclaimer`, `is_synthetic` (`true`), `synthetic_data_disclaimer`, `execution_duration_seconds`, `evaluation_duration_seconds`, `total_duration_seconds`, `total_tasks`, `passed_tasks`, `failed_tasks`, `passed_task_ids`, `failed_task_ids`, `pass_rate`, `mean_score`, `tolerances`, `category_breakdown`, `task_results` (per-task check results and scores), and `environment`.

The CLI exits with code `0` when all tasks pass and `1` if any task fails (while still saving the full report transparently).

### Sample Report
A generated sample output from the deterministic baseline runner is stored at [`benchmarks/evaluation/sample_baseline_report.json`](../benchmarks/evaluation/sample_baseline_report.json).

Run tests:

```bash
python -m pytest -v
```

---

## 6. Synthetic-Data & Scope Limitations

- **Synthetic data only:** All 8 tasks use small synthetic arrays, geometric phantoms, or synthetic metadata created in memory / temporary directories. No real in-vivo ASL MRI scans are included.
- **No LLM agent evaluated yet:** The built-in runner is a deterministic baseline verifying pipeline wiring and evaluator mechanics — it is **not** an LLM agent, and passing all 8 tasks does **not** measure LLM capability or benchmark novelty.
- **No clinical claims:** Task outputs do not establish diagnostic accuracy, clinical usability, or universal QC thresholds.
- **Known limitation of `WF-001` reference:** Its scalar floats (`intensity_mean`, `tsnr_mean`, `m0_mean`, `asl_mean_diff_avg`) are deterministic regression outputs of `create_synthetic_4d_asl_dataset(seed=42)` and the existing Phase 4/7 pipeline, rather than independently measured real-world ground truth. If NumPy's RNG stream or synthetic generator changes in a future major version, those regression floats should be regenerated transparently and version-bumped.
- **No physical motion estimation:** Consistent with Phases 4–8, no registration-based head displacement metrics exist in v0.1.
