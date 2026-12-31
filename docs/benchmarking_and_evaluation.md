# Phase 8: Benchmarking and Evaluation Framework

> **Scope Notice:** Phase 8 benchmarks **software execution and pipeline completeness on synthetic fixtures only**. No real-world MRI data, ML models, accuracy scores, or clinical validation results are reported.

---

## 1. Benchmark Methodology

[`src/aura_research/benchmarking.py`](../src/aura_research/benchmarking.py) uses Python standard library timing (`time.perf_counter()`), summary statistics (`statistics`), and environment inspection (`platform`, `sys`, `importlib.metadata`) with **zero extra dependencies**.

Each benchmark run creates a deterministic synthetic 4D ASL BIDS bundle inside a `tempfile.TemporaryDirectory()` (automatically cleaned up) and times five stages reusing existing Phase 2–7 functions directly:

1. `nifti_loading_and_inspection` — `load_nifti`, `extract_image_data`, `inspect_nifti_header`
2. `metadata_validation` — `read_asl_context`, `load_json_metadata`, `validate_asl_metadata`
3. `qc_metric_generation` — `build_qc_report`
4. `feature_extraction` — `extract_qc_features`
5. `complete_workflow_execution` — `run_asl_qc_workflow`

---

## 2. Measured Quantities

- **Execution timing (per stage):** `repeats`, `warmup`, raw `durations_seconds`, `min_seconds`, `max_seconds`, `mean_seconds`, `median_seconds`, `std_seconds`, `total_seconds`.
- **Input dimensions:** 4D synthetic shape `[nx, ny, nz, nt]`.
- **Feature completeness:** `total_features`, `available_features`, `missing_features`.
- **Execution status:** `"passed"` / `"failed"` per stage and overall, capturing any exception type/message explicitly.
- **Environment & versions:** Python version, OS/platform, machine/processor, `aura_research`, workflow, feature-extraction, and benchmark versions, plus installed `numpy`, `nibabel`, `matplotlib`, and `pytest` versions.

---

## 3. Reproducibility

- Fixed deterministic seed (`seed=42` default) and explicit `configuration` dictionary recorded in every exported JSON report.
- `export_benchmark_json()` writes deterministic UTF-8 JSON for archival or comparison across machines.
- Temporary synthetic NIfTI/JSON/TSV files are created and removed automatically.

---

## 4. Synthetic Benchmark Limitations

- Small synthetic phantom volumes do not reflect real full-resolution multi-slice/multi-PLD clinical acquisition sizes, disk I/O contention, or scanner metadata edge cases.
- Hardware/OS background load causes run-to-run timing variability.
- Software runtime benchmarking is **not** scientific or clinical QC validation.

---

## 5. Future Real-Data Evaluation Plan

Once a licensed, de-identified real ASL dataset (e.g., evaluating OpenNeuro `ds000240` first) and documented QC labels are approved:
1. Run the same benchmark harness across real volume sizes and multi-subject cohorts (storing outputs out of Git).
2. Measure missingness rates, metadata validation failures, and runtime scaling across realistic BIDS structures.
3. Add ML evaluation benchmarks (subject-grouped CV, PR-AUC, ROC-AUC, balanced accuracy, calibration) only after real labeled data exists.

---

## 6. How to Run Tests & Notebook

```bash
python -m pytest -v
jupyter notebook notebooks/05_asl_qc_benchmarking.ipynb
```
