# AURA-Research: Research Scope

> **Current Status (Phases 1–8 Infrastructure Implemented):** Core Python infrastructure for NIfTI inspection, BIDS ASL metadata parsing/validation, descriptive quantitative QC metrics, 44-feature tabular extraction, XAI interpretation metadata, deterministic QC workflow orchestration, and synthetic software benchmarking is implemented and tested. All current verification is **synthetic-data based**. Real-data validation, supervised machine learning, model-based explainability (e.g., SHAP/LIME), preprocessing pipelines, and diagnostic capabilities are **not** implemented or completed.

## Purpose

AURA-Research aims to provide a reproducible, open-source research framework for investigating Arterial Spin Labeling (ASL) MRI quality control (QC), artifact analysis, interpretable machine learning, and agent-based evaluation workflows.

This project is strictly for **research and methodological evaluation**. It is **not** a clinical tool and does **not** perform medical diagnosis.

## Implemented vs. Planned Work

| Area | Package / Directory | Status | Description |
| :--- | :--- | :--- | :--- |
| Repository & Package Scaffolding | `src/aura_research/`, `pyproject.toml`, `requirements.txt` | **Implemented (Phase 1)** | `src/`-layout Python package, dependency list, `.gitignore` rules, and pytest configuration. |
| Smoke / Import Tests | `tests/test_imports.py` | **Implemented (Phase 1)** | Automated pytest checks confirming `aura_research` and its subpackages import cleanly. |
| Data Directory & Git Hygiene | `data/`, `.gitignore` | **Implemented (Phase 1)** | Empty folder layout for raw/processed/sample data with `.gitignore` rules excluding medical imaging data and temporary files. |
| NIfTI Inspection & Header Analysis | `src/aura_research/data_processing/nifti_inspection.py` | **Implemented (Phases 2–3)** | Loading, voxel-to-world conversion, header inspection, slice visualization, and synthetic 3D phantom utilities. |
| ASL Metadata Parsing & Validation | `src/aura_research/data_processing/{asl_metadata,metadata_validation}.py` | **Implemented (Phase 3)** | BIDS-style ASL JSON sidecar and `*_aslcontext.tsv` parsing, structural validation, file pairing checks, and reporting. |
| Quantitative QC Indicators | `src/aura_research/qc/` | **Implemented (Phase 4)** | Descriptive intensity, temporal, paired ASL (`control - label`), M0 summary, and motion-sensitive intensity indicators plus QC reporting (no clinical thresholds). |
| ML Readiness & Dataset Research | `docs/phase5_ml_readiness_audit.md`, `docs/asl_mri_dataset_research.md` | **Completed (Phase 5)** | Formal audit confirming real data/labels are absent, plus survey of candidate public ASL datasets (recommending OpenNeuro `ds000240` first). |
| Feature Extraction Infrastructure | `src/aura_research/features/qc_feature_table.py` | **Implemented (Phase 5A)** | Canonical 44-feature extraction, explicit missingness flags, and deterministic stdlib CSV export (no ML training). |
| XAI Interpretation Metadata | `src/aura_research/explainability/feature_interpretation.py` | **Implemented (Phase 6 — metadata only)** | 1:1 plain-language metadata and cautions for all 44 features. Actual model attributions (e.g., SHAP/LIME) are **pending** real data and trained models. |
| Deterministic QC Workflow Agent | `src/aura_research/agents/qc_workflow_agent.py` | **Implemented (Phase 7)** | Local deterministic orchestrator chaining Phases 2–6 (no external LLM APIs, no ML predictions). |
| Software Benchmarking | `src/aura_research/benchmarking.py` | **Implemented (Phase 8 — synthetic only)** | `time.perf_counter()` timing harness across 5 pipeline stages with JSON export on synthetic fixtures. |
| Exploratory Notebooks | `notebooks/` | **Implemented (`01`–`03`, `05`)** | Interactive walkthroughs using synthetic data. **Notebook `04` (ML experiments) is intentionally deferred** until real ASL MRI data and reliable artifact labels are available. |
| Preprocessing & Registration | `src/aura_research/preprocessing/` | **Planned** | Brain masking, rigid-body motion estimation, registration, and CBF quantification. |
| Machine Learning Models | `src/aura_research/models/` | **Planned (blocked)** | Baseline and experimental QC models — pending real, licensed, labeled ASL MRI data. |
| Real-Data Evaluation & Experiments | `experiments/`, `benchmarks/tasks/`, `benchmarks/evaluation/` | **Planned** | Reproducible real-data QC evaluation, cohort benchmarking, and recorded experimental runs. |

## Planned Research Questions & Areas

1. **ASL MRI Quality Characterization**
   - What quantitative metrics and artifacts best capture clinically and scientifically relevant scan quality issues in ASL MRI?
2. **Preprocessing Sensitivity**
   - How do preprocessing choices affect downstream QC metrics and artifact visibility?
3. **Interpretable ML for QC**
   - How accurately and transparently can classical and modern ML approaches support automated QC screening without acting as opaque black boxes?
4. **Explainability & Human Review**
   - What visual or tabular explanations make QC predictions most informative for researchers reviewing flagged scans?
5. **Agent-Based Evaluation & Benchmarking**
   - How can structured, reproducible workflows be systematically benchmarked on real medical imaging QC tasks?

## Experimental & Validation Status

- **Verification basis:** Synthetic demonstration data and automated unit tests only.
- **Real-data validation:** Pending (no real ASL MRI dataset is stored in the repository).
- **Trained ML models:** None (supervised ML is deferred until real data and reliable labels exist).
- **Model-based explanations (SHAP/LIME/permutation importance):** None.
- **Diagnostic / clinical capabilities:** None (out of scope).

## Data Handling Principles

- Raw and processed medical imaging datasets are kept strictly out of Git version control (`data/raw/`, `data/processed/`, and common imaging file extensions).
- Only de-identified, appropriately licensed, or synthetic sample data should ever be placed in `data/sample/`.
