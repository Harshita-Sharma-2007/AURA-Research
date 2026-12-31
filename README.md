# AURA-Research
An open-source research framework for ASL MRI quality control, artifact analysis, machine learning, and intelligent agent-based medical imaging evaluation.

> **Status: Phases 1–4, 5A, 6, 7 & 8 Implemented (Scaffolding, NIfTI Exploration, ASL Metadata, Quantitative QC Indicators, Feature Extraction, XAI Interpretation Metadata, Deterministic QC Workflow Agent, and Software Benchmarking)**
> No machine learning models have been trained, no external LLM APIs are called, no SHAP/LIME scores or predictions exist, no diagnostic tools are implemented, and no clinical thresholds exist.

## Implementation Progress

| Phase | Scope | Status | Documentation |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Repository structure, package scaffolding, `.gitignore`, import tests | Implemented | [docs/research_scope.md](docs/research_scope.md) |
| **Phase 2** | NIfTI MRI data exploration using Python & NiBabel (synthetic demo data) | Implemented | [docs/nifti_data_exploration.md](docs/nifti_data_exploration.md) |
| **Phase 3** | NIfTI header analysis, BIDS ASL JSON/TSV parsing, structural validation & reporting | Implemented | [docs/asl_metadata_analysis.md](docs/asl_metadata_analysis.md) |
| **Phase 4** | Descriptive quantitative QC metrics (intensity, temporal, ASL paired, motion-sensitive indicators, reporting) | Implemented | [docs/quantitative_asl_qc.md](docs/quantitative_asl_qc.md) |
| **Phase 5 Audit** | ML readiness audit (real data & labels absent; supervised ML deferred) | Completed | [docs/phase5_ml_readiness_audit.md](docs/phase5_ml_readiness_audit.md) |
| **Phase 5A** | QC feature extraction infrastructure & deterministic CSV export (no ML training) | Implemented | [docs/qc_feature_extraction.md](docs/qc_feature_extraction.md) |
| **Phase 5 Data Research** | Survey of candidate public ASL MRI datasets & licenses | Completed | [docs/asl_mri_dataset_research.md](docs/asl_mri_dataset_research.md) |
| **Phase 6** | Explainable AI foundations & interpretation metadata for all 44 features (no SHAP/model scores) | Implemented | [docs/explainable_ai_foundations.md](docs/explainable_ai_foundations.md) |
| **Phase 7** | Deterministic ASL MRI QC workflow orchestrator reusing Phases 2–6 (no LLM APIs/ML) | Implemented | [docs/asl_qc_workflow_agent.md](docs/asl_qc_workflow_agent.md) |
| **Phase 8** | Reproducible software benchmarking framework on synthetic fixtures (`perf_counter`, JSON export) | Implemented | [docs/benchmarking_and_evaluation.md](docs/benchmarking_and_evaluation.md) |
| **Future Phases** | Preprocessing, artifact analysis, real-data QC testing, ML experiments & real XAI (pending labeled data) | Planned | [docs/research_scope.md](docs/research_scope.md) |

## Project Overview

AURA-Research is designed as a structured, reproducible Python research environment for investigating Arterial Spin Labeling (ASL) MRI quality control (QC), artifact characterization, quantitative feature analysis, interpretable machine learning, and agent-based evaluation workflows.

## Research Objectives

Planned research directions (not yet implemented) include:

1. **Data Organization & Preprocessing**: Reproducible pipelines for organizing and preparing ASL MRI volumes and associated metadata.
2. **Quality Control & Artifact Analysis**: Quantitative metrics and workflows for assessing scan quality and detecting imaging artifacts.
3. **Feature Extraction & Modeling**: Interpretable feature engineering and machine learning approaches for QC classification or scoring.
4. **Explainability**: Transparent analysis of model predictions and quality flags.
5. **Agent-Based Evaluation & Benchmarking**: Structured tasks and evaluation harnesses for intelligent agent-assisted imaging evaluation.

See [docs/research_scope.md](docs/research_scope.md) for a detailed breakdown of planned versus implemented work.

## Repository Structure

```text
AURA-Research/
├── data/
│   ├── raw/                 # Raw imaging data (excluded from Git)
│   ├── processed/           # Processed intermediate data (excluded from Git)
│   └── sample/              # Small non-sensitive sample assets (if added later)
├── notebooks/               # Exploratory Jupyter notebooks
├── src/
│   └── aura_research/
│       ├── __init__.py
│       ├── data_processing/ # Planned data ingestion & organization
│       ├── preprocessing/   # Planned ASL MRI preprocessing
│       ├── qc/              # Planned quality control & artifact analysis
│       ├── features/        # Planned feature extraction
│       ├── models/          # Planned machine learning models
│       ├── explainability/  # Planned interpretability methods
│       └── agents/          # Planned agent-based evaluation workflows
├── experiments/             # Experiment configurations and logs (outputs excluded from Git)
├── benchmarks/
│   ├── tasks/               # Planned benchmark task definitions
│   └── evaluation/          # Planned evaluation protocols
├── tests/                   # Automated pytest test suite
├── docs/                    # Research scope and documentation
├── pyproject.toml           # Package metadata and pytest configuration
├── requirements.txt         # Core Python dependencies
├── LICENSE
└── README.md
```

## Setup Instructions

1. **Create and activate a virtual environment** (Python 3.10+ recommended):

   ```bash
   python -m venv .venv
   ```

   - Windows (PowerShell):
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - macOS / Linux:
     ```bash
     source .venv/bin/activate
     ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Install the package in editable mode**:

   ```bash
   pip install -e . --no-build-isolation
   ```

## Testing Instructions

Run the test suite with `pytest` from the repository root:

```bash
pytest
```

Or explicitly via the Python interpreter:

```bash
python -m pytest
```

`pyproject.toml` configures `pythonpath = ["src"]` and `testpaths = ["tests"]`, so package imports resolve directly without requiring a separate installation step.

## Data Privacy & Git Hygiene

Raw and processed medical imaging files (e.g., NIfTI, DICOM, derived arrays, and temporary outputs) are excluded from version control via `.gitignore`. Never commit sensitive or patient-identifiable imaging data to Git.

## License

This project is licensed under the terms of the [LICENSE](LICENSE) file.

