# AURA-Research: Research Scope

> **Phase 1 Notice:** This repository is currently in **Phase 1 (Project Scaffolding)**. No machine learning models, quality control algorithms, AI agents, diagnostic tools, or research experiments have been implemented or completed. All research modules described below are **planned work** unless explicitly listed as implemented.

## Purpose

AURA-Research aims to provide a reproducible, open-source research framework for investigating Arterial Spin Labeling (ASL) MRI quality control (QC), artifact analysis, interpretable machine learning, and intelligent agent-based evaluation workflows.

This project is strictly for **research and methodological evaluation**. It is **not** a clinical tool and does **not** perform medical diagnosis.

## Implemented vs. Planned Work

| Area | Package / Directory | Status | Description |
| :--- | :--- | :--- | :--- |
| Repository & Package Scaffolding | `src/aura_research/`, `pyproject.toml`, `requirements.txt` | **Implemented (Phase 1)** | Basic `src/`-layout Python package, empty subpackage placeholders, dependency list, and pytest configuration. |
| Smoke / Import Tests | `tests/test_imports.py` | **Implemented (Phase 1)** | Basic pytest checks confirming `aura_research` and its subpackages can be imported. |
| Data Directory & Git Hygiene | `data/`, `.gitignore` | **Implemented (Phase 1)** | Folder layout for raw/processed/sample data and `.gitignore` rules excluding medical imaging data and temporary files. |
| Documentation | `README.md`, `docs/research_scope.md` | **Implemented (Phase 1)** | Project overview, setup/testing instructions, and scope definition. |
| Data Processing | `src/aura_research/data_processing/` | **Planned** | Dataset indexing, validation, metadata handling, and reproducible splitting utilities. |
| Preprocessing | `src/aura_research/preprocessing/` | **Planned** | ASL MRI volume loading, alignment, normalization, masking, and preparation pipelines. |
| Quality Control & Artifact Analysis | `src/aura_research/qc/` | **Planned** | Quantitative QC metrics and analysis of common ASL MRI artifacts (e.g., motion, distortion, signal dropout, labeling issues). |
| Feature Extraction | `src/aura_research/features/` | **Planned** | Extraction of spatial, intensity, temporal, and domain-specific QC descriptors. |
| Machine Learning Models | `src/aura_research/models/` | **Planned** | Baseline and experimental models for automated QC assessment and artifact detection. |
| Explainability | `src/aura_research/explainability/` | **Planned** | Interpretability and attribution methods to support human review of model outputs. |
| Agent-Based Evaluation | `src/aura_research/agents/` | **Planned** | Exploration of structured, intelligent agent-based workflows for imaging evaluation and reporting. |
| Experiments | `experiments/` | **Planned** | Reproducible experiment configurations, run tracking, and recorded evaluation results. |
| Benchmarking | `benchmarks/tasks/`, `benchmarks/evaluation/` | **Planned** | Standardized benchmark tasks, evaluation criteria, and comparison protocols. |
| Exploratory Notebooks | `notebooks/` | **Planned** | Interactive analysis, visualization, and prototyping notebooks. |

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
   - How can intelligent agent-based workflows be systematically benchmarked against reproducible evaluation tasks for medical imaging QC?

## Experimental Status

- **Completed experiments:** None.
- **Trained models:** None.
- **Validated QC algorithms:** None.
- **Diagnostic capabilities:** None (out of scope).

## Data Handling Principles

- Raw and processed medical imaging datasets are kept strictly out of Git version control (`data/raw/`, `data/processed/`, and common imaging file extensions).
- Only de-identified, appropriately licensed, or synthetic sample data should ever be placed in `data/sample/`.
