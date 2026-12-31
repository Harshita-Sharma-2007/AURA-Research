# Phase 5: Machine Learning Readiness Audit — ASL MRI Quality Control

> **Audit Status:** READ-ONLY AUDIT COMPLETE — **No Phase 1–4 files were modified, no packages were installed, and no ML models were implemented or trained.**
> **Recommendation Summary:** **Do NOT start supervised ML model training or claim artifact-detection performance yet.** Real ASL MRI data and real artifact/QC labels are completely absent from the repository. Only **software-engineering scaffolding** (optional feature-table extraction and split/pipeline validation tested strictly on synthetic fixtures) can proceed until real, licensed, de-identified data and documented annotations are available.

---

## 1. Files & Environment Inspected

### Documentation & Configuration
- `README.md` (116 lines — shows Phases 1–4 implemented; repository tree comments still carry Phase 1 `# Planned` labels for `data_processing/` and `qc/`)
- `docs/research_scope.md` (53 lines — retains original Phase 1 notice banner; not yet synced with Phases 2–4)
- `docs/nifti_data_exploration.md` (128 lines)
- `docs/asl_metadata_analysis.md` (131 lines)
- `docs/quantitative_asl_qc.md` (123 lines)
- `pyproject.toml` (18 lines — `src/` layout, `requires-python = ">=3.10"`, pytest config)
- `requirements.txt` (10 packages listed)

### Source Packages
- `src/aura_research/data_processing/__init__.py` (re-exports Phase 2 & Phase 3 APIs)
  - `nifti_inspection.py` (Phase 2 + Phase 3 header analysis)
  - `asl_metadata.py` (Phase 3 JSON/TSV parsing & schema)
  - `metadata_validation.py` (Phase 3 structural validation & reporting)
- `src/aura_research/qc/__init__.py` (re-exports Phase 4 APIs)
  - `intensity_metrics.py`, `temporal_metrics.py`, `asl_metrics.py`, `motion_indicators.py`, `qc_reporting.py`
- Empty placeholder packages (docstring only):
  - `src/aura_research/features/__init__.py`
  - `src/aura_research/models/__init__.py`
  - `src/aura_research/preprocessing/__init__.py`
  - `src/aura_research/explainability/__init__.py`
  - `src/aura_research/agents/__init__.py`

### Data, Experiment, Benchmark, Notebook & Test Directories
- `data/raw/`, `data/processed/`, `data/sample/` — **empty** (`.gitkeep` only)
- `experiments/` — **empty** (`.gitkeep` only)
- `benchmarks/tasks/`, `benchmarks/evaluation/` — **empty** (`.gitkeep` only)
- `notebooks/` — `01_nifti_data_exploration.ipynb`, `02_asl_metadata_analysis.ipynb`, `03_quantitative_asl_qc.ipynb`
- `tests/` — 9 test modules (42 passing tests from Phases 1–4): `test_imports.py`, `test_nifti_inspection.py`, `test_asl_metadata.py`, `test_metadata_validation.py`, `test_intensity_metrics.py`, `test_temporal_metrics.py`, `test_asl_metrics.py`, `test_motion_indicators.py`, `test_qc_reporting.py`

### Python Environment Audit (`.venv`)
- **Installed:** `numpy 2.6.0`, `matplotlib 3.11.2`, `nibabel 5.5.0`, `pytest 9.2.0` (plus transitive dependencies) on **Python `3.15.2`**.
- **Listed in `requirements.txt` but NOT installed yet:** `scipy`, `pandas`, `seaborn`, `scikit-learn`, `jupyter`, `ipykernel`.
- **Compatibility note:** Before installing `scikit-learn`, `scipy`, or `pandas` in a future approved step, wheel availability for Python `3.15.2` should be checked without silently changing the Python version.
- **Git status:** Clean working tree on `main`.

---

## 2. Existing Reusable Functions Available for Feature Extraction

| Module | Reusable Functions / Constants | Role in a Future Feature Pipeline |
| :--- | :--- | :--- |
| `data_processing.nifti_inspection` | `load_nifti`, `extract_image_data`, `get_nifti_summary`, `inspect_nifti_header`, `voxel_to_world` | Load volumes and extract geometry/header metadata (`shape`, `ndim`, `voxel_spacing`, `spatial_units`, `temporal_units`, `qform_code`, `sform_code`, `scl_slope`, `scl_inter`). |
| `data_processing.asl_metadata` | `load_json_metadata`, `extract_asl_fields`, `find_missing_fields`, `read_asl_context`, `ASL_PARAMETER_SCHEMA` | Extract BIDS ASL acquisition covariates (`ArterialSpinLabelingType`, `PostLabelingDelay`, `LabelingDuration`, `M0Type`, `BackgroundSuppression`, `MRAcquisitionType`, `RepetitionTimePreparation`, `TotalAcquiredPairs`, `MagneticFieldStrength`). |
| `data_processing.metadata_validation` | `validate_asl_metadata`, `validate_asl_context`, `check_bids_file_pairing` | Gate/flag structurally invalid scans and expose `is_structurally_valid`, missing required count, invalid field count, and context validity as provenance metadata. |
| `qc.intensity_metrics` | `calculate_mean_intensity`, `calculate_std_intensity`, `calculate_min_max_intensity`, `calculate_intensity_range`, `calculate_intensity_histogram`, `calculate_nonfinite_voxel_count`, `calculate_zero_voxel_fraction`, `calculate_nonzero_voxel_fraction` | Scalar intensity descriptors (3D volume or 4D temporal mean map), explicit non-finite counts, zero/nonzero fractions. |
| `qc.temporal_metrics` | `calculate_temporal_mean`, `calculate_temporal_std`, `calculate_temporal_snr`, `calculate_coefficient_of_variation`, `calculate_volume_mean_intensities`, `calculate_volume_intensity_variability` | Scalar summaries of temporal mean/std/tSNR/CV (`mean`, `median`, `std`, `min`, `max`, `zero_denominator_count`, `negative_mean_count`) plus volume-mean variability. |
| `qc.asl_metrics` | `identify_control_volumes`, `identify_label_volumes`, `extract_control_label_pairs`, `calculate_pairwise_difference`, `calculate_mean_asl_difference`, `calculate_asl_difference_variability`, `calculate_pairwise_signal_stability`, `calculate_m0_summary` | Context-aware paired `control - label` summaries, pair counts, unmatched indices, cross-pair CV, difference SNR across pairs, and optional M0 intensity summaries. |
| `qc.motion_indicators` | `calculate_volume_mean_changes`, `calculate_volume_difference_summary`, `calculate_temporal_intensity_changes`, `calculate_volume_variability` | Adjacent-volume intensity-change descriptors (`mean_abs_change`, `max_abs_change`, `overall_mean_rmse`, `max_rmse`, per-volume spatial std/range). |
| `qc.qc_reporting` | `build_qc_report`, `generate_qc_json_report`, `generate_qc_text_report` | Single unified entry point returning JSON-safe dictionaries that aggregate all applicable QC metrics and transparently record missing/unavailable metrics. |

---

## 3. Dataset & Label Readiness Audit

| Audit Question | Finding |
| :--- | :--- |
| **1. Is any real ASL MRI dataset currently available?** | **No.** `data/raw/`, `data/processed/`, and `data/sample/` contain only `.gitkeep`. |
| **2. Are real artifact labels available?** | **No.** Zero labeled scans exist in the repository. |
| **3. How are labels annotated?** | **Absent** (neither manually annotated nor externally provided). |
| **4. Which QC metrics can be extracted today?** | Intensity statistics (mean, std, min, max, range, non-finite count/fraction, zero/nonzero fraction), temporal statistics (mean/median/std/min/max of temporal mean, temporal std, tSNR, CV, zero-denominator count, volume-mean std/range/CV), ASL paired statistics (`num_pairs`, mean/median/std of `control - label`, difference variability, cross-pair CV/SNR), optional M0 statistics (mean/std/min/max), motion-sensitive intensity indicators (`mean_abs_change`, `max_abs_change`, `overall_mean_rmse`, `max_rmse`), and metadata/header provenance fields. |
| **5. Can these metrics form a meaningful feature table?** | **Structurally yes** — they produce ~30–40 well-defined numeric/categorical columns per scan plus explicit missingness flags. **Scientifically not yet complete for real-world modeling** because key MRI QC signals are missing (see item 6) and unmasked background voxels can distort whole-volume stats. |
| **6. What additional information is required before supervised ML?** | (a) A real, de-identified, appropriately licensed multi-subject ASL MRI dataset (e.g., BIDS-formatted, with explicit ethics/license compliance).<br>(b) Clear, documented target definition and **real labels** (e.g., multi-rater visual QC ratings with inter-rater agreement, specific artifact tags such as motion, labeling failure, arterial transit artifact, or susceptibility distortion, or an externally validated target score).<br>(c) Subject IDs (and session/site/scanner IDs) for leak-free grouped splitting.<br>(d) Acquisition-protocol covariates (`ArterialSpinLabelingType`, `PostLabelingDelay`, `LabelingDuration`, `BackgroundSuppression`, `MagneticFieldStrength`, `MRAcquisitionType`, voxel spacing) to avoid confounding.<br>(e) Preprocessing/registration prerequisites if claiming motion or anatomical QC (brain mask / tissue masks, rigid-body head motion / Framewise Displacement, coregistration alignment). |
| **7. What experiments can be performed *without* real labeled data?** | **Software-engineering verification only:** (1) verifying the feature-table extractor handles 3D/4D inputs, missing M0/context, `NaN`/`None`, and mixed protocols cleanly; (2) verifying leak-free splitters, scaling pipelines, and experiment serialization on small synthetic fixtures strictly for unit testing; (3) sensitivity/sanity checks confirming how known synthetic perturbations (e.g., adding Gaussian noise, inserting `NaN`s, shifting one volume's intensity) move individual descriptive metrics — **explicitly NOT framed as ML accuracy or artifact detection.** |

---

## 4. Scientifically Responsible ML Experiment Plan (For When Real Data Exists)

Once a real, labeled ASL MRI dataset is acquired and audited, experiments should follow these principles (favoring simple, interpretable tabular models before any deep learning):

1. **Feature Extraction & Schema Stability**
   - Build a single flat feature row per scan (keyed by `subject_id`, `session_id`, `run_id`, `site_id`, `source_path`) reusing `build_qc_report()`, `inspect_nifti_header()`, and `extract_asl_fields()`.
   - Record feature extraction version, mask status (`masked` vs unmasked), sign convention (`control - label`), and missingness indicators (e.g., `m0_available`) explicitly.
2. **Missing-Value Handling**
   - Fit imputers **strictly inside training folds** (never on the full dataset).
   - Prefer median imputation (numeric) and explicit `"missing"` category (categorical) paired with binary missingness-indicator flags where absence is informative (e.g., missing `M0` or missing `LabelingDuration` for `PASL`).
   - Drop or isolate features that are `> X%` missing or constant inside a fold (threshold chosen transparently and recorded in config).
3. **Feature Scaling & Encoding**
   - Fit `StandardScaler` / `RobustScaler` (numeric) and `OneHotEncoder(handle_unknown="ignore")` (categorical acquisition covariates) inside a single `Pipeline` / `ColumnTransformer` per fold.
   - Compare models with and without acquisition-protocol covariates to detect site/protocol shortcut learning.
4. **Leak-Free Data Splitting (Subject-Level)**
   - **Mandatory `GroupKFold` / `StratifiedGroupKFold` / `GroupShuffleSplit` keyed on `subject_id`** so no subject's sessions, runs, or repeated scans appear in both train and validation/test sets.
   - If multi-site data exists, additionally plan a **leave-one-site-out** check to measure cross-scanner generalization.
   - Hold out a locked test set before hyperparameter tuning.
5. **Baseline Models (No Unnecessary Deep Learning)**
   - Dummy baseline (`DummyClassifier` / `DummyRegressor`) to establish chance performance.
   - Simple interpretable linear baseline (`LogisticRegression` with L2 regularization, or `Ridge` for continuous scores).
   - Tree-based tabular baseline (`RandomForestClassifier` / `HistGradientBoostingClassifier` only if sample size justifies non-linear splits).
6. **Cross-Validation & Hyperparameter Selection**
   - Nested or inner grouped CV strictly inside the training split; keep fold assignments fixed across models for paired comparisons.
7. **Class Imbalance Handling**
   - Report class distribution before modeling.
   - Use class-weighted losses (`class_weight="balanced"`), threshold tuning on **validation** folds only, and avoid naive oversampling before splitting (which causes leakage).
8. **Evaluation Metrics**
   - Do **not** rely on raw accuracy alone (misleading under QC class imbalance, where most scans may pass).
   - Report **PR-AUC** (average precision), **ROC-AUC**, **balanced accuracy**, **F1** (macro & minority class), **sensitivity/specificity**, **confusion matrices**, and **calibration** (e.g., Brier score) with mean ± std across folds (and confidence intervals if sample size allows).
9. **Reproducibility**
   - Fix and record random seeds, Python/library versions, dataset manifest hash/version, feature schema version, and split IDs for every run.
   - Save experiment configs and metrics under `experiments/` (keeping raw imaging data out of Git).

> **Note:** Supervised classification should **only** be run once a real dataset with documented target labels and adequate sample size per class is confirmed.

---

## 5. Proposed Minimal Implementation Structure (Deferred Until Approval)

When approved (and **only** scoped to dataset readiness), the smallest non-duplicating set of new files would be:

```text
src/aura_research/
├── features/
│   ├── __init__.py              # Re-export feature extraction helpers
│   └── qc_feature_table.py      # Flatten Phase 3 + Phase 4 outputs into tabular rows/CSV
└── models/
    ├── __init__.py              # Re-export baseline pipeline & evaluation helpers
    ├── baseline_pipeline.py     # Leak-free subject-grouped split + sklearn Pipeline builders
    └── evaluation.py            # Imbalance-aware metrics & reproducible experiment summary writer

experiments/
└── configs/
    └── baseline_experiment_template.json  # Declarative config template (no fake results)

notebooks/
└── 04_qc_feature_extraction_and_ml_plan.ipynb  # Feature-table walkthrough (synthetic ONLY for schema demo)

tests/
├── test_qc_feature_table.py     # Tests flattening, missing M0/context, NaN/None handling
└── test_baseline_pipeline.py    # Tests subject-level leakage prevention & dry-run pipeline mechanics

docs/
└── ml_experiment_protocol.md    # Formalized protocol once real dataset & labels are confirmed
```

*Zero duplication:* `qc_feature_table.py` strictly calls existing Phase 2–4 functions (`inspect_nifti_header`, `extract_asl_fields`, `validate_asl_metadata`, `build_qc_report`). No existing Phase 1–4 modules need modification.

---

## 6. Scientific Limitations & Scope Boundaries

### What We Can Currently Demonstrate
- Reproducible loading, inspection, visualization, and header analysis of NIfTI volumes (Phases 2–3).
- Structural parsing, validation, and reporting of BIDS-style ASL JSON sidecars and `aslcontext.tsv` tables (Phase 3).
- Modular, non-mutating computation of descriptive intensity, temporal, paired ASL (`control - label`), M0, and motion-sensitive intensity indicators with explicit `NaN`/`±Inf`/zero-denominator handling (Phase 4).
- Automated verification across 42 unit tests using synthetic fixtures.

### What Cannot Yet Be Scientifically Claimed
- Real-world MRI artifact detection accuracy, sensitivity, specificity, or ROC/PR performance.
- Generalizability across scanners, field strengths, vendors, sequences (`PCASL`/`PASL`/`CASL`), or clinical populations.
- Physical head-motion estimation (adjacent-volume RMSE is **not** Framewise Displacement).
- Clinical usability, diagnostic validity, or automated pass/fail screening capability.

### Real Data & Annotations Still Needed
- De-identified, licensed, multi-subject BIDS ASL dataset(s) stored strictly outside Git (`data/raw/`).
- Documented human QC ratings / artifact labels (ideally multi-rater with adjudication or inter-rater reliability) and clear inclusion/exclusion definitions.
- Protocol metadata sufficient to control for sequence/site confounders.
- Ideally anatomical T1w / brain masks / registration outputs if expanding beyond raw-volume descriptive indicators.

### Permissible Use of Synthetic Data
- **Allowed:** Unit testing, edge-case testing (`NaN`, zero denominator, missing files, mismatched context), API schema verification, and beginner tutorials demonstrating pipeline mechanics.
- **Not allowed:** Training an ML classifier on synthetic geometric phantoms and reporting its score as real-world MRI artifact detection performance, or calibrating clinical quality thresholds on synthetic data.

---

## 7. Minor Housekeeping Notes Observed (No Edits Made)
- `docs/research_scope.md` still displays the original Phase 1 notice banner and lists Phases 2–4 modules as "Planned".
- `README.md` repository structure comments still mark `data_processing/` and `qc/` as `# Planned`.
- These can be synced in a future documentation update if desired.

---

## 8. Final Recommendation

- **Can supervised ML model training & evaluation begin?** **NO — Blocked by missing real ASL MRI data and missing real artifact labels.**
- **Can minimal feature-table infrastructure (`qc_feature_table.py` + tests) begin?** **Optionally YES**, strictly scoped as data-engineering infrastructure tested on synthetic fixtures for schema/edge-case correctness only — **provided** no model performance claims are made and `pandas`/`scikit-learn` compatibility on Python `3.15.2` is checked first if added.
- **Recommended next step:** Pause Phase 5 implementation here and decide whether to:
  1. Acquire/confirm a licensed, de-identified public BIDS ASL dataset with documented QC labels before implementing `features/` and `models/`, **or**
  2. Authorize **only** the minimal `src/aura_research/features/qc_feature_table.py` schema-extraction step (keeping ML training paused until real labeled data is loaded).

**Audit complete. Stopping here and awaiting your approval before implementing anything.**
