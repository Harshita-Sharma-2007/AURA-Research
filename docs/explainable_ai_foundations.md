# Phase 6: Explainable AI Foundations for ASL MRI Quality Control

> **Current Status:** Foundations & metadata architecture only. Because AURA-Research currently has **no real labelled ASL MRI dataset** and **no trained ML model**, **no SHAP values, LIME scores, permutation importances, feature attribution scores, or predictions are generated or implemented**. No external explainability packages (e.g., `shap`, `lime`) have been installed.

---

## 1. What Explainable AI (XAI) Means in Medical Imaging QC

**Explainable AI (XAI)** refers to methods and documentation practices that help human researchers understand *why* a statistical or machine learning model produced a particular output. In ASL MRI quality control, explainability supports:
- Auditing whether a model relies on physically sensible QC cues or shortcut confounders (e.g., scanner ID, intensity scale, missing-data flags).
- Giving human reviewers transparent context when inspecting a flagged scan.
- Detecting data-leakage or protocol-shift bugs before drawing research conclusions.

---

## 2. Core Concepts & Future Methods

| Method | Scope | How It Works | Inputs Required (Not Yet Available) |
| :--- | :--- | :--- | :--- |
| **Model Feature Importance** | **Global** | Reads intrinsic model weights/coefficients (e.g., standardized `LogisticRegression` weights or tree split-based importance). | A trained baseline model + canonical feature names + fold scaling parameters. |
| **Permutation Importance** | **Global** | Shuffles one feature at a time on a **held-out validation/test set** and measures the drop in a chosen evaluation metric (e.g., PR-AUC). | A trained model + held-out real labeled dataset + leak-free subject-grouped split + evaluation metric. |
| **SHAP (SHapley Additive exPlanations)** | **Global & Local** | Uses cooperative game-theory approximations to attribute each feature's additive contribution to an individual prediction relative to a background distribution. | A trained model + representative background training sample + held-out scan rows + `shap` package. |
| **Local vs. Global Explanations** | Local / Global | **Global:** summarizes overall model behavior across a cohort.<br>**Local:** explains why *one specific scan* received its output score. | Both require a trained model; local explanations should always be paired with raw feature values and `feature_interpretation.py` cautions. |

> **Scientific Caution:** Feature importance and SHAP explain **model behavior**, *not* causal MRI physics or clinical truth. Correlated features (e.g., `intensity_zero_fraction` vs. `intensity_nonzero_fraction`, or `tsnr_mean` vs. `tsnr_median`) can split or distort attributions.

---

## 3. Why Actual Model Explanations Are Currently Blocked

From [phase5_ml_readiness_audit.md](phase5_ml_readiness_audit.md) and [asl_mri_dataset_research.md](asl_mri_dataset_research.md):
1. **No real labelled ASL MRI dataset** is present in the repository.
2. **No ML model has been trained** on real data.
3. Generating SHAP/attribution numbers on a toy model trained on synthetic geometric phantoms would produce misleading, scientifically meaningless outputs.

---

## 4. Future-Compatible Explainability Architecture

Once real labeled ASL data and a validated Phase 5 baseline model exist, `src/aura_research/explainability/` is designed to expand cleanly with minimal modules:

```text
src/aura_research/explainability/
├── __init__.py
├── feature_interpretation.py   # [Implemented — Phase 6] Pure metadata for all 44 features
├── global_explanations.py      # [Planned] Coefficient/model importance & permutation importance
├── local_explanations.py       # [Planned] Per-scan SHAP/local attribution wrapper (after approval)
└── explanation_reporting.py    # [Planned] Combine raw features + interpretation cautions + attributions
```

### Planned Data Flow
1. Phase 5A extracts canonical versioned features (`qc_feature_table.py`).
2. Future Phase 5 trains leak-free, subject-grouped baseline models (`models/`).
3. Future explainability modules attach **global** (importance / permutation) and **local** (per-scan attribution) views strictly on held-out folds.
4. `explanation_reporting.py` joins each attribution with its plain-language meaning, unit, limitation, and caution from `feature_interpretation.py` so outputs remain grounded and non-clinical.

---

## 5. What Was Implemented in Phase 6

- [`src/aura_research/explainability/feature_interpretation.py`](../src/aura_research/explainability/feature_interpretation.py): Pure-metadata registry covering all 44 canonical Phase 5A features with `group`, `unit`, `meaning`, `descriptive_interpretation`, `descriptive_direction`, `requires_clinical_context`, `scientific_limitations`, and `caution`, plus safe lookup for unknown features and 1:1 coverage validation against `FEATURE_SCHEMA`.
- [`docs/asl_qc_feature_interpretation.md`](asl_qc_feature_interpretation.md): Full human-readable interpretation table.
- [`tests/test_feature_interpretation.py`](../tests/test_feature_interpretation.py): Automated coverage and schema-alignment tests.
- `docs/explainable_ai_foundations.md` (this file).

---

## 6. Future Implementation Requirements (Prerequisites)

Before implementing real XAI algorithms:
1. Acquire and audit a real, de-identified, licensed ASL MRI dataset (e.g., start by evaluating OpenNeuro `ds000240`).
2. Establish documented real QC / artifact labels with a written rubric.
3. Train and evaluate leak-free, subject-grouped baseline models (Phase 5B+).
4. Check Python `3.15.2` wheel compatibility before installing `shap` or other optional explainability libraries.
