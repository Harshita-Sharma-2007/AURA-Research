# Phase 5A: QC Feature Extraction Infrastructure

> **Scope Notice:** Phase 5A implements **feature-table extraction infrastructure only**. No machine learning models are trained, no classification or prediction is performed, no artifact labels exist, and no clinical or diagnostic claims are made. All unit tests use **synthetic fixtures solely for software verification**.

---

## 1. What Is a Feature?

In a tabular analysis or future machine learning workflow, a **feature** is a single, well-defined scalar measurement representing one property of a scan (for example, `intensity_mean`, `tsnr_mean`, `asl_mean_diff_avg`, or `adj_vol_overall_mean_rmse`).

To keep feature extraction transparent and reproducible, every extracted feature in Phase 5A carries explicit metadata:
- `name` — canonical snake_case identifier
- `value` — numeric value (`float`/`int`) or `None` if unavailable/non-finite
- `available` — boolean (`True` when finite and valid, `False` otherwise)
- `unit` — physical or descriptive unit (`"a.u."`, `"fraction"`, `"count"`, `"ratio"`, `"pairs"`, `"volumes"`)
- `group` — source metric group (`intensity`, `temporal`, `asl`, `m0`, `motion_indicator`)
- `extraction_version` — schema version (`FEATURE_EXTRACTION_VERSION = "0.1.0"`)
- `reason` — explicit explanation when unavailable (e.g., `nonfinite_value`, `requires_additional_info`, `unavailable`)

---

## 2. Reused Phase 2–4 Functionality

Phase 5A introduces **zero duplicated QC math** and leaves all Phase 1–4 source files unchanged. It builds directly on:

- [`src/aura_research/qc/qc_reporting.py`](../src/aura_research/qc/qc_reporting.py): `build_qc_report()` (which internally reuses `intensity_metrics`, `temporal_metrics`, `asl_metrics`, and `motion_indicators`).
- No existing Phase 1–4 modules were modified.

---

## 3. Extracted Features (`FEATURE_SCHEMA`)

| Group | Features | Units | Notes |
| :--- | :--- | :--- | :--- |
| **`intensity`** (9) | `intensity_mean`, `intensity_std`, `intensity_min`, `intensity_max`, `intensity_range`, `intensity_nonfinite_count`, `intensity_nonfinite_fraction`, `intensity_zero_fraction`, `intensity_nonzero_fraction` | `a.u.`, `count`, `fraction` | Computed on 3D volume or 4D temporal mean map (excluding `NaN`/`±Inf`). |
| **`temporal`** (15) | `temporal_mean_avg`, `temporal_mean_median`, `temporal_std_avg`, `temporal_std_median`, `tsnr_mean`, `tsnr_median`, `tsnr_zero_denom_count`, `cv_mean`, `cv_median`, `cv_zero_denom_count`, `cv_negative_mean_count`, `volume_mean_of_means`, `volume_std_of_means`, `volume_range_of_means`, `volume_cv_of_means` | `a.u.`, `ratio`, `count` | 4D only (`axis=-1`). Raw ASL `tSNR` is **not** a universally valid measure of perfusion quality. |
| **`asl`** (9) | `asl_num_pairs`, `asl_mean_diff_avg`, `asl_mean_diff_median`, `asl_mean_diff_std`, `asl_diff_variability_mean`, `asl_pairwise_mean_across_pairs`, `asl_pairwise_std_across_pairs`, `asl_pairwise_cv_across_pairs`, `asl_pairwise_diff_snr` | `pairs`, `a.u.`, `ratio` | Uses Phase 4 `control - label` demonstration convention and Phase 3 context labels. |
| **`m0`** (6) | `m0_num_volumes`, `m0_mean`, `m0_std`, `m0_min`, `m0_max`, `m0_nonfinite_count` | `volumes`, `a.u.`, `count` | Available only when separate M0 or embedded `m0scan` volume(s) are supplied. |
| **`motion_indicator`** (5) | `adj_vol_mean_abs_change`, `adj_vol_max_abs_change`, `adj_vol_overall_mean_abs_diff`, `adj_vol_overall_mean_rmse`, `adj_vol_max_rmse` | `a.u.` | Adjacent-volume intensity changes only — **NOT** physical head displacement. |

**Total:** 44 canonical scalar features (+ 7 provenance columns + optional 44 binary `<feature>__is_missing` indicator columns = 95 CSV columns).

---

## 4. Handling Missing & Non-Finite Values

- Missing sections (e.g., 3D input lacking temporal/ASL/motion metrics, missing `aslcontext.tsv`, missing M0 image) are **never** silently replaced with `0`.
- `NaN`, `+Inf`, `-Inf`, and unexpected value types (such as `bool` in a numeric field) are converted explicitly to `None` with `available=False` and an explanatory `reason`.
- In flat table rows, missingness indicator columns (`<feature_name>__is_missing`) record `1` when missing and `0` when available.
- In CSV exports, `None` is written as an **empty string (`""`)**, never `"0"`.

---

## 5. Dependency Choice (`pandas` vs. Standard Library)

- Compatibility check (`pip install --dry-run pandas`) confirmed `pandas-3.1.2-cp315-cp315-win_amd64.whl` **is** compatible with Python `3.15.2` (with all dependencies already satisfied).
- Following the principle of avoiding unnecessary dependencies, Phase 5A implements CSV export using Python's built-in `csv` module — requiring **zero** new package installations.

---

## 6. Usage Example

```python
from aura_research.features import (
    build_feature_table,
    export_feature_table_csv,
    extract_qc_features_from_data,
)
from aura_research.qc import create_synthetic_4d_asl_dataset

# Synthetic demonstration fixture only (NOT real MRI data)
synth = create_synthetic_4d_asl_dataset(shape=(8, 8, 6), num_pairs=3, seed=42)

record = extract_qc_features_from_data(
    synth["asl_img"].get_fdata(),
    context=synth["volume_types"],
    m0_data=synth["m0_img"].get_fdata(),
    mask=synth["mask"],
    metadata=synth["metadata"],
    source_label="synthetic_demo",
    is_synthetic=True,
    sample_id="synth-001",
    subject_id="sub-synth-01",
)

table = build_feature_table([record], include_missingness_indicators=True)
export_feature_table_csv(table, "path/to/output.csv")
```

Run tests:

```bash
python -m pytest -v
```

---

## 7. Scientific Limitations

- **No real dataset or labels:** Real ASL MRI scans and artifact labels remain absent; supervised ML training is blocked (see [phase5_ml_readiness_audit.md](phase5_ml_readiness_audit.md)).
- **No model training or evaluation:** No accuracy, AUC, F1, or artifact-detection claims exist.
- **Not clinical QC:** Descriptive features do not prove clinical validity, and no thresholds are applied.
- **Not physical motion:** `adj_vol_*` features reflect adjacent-volume intensity differences only, not head displacement in mm or degrees.
