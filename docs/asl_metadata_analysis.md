# Phase 3: MRI Metadata Analysis (Focus: ASL MRI)

> **Data & Scope Notice:** All Phase 3 examples, tests, and notebook demonstrations use **synthetic metadata, synthetic TSV context tables, and temporary synthetic NIfTI volumes**. No real patient data was used, downloaded, or committed. Structural validation checks format and consistency only — it does **not** perform clinical validation, quality control scoring, machine learning, or medical diagnosis.

---

## 1. Understanding MRI Metadata

An MRI image file contains a grid of numbers (voxel intensities), but numbers alone cannot tell you what kind of scan was acquired or how to interpret it. Five distinct layers of metadata work together:

| Metadata Type | Where It Lives | What It Captures |
| :--- | :--- | :--- |
| **1. NIfTI header metadata** | Inside `.nii` / `.nii.gz` | Image shape, data type, voxel spacing (`pixdim`), spatial/temporal units (`xyzt_units`), `qform`/`sform` codes, scaling (`scl_slope`, `scl_inter`), and header description. |
| **2. NIfTI affine information** | Inside `.nii` / `.nii.gz` | The `4×4` transformation matrix mapping integer voxel indices `(i, j, k)` to real-world coordinates `(x, y, z)` in millimetres. |
| **3. ASL acquisition metadata** | Scanner protocol / exported JSON | Perfusion-specific acquisition settings such as labeling strategy (`PCASL`/`PASL`/`CASL`), Post Labeling Delay (`PostLabelingDelay`), labeling duration, background suppression, and `M0` calibration mode. |
| **4. BIDS metadata** | Dataset directory & naming rules | Standardized directory layout (`sub-01/perf/`), file suffixes (`_asl`, `_m0scan`, `_aslcontext`), and metadata schemas enabling reproducible multi-site research. |
| **5. JSON sidecar files** | Paired `.json` files (e.g. `sub-01_asl.json`) | Plain-text, machine-readable key–value files describing acquisition parameters for the paired NIfTI file. |

---

## 2. Extended NIfTI Header Analysis

Phase 3 adds `inspect_nifti_header()` and `format_nifti_header_report()` in [`src/aura_research/data_processing/nifti_inspection.py`](../src/aura_research/data_processing/nifti_inspection.py). They reuse Phase 2's `get_nifti_summary()` without duplicating core logic and add:

- `temporal_units` (e.g., `"sec"`, `"msec"`, `"unknown"`) alongside `spatial_units`.
- `qform_code` / `qform_code_name` and `sform_code` / `sform_code_name` (human-readable labels for codes `0`–`4`).
- `scl_slope` and `scl_inter` (`None` when unset or `NaN`).
- Decoded `description` (`descrip` header field).

---

## 3. Important ASL MRI Acquisition Parameters

Requirement levels follow **BIDS stable (v1.11.x; ASL-BIDS introduced in v1.5.0)**. Numeric values depend on scanner hardware, field strength, sequence vendor, subject population, and study protocol — **no universal valid numeric ranges are assumed or hardcoded**.

| Parameter / Concept | BIDS Field Name | Meaning & Why It Matters | Expected Type | BIDS Requirement | Units / Format | Illustrative Synthetic Example |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Arterial Spin Labeling (ASL) Type** | `ArterialSpinLabelingType` | Labeling technique used to magnetically tag arterial blood water (`CASL`, `PCASL`, or `PASL`). Determines kinetic model and required timing fields. | String | **Required** | Enum: `"CASL"`, `"PCASL"`, `"PASL"` | `"PCASL"` |
| **Post Labeling Delay (PLD)** | `PostLabelingDelay` | Delay between labeling and excitation readout. Governs how far labeled blood travels before imaging. | Number or array of numbers | **Required** | Seconds (scalar for single-PLD, list for multi-PLD) | `1.8` |
| **Labeling Duration** | `LabelingDuration` | Duration of the labeling pulse train. Controls total labeled blood bolus volume. | Number or array of numbers | **Conditionally required** (required for `CASL` / `PCASL`) | Seconds | `1.8` |
| **M0 Calibration Type** | `M0Type` | How equilibrium magnetization (`M0`) calibration data is supplied for quantification. | String | **Required** | Enum: `"Separate"`, `"Included"`, `"Estimate"`, `"Absent"` | `"Separate"` |
| **M0 Scalar Estimate** | `M0Estimate` | Whole-brain scalar `M0` value when no `m0scan` image is provided. | Number | **Conditionally required** (required when `M0Type == "Estimate"`) | Arbitrary units | *(omitted when `M0Type == "Separate"`)* |
| **Background Suppression** | `BackgroundSuppression` | Whether static background tissue signal was suppressed to reduce physiological noise. | Boolean | **Required** | `true` / `false` | `true` |
| **Background Suppression Pulse Time** | `BackgroundSuppressionPulseTime` | Timing of suppression pulses relative to labeling start (relevant when background suppression is enabled). | Array of numbers | **Recommended** | Seconds | `[1.85, 2.55]` |
| **Readout Dimension** | `MRAcquisitionType` | Whether acquisition uses a `2D` or `3D` readout (affects slice-timing dependencies). | String | **Recommended** | Enum: `"2D"`, `"3D"` | `"3D"` |
| **Preparation Repetition Time** | `RepetitionTimePreparation` | Interval between consecutive preparation blocks; may vary across volumes (e.g., `M0` vs ASL). | Number or array of numbers | **Required** | Seconds | `4.2` |
| **Total Acquisition Time** | `AcquisitionDuration` *(optional vendor/export field)* | Total duration of the scan. Note: BIDS ASL does not enforce a single universal mandatory total-time field across all sequences; timing is commonly tracked via `RepetitionTimePreparation`. | Number | **Optional** | Seconds | `16.8` |
| **Control & Label Pairs** | `TotalAcquiredPairs` | Number of acquired control–label pairs; tracks SNR basis even if data is later averaged. | Integer | **Required** | Count (pairs) | `2` *(tiny synthetic demo)* |
| **Magnetic Field Strength** | `MagneticFieldStrength` | Static scanner magnetic field strength; affects T1 relaxation assumptions. | Number | **Recommended** | Tesla | `3.0` |
| **Slice Timing** | `SliceTiming` | Per-slice acquisition time offset, relevant for 2D readouts. | Array of numbers | **Optional** (dependency rules apply for 2D) | Seconds | *(omitted in 3D demo)* |
| **ASL Context Information** | `*_aslcontext.tsv` (`volume_type` column) | Row-for-row table identifying each volume inside a 4D `*_asl.nii[.gz]` time series. | TSV string column | **Required** companion file for ASL time series | Enum per row: `control`, `label`, `m0scan`, `deltam`, `cbf` | `control`, `label`, `control`, `label` |

---

## 4. BIDS ASL File Organization

In BIDS, perfusion scans live under `perf/` with matching entity prefixes:

```text
sub-01/
└── perf/
    ├── sub-01_asl.nii.gz          # 4D ASL time series (3D placeholder in synthetic demo)
    ├── sub-01_asl.json            # ASL JSON sidecar metadata
    ├── sub-01_aslcontext.tsv      # Row-per-volume label table (column: volume_type)
    ├── sub-01_m0scan.nii.gz       # Separate M0 calibration scan (when M0Type == "Separate")
    └── sub-01_m0scan.json         # M0 scan JSON sidecar metadata
```

Dataset-level metadata files (`dataset_description.json`, `participants.tsv`) sit at the root of a full BIDS dataset (not generated in Phase 3's minimal per-subject temporary demo).

---

## 5. Module Organization (Parsing vs. Validation)

- **Parsing** — [`src/aura_research/data_processing/asl_metadata.py`](../src/aura_research/data_processing/asl_metadata.py):
  - `load_json_metadata(file_path)` — safely loads `.json` and confirms the root is a `dict`.
  - `validate_json_object(data)` — ensures parsed JSON content is a `dict`.
  - `extract_asl_fields(metadata, fields=None)` — extracts present fields without inventing missing values.
  - `find_missing_fields(metadata, expected_fields=None)` — lists absent or `None` schema fields.
  - `find_unexpected_types(metadata, schema=None)` — checks types strictly (booleans never match `int`/`number`).
  - `build_normalized_metadata_summary(metadata, source_path=None)` — produces a structured summary.
  - `read_asl_context(file_path)` — reads `*_aslcontext.tsv` and summarizes `volume_type` counts and unknown labels.
  - `build_synthetic_asl_examples()` — provides clearly labelled synthetic metadata and TSV examples.
- **Structural Validation & Reporting** — [`src/aura_research/data_processing/metadata_validation.py`](../src/aura_research/data_processing/metadata_validation.py):
  - `validate_asl_context(...)` — checks `volume_type` column, recognized labels, control/label balance, optional volume/pair counts, and `M0Type` consistency.
  - `check_bids_file_pairing(...)` — checks file existence and BIDS base-stem pairing for ASL and separate M0 files.
  - `validate_asl_metadata(...)` — evaluates required/conditional fields, types, enums, optional context check, and optional file pairing check.
  - `generate_json_report(...)` and `generate_text_report(...)` — serialize findings with explicit disclaimer.

### Finding Categories Explained
- **Missing metadata**: A required (or conditionally required) field is absent, `None`, or empty.
- **Invalid metadata**: A present field has the wrong data type, a disallowed enum value, or breaks a structural consistency rule (e.g., unbalanced `control`/`label` rows).
- **Incomplete metadata**: Optional or recommended fields are absent. Logged as **warnings**, **not** errors.
- **Unchecked fields**: Extra fields present in the JSON that fall outside the Phase 3 structural schema and cannot be evaluated automatically here.

---

## 6. How to Run the Notebook & Tests

Run all tests (Phases 1, 2, and 3) from the repository root:

```bash
python -m pytest -v
```

Launch the Phase 3 notebook (with `jupyter` / `ipykernel` installed in `.venv`):

```bash
jupyter notebook notebooks/02_asl_metadata_analysis.ipynb
```

All temporary synthetic `.nii.gz`, `.json`, and `.tsv` files are created via `tempfile.TemporaryDirectory()` and cleaned up automatically.

---

## 7. Known Limitations

- Phase 3 validates **structure only** — it does **not** verify acquisition physics, scientific validity, image quality, or clinical correctness.
- No universal numeric parameter ranges are enforced (ranges depend on protocol, scanner, and population).
- Full dataset-level BIDS validation (e.g., `bids-validator`, `dataset_description.json`, `participants.tsv`, BIDS inheritance principle across folders) is not yet implemented.
- **Planned / not yet implemented**: preprocessing pipelines, QC metrics, artifact detection, feature extraction, ML models, explainability, AI agents, and benchmarking.

---

## 8. Authoritative References

1. **Brain Imaging Data Structure (BIDS) Specification** — *Arterial Spin Labeling perfusion data* (stable v1.11.x; ASL-BIDS introduced in v1.5.0):
   https://bids-specification.readthedocs.io/en/stable/modality-specific-files/magnetic-resonance-imaging-data.html#arterial-spin-labeling-perfusion-data
2. **Clement, P., Alsop, D. C., Mutsaerts, H. J. M. M., et al. (2022)** — *ASL-BIDS, the brain imaging data structure extension for arterial spin labeling*, *Scientific Data*, DOI: https://doi.org/10.1038/s41597-022-01615-9
3. **Alsop, D. C., Detre, J. A., Golay, X., et al. (2015)** — *Recommended implementation of arterial spin-labeled perfusion MRI for clinical applications: A consensus of the ISMRM Perfusion Study Group and the European consortium for ASL in dementia*, *Magnetic Resonance in Medicine*, 73(1), 102–116.
4. **NiBabel Documentation** — *Coordinate systems and affines* (`https://nipy.org/nibabel/coordinate_systems.html`), *Working with images* (`https://nipy.org/nibabel/nibabel_images.html`), and *NIfTI-1 API reference* (`https://nipy.org/nibabel/api/nibabel.nifti1.html`).
