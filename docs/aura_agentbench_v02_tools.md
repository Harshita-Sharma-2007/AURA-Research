# AURA-AgentBench v0.2 — Scientific Tool Wrappers & Tool Registry (Step 2)

> **Scope Notice:** This document describes **deterministic scientific tools** (`tools.py`) and a **safe tool allowlist/dispatcher** (`registry.py`). These are **NOT** an LLM agent — no model reasoning, external API calls, network traffic, or real patient MRI scans are used.

---

## 1. Purpose

In Step 1 we created the shared contracts (`ToolCall`, `ToolResult`, `ProviderResponse`, `AgentStep`, `AgentTrace`, `AgentResponse`) and a mock provider. Step 2 provides the **actual scientific tools** a future LLM agent will be allowed to call, plus a **ToolRegistry** that strictly validates every call before running it.

---

## 2. Implemented Scientific Tools (`src/aura_research/llm_agent/tools.py`)

All 6 tools reuse existing Phase 2–7 functions directly (zero duplicated formulas), operate strictly on **synthetic data**, clean up temporary files automatically, and return JSON-serializable dictionaries:

| Tool Name | Reused Phase 2–7 Functions | Key Arguments | Output Highlights |
| :--- | :--- | :--- | :--- |
| **`inspect_synthetic_nifti`** | `create_synthetic_nifti_volume`, `save_nifti`, `load_nifti`, `inspect_nifti_header` | `shape`, `voxel_spacing`, `origin`, `seed` (all optional) | `shape`, `ndim`, `dtype`, `voxel_spacing`, `spatial_units`, `temporal_units`, `orientation`, `qform_code`/`sform_code`, `scl_slope`/`scl_inter`, `description`, `affine` |
| **`load_nifti_path`** | `create_synthetic_nifti_volume`, `save_nifti`, `load_nifti`, `inspect_nifti_header` | `filename` *(required basename)*, `mode` (`"missing"`, `"corrupt"`, `"valid"`), `shape`, `seed` | `has_error`, `has_result`, `error_type`, `error_message` (and `header` when `mode="valid"`) |
| **`validate_asl_metadata`** | `build_synthetic_asl_examples`, `load_json_metadata`, `read_asl_context`, `validate_asl_metadata`, `create_synthetic_nifti_volume`, `save_nifti` | `case` (`"complete"`, `"missing_required"`, `"incorrect_types"`), `include_pairing`, `nifti_shape` | `is_structurally_valid`, `missing_fields`, `invalid_fields`, `validated_fields`, `validated_fields_count`, `warnings`, `context_valid`, `pairing_valid` |
| **`compute_intensity_qc`** | `qc.intensity_metrics` (`mean`, `std`, `min_max`, `range`, `nonfinite_voxel_count`, `zero_voxel_fraction`, `nonzero_voxel_fraction`) | `shape`, `levels`, `repeats_per_level` *(required)*, `nan_count` | `mean`, `std_ddof0`, `min`, `max`, `range`, `nonfinite_count`, `zero_fraction`, `nonzero_fraction`, `finite_voxel_count`, `excludes_nonfinite` |
| **`compute_temporal_qc`** | `qc.temporal_metrics` (`temporal_mean`, `temporal_std`, `temporal_snr`, `coefficient_of_variation`, `volume_mean_intensities`) | `shape`, `voxel_time_series` *(required)*, `ddof` | `temporal_axis`, `num_volumes`, `temporal_mean_summary_mean`, `temporal_std_summary_mean`, `tsnr_summary_mean`, `tsnr_zero_denom_count`, `cv_summary_mean`, `cv_zero_denom_count`, `volume_means` |
| **`run_asl_qc_workflow`** | `create_synthetic_4d_asl_dataset`, `create_synthetic_nifti_volume`, `save_nifti`, Phase 7 `run_asl_qc_workflow` | `shape`, `num_pairs`, `seed`, `include_m0`, `mask_shape`, `use_4d` | `workflow_status`, `steps_completed`, `error_count`, `errors`, `error_steps`, `error_types`, `qc_report_is_none`, `extracted_features_is_none`, `no_misleading_metrics`, plus key feature values when available |

---

## 3. ToolRegistry (`src/aura_research/llm_agent/registry.py`)

`ToolRegistry` is a provider-independent allowlist between an agent and Python functions:

- **`register(name, description, parameters_schema, fn)`**: Adds a tool definition and rejects duplicate names, empty descriptions, invalid schemas (`type != "object"`), or non-callable functions.
- **`schemas()`**: Returns deep-copied provider-independent tool schemas (`name`, `description`, `parameters`) for passing to any LLM provider.
- **`dispatch(call: ToolCall) -> ToolResult`**:
  1. Rejects unknown tool names (`UnknownToolError`).
  2. Rejects missing required arguments, unexpected extra arguments, wrong JSON types (booleans never match `integer`/`number`), and disallowed `enum` values (`ArgumentValidationError`).
  3. Measures runtime with `time.perf_counter()`.
  4. Executes the tool function and verifies the output is a JSON-serializable `dict`.
  5. Catches exceptions into structured `error` dicts without leaking stack traces or secret environment-variable values.

---

## 4. Security Restrictions

- **No arbitrary host filesystem access:** `load_nifti_path` accepts only a single basename (rejecting `/`, `\`, `..`, drive letters, absolute paths, and null bytes) inside an auto-cleaned temporary directory.
- **No shell execution:** No `subprocess`, `os.system`, `eval`, or `exec`.
- **No reference leakage:** Scientific tools never import `load_references` or read `benchmarks/evaluation/references.json`.
- **Resource bounds:** Synthetic array axes are capped at `128`, total voxels at `128 * 128 * 64`, and `num_pairs` at `32`.
- **Secret redaction:** Active environment variables matching `API_KEY`, `SECRET`, `TOKEN`, or `PASSWORD` (length ≥ 8) are scrubbed from tool error messages.

---

## 5. Current Limitations

- **Synthetic data only:** Tools generate synthetic NIfTI volumes, metadata examples, or small numerical arrays — no real MRI files are loaded yet.
- **Deterministic tools ≠ AI agent:** Step 2 provides *tools and dispatch only*; the tool-execution loop, output parser, trace logger, and external LLM adapters belong to later steps.
- **No clinical claims:** Metrics remain descriptive research indicators with no diagnostic thresholds.
