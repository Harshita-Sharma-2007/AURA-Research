# Phase 7: ASL MRI Quality Control Workflow Agent

> **Scope Notice:** `run_asl_qc_workflow()` is a **deterministic local workflow orchestrator** — **not** an LLM agent, **not** an ML model, and **not** a clinical diagnostic tool. It makes zero external API calls, performs zero data uploads, and never downloads datasets automatically.

---

## 1. Workflow Architecture

The Phase 7 orchestrator in [`src/aura_research/agents/qc_workflow_agent.py`](../src/aura_research/agents/qc_workflow_agent.py) chains existing Phase 2–6 modules with zero duplicated math:

```text
nifti_path (+ optional metadata JSON, aslcontext TSV, M0 NIfTI/JSON, mask)
   │
   ▼
[1] nifti_inspection       → load_nifti, extract_image_data, inspect_nifti_header (Phase 2/3)
   │
   ▼
[2] m0_loading             → load_nifti, extract_image_data [optional] (Phase 2/3)
   │
   ▼
[3] asl_context_loading    → read_asl_context [optional] (Phase 3)
   │
   ▼
[4] metadata_validation    → load_json_metadata, validate_asl_metadata [optional] (Phase 3)
   │
   ▼
[5] qc_report_generation   → build_qc_report (Phase 4)
   │
   ▼
[6] feature_extraction     → extract_qc_features (Phase 5A)
   │
   ▼
[7] feature_interpretation → get_feature_interpretation for all 44 features (Phase 6)
   │
   ▼
Structured, deterministic result dictionary
```

---

## 2. Output Schema

Every call returns a dictionary with the exact top-level keys:

| Key | Description |
| :--- | :--- |
| `workflow_version` | Workflow version string (`"0.1.0"`). |
| `status` | `"completed"`, `"completed_with_warnings"`, or `"failed"`. |
| `disclaimer` | Explicit non-clinical, non-ML, non-LLM, non-displacement statement. |
| `steps_completed` | Ordered list of steps executed successfully. |
| `input_summary` | Local file paths, provenance IDs, shape/ndim/dtype/spacing/units/orientation/qform/sform/scaling, and JSON-safe affine (`None` if primary NIfTI fails). |
| `metadata_validation` | Phase 3 `validate_asl_metadata()` result, or `None` if skipped/failed. |
| `qc_report` | Phase 4 `build_qc_report()` result, or `None` if failed. |
| `extracted_features` | Phase 5A `extract_qc_features()` result (`None` for unavailable values — never `0`). |
| `feature_interpretations` | Phase 6 interpretation metadata dict keyed by all 44 canonical feature names. |
| `warnings` | Collected warnings (e.g., synthetic-data notice, missing optional files, validation warnings). |
| `errors` | Structured error records (`step`, `error_type`, `message`). Errors are never silently hidden. |

---

## 3. Error Handling Rules

- **Primary NIfTI failure** → records error under `nifti_inspection`, stops cleanly, returns `status="failed"`.
- **QC report failure** (e.g., mismatched mask shape) → records error under `qc_report_generation`, stops cleanly, returns `status="failed"`.
- **Feature extraction failure** → records error under `feature_extraction`, stops cleanly, returns `status="failed"`.
- **Optional sidecar failures** (missing/malformed JSON, TSV, or M0) → recorded explicitly under `errors` and `warnings`; workflow continues using available inputs and preserves missing features as `None`.

---

## 4. Example Usage (Synthetic Data Only)

```python
import json
import tempfile
from pathlib import Path

from aura_research.agents import run_asl_qc_workflow
from aura_research.data_processing import save_nifti
from aura_research.qc import create_synthetic_4d_asl_dataset

with tempfile.TemporaryDirectory() as tmpdir:
    root = Path(tmpdir)
    synth = create_synthetic_4d_asl_dataset(shape=(8, 8, 6), num_pairs=3, seed=42)
    asl_path = save_nifti(synth["asl_img"], root / "sub-01_asl.nii.gz")
    m0_path = save_nifti(synth["m0_img"], root / "sub-01_m0scan.nii.gz")
    json_path = root / "sub-01_asl.json"
    json_path.write_text(json.dumps(synth["metadata"]), encoding="utf-8")
    tsv_path = root / "sub-01_aslcontext.tsv"
    tsv_path.write_text(synth["asl_context_tsv"], encoding="utf-8")

    result = run_asl_qc_workflow(
        nifti_path=asl_path,
        metadata_json_path=json_path,
        asl_context_path=tsv_path,
        m0_nifti_path=m0_path,
        mask=synth["mask"],
        sample_id="synth-001",
        subject_id="sub-01",
        is_synthetic=True,
    )
    print(result["status"], result["steps_completed"])
```

Run tests:

```bash
python -m pytest -v
```

---

## 5. Scientific Limitations

- Deterministic pipeline orchestration only — no ML inference, no LLM reasoning, no clinical diagnosis.
- Adjacent-volume intensity indicators (`adj_vol_*`) are **not** physical head displacement measurements.
- Missing measurements remain `None` and are never imputed with `0`.
- Raw ASL `tSNR` is not a universally valid measure of perfusion quality.
- All automated tests use synthetic fixtures only.
