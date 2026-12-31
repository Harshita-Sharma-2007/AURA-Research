# Phase 4: Quantitative MRI Quality Control (Focus: ASL MRI)

> **Important Notice:** All Phase 4 tests and notebook demonstrations use **synthetic 3D and 4D ASL-like phantom data**. No real patient MRI scans were used, downloaded, or committed. Every metric implemented in Phase 4 is a **descriptive indicator** — **not** a validated clinical quality score, **not** a diagnostic tool, and **not** paired with arbitrary pass/fail thresholds.

---

## 1. Module Overview

Phase 4 adds a modular quantitative QC layer under `src/aura_research/qc/`:

- [`intensity_metrics.py`](../src/aura_research/qc/intensity_metrics.py) — Descriptive 3D intensity statistics with explicit `NaN`/`±Inf` handling and optional masking.
- [`temporal_metrics.py`](../src/aura_research/qc/temporal_metrics.py) — 4D temporal statistics along `axis = -1` (mean, std, tSNR, CV, and volume-level variability).
- [`asl_metrics.py`](../src/aura_research/qc/asl_metrics.py) — Context-driven ASL pairing (`control - label` demonstration convention), difference maps, pairwise stability, M0 summary, and a temporary synthetic 4D ASL generator.
- [`motion_indicators.py`](../src/aura_research/qc/motion_indicators.py) — Adjacent-volume intensity-change indicators (**motion-sensitive only**, not physical head displacement).
- [`qc_reporting.py`](../src/aura_research/qc/qc_reporting.py) — Structured JSON and readable plain-text QC report generation separating calculated, missing-info, unavailable metrics, warnings, and limitations.

---

## 2. Implemented Metrics & Mathematical Formulas

Let $x_1, \dots, x_N$ denote the $N$ **finite** voxel intensities inside a 3D volume (or optional binary mask), excluding `NaN`, `+Inf`, and `-Inf`.

### A. Intensity Metrics (`intensity_metrics.py`)

| Function | Formula / Definition | Input Requirements | Notes & Limitations |
| :--- | :--- | :--- | :--- |
| `calculate_mean_intensity` | $\mu = \frac{1}{N}\sum_{i=1}^{N} x_i$ | Non-empty 3D numeric array, optional mask | Excludes non-finite voxels; returns `None` if $N=0$. |
| `calculate_std_intensity` | $\sigma = \sqrt{\frac{1}{N - \text{ddof}}\sum_{i=1}^{N}(x_i - \mu)^2}$ | 3D array, `ddof >= 0`, optional mask | Default `ddof=0`; returns `None` if $N \le \text{ddof}$. |
| `calculate_min_max_intensity` | $\min(x), \max(x)$ | 3D array, optional mask | Excludes non-finite voxels. |
| `calculate_intensity_range` | $R = \max(x) - \min(x)$ | 3D array, optional mask | Sensitive to single extreme outliers. |
| `calculate_intensity_histogram` | Bin counts & edges over finite $x_i$ | 3D array, `bins`, optional `value_range`, mask | Empty lists returned when $N=0$. |
| `calculate_nonfinite_voxel_count` | Counts of `NaN`, `+Inf`, `-Inf` | 3D array, optional mask | Reports total non-finite count and fraction. |
| `calculate_zero_voxel_fraction` | $\frac{1}{N}\sum_{i=1}^{N}\mathbb{1}(|x_i| \le \text{atol})$ | 3D array, `atol >= 0`, optional mask | Unmasked volumes often have high zero fractions from background. |
| `calculate_nonzero_voxel_fraction` | $1 - f_{\text{zero}}$ | 3D array, `atol >= 0`, optional mask | Complementary to zero fraction. |

### B. Temporal Metrics (`temporal_metrics.py`)

For a 4D array $V(x, y, z, t)$ where the **last axis** ($t = 0, \dots, T-1$) represents image volumes:

| Function | Formula / Definition | Handling of Edge Cases |
| :--- | :--- | :--- |
| `calculate_temporal_mean` | $\mu_t(v) = \frac{1}{N_v}\sum_{t \in \text{finite}} V(v, t)$ | All-nonfinite voxels become `NaN`. |
| `calculate_temporal_std` | $\sigma_t(v) = \sqrt{\frac{1}{N_v - \text{ddof}}\sum_{t \in \text{finite}}(V(v,t)-\mu_t(v))^2}$ | Default `ddof=1`; voxels with $N_v \le \text{ddof}$ become `NaN`. |
| `calculate_temporal_snr` | $\text{tSNR}(v) = \frac{\mu_t(v)}{\sigma_t(v)}$ | Zero-std voxels set to `NaN` and counted in `zero_denominator_count`. |
| `calculate_coefficient_of_variation` | $\text{CV}(v) = \frac{\sigma_t(v)}{\mu_t(v)}$ | Zero-mean voxels set to `NaN`; negative means counted separately. |
| `calculate_volume_mean_intensities` | $\bar{V}_t = \text{mean}_{v \in \text{mask}}(V(v, t))$ | Per-volume non-finite counts recorded explicitly. |
| `calculate_volume_intensity_variability` | $\text{std}(\bar{V}_t)$, $\text{range}(\bar{V}_t)$, $\text{CV}(\bar{V}_t)$ | Undefined stats return `None`. |

> **Scientific Caution on tSNR:** As discussed in fMRI methodology literature (Murphy et al., 2007), tSNR summarizes signal stability relative to temporal variance. In raw ASL time series that interleave `control` and `label` volumes, **intentional perfusion modulation increases $\sigma_t$**, and background suppression lowers baseline $\mu_t$. Therefore, raw ASL tSNR is **not** a universally valid measure of perfusion quality.

### C. ASL-Specific Metrics (`asl_metrics.py`)

Uses Phase 3 ASL context (`read_asl_context()` dictionary or sequence of labels) and enforces `len(volume_types) == data.shape[-1]`. Volumes labelled `m0scan`, `cbf`, or `deltam` are **never** treated as control–label pairs.

- **Chosen demonstration sign convention:** $\Delta M_p(v) = \text{control}_p(v) - \text{label}_p(v)$ (not universal for every downstream pipeline).
- `identify_control_volumes`, `identify_label_volumes`, `extract_control_label_pairs` — Match control and label indices in acquisition order without assuming alternating order.
- `calculate_pairwise_difference` — Returns 4D $\Delta M_p$ array and per-pair mean/std summaries.
- `calculate_mean_asl_difference` — Voxel-wise mean across pairs: $\overline{\Delta M}(v) = \frac{1}{P}\sum_{p=1}^{P}\Delta M_p(v)$.
- `calculate_asl_difference_variability` — Voxel-wise std across pairs: $\sigma_{\Delta M}(v)$.
- `calculate_pairwise_signal_stability` — Mean, std, min, max, CV, and mean/std across per-pair mean difference values.
- `calculate_m0_summary` — Summarizes either a separate M0 volume or embedded `m0scan` volumes. **Role & limitation:** M0 is an equilibrium magnetization calibration reference; summary intensities alone do not verify calibration accuracy or clinical image quality.

### D. Motion-Sensitive Indicators (`motion_indicators.py`)

For adjacent volumes $t-1 \to t$ ($t = 1, \dots, T-1$):

- `calculate_volume_mean_changes`: $\Delta \bar{V}_t = \bar{V}_t - \bar{V}_{t-1}$ and $|\Delta \bar{V}_t|$.
- `calculate_volume_difference_summary`: Mean/median/std/max of $|V_t - V_{t-1}|$ and $\text{RMSE}_t = \sqrt{\frac{1}{N}\sum_{v}(V_t(v) - V_{t-1}(v))^2}$.
- `calculate_temporal_intensity_changes`: Combined summary of mean changes and voxel-wise differences.
- `calculate_volume_variability`: Per-volume spatial std and range alongside cross-volume mean variability.

> **Important:** These indicators are sensitive to motion, noise, scanner drift, and ASL control/label contrast switching. They do **NOT** measure physical head displacement (translation/rotation). True motion estimation requires image registration (outside Phase 4 scope).

---

## 3. Descriptive Indicators vs. Validated Clinical Quality Measures

| Phase 4 Implemented Indicators | Validated / Registration-Based QC (Not Yet Implemented) |
| :--- | :--- |
| Intensity summaries, non-finite counts, zero fractions | Framewise displacement (FD) from rigid-body registration |
| Raw temporal mean, std, tSNR, CV | Coregistration Dice/Jaccard/BBR alignment metrics |
| Paired `control - label` difference & stability | Automated Quality Evaluation Index (QEI) on quantified CBF maps |
| Adjacent-volume intensity RMSE changes | Clinical visual grading & diagnostic usability assessment |

---

## 4. How to Run Tests & Notebook

Run the full pytest suite (Phases 1–4):

```bash
python -m pytest -v
```

Launch the Phase 4 notebook (requires `jupyter`/`ipykernel` in `.venv`):

```bash
jupyter notebook notebooks/03_quantitative_asl_qc.ipynb
```

All generated NIfTI and TSV files in the notebook are placed in a `tempfile.TemporaryDirectory()` and deleted automatically.

---

## 5. Known Limitations

- No clinical pass/fail thresholds are implemented or assumed.
- No motion correction, registration, skull stripping, segmentation, or CBF quantification is implemented.
- No ML models, explainability tools, or AI agents are implemented.
- Synthetic 4D phantom data does not capture real brain anatomy, arterial transit artifacts, partial volume effects, or scanner-specific noise.

---

## 6. Authoritative References

1. **Alsop, D. C., Detre, J. A., Golay, X., et al. (2015)** — *Recommended implementation of arterial spin-labeled perfusion MRI for clinical applications: A consensus of the ISMRM Perfusion Study Group and the European consortium for ASL in dementia*, *Magnetic Resonance in Medicine*, 73(1), 102–116.
2. **BIDS Specification — Arterial Spin Labeling perfusion data** (stable v1.11.x; ASL-BIDS introduced in v1.5.0): https://bids-specification.readthedocs.io/en/stable/modality-specific-files/magnetic-resonance-imaging-data.html#arterial-spin-labeling-perfusion-data
3. **Clement, P., Alsop, D. C., Mutsaerts, H. J. M. M., et al. (2022)** — *ASL-BIDS, the brain imaging data structure extension for arterial spin labeling*, *Scientific Data*, DOI: https://doi.org/10.1038/s41597-022-01615-9
4. **Adebimpe, A., Bertolero, M., Dolui, S., et al. (2022)** — *ASLPrep: a platform for processing of arterial spin labeled MRI and quantification of regional brain perfusion*, *Nature Methods*, 19(6), 683–686, DOI: https://doi.org/10.1038/s41592-022-01458-7
5. **Dolui, S., Wang, Z., Wolf, R. L., et al. (2024)** — *Automated Quality Evaluation Index for Arterial Spin Labeling Derived Cerebral Blood Flow Maps*, *Journal of Magnetic Resonance Imaging*, DOI: https://doi.org/10.1002/jmri.29308
6. **Murphy, K., Bodurka, J., & Bandettini, P. A. (2007)** — *How long to scan? The relationship between fMRI temporal signal to noise ratio and necessary scan duration*, *NeuroImage*, 34(2), 565–574, DOI: https://doi.org/10.1016/j.neuroimage.2006.09.032

*(Note: Literature references provide methodological context only. They do **not** claim clinical validation of Phase 4's descriptive indicators or synthetic phantom data.)*
