# Phase 6: ASL MRI QC Feature Interpretation Guide

> **Scope Notice:** This guide documents all **44 canonical features** extracted by Phase 5A (`src/aura_research/features/qc_feature_table.py`). It distinguishes **descriptive interpretation** (what the math says about an array) from **clinical interpretation** (which requires real scanner context, anatomy, labels, and human expert review). **No clinical thresholds are defined or implied.**

Machine-readable metadata mirroring this table lives in [`src/aura_research/explainability/feature_interpretation.py`](../src/aura_research/explainability/feature_interpretation.py).

---

## Descriptive vs. Clinical Interpretation

- **Descriptive interpretation** states what a statistic measures mathematically (e.g., higher `temporal_std_avg` means larger intensity fluctuation over time).
- **Clinical / scientific interpretation** asks *why* that value occurred and whether a scan is usable for a given study. That **always** requires additional context: mask status, scanner/vendor scaling, ASL labeling type, PLD, background suppression, `aslcontext.tsv`, visual review, and (eventually) validated real-data benchmarks.

---

## 1. Intensity Features (9 features)

Computed on a 3D volume directly or on the 4D temporal-mean map, excluding non-finite voxels.

| Feature | Unit | Meaning | Descriptive Direction | Key Limitation / Caution |
| :--- | :--- | :--- | :--- | :--- |
| `intensity_mean` | `a.u.` | Mean finite voxel intensity | Context-dependent | Arbitrary scanner units; strongly affected by background when unmasked. |
| `intensity_std` | `a.u.` | Std of finite voxel intensities | Context-dependent | Mixes tissue contrast, background air, shading, and noise. |
| `intensity_min` | `a.u.` | Minimum finite intensity | Context-dependent | Sensitive to single outliers and header scaling. |
| `intensity_max` | `a.u.` | Maximum finite intensity | Context-dependent | Dominated by single spikes, vessels, or wraparound. |
| `intensity_range` | `a.u.` | `max - min` over finite voxels | Context-dependent | Very sensitive to extreme outliers. |
| `intensity_nonfinite_count` | `count` | Total `NaN`, `+Inf`, `-Inf` voxels | Zero expected if clean | Nonzero signals numerical corruption or upstream issues. |
| `intensity_nonfinite_fraction` | `fraction` | Non-finite voxel proportion | Zero expected if clean | Does not show spatial clustering. |
| `intensity_zero_fraction` | `fraction` | Proportion of finite voxels ≈ 0 | Context-dependent | High in unmasked volumes due to background air. |
| `intensity_nonzero_fraction` | `fraction` | `1 - intensity_zero_fraction` | Context-dependent | Redundant with zero fraction; check multicollinearity in ML. |

---

## 2. Temporal Features (15 features)

Computed on 4D arrays along `axis = -1`.

| Feature | Unit | Meaning | Descriptive Direction | Key Limitation / Caution |
| :--- | :--- | :--- | :--- | :--- |
| `temporal_mean_avg` | `a.u.` | Spatial mean of temporal mean map | Context-dependent | Lower under background suppression is expected by design. |
| `temporal_mean_median` | `a.u.` | Spatial median of temporal mean map | Context-dependent | Outlier-resistant; still uncalibrated units. |
| `temporal_std_avg` | `a.u.` | Spatial mean of temporal std map | Lower → more stable | Conflates control/label modulation, drift, motion, and noise. |
| `temporal_std_median` | `a.u.` | Spatial median of temporal std map | Lower → more stable | Robust central fluctuation; still mixes intentional ASL contrast. |
| `tsnr_mean` | `ratio` | Spatial mean of `mean / std` | Higher → more stable | **NOT** a universally valid ASL perfusion quality metric. |
| `tsnr_median` | `ratio` | Spatial median of `mean / std` | Higher → more stable | Do not apply fMRI tSNR cutoffs to raw ASL. |
| `tsnr_zero_denom_count` | `count` | Voxels with `temporal_std == 0` | Context-dependent | Often padded/masked regions; inspect if inside brain mask. |
| `cv_mean` | `ratio` | Spatial mean of `std / mean` | Lower → more stable | Inflates near zero mean; check sign and zero-denom counts. |
| `cv_median` | `ratio` | Spatial median of `std / mean` | Lower → more stable | Still sensitive to background suppression & control/label contrast. |
| `cv_zero_denom_count` | `count` | Voxels with `temporal_mean == 0` | Context-dependent | Often background air when unmasked. |
| `cv_negative_mean_count` | `count` | Voxels with `temporal_mean < 0` | Context-dependent | May be normal in subtracted (`deltam`) data. |
| `volume_mean_of_means` | `a.u.` | Mean of per-volume mean intensities | Context-dependent | Mixes all volume types in the 4D array. |
| `volume_std_of_means` | `a.u.` | Std of per-volume mean intensities | Lower → more stable | Spikes legitimately if M0 volumes are embedded. |
| `volume_range_of_means` | `a.u.` | Range of per-volume mean intensities | Lower → more stable | Driven by a single extreme volume. |
| `volume_cv_of_means` | `ratio` | CV of per-volume mean intensities | Lower → more stable | Unstable if global mean approaches zero. |

---

## 3. ASL Paired Features (9 features)

Computed using Phase 3 `aslcontext.tsv` labels and Phase 4's explicit `control - label` demonstration convention.

| Feature | Unit | Meaning | Descriptive Direction | Key Limitation / Caution |
| :--- | :--- | :--- | :--- | :--- |
| `asl_num_pairs` | `pairs` | Matched control–label pairs | Context-dependent | Count only; does not verify pair quality. |
| `asl_mean_diff_avg` | `a.u.` | Spatial mean of mean `(control - label)` | Context-dependent | Uncalibrated raw difference; **NOT** CBF in mL/100g/min. |
| `asl_mean_diff_median` | `a.u.` | Spatial median of mean `(control - label)` | Context-dependent | Interpret with M0 calibration, labeling type, and PLD. |
| `asl_mean_diff_std` | `a.u.` | Spatial std of mean `(control - label)` | Context-dependent | Mixes GM/WM contrast with noise and focal artifacts. |
| `asl_diff_variability_mean` | `a.u.` | Mean voxel-wise std across pairs | Lower → more stable | Depends on pair count, noise, physiology, and motion. |
| `asl_pairwise_mean_across_pairs` | `a.u.` | Mean of per-pair global means | Context-dependent | Opposite-sign local artifacts can cancel globally. |
| `asl_pairwise_std_across_pairs` | `a.u.` | Std of per-pair global means | Lower → more stable | Undefined for `< 2` pairs (`ddof=1`). |
| `asl_pairwise_cv_across_pairs` | `ratio` | CV of per-pair global means | Lower → more stable | Inflates when mean difference is near zero. |
| `asl_pairwise_diff_snr` | `ratio` | Mean / std across per-pair means | Higher → more stable | Not voxel-wise perfusion SNR or CBF quality. |

---

## 4. M0 Calibration Summary Features (6 features)

Computed only when a separate M0 volume or embedded `m0scan` volume(s) are supplied.

| Feature | Unit | Meaning | Descriptive Direction | Key Limitation / Caution |
| :--- | :--- | :--- | :--- | :--- |
| `m0_num_volumes` | `volumes` | Count of M0 volumes summarized | Context-dependent | Cross-check against `M0Type` metadata. |
| `m0_mean` | `a.u.` | Mean finite M0 intensity | Context-dependent | Does not verify calibration accuracy. |
| `m0_std` | `a.u.` | Std of finite M0 intensities | Context-dependent | Mixes tissue variation, coil shading, and background. |
| `m0_min` | `a.u.` | Minimum finite M0 intensity | Context-dependent | Very low/zero values inside brain affect CBF scaling. |
| `m0_max` | `a.u.` | Maximum finite M0 intensity | Context-dependent | Sensitive to single spikes or bright CSF voxels. |
| `m0_nonfinite_count` | `count` | Total non-finite M0 voxels | Zero expected if clean | Check file/upstream math if > 0. |

---

## 5. Motion-Sensitive Intensity Indicators (5 features)

Adjacent-volume intensity differences only — **NOT physical head displacement**.

| Feature | Unit | Meaning | Descriptive Direction | Key Limitation / Caution |
| :--- | :--- | :--- | :--- | :--- |
| `adj_vol_mean_abs_change` | `a.u.` | Mean `|V̄_t - V̄_{t-1}|` | Lower → more stable | Conflates control/label switching, drift, noise, and motion. |
| `adj_vol_max_abs_change` | `a.u.` | Max `|V̄_t - V̄_{t-1}|` | Lower → more stable | Do **NOT** interpret as Framewise Displacement (mm). |
| `adj_vol_overall_mean_abs_diff` | `a.u.` | Mean voxel-wise `|V_t - V_{t-1}|` | Lower → more stable | Registration is required for physical motion. |
| `adj_vol_overall_mean_rmse` | `a.u.` | Mean adjacent-volume RMSE | Lower → more stable | Intensity space only; not displacement. |
| `adj_vol_max_rmse` | `a.u.` | Max adjacent-volume RMSE | Lower → more stable | Sensitive to embedded non-pair scans or spikes. |
