"""Machine-readable interpretation metadata for Phase 5A ASL QC features.

Phase 6 scope:
- Provides structured descriptions, units, descriptive interpretations,
  scientific limitations, and cautions for all 44 canonical features defined
  in :mod:`aura_research.features.qc_feature_table`.
- Strictly metadata only: does **NOT** compute SHAP values, LIME scores,
  permutation importances, feature attributions, predictions, or clinical
  thresholds.

No real labelled ASL MRI dataset or trained ML model currently exists in
AURA-Research; therefore, actual model explanations are blocked until those
prerequisites are met.
"""

from __future__ import annotations

from typing import Any

from aura_research.features.qc_feature_table import FEATURE_NAMES, FEATURE_SCHEMA

FEATURE_INTERPRETATION_VERSION = "0.1.0"

INTERPRETATION_DISCLAIMER = (
    "Descriptive feature-interpretation metadata only. No clinical thresholds, "
    "diagnostic labels, model predictions, or attribution scores (e.g. SHAP/LIME) "
    "are computed or implied."
)

# Concise interpretation metadata for all 44 canonical Phase 5A features.
# Keys match FEATURE_NAMES from src/aura_research/features/qc_feature_table.py.
FEATURE_INTERPRETATIONS: dict[str, dict[str, Any]] = {
    # --- Intensity (9) ---
    "intensity_mean": {
        "group": "intensity",
        "unit": "a.u.",
        "meaning": "Arithmetic mean intensity across finite voxels.",
        "descriptive_interpretation": "Summarizes overall signal brightness level; strongly influenced by background voxels when unmasked.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Arbitrary scanner units; cannot compare directly across scanners, sequences, or scaling conventions without calibration.",
        "caution": "Do not interpret raw mean intensity as perfusion or scan quality on its own.",
    },
    "intensity_std": {
        "group": "intensity",
        "unit": "a.u.",
        "meaning": "Standard deviation of intensity across finite voxels.",
        "descriptive_interpretation": "Reflects spatial spread of signal intensities within the image or mask.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Conflates anatomical tissue contrast, background air, bias-field shading, and noise.",
        "caution": "High std can indicate either strong anatomy/mask contrast or artifacts/outliers.",
    },
    "intensity_min": {
        "group": "intensity",
        "unit": "a.u.",
        "meaning": "Minimum intensity value among finite voxels.",
        "descriptive_interpretation": "Shows the lowest finite intensity; negative values may arise from subtraction, noise, or scaling.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Highly sensitive to single outlier voxels.",
        "caution": "Interpret together with mask status and header scaling (scl_slope/scl_inter).",
    },
    "intensity_max": {
        "group": "intensity",
        "unit": "a.u.",
        "meaning": "Maximum intensity value among finite voxels.",
        "descriptive_interpretation": "Shows the highest finite intensity; extreme peaks may indicate bright vessels, wraparound, or outliers.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Single-voxel spikes dominate this statistic.",
        "caution": "Not comparable across uncalibrated scanners or arbitrary gain settings.",
    },
    "intensity_range": {
        "group": "intensity",
        "unit": "a.u.",
        "meaning": "Difference between maximum and minimum finite intensities (max - min).",
        "descriptive_interpretation": "Measures total dynamic intensity span of finite voxels.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Very sensitive to single extreme voxels and background inclusion.",
        "caution": "Pair with histogram or robust percentiles before drawing conclusions.",
    },
    "intensity_nonfinite_count": {
        "group": "intensity",
        "unit": "count",
        "meaning": "Total count of NaN, +Inf, and -Inf voxels in the evaluated region.",
        "descriptive_interpretation": "Zero is expected for clean numerical arrays; nonzero indicates numerical corruption or undefined upstream math.",
        "descriptive_direction": "zero_expected_if_clean",
        "requires_clinical_context": True,
        "scientific_limitations": "Depends on volume size; compare alongside fraction.",
        "caution": "Investigate upstream processing or file integrity if > 0.",
    },
    "intensity_nonfinite_fraction": {
        "group": "intensity",
        "unit": "fraction",
        "meaning": "Proportion of selected voxels that are NaN or infinite.",
        "descriptive_interpretation": "Size-normalized measure of numerical invalidity (0.0 means all selected voxels are finite).",
        "descriptive_direction": "zero_expected_if_clean",
        "requires_clinical_context": True,
        "scientific_limitations": "Does not identify spatial clustering of invalid voxels.",
        "caution": "Zero non-finite voxels do not guarantee image quality.",
    },
    "intensity_zero_fraction": {
        "group": "intensity",
        "unit": "fraction",
        "meaning": "Proportion of finite voxels equal to zero (within tolerance atol).",
        "descriptive_interpretation": "Often high in unmasked volumes due to background air; unexpectedly high values inside a brain mask may warrant inspection.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Strongly affected by skull stripping, FOV padding, and masking.",
        "caution": "Always check mask status before interpreting zero fraction.",
    },
    "intensity_nonzero_fraction": {
        "group": "intensity",
        "unit": "fraction",
        "meaning": "Proportion of finite voxels differing from zero (beyond tolerance atol).",
        "descriptive_interpretation": "Complementary to zero fraction (1 - intensity_zero_fraction).",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Redundant with intensity_zero_fraction; keep multicollinearity in mind for future models.",
        "caution": "Noise floors in background air can inflate nonzero fraction.",
    },
    # --- Temporal (15) ---
    "temporal_mean_avg": {
        "group": "temporal",
        "unit": "a.u.",
        "meaning": "Spatial mean of the voxel-wise temporal mean map across axis=-1.",
        "descriptive_interpretation": "Average time-averaged baseline intensity across the spatial region.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Arbitrary scanner units; depends heavily on background suppression and masking.",
        "caution": "Lower under background suppression is expected by sequence design, not necessarily a defect.",
    },
    "temporal_mean_median": {
        "group": "temporal",
        "unit": "a.u.",
        "meaning": "Spatial median of the voxel-wise temporal mean map across axis=-1.",
        "descriptive_interpretation": "More outlier-resistant summary of time-averaged baseline intensity than spatial mean.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Still in arbitrary units and sensitive to masking.",
        "caution": "Interpret with acquisition metadata (e.g., BackgroundSuppression).",
    },
    "temporal_std_avg": {
        "group": "temporal",
        "unit": "a.u.",
        "meaning": "Spatial mean of voxel-wise temporal standard deviation across axis=-1.",
        "descriptive_interpretation": "Higher values indicate greater volume-to-volume intensity fluctuation on average.",
        "descriptive_direction": "lower_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Includes intentional ASL control-label modulation, physiological noise, drift, and motion.",
        "caution": "Not directly comparable across protocols or different numbers of volumes.",
    },
    "temporal_std_median": {
        "group": "temporal",
        "unit": "a.u.",
        "meaning": "Spatial median of voxel-wise temporal standard deviation across axis=-1.",
        "descriptive_interpretation": "Robust central tendency of temporal intensity fluctuation.",
        "descriptive_direction": "lower_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Conflates intentional control-label signal switching with unwanted noise.",
        "caution": "Always interpret separately from physical motion estimates.",
    },
    "tsnr_mean": {
        "group": "temporal",
        "unit": "ratio",
        "meaning": "Spatial mean of voxel-wise temporal SNR (temporal_mean / temporal_std).",
        "descriptive_interpretation": "Higher values indicate larger baseline signal relative to temporal fluctuation.",
        "descriptive_direction": "higher_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Raw mixed control/label ASL series intentionally modulate signal, increasing temporal_std; background suppression lowers temporal_mean.",
        "caution": "tSNR is NOT a universally valid measure of ASL perfusion quality.",
    },
    "tsnr_median": {
        "group": "temporal",
        "unit": "ratio",
        "meaning": "Spatial median of voxel-wise temporal SNR (temporal_mean / temporal_std).",
        "descriptive_interpretation": "More resistant to extreme high-tSNR voxels than spatial mean tSNR.",
        "descriptive_direction": "higher_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Same ASL confounding factors as tsnr_mean (control/label modulation, background suppression).",
        "caution": "Do not apply arbitrary fMRI tSNR cutoffs to raw ASL scans.",
    },
    "tsnr_zero_denom_count": {
        "group": "temporal",
        "unit": "count",
        "meaning": "Number of voxels excluded from tSNR because temporal_std was exactly zero.",
        "descriptive_interpretation": "Tracks constant voxels (often masked or padded zero regions) where tSNR is undefined.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Depends on volume size and masking; large counts inside brain tissue warrant inspection.",
        "caution": "Zero-denominator voxels are intentionally omitted rather than clamped.",
    },
    "cv_mean": {
        "group": "temporal",
        "unit": "ratio",
        "meaning": "Spatial mean of voxel-wise temporal coefficient of variation (temporal_std / temporal_mean).",
        "descriptive_interpretation": "Relative temporal variability; lower magnitudes indicate steadier relative signal.",
        "descriptive_direction": "lower_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Inflates severely when temporal_mean approaches zero; sign flips if temporal_mean is negative.",
        "caution": "Check cv_zero_denom_count and cv_negative_mean_count before interpretation.",
    },
    "cv_median": {
        "group": "temporal",
        "unit": "ratio",
        "meaning": "Spatial median of voxel-wise temporal coefficient of variation (temporal_std / temporal_mean).",
        "descriptive_interpretation": "More robust to near-zero denominators than cv_mean.",
        "descriptive_direction": "lower_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Still sensitive to background suppression and intentional control-label modulation.",
        "caution": "Do not equate low raw ASL CV with strong perfusion signal.",
    },
    "cv_zero_denom_count": {
        "group": "temporal",
        "unit": "count",
        "meaning": "Number of voxels excluded from CV because temporal_mean was exactly zero.",
        "descriptive_interpretation": "Tracks zero-mean voxels where CV is mathematically undefined.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Often dominated by background air in unmasked volumes.",
        "caution": "Check mask status when interpreting this count.",
    },
    "cv_negative_mean_count": {
        "group": "temporal",
        "unit": "count",
        "meaning": "Number of voxels with negative temporal mean intensity.",
        "descriptive_interpretation": "Flags voxels where signed CV becomes negative and harder to interpret.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Can be expected in subtracted (deltam) or zero-centered data.",
        "caution": "Do not assume negative mean indicates a scanner fault without checking volume type.",
    },
    "volume_mean_of_means": {
        "group": "temporal",
        "unit": "a.u.",
        "meaning": "Arithmetic mean of the per-volume spatial mean intensities across the 4D series.",
        "descriptive_interpretation": "Summarizes global signal level across the full scan duration.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Arbitrary units; mixes all volume types present in the 4D array.",
        "caution": "Check aslcontext.tsv if M0 scans are embedded in the same 4D file.",
    },
    "volume_std_of_means": {
        "group": "temporal",
        "unit": "a.u.",
        "meaning": "Standard deviation across per-volume spatial mean intensities.",
        "descriptive_interpretation": "Measures global volume-to-volume intensity drift or jumps.",
        "descriptive_direction": "lower_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Can spike legitimately if M0 volumes are embedded alongside ASL volumes.",
        "caution": "Always review alongside volume_type labels in aslcontext.tsv.",
    },
    "volume_range_of_means": {
        "group": "temporal",
        "unit": "a.u.",
        "meaning": "Range (max - min) across per-volume spatial mean intensities.",
        "descriptive_interpretation": "Highlights the largest global intensity shift between any two volumes.",
        "descriptive_direction": "lower_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Driven by a single extreme volume (e.g., dummy scan or embedded M0).",
        "caution": "Confirm whether extreme volume is an expected non-pair scan.",
    },
    "volume_cv_of_means": {
        "group": "temporal",
        "unit": "ratio",
        "meaning": "Coefficient of variation across per-volume spatial mean intensities.",
        "descriptive_interpretation": "Relative global intensity variability over time.",
        "descriptive_direction": "lower_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Unstable if volume_mean_of_means is close to zero.",
        "caution": "Scale-normalized but still protocol- and context-dependent.",
    },
    # --- ASL paired (9) ---
    "asl_num_pairs": {
        "group": "asl",
        "unit": "pairs",
        "meaning": "Number of matched control-label volume pairs extracted from ASL context.",
        "descriptive_interpretation": "Counts available paired acquisitions; more pairs generally allow greater averaging.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Does not measure whether individual pairs are artifact-free.",
        "caution": "Compare against TotalAcquiredPairs in the JSON sidecar for consistency.",
    },
    "asl_mean_diff_avg": {
        "group": "asl",
        "unit": "a.u.",
        "meaning": "Spatial mean of the voxel-wise mean paired difference map (control - label).",
        "descriptive_interpretation": "Average raw perfusion-weighted difference signal under the 'control - label' convention.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Uncalibrated raw units; sign depends on pipeline convention and background suppression.",
        "caution": "NOT calibrated cerebral blood flow (CBF) in mL/100g/min.",
    },
    "asl_mean_diff_median": {
        "group": "asl",
        "unit": "a.u.",
        "meaning": "Spatial median of the voxel-wise mean paired difference map (control - label).",
        "descriptive_interpretation": "Outlier-resistant summary of central raw difference signal.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Uncalibrated raw difference; affected by masking and tissue mix.",
        "caution": "Interpret with M0 calibration info, labeling type, and PLD.",
    },
    "asl_mean_diff_std": {
        "group": "asl",
        "unit": "a.u.",
        "meaning": "Spatial standard deviation of the mean paired difference map (control - label).",
        "descriptive_interpretation": "Reflects spatial heterogeneity of the raw difference signal across voxels.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Mixes expected gray/white perfusion differences with noise and focal artifacts.",
        "caution": "High spatial std alone does not distinguish physiology from artifact.",
    },
    "asl_diff_variability_mean": {
        "group": "asl",
        "unit": "a.u.",
        "meaning": "Spatial mean of voxel-wise std across paired (control - label) difference volumes.",
        "descriptive_interpretation": "Summarizes how strongly paired differences fluctuate across repeated pairs.",
        "descriptive_direction": "lower_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Depends on pair count, noise level, physiological fluctuations, and motion.",
        "caution": "Cannot be compared across uncalibrated scanners without normalization.",
    },
    "asl_pairwise_mean_across_pairs": {
        "group": "asl",
        "unit": "a.u.",
        "meaning": "Mean of the per-pair global mean (control - label) values.",
        "descriptive_interpretation": "Global average paired difference across all matched pairs.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Uncalibrated; ignores regional variation and opposite-sign artifacts cancelling out.",
        "caution": "Review alongside spatial maps and per-pair values.",
    },
    "asl_pairwise_std_across_pairs": {
        "group": "asl",
        "unit": "a.u.",
        "meaning": "Standard deviation across the per-pair global mean (control - label) values.",
        "descriptive_interpretation": "Higher values reflect greater pair-to-pair inconsistency in global difference signal.",
        "descriptive_direction": "lower_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Undefined when fewer than 2 pairs exist (with ddof=1).",
        "caution": "Sensitive to single outlier pairs (e.g., sudden motion or labeling instability).",
    },
    "asl_pairwise_cv_across_pairs": {
        "group": "asl",
        "unit": "ratio",
        "meaning": "Coefficient of variation across per-pair global mean (control - label) values.",
        "descriptive_interpretation": "Relative pair-to-pair inconsistency of the global difference signal.",
        "descriptive_direction": "lower_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Inflates when the mean difference is near zero; sign depends on convention.",
        "caution": "Do not treat as a universal ASL pass/fail score.",
    },
    "asl_pairwise_diff_snr": {
        "group": "asl",
        "unit": "ratio",
        "meaning": "Mean divided by std across per-pair global mean (control - label) values.",
        "descriptive_interpretation": "Higher magnitude indicates more consistent global difference signal across pairs.",
        "descriptive_direction": "higher_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Undefined for zero std or < 2 pairs; global summary misses local artifacts.",
        "caution": "Not equivalent to voxel-wise perfusion SNR or calibrated CBF quality.",
    },
    # --- M0 summary (6) ---
    "m0_num_volumes": {
        "group": "m0",
        "unit": "volumes",
        "meaning": "Number of M0 calibration volumes summarized (separate or embedded m0scan).",
        "descriptive_interpretation": "Confirms how many calibration volumes contributed to M0 summary stats.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Does not confirm whether TR/scaling of M0 matches protocol assumptions.",
        "caution": "Cross-check against M0Type and RepetitionTimePreparation metadata.",
    },
    "m0_mean": {
        "group": "m0",
        "unit": "a.u.",
        "meaning": "Mean intensity of finite voxels in the M0 calibration volume(s).",
        "descriptive_interpretation": "Describes baseline equilibrium magnetization signal magnitude.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Arbitrary scanner units; coil sensitivity and gain vary across systems.",
        "caution": "Summary M0 intensity does not verify calibration accuracy for CBF quantification.",
    },
    "m0_std": {
        "group": "m0",
        "unit": "a.u.",
        "meaning": "Standard deviation of finite voxels in the M0 calibration volume(s).",
        "descriptive_interpretation": "Describes spatial spread of calibration intensities.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Conflates tissue differences, coil shading, and background voxels.",
        "caution": "Interpret with mask status and coil configuration.",
    },
    "m0_min": {
        "group": "m0",
        "unit": "a.u.",
        "meaning": "Minimum finite voxel intensity in the M0 calibration volume(s).",
        "descriptive_interpretation": "Lower bound of M0 intensity; zero values inside a brain mask affect division in CBF scaling.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Sensitive to single outlier voxels.",
        "caution": "Check spatial location if unexpectedly low or negative.",
    },
    "m0_max": {
        "group": "m0",
        "unit": "a.u.",
        "meaning": "Maximum finite voxel intensity in the M0 calibration volume(s).",
        "descriptive_interpretation": "Upper bound of M0 intensity.",
        "descriptive_direction": "context_dependent",
        "requires_clinical_context": True,
        "scientific_limitations": "Sensitive to single spikes or bright CSF/fluid voxels.",
        "caution": "Arbitrary units; not comparable across scanners.",
    },
    "m0_nonfinite_count": {
        "group": "m0",
        "unit": "count",
        "meaning": "Total count of NaN and infinite voxels in the M0 calibration volume(s).",
        "descriptive_interpretation": "Zero is expected for clean numerical calibration volumes.",
        "descriptive_direction": "zero_expected_if_clean",
        "requires_clinical_context": True,
        "scientific_limitations": "Does not evaluate spatial coverage or alignment to ASL.",
        "caution": "Investigate file integrity or upstream math if > 0.",
    },
    # --- Motion-sensitive indicators (5) ---
    "adj_vol_mean_abs_change": {
        "group": "motion_indicator",
        "unit": "a.u.",
        "meaning": "Mean absolute change in global volume mean between adjacent volumes.",
        "descriptive_interpretation": "Higher values indicate larger average volume-to-volume global intensity shifts.",
        "descriptive_direction": "lower_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Sensitive to ASL control/label switching, drift, noise, and motion; NOT physical head displacement.",
        "caution": "Registration is required to estimate real head motion in mm/degrees.",
    },
    "adj_vol_max_abs_change": {
        "group": "motion_indicator",
        "unit": "a.u.",
        "meaning": "Maximum absolute change in global volume mean between any adjacent volumes.",
        "descriptive_interpretation": "Highlights the largest single global jump between consecutive volumes.",
        "descriptive_direction": "lower_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Sensitive to embedded non-pair scans (e.g. M0), spikes, and contrast switching; NOT head displacement.",
        "caution": "Do NOT interpret as maximum Framewise Displacement.",
    },
    "adj_vol_overall_mean_abs_diff": {
        "group": "motion_indicator",
        "unit": "a.u.",
        "meaning": "Mean voxel-wise absolute intensity difference between adjacent volumes.",
        "descriptive_interpretation": "Higher values reflect greater overall voxel-level change between consecutive frames.",
        "descriptive_direction": "lower_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Conflates noise, control/label contrast, drift, and motion; NOT physical displacement.",
        "caution": "Cannot replace rigid-body realignment parameters.",
    },
    "adj_vol_overall_mean_rmse": {
        "group": "motion_indicator",
        "unit": "a.u.",
        "meaning": "Mean voxel-wise root-mean-square intensity difference between adjacent volumes.",
        "descriptive_interpretation": "Penalizes larger voxel-level intensity jumps more heavily than mean absolute difference.",
        "descriptive_direction": "lower_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Intensity-space indicator only; NOT physical head displacement.",
        "caution": "Always label as motion-sensitive intensity indicator, never head motion.",
    },
    "adj_vol_max_rmse": {
        "group": "motion_indicator",
        "unit": "a.u.",
        "meaning": "Maximum voxel-wise RMSE intensity difference observed across adjacent transitions.",
        "descriptive_interpretation": "Points to the single most divergent consecutive volume transition.",
        "descriptive_direction": "lower_means_more_stable",
        "requires_clinical_context": True,
        "scientific_limitations": "Intensity-space indicator only; sensitive to single-volume spikes and non-pair scans.",
        "caution": "Requires visual inspection or registration to confirm physical motion.",
    },
}


def get_feature_interpretation(feature_name: str) -> dict[str, Any]:
    """Return structured interpretation metadata for a single feature name.

    Handles unknown feature names safely without raising or inventing definitions.
    """
    if not isinstance(feature_name, str) or not feature_name.strip():
        return {
            "name": str(feature_name),
            "found": False,
            "reason": "invalid_or_empty_feature_name",
            "disclaimer": INTERPRETATION_DISCLAIMER,
        }

    entry = FEATURE_INTERPRETATIONS.get(feature_name)
    if entry is None:
        return {
            "name": feature_name,
            "found": False,
            "reason": "unknown_feature",
            "disclaimer": INTERPRETATION_DISCLAIMER,
        }

    return {
        "name": feature_name,
        "found": True,
        "version": FEATURE_INTERPRETATION_VERSION,
        **entry,
        "disclaimer": INTERPRETATION_DISCLAIMER,
    }


def list_features_by_group(group: str | None = None) -> list[str]:
    """Return canonical feature names in Phase 5A order, optionally filtered by group."""
    if group is None:
        return list(FEATURE_NAMES)
    return [
        name
        for name in FEATURE_NAMES
        if FEATURE_INTERPRETATIONS.get(name, {}).get("group") == group
    ]


def validate_interpretation_coverage() -> dict[str, Any]:
    """Check 1:1 coverage and group/unit alignment against Phase 5A ``FEATURE_SCHEMA``."""
    schema_names = [spec["name"] for spec in FEATURE_SCHEMA]
    interp_names = list(FEATURE_INTERPRETATIONS.keys())

    missing = sorted(set(schema_names) - set(interp_names))
    extra = sorted(set(interp_names) - set(schema_names))
    duplicates_in_schema = sorted(
        name for name in set(schema_names) if schema_names.count(name) > 1
    )

    mismatched_metadata: dict[str, list[str]] = {}
    for spec in FEATURE_SCHEMA:
        name = spec["name"]
        entry = FEATURE_INTERPRETATIONS.get(name)
        if entry is None:
            continue
        diffs: list[str] = []
        if entry["group"] != spec["group"]:
            diffs.append(f"group: expected={spec['group']!r}, got={entry['group']!r}")
        if entry["unit"] != spec["unit"]:
            diffs.append(f"unit: expected={spec['unit']!r}, got={entry['unit']!r}")
        if diffs:
            mismatched_metadata[name] = diffs

    is_valid = (
        not missing
        and not extra
        and not duplicates_in_schema
        and not mismatched_metadata
    )
    return {
        "is_valid": is_valid,
        "expected_count": len(schema_names),
        "documented_count": len(interp_names),
        "missing": missing,
        "extra": extra,
        "duplicates_in_schema": duplicates_in_schema,
        "mismatched_metadata": mismatched_metadata,
    }


def get_interpretation_summary() -> dict[str, Any]:
    """Return a machine-readable overview of documented feature interpretations."""
    group_counts: dict[str, int] = {}
    for name in FEATURE_NAMES:
        grp = FEATURE_INTERPRETATIONS[name]["group"]
        group_counts[grp] = group_counts.get(grp, 0) + 1

    return {
        "version": FEATURE_INTERPRETATION_VERSION,
        "total_features": len(FEATURE_INTERPRETATIONS),
        "group_counts": group_counts,
        "coverage": validate_interpretation_coverage(),
        "disclaimer": INTERPRETATION_DISCLAIMER,
    }
