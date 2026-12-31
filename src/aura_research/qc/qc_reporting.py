"""Structured JSON and human-readable text reporting for Phase 4 QC metrics.

Important:
- Collects descriptive measurements without assigning clinical pass/fail verdicts.
- Does not invent universal quality thresholds.
- Clearly separates successfully calculated metrics, metrics requiring additional
  information, unavailable metrics, warnings, and scientific limitations.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from aura_research.qc.asl_metrics import (
    DIFFERENCE_SIGN_CONVENTION,
    calculate_asl_difference_variability,
    calculate_m0_summary,
    calculate_mean_asl_difference,
    calculate_pairwise_signal_stability,
)
from aura_research.qc.intensity_metrics import (
    calculate_intensity_histogram,
    calculate_intensity_range,
    calculate_mean_intensity,
    calculate_min_max_intensity,
    calculate_nonfinite_voxel_count,
    calculate_nonzero_voxel_fraction,
    calculate_std_intensity,
    calculate_zero_voxel_fraction,
)
from aura_research.qc.motion_indicators import (
    MOTION_INDICATOR_DISCLAIMER,
    calculate_temporal_intensity_changes,
    calculate_volume_variability,
)
from aura_research.qc.temporal_metrics import (
    TSNR_LIMITATION_NOTE,
    calculate_coefficient_of_variation,
    calculate_temporal_mean,
    calculate_temporal_snr,
    calculate_temporal_std,
    calculate_volume_intensity_variability,
    calculate_volume_mean_intensities,
)

QC_REPORT_DISCLAIMER = (
    "Descriptive quantitative QC indicators only. No clinical pass/fail verdict "
    "or universal quality threshold is applied. These metrics do not prove "
    "clinical or diagnostic image quality."
)

METRIC_DESCRIPTIONS: dict[str, str] = {
    "intensity_metrics": (
        "Summary intensity statistics (mean, std, min, max, range, histogram, "
        "non-finite counts, zero/nonzero fractions) excluding NaN/Inf."
    ),
    "temporal_metrics": (
        "4D temporal mean, std, tSNR (mean/std), CV (std/mean), and volume mean "
        "intensity variability along the last axis."
    ),
    "asl_metrics": (
        f"Context-aware ASL paired metrics using '{DIFFERENCE_SIGN_CONVENTION}' "
        "convention: mean difference, difference variability, and pairwise stability."
    ),
    "m0_summary": (
        "Descriptive intensity summary of M0 calibration volume(s), if provided."
    ),
    "motion_indicators": (
        "Adjacent-volume intensity difference and variability indicators "
        "(motion-sensitive only; NOT physical head displacement)."
    ),
}


def _strip_numpy_maps(obj: Any) -> Any:
    """Recursively replace large NumPy arrays with lightweight metadata for JSON reports."""
    if isinstance(obj, np.ndarray):
        return {
            "omitted_array_shape": list(obj.shape),
            "dtype": str(obj.dtype),
        }
    if isinstance(obj, dict):
        return {key: _strip_numpy_maps(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_strip_numpy_maps(item) for item in obj]
    if isinstance(obj, tuple):
        return [_strip_numpy_maps(item) for item in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def build_qc_report(
    data: Any,
    context: Any | None = None,
    m0_data: Any | None = None,
    mask: Any | None = None,
    metadata: dict[str, Any] | None = None,
    source_label: str = "in_memory_array",
    is_synthetic: bool = True,
) -> dict[str, Any]:
    """Run applicable Phase 4 QC measurements and assemble a structured report.

    Supports both 3D MRI volumes and 4D ASL MRI time series. Missing optional
    inputs (such as ASL context or M0 images) are documented transparently
    under ``metrics_requiring_additional_info`` instead of failing silently.
    """
    arr = np.asarray(data)
    if arr.size == 0 or arr.ndim not in (3, 4):
        raise ValueError(
            f"Expected a non-empty 3D or 4D numeric array, got shape {arr.shape}."
        )
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"Expected a numeric array, got dtype '{arr.dtype}'.")

    calculated_metrics: dict[str, Any] = {}
    metrics_requiring_info: dict[str, str] = {}
    unavailable_metrics: dict[str, str] = {}
    warnings: list[str] = []
    limitations: list[str] = [
        QC_REPORT_DISCLAIMER,
        TSNR_LIMITATION_NOTE,
        MOTION_INDICATOR_DISCLAIMER,
    ]

    if is_synthetic:
        warnings.append(
            "Input is flagged as synthetic demonstration data; results do NOT "
            "reflect real patient MRI acquisitions."
        )

    input_characteristics: dict[str, Any] = {
        "source_label": source_label,
        "is_synthetic": is_synthetic,
        "shape": list(arr.shape),
        "ndim": int(arr.ndim),
        "dtype": str(arr.dtype),
        "masked": mask is not None,
        "has_asl_context": context is not None,
        "has_separate_m0": m0_data is not None,
        "has_metadata": metadata is not None,
    }
    if metadata is not None:
        input_characteristics["asl_labeling_type"] = metadata.get("ArterialSpinLabelingType")
        input_characteristics["m0_type"] = metadata.get("M0Type")

    # 1. Intensity metrics (computed on 3D volume directly or temporal mean of 4D volume)
    if arr.ndim == 3:
        intensity_target = arr
        intensity_basis = "3d_volume"
    else:
        intensity_target = calculate_temporal_mean(arr)["map"]
        intensity_basis = "4d_temporal_mean_map"

    calculated_metrics["intensity_metrics"] = {
        "basis": intensity_basis,
        "mean": calculate_mean_intensity(intensity_target, mask=mask),
        "std": calculate_std_intensity(intensity_target, mask=mask),
        "min_max": calculate_min_max_intensity(intensity_target, mask=mask),
        "range": calculate_intensity_range(intensity_target, mask=mask),
        "histogram": calculate_intensity_histogram(intensity_target, bins=16, mask=mask),
        "nonfinite_voxel_count": calculate_nonfinite_voxel_count(intensity_target, mask=mask),
        "zero_voxel_fraction": calculate_zero_voxel_fraction(intensity_target, mask=mask),
        "nonzero_voxel_fraction": calculate_nonzero_voxel_fraction(intensity_target, mask=mask),
    }

    nonfinite_total = calculated_metrics["intensity_metrics"]["nonfinite_voxel_count"][
        "total_nonfinite_count"
    ]
    if nonfinite_total > 0:
        warnings.append(
            f"Detected {nonfinite_total} non-finite voxel(s) in {intensity_basis}; "
            "summary statistics excluded non-finite values."
        )

    # 2. Temporal metrics & motion-sensitive indicators (4D only)
    if arr.ndim == 4:
        num_vols = int(arr.shape[-1])
        calculated_metrics["temporal_metrics"] = {
            "temporal_mean": calculate_temporal_mean(arr, mask=mask),
            "temporal_std": calculate_temporal_std(arr, mask=mask),
            "temporal_snr": calculate_temporal_snr(arr, mask=mask),
            "coefficient_of_variation": calculate_coefficient_of_variation(arr, mask=mask),
            "volume_mean_intensities": calculate_volume_mean_intensities(arr, mask=mask),
            "volume_intensity_variability": calculate_volume_intensity_variability(
                arr, mask=mask
            ),
        }

        if num_vols >= 2:
            calculated_metrics["motion_indicators"] = {
                "temporal_intensity_changes": calculate_temporal_intensity_changes(
                    arr, mask=mask
                ),
                "volume_variability": calculate_volume_variability(arr, mask=mask),
            }
        else:
            unavailable_metrics["motion_indicators"] = (
                "At least 2 volumes are required to compute adjacent-volume changes."
            )

        # 3. ASL-specific paired metrics (requires context)
        if context is None:
            metrics_requiring_info["asl_metrics"] = (
                "Requires ASL context TSV/labels ('control' and 'label') to pair volumes safely."
            )
        else:
            try:
                mean_diff = calculate_mean_asl_difference(arr, context, mask=mask)
                diff_var = calculate_asl_difference_variability(arr, context, mask=mask)
                stability = calculate_pairwise_signal_stability(arr, context, mask=mask)
                calculated_metrics["asl_metrics"] = {
                    "mean_asl_difference": mean_diff,
                    "asl_difference_variability": diff_var,
                    "pairwise_signal_stability": stability,
                }
            except (TypeError, ValueError) as exc:
                unavailable_metrics["asl_metrics"] = str(exc)
    else:
        metrics_requiring_info["temporal_metrics"] = "Requires a 4D time-series array."
        metrics_requiring_info["motion_indicators"] = "Requires a 4D time-series array."
        metrics_requiring_info["asl_metrics"] = (
            "Requires a 4D ASL time series and matching ASL context labels."
        )

    # 4. M0 calibration summary (optional)
    try:
        m0_summary = calculate_m0_summary(
            m0_data=m0_data,
            asl_data=arr if arr.ndim == 4 else None,
            context=context,
            mask=mask,
        )
        if m0_summary["available"]:
            calculated_metrics["m0_summary"] = m0_summary
        else:
            metrics_requiring_info["m0_summary"] = m0_summary["reason"]
    except (TypeError, ValueError) as exc:
        unavailable_metrics["m0_summary"] = str(exc)

    return _strip_numpy_maps(
        {
            "report_type": "quantitative_asl_qc_report",
            "disclaimer": QC_REPORT_DISCLAIMER,
            "input_characteristics": input_characteristics,
            "metric_descriptions": METRIC_DESCRIPTIONS,
            "calculated_metrics": calculated_metrics,
            "metrics_requiring_additional_info": metrics_requiring_info,
            "unavailable_metrics": unavailable_metrics,
            "warnings": warnings,
            "limitations": limitations,
        }
    )


def generate_qc_json_report(report: dict[str, Any]) -> str:
    """Serialize a structured QC report dictionary as formatted JSON text."""
    return json.dumps(_strip_numpy_maps(report), indent=2)


def _fmt_num(value: Any, decimals: int = 4) -> str:
    """Format a scalar number safely, returning ``'N/A'`` for ``None``."""
    if value is None:
        return "N/A"
    return f"{float(value):.{decimals}f}"


def generate_qc_text_report(report: dict[str, Any]) -> str:
    """Format a structured QC report into a readable plain-text summary."""
    info = report["input_characteristics"]
    calc = report["calculated_metrics"]

    lines = [
        "AURA-Research Quantitative ASL QC Report",
        "========================================",
        f"Notice        : {report['disclaimer']}",
        f"Source        : {info['source_label']} (synthetic={info['is_synthetic']})",
        f"Input shape   : {tuple(info['shape'])} ({info['ndim']}D, dtype={info['dtype']}, masked={info['masked']})",
        "",
        "Successfully Calculated Metrics",
        "-------------------------------",
    ]

    if "intensity_metrics" in calc:
        im = calc["intensity_metrics"]
        lines.append(
            f"- Intensity ({im['basis']}): "
            f"mean={_fmt_num(im['mean']['value'])}, "
            f"std={_fmt_num(im['std']['value'])}, "
            f"min={_fmt_num(im['min_max']['min'])}, "
            f"max={_fmt_num(im['min_max']['max'])}, "
            f"range={_fmt_num(im['range']['value'])}, "
            f"nonfinite={im['nonfinite_voxel_count']['total_nonfinite_count']}, "
            f"zero_frac={_fmt_num(im['zero_voxel_fraction']['fraction'])}"
        )

    if "temporal_metrics" in calc:
        tm = calc["temporal_metrics"]
        lines.append(
            f"- Temporal (axis=-1): "
            f"mean_tSNR={_fmt_num(tm['temporal_snr']['summary']['mean'])}, "
            f"median_tSNR={_fmt_num(tm['temporal_snr']['summary']['median'])}, "
            f"mean_CV={_fmt_num(tm['coefficient_of_variation']['summary']['mean'])}, "
            f"vol_mean_std={_fmt_num(tm['volume_intensity_variability']['std_of_volume_means'])}"
        )

    if "asl_metrics" in calc:
        am = calc["asl_metrics"]
        md = am["mean_asl_difference"]
        st = am["pairwise_signal_stability"]
        lines.append(
            f"- ASL Paired ({md['sign_convention']}, pairs={md['num_pairs']}): "
            f"mean_diff={_fmt_num(md['summary']['mean'])}, "
            f"std_diff_map_mean={_fmt_num(am['asl_difference_variability']['summary']['mean'])}, "
            f"cross_pair_CV={_fmt_num(st['cv_across_pairs'])}"
        )

    if "m0_summary" in calc:
        m0 = calc["m0_summary"]
        lines.append(
            f"- M0 Summary ({m0['source']}, vols={m0['num_m0_volumes']}): "
            f"mean={_fmt_num(m0['mean'])}, std={_fmt_num(m0['std'])}, "
            f"min={_fmt_num(m0['min'])}, max={_fmt_num(m0['max'])}"
        )

    if "motion_indicators" in calc:
        mi = calc["motion_indicators"]["temporal_intensity_changes"]
        lines.append(
            f"- Motion-Sensitive Indicators (NOT displacement): "
            f"mean_abs_vol_change={_fmt_num(mi['volume_mean_changes']['mean_abs_change'])}, "
            f"overall_mean_RMSE={_fmt_num(mi['volume_difference_summary']['overall_mean_rmse'])}"
        )

    lines.append("")
    lines.append("Metrics Requiring Additional Information")
    lines.append("----------------------------------------")
    if report["metrics_requiring_additional_info"]:
        for key, reason in report["metrics_requiring_additional_info"].items():
            lines.append(f"- {key}: {reason}")
    else:
        lines.append("(none)")

    lines.append("")
    lines.append("Unavailable Metrics")
    lines.append("-------------------")
    if report["unavailable_metrics"]:
        for key, reason in report["unavailable_metrics"].items():
            lines.append(f"- {key}: {reason}")
    else:
        lines.append("(none)")

    lines.append("")
    lines.append(f"Warnings ({len(report['warnings'])})")
    lines.append("--------")
    if report["warnings"]:
        for warning in report["warnings"]:
            lines.append(f"- {warning}")
    else:
        lines.append("(none)")

    lines.append("")
    lines.append("Scientific Limitations")
    lines.append("----------------------")
    for note in report["limitations"]:
        lines.append(f"- {note}")

    return "\n".join(lines)
