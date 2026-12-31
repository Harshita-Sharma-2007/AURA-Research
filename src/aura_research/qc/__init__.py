"""Phase 4 foundational quantitative quality-control (QC) metrics for ASL MRI.

Provides descriptive, modular, non-mutating indicators only:
- Intensity metrics (:mod:`aura_research.qc.intensity_metrics`)
- Temporal metrics (:mod:`aura_research.qc.temporal_metrics`)
- ASL-specific paired metrics & synthetic 4D generator (:mod:`aura_research.qc.asl_metrics`)
- Motion-sensitive intensity indicators (:mod:`aura_research.qc.motion_indicators`)
- Structured JSON and text QC reporting (:mod:`aura_research.qc.qc_reporting`)

No clinical pass/fail thresholds, ML models, AI agents, or diagnosis tools are
implemented in this phase.
"""

from aura_research.qc.asl_metrics import (
    DIFFERENCE_SIGN_CONVENTION,
    calculate_asl_difference_variability,
    calculate_m0_summary,
    calculate_mean_asl_difference,
    calculate_pairwise_difference,
    calculate_pairwise_signal_stability,
    create_synthetic_4d_asl_dataset,
    extract_control_label_pairs,
    identify_control_volumes,
    identify_label_volumes,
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
    calculate_temporal_intensity_changes,
    calculate_volume_difference_summary,
    calculate_volume_mean_changes,
    calculate_volume_variability,
)
from aura_research.qc.qc_reporting import (
    build_qc_report,
    generate_qc_json_report,
    generate_qc_text_report,
)
from aura_research.qc.temporal_metrics import (
    calculate_coefficient_of_variation,
    calculate_temporal_mean,
    calculate_temporal_snr,
    calculate_temporal_std,
    calculate_volume_intensity_variability,
    calculate_volume_mean_intensities,
)

__all__ = [
    "DIFFERENCE_SIGN_CONVENTION",
    "build_qc_report",
    "calculate_asl_difference_variability",
    "calculate_coefficient_of_variation",
    "calculate_intensity_histogram",
    "calculate_intensity_range",
    "calculate_m0_summary",
    "calculate_mean_asl_difference",
    "calculate_mean_intensity",
    "calculate_min_max_intensity",
    "calculate_nonfinite_voxel_count",
    "calculate_nonzero_voxel_fraction",
    "calculate_pairwise_difference",
    "calculate_pairwise_signal_stability",
    "calculate_std_intensity",
    "calculate_temporal_intensity_changes",
    "calculate_temporal_mean",
    "calculate_temporal_snr",
    "calculate_temporal_std",
    "calculate_volume_difference_summary",
    "calculate_volume_intensity_variability",
    "calculate_volume_mean_changes",
    "calculate_volume_mean_intensities",
    "calculate_volume_variability",
    "calculate_zero_voxel_fraction",
    "create_synthetic_4d_asl_dataset",
    "extract_control_label_pairs",
    "generate_qc_json_report",
    "generate_qc_text_report",
    "identify_control_volumes",
    "identify_label_volumes",
]
