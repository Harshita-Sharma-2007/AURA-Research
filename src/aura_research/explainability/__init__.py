"""Phase 6 explainable AI foundations (interpretation metadata only).

No SHAP values, LIME scores, permutation importances, predictions, or trained
model explanations are implemented yet because no real labelled ASL MRI dataset
or trained ML model exists in AURA-Research.
"""

from aura_research.explainability.feature_interpretation import (
    FEATURE_INTERPRETATION_VERSION,
    FEATURE_INTERPRETATIONS,
    INTERPRETATION_DISCLAIMER,
    get_feature_interpretation,
    get_interpretation_summary,
    list_features_by_group,
    validate_interpretation_coverage,
)

__all__ = [
    "FEATURE_INTERPRETATION_VERSION",
    "FEATURE_INTERPRETATIONS",
    "INTERPRETATION_DISCLAIMER",
    "get_feature_interpretation",
    "get_interpretation_summary",
    "list_features_by_group",
    "validate_interpretation_coverage",
]
