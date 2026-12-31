"""Phase 5A QC feature extraction infrastructure (no ML training).

Converts Phase 4 descriptive QC reports into a consistent, versioned feature
structure and deterministic CSV tables without introducing extra dependencies.
"""

from aura_research.features.qc_feature_table import (
    FEATURE_EXTRACTION_VERSION,
    FEATURE_NAMES,
    FEATURE_SCHEMA,
    PROVENANCE_COLUMNS,
    build_feature_table,
    export_feature_table_csv,
    extract_qc_features,
    extract_qc_features_from_data,
    feature_record_to_row,
    get_feature_table_columns,
)

__all__ = [
    "FEATURE_EXTRACTION_VERSION",
    "FEATURE_NAMES",
    "FEATURE_SCHEMA",
    "PROVENANCE_COLUMNS",
    "build_feature_table",
    "export_feature_table_csv",
    "extract_qc_features",
    "extract_qc_features_from_data",
    "feature_record_to_row",
    "get_feature_table_columns",
]
