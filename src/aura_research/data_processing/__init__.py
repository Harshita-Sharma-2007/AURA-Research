"""Data ingestion, organization, NIfTI inspection, and ASL metadata utilities.

- Phase 2: NIfTI loading, inspection, synthetic phantom creation, affine
  conversion, and slice visualization in
  :mod:`aura_research.data_processing.nifti_inspection`.
- Phase 3: Extended NIfTI header analysis, ASL JSON/TSV metadata parsing in
  :mod:`aura_research.data_processing.asl_metadata`, and structural validation
  & reporting in :mod:`aura_research.data_processing.metadata_validation`.
"""

from aura_research.data_processing.asl_metadata import (
    ASL_PARAMETER_SCHEMA,
    BIDS_SPEC_VERSION,
    VALID_ACQUISITION_TYPES,
    VALID_ASL_CONTEXT_TYPES,
    VALID_LABELING_TYPES,
    VALID_M0_TYPES,
    build_normalized_metadata_summary,
    build_synthetic_asl_examples,
    extract_asl_fields,
    find_missing_fields,
    find_unexpected_types,
    load_json_metadata,
    read_asl_context,
    validate_json_object,
)
from aura_research.data_processing.metadata_validation import (
    check_bids_file_pairing,
    generate_json_report,
    generate_text_report,
    validate_asl_context,
    validate_asl_metadata,
)
from aura_research.data_processing.nifti_inspection import (
    create_synthetic_nifti_volume,
    extract_image_data,
    format_nifti_header_report,
    format_nifti_summary,
    get_nifti_summary,
    get_orthogonal_slices,
    inspect_nifti_header,
    load_nifti,
    plot_orthogonal_views,
    plot_slice_grid,
    save_nifti,
    voxel_to_world,
)

__all__ = [
    "ASL_PARAMETER_SCHEMA",
    "BIDS_SPEC_VERSION",
    "VALID_ACQUISITION_TYPES",
    "VALID_ASL_CONTEXT_TYPES",
    "VALID_LABELING_TYPES",
    "VALID_M0_TYPES",
    "build_normalized_metadata_summary",
    "build_synthetic_asl_examples",
    "check_bids_file_pairing",
    "create_synthetic_nifti_volume",
    "extract_asl_fields",
    "extract_image_data",
    "find_missing_fields",
    "find_unexpected_types",
    "format_nifti_header_report",
    "format_nifti_summary",
    "generate_json_report",
    "generate_text_report",
    "get_nifti_summary",
    "get_orthogonal_slices",
    "inspect_nifti_header",
    "load_json_metadata",
    "load_nifti",
    "plot_orthogonal_views",
    "plot_slice_grid",
    "read_asl_context",
    "save_nifti",
    "validate_asl_context",
    "validate_asl_metadata",
    "validate_json_object",
    "voxel_to_world",
]
