"""Data ingestion, organization, and NIfTI inspection utilities.

Phase 2 implements beginner-friendly NIfTI loading, metadata inspection,
synthetic demonstration volume creation, affine coordinate conversion, and
slice visualization helpers in :mod:`aura_research.data_processing.nifti_inspection`.
"""

from aura_research.data_processing.nifti_inspection import (
    create_synthetic_nifti_volume,
    extract_image_data,
    format_nifti_summary,
    get_nifti_summary,
    get_orthogonal_slices,
    load_nifti,
    plot_orthogonal_views,
    plot_slice_grid,
    save_nifti,
    voxel_to_world,
)

__all__ = [
    "create_synthetic_nifti_volume",
    "extract_image_data",
    "format_nifti_summary",
    "get_nifti_summary",
    "get_orthogonal_slices",
    "load_nifti",
    "plot_orthogonal_views",
    "plot_slice_grid",
    "save_nifti",
    "voxel_to_world",
]
