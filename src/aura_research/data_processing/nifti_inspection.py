"""Beginner-friendly utilities for inspecting and visualizing NIfTI MRI files.

Phase 2 scope:
- Loading and validating NIfTI (.nii / .nii.gz) images using NiBabel.
- Extracting image arrays, headers, dimensions, voxel spacing, orientation,
  affine matrices, and basic intensity summary statistics.
- Generating strictly synthetic 3D geometric demonstration volumes (NOT real
  patient MRI scans) for safe local learning and automated testing.
- Converting voxel coordinates to world coordinates.
- Creating reusable orthogonal-view and multi-slice Matplotlib figures.

This module does NOT perform machine learning, QC scoring, artifact detection,
AI agent reasoning, or medical diagnosis.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.figure import Figure
from nibabel.affines import apply_affine
from nibabel.filebasedimages import ImageFileError

VALID_NIFTI_SUFFIXES = (".nii", ".nii.gz")
AXIS_VIEW_NAMES = {0: "Sagittal (axis 0)", 1: "Coronal (axis 1)", 2: "Axial (axis 2)"}
SYNTHETIC_HEADER_DESCRIPTION = b"SYNTHETIC DEMO VOLUME - NOT REAL MRI DATA"
NIFTI_XFORM_CODES = {
    0: "unknown",
    1: "scanner_anat",
    2: "aligned_anat",
    3: "talairach",
    4: "mni_152",
}


def _validate_nifti_path(file_path: str | Path, must_exist: bool) -> Path:
    """Validate a NIfTI file path and return it as a ``Path`` object."""
    if not isinstance(file_path, (str, Path)):
        raise TypeError(
            f"Expected a file path (str or pathlib.Path), got {type(file_path).__name__}."
        )

    raw = str(file_path).strip()
    if not raw:
        raise ValueError("File path cannot be empty.")

    path = Path(raw)
    name_lower = path.name.lower()
    if not name_lower.endswith(VALID_NIFTI_SUFFIXES):
        raise ValueError(
            f"Expected a NIfTI file ending in .nii or .nii.gz, got '{path.name}'."
        )

    if must_exist:
        if not path.exists():
            raise FileNotFoundError(f"NIfTI file not found: {path}")
        if not path.is_file():
            raise ValueError(f"Expected a file path, not a directory: {path}")

    return path


def _validate_nifti_image(img: Any) -> nib.Nifti1Image | nib.Nifti2Image:
    """Ensure the provided object is a NiBabel NIfTI image."""
    if not isinstance(img, (nib.Nifti1Image, nib.Nifti2Image)):
        raise TypeError(
            f"Expected a NiBabel NIfTI image (Nifti1Image or Nifti2Image), "
            f"got {type(img).__name__}."
        )
    return img


def load_nifti(file_path: str | Path) -> nib.Nifti1Image | nib.Nifti2Image:
    """Load a NIfTI file (``.nii`` or ``.nii.gz``) using NiBabel.

    Parameters
    ----------
    file_path:
        Path to an existing ``.nii`` or ``.nii.gz`` file.

    Returns
    -------
    nibabel.Nifti1Image | nibabel.Nifti2Image
        The loaded NiBabel image object (header, affine, and lazy data proxy).

    Raises
    ------
    TypeError
        If ``file_path`` is not a ``str`` or ``pathlib.Path``.
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the path is empty, is a directory, does not have a NIfTI extension,
        or does not contain a valid NIfTI image.
    """
    path = _validate_nifti_path(file_path, must_exist=True)
    try:
        img = nib.load(str(path))
    except (ImageFileError, OSError, ValueError) as exc:
        raise ValueError(f"Failed to load NIfTI image from '{path}': {exc}") from exc

    if not isinstance(img, (nib.Nifti1Image, nib.Nifti2Image)):
        raise ValueError(
            f"Loaded file '{path}' is not a NIfTI image (got {type(img).__name__})."
        )
    return img


def extract_image_data(
    img: nib.Nifti1Image | nib.Nifti2Image,
    dtype: np.dtype | type | None = None,
) -> np.ndarray:
    """Extract the numerical image array from a NiBabel NIfTI image.

    Uses ``img.get_fdata()``, which returns floating-point values with any
    NIfTI header intensity scaling (slope/intercept) applied.

    Parameters
    ----------
    img:
        Loaded NiBabel NIfTI image.
    dtype:
        Optional NumPy dtype to cast the returned array to (for example,
        ``np.float32``).

    Returns
    -------
    numpy.ndarray
        Image voxel intensities as a NumPy array.
    """
    validated_img = _validate_nifti_image(img)
    data = np.asarray(validated_img.get_fdata())
    if dtype is not None:
        data = data.astype(dtype, copy=False)
    return data


def get_nifti_summary(img: nib.Nifti1Image | nib.Nifti2Image) -> dict[str, Any]:
    """Return a structured summary of key NIfTI metadata and voxel statistics.

    Parameters
    ----------
    img:
        Loaded NiBabel NIfTI image.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - ``shape``: Tuple of array dimensions, e.g. ``(64, 64, 48)``.
        - ``ndim``: Number of array dimensions (e.g. ``3`` for a 3D volume).
        - ``dtype``: On-disk image data type stored in the NIfTI header.
        - ``voxel_spacing``: Physical voxel size along each axis (zooms).
        - ``spatial_units``: Spatial unit label from the header (e.g. ``"mm"``).
        - ``affine``: Copy of the 4x4 affine transformation matrix.
        - ``orientation``: 3-letter axis orientation codes from ``aff2axcodes``.
        - ``min_value``: Minimum voxel intensity.
        - ``max_value``: Maximum voxel intensity.
        - ``mean_value``: Mean voxel intensity.
    """
    validated_img = _validate_nifti_image(img)
    data = extract_image_data(validated_img)
    header = validated_img.header
    spatial_units, _ = header.get_xyzt_units()
    affine = np.array(validated_img.affine, dtype=np.float64, copy=True)

    return {
        "shape": tuple(int(dim) for dim in data.shape),
        "ndim": int(data.ndim),
        "dtype": str(validated_img.get_data_dtype()),
        "voxel_spacing": tuple(float(z) for z in header.get_zooms()),
        "spatial_units": str(spatial_units),
        "affine": affine,
        "orientation": tuple(str(code) for code in nib.aff2axcodes(affine)),
        "min_value": float(np.min(data)),
        "max_value": float(np.max(data)),
        "mean_value": float(np.mean(data)),
    }


def format_nifti_summary(summary: dict[str, Any]) -> str:
    """Format a summary dictionary from :func:`get_nifti_summary` for display."""
    units = summary.get("spatial_units") or "unknown"
    spacing_str = ", ".join(f"{val:.3f}" for val in summary["voxel_spacing"])
    orientation_str = "".join(summary["orientation"])
    affine_str = np.array2string(summary["affine"], precision=3, suppress_small=True)

    return (
        "NIfTI Image Summary\n"
        "-------------------\n"
        f"Image shape      : {summary['shape']} (voxels per axis)\n"
        f"Dimensions (ndim): {summary['ndim']}D\n"
        f"Stored dtype     : {summary['dtype']}\n"
        f"Voxel spacing    : ({spacing_str}) [{units}]\n"
        f"Axis orientation : {orientation_str} (from affine)\n"
        f"Min intensity    : {summary['min_value']:.4f}\n"
        f"Max intensity    : {summary['max_value']:.4f}\n"
        f"Mean intensity   : {summary['mean_value']:.4f}\n"
        f"Affine matrix    :\n{affine_str}"
    )


def _clean_header_float(value: Any) -> float | None:
    """Convert a NIfTI header scalar to float, returning ``None`` for NaN/missing."""
    if value is None:
        return None
    val = float(value)
    return None if math.isnan(val) else val


def inspect_nifti_header(img: nib.Nifti1Image | nib.Nifti2Image) -> dict[str, Any]:
    """Inspect detailed NIfTI header fields, reusing :func:`get_nifti_summary`.

    Adds header-level metadata relevant to MRI data provenance and geometry
    without duplicating Phase 2 extraction logic:
    - ``temporal_units`` (e.g. ``"sec"``, ``"msec"``, ``"unknown"``)
    - ``qform_code`` and ``qform_code_name``
    - ``sform_code`` and ``sform_code_name``
    - ``scl_slope`` and ``scl_inter`` (intensity scaling; ``None`` if unset/NaN)
    - ``description`` (decoded ``descrip`` header string)
    """
    validated_img = _validate_nifti_image(img)
    base_summary = get_nifti_summary(validated_img)
    header = validated_img.header

    spatial_units, temporal_units = header.get_xyzt_units()
    _, qform_code = header.get_qform(coded=True)
    _, sform_code = header.get_sform(coded=True)
    q_code = int(qform_code)
    s_code = int(sform_code)

    raw_descrip = header["descrip"]
    if isinstance(raw_descrip, np.ndarray) or hasattr(raw_descrip, "tobytes"):
        description = (
            raw_descrip.tobytes().decode("ascii", errors="ignore").strip("\x00 ").strip()
        )
    else:
        description = str(raw_descrip).strip()

    return {
        "shape": base_summary["shape"],
        "ndim": base_summary["ndim"],
        "dtype": base_summary["dtype"],
        "voxel_spacing": base_summary["voxel_spacing"],
        "spatial_units": str(spatial_units),
        "temporal_units": str(temporal_units),
        "orientation": base_summary["orientation"],
        "affine": base_summary["affine"],
        "qform_code": q_code,
        "qform_code_name": NIFTI_XFORM_CODES.get(q_code, f"code_{q_code}"),
        "sform_code": s_code,
        "sform_code_name": NIFTI_XFORM_CODES.get(s_code, f"code_{s_code}"),
        "scl_slope": _clean_header_float(header.get("scl_slope")),
        "scl_inter": _clean_header_float(header.get("scl_inter")),
        "description": description,
    }


def format_nifti_header_report(header_info: dict[str, Any]) -> str:
    """Format the output of :func:`inspect_nifti_header` as readable text."""
    spacing_str = ", ".join(f"{val:.3f}" for val in header_info["voxel_spacing"])
    orientation_str = "".join(header_info["orientation"])
    affine_str = np.array2string(header_info["affine"], precision=3, suppress_small=True)
    slope = "unset" if header_info["scl_slope"] is None else f"{header_info['scl_slope']:.6g}"
    inter = "unset" if header_info["scl_inter"] is None else f"{header_info['scl_inter']:.6g}"

    return (
        "NIfTI Header Analysis\n"
        "---------------------\n"
        f"Image shape      : {header_info['shape']} ({header_info['ndim']}D)\n"
        f"Voxel spacing    : ({spacing_str})\n"
        f"Stored dtype     : {header_info['dtype']}\n"
        f"Spatial units    : {header_info['spatial_units'] or 'unknown'}\n"
        f"Temporal units   : {header_info['temporal_units'] or 'unknown'}\n"
        f"Axis orientation : {orientation_str}\n"
        f"qform code       : {header_info['qform_code']} ({header_info['qform_code_name']})\n"
        f"sform code       : {header_info['sform_code']} ({header_info['sform_code_name']})\n"
        f"Scaling (slope)  : {slope}\n"
        f"Scaling (inter)  : {inter}\n"
        f"Description      : {header_info['description'] or '(empty)'}\n"
        f"Affine matrix    :\n{affine_str}"
    )


def voxel_to_world(
    voxel_coords: Sequence[float] | np.ndarray,
    affine: np.ndarray,
) -> np.ndarray:
    """Convert a 3D voxel index ``(i, j, k)`` to world coordinates ``(x, y, z)``.

    Uses the homogeneous affine relationship::

        [x, y, z, 1]^T = affine @ [i, j, k, 1]^T

    Parameters
    ----------
    voxel_coords:
        A 3-element sequence or 1D array representing ``(i, j, k)``.
    affine:
        A 4x4 affine transformation matrix.

    Returns
    -------
    numpy.ndarray
        A 1D float64 array of length 3 containing ``(x, y, z)`` world coordinates.
    """
    coords = np.asarray(voxel_coords, dtype=np.float64)
    if coords.shape != (3,):
        raise ValueError(
            f"voxel_coords must be a 3-element vector (i, j, k), got shape {coords.shape}."
        )

    matrix = np.asarray(affine, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(
            f"affine must be a 4x4 matrix, got shape {matrix.shape}."
        )

    return np.asarray(apply_affine(matrix, coords), dtype=np.float64)


def create_synthetic_nifti_volume(
    shape: tuple[int, int, int] = (64, 64, 48),
    voxel_spacing: tuple[float, float, float] = (2.0, 2.0, 2.5),
    origin: tuple[float, float, float] = (-64.0, -64.0, -60.0),
    seed: int = 42,
) -> nib.Nifti1Image:
    """Create a small **synthetic** 3D geometric phantom as a NIfTI image.

    .. warning::
       This generates artificial geometric shapes with mild Gaussian noise for
       software testing and learning purposes only. It is **NOT** a real MRI
       scan and must **NOT** be represented as patient or clinical data.

    The phantom includes:
    - An outer ellipsoid (abstract foreground volume),
    - An inner ellipsoid with higher intensity,
    - An asymmetric off-center sphere so Left/Right, Anterior/Posterior, and
      Superior/Inferior orientation changes are visually obvious,
    - Mild deterministic Gaussian noise.

    Parameters
    ----------
    shape:
        Volume size ``(nx, ny, nz)`` in voxels. Each dimension must be positive.
    voxel_spacing:
        Physical voxel dimensions ``(dx, dy, dz)`` in millimetres.
    origin:
        World-space coordinate ``(x0, y0, z0)`` assigned to voxel ``(0, 0, 0)``.
    seed:
        Random seed for reproducible synthetic noise.

    Returns
    -------
    nibabel.Nifti1Image
        In-memory synthetic NIfTI image (``float32``) with spatial units in ``mm``.
    """
    if len(shape) != 3 or any(int(dim) <= 0 or dim != int(dim) for dim in shape):
        raise ValueError(f"shape must contain 3 positive integers, got {shape}.")
    if len(voxel_spacing) != 3 or any(float(s) <= 0 for s in voxel_spacing):
        raise ValueError(
            f"voxel_spacing must contain 3 positive numbers, got {voxel_spacing}."
        )
    if len(origin) != 3:
        raise ValueError(f"origin must contain 3 numbers, got {origin}.")

    nx, ny, nz = (int(dim) for dim in shape)
    dx, dy, dz = (float(s) for s in voxel_spacing)
    x0, y0, z0 = (float(o) for o in origin)

    # Normalized coordinate grid in [-1, 1] along each axis
    xs = np.linspace(-1.0, 1.0, nx, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, ny, dtype=np.float32)
    zs = np.linspace(-1.0, 1.0, nz, dtype=np.float32)
    grid_x, grid_y, grid_z = np.meshgrid(xs, ys, zs, indexing="ij")

    volume = np.zeros((nx, ny, nz), dtype=np.float32)

    # Outer ellipsoid
    outer = (grid_x / 0.72) ** 2 + (grid_y / 0.80) ** 2 + (grid_z / 0.70) ** 2 <= 1.0
    volume[outer] = 45.0

    # Inner ellipsoid
    inner = (grid_x / 0.45) ** 2 + (grid_y / 0.50) ** 2 + (grid_z / 0.42) ** 2 <= 1.0
    volume[inner] = 85.0

    # Asymmetric off-center marker sphere (makes orientation unmistakable)
    marker = (
        (grid_x - 0.25) ** 2 + (grid_y - 0.22) ** 2 + (grid_z - 0.18) ** 2 <= 0.16**2
    )
    volume[marker] = 130.0

    # Mild deterministic noise for realistic floating-point intensity spread
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=1.5, size=(nx, ny, nz)).astype(np.float32)
    volume = np.clip(volume + noise, a_min=0.0, a_max=None)

    affine = np.array(
        [
            [dx, 0.0, 0.0, x0],
            [0.0, dy, 0.0, y0],
            [0.0, 0.0, dz, z0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    img = nib.Nifti1Image(volume, affine)
    img.header.set_zooms((dx, dy, dz))
    img.header.set_xyzt_units("mm")
    img.header["descrip"] = SYNTHETIC_HEADER_DESCRIPTION
    return img


def save_nifti(
    img: nib.Nifti1Image | nib.Nifti2Image,
    output_path: str | Path,
) -> Path:
    """Save a NiBabel NIfTI image to disk as ``.nii`` or ``.nii.gz``.

    Parent directories are created automatically if they do not exist.
    """
    validated_img = _validate_nifti_image(img)
    path = _validate_nifti_path(output_path, must_exist=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(validated_img, str(path))
    return path


def get_orthogonal_slices(
    data: np.ndarray,
    indices: tuple[int, int, int] | None = None,
) -> dict[str, tuple[int, np.ndarray]]:
    """Extract sagittal, coronal, and axial 2D slices from a 3D volume.

    Parameters
    ----------
    data:
        3D NumPy array representing a volume with axes ``(x, y, z)``.
    indices:
        Optional ``(x_idx, y_idx, z_idx)`` slice indices. Defaults to the
        center slice along each axis.

    Returns
    -------
    dict[str, tuple[int, numpy.ndarray]]
        Mapping of ``"sagittal"``, ``"coronal"``, and ``"axial"`` to
        ``(slice_index, slice_2d)``.
    """
    arr = np.asarray(data)
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D volume array, got {arr.ndim}D array.")

    if indices is None:
        idx_x, idx_y, idx_z = (dim // 2 for dim in arr.shape)
    else:
        if len(indices) != 3:
            raise ValueError(f"indices must contain 3 integers, got {indices}.")
        idx_x, idx_y, idx_z = (int(i) for i in indices)

    for axis, idx in enumerate((idx_x, idx_y, idx_z)):
        if idx < 0 or idx >= arr.shape[axis]:
            raise IndexError(
                f"Slice index {idx} is out of bounds for axis {axis} "
                f"with size {arr.shape[axis]}."
            )

    return {
        "sagittal": (idx_x, arr[idx_x, :, :]),
        "coronal": (idx_y, arr[:, idx_y, :]),
        "axial": (idx_z, arr[:, :, idx_z]),
    }


def plot_orthogonal_views(
    data: np.ndarray,
    indices: tuple[int, int, int] | None = None,
    title: str = "Synthetic 3D Volume — Orthogonal Views (Not Real MRI)",
    cmap: str = "gray",
) -> Figure:
    """Plot Axial, Coronal, and Sagittal 2D slices side by side.

    Returns the Matplotlib ``Figure`` without calling ``plt.show()`` so it can
    be used cleanly in notebooks, scripts, and automated tests.
    """
    slices = get_orthogonal_slices(data, indices=indices)
    vmin = float(np.min(data))
    vmax = float(np.max(data))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)

    view_specs = [
        ("axial", "Axis 0 (x)", "Axis 1 (y)"),
        ("coronal", "Axis 0 (x)", "Axis 2 (z)"),
        ("sagittal", "Axis 1 (y)", "Axis 2 (z)"),
    ]

    im = None
    for ax, (view_name, xlabel, ylabel) in zip(axes, view_specs):
        slice_idx, slice_2d = slices[view_name]
        # Transpose so the first listed axis runs horizontally (with origin="lower").
        im = ax.imshow(
            slice_2d.T,
            cmap=cmap,
            origin="lower",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(f"{view_name.capitalize()} view (slice {slice_idx})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    if im is not None:
        cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
        cbar.set_label("Voxel Intensity (a.u.)")

    return fig


def plot_slice_grid(
    data: np.ndarray,
    axis: int = 2,
    slice_indices: Sequence[int] | None = None,
    ncols: int = 4,
    title: str | None = None,
    cmap: str = "gray",
) -> Figure:
    """Plot multiple 2D slices along one axis of a 3D volume in a grid.

    Parameters
    ----------
    data:
        3D NumPy array.
    axis:
        Axis to slice along: ``0`` (Sagittal), ``1`` (Coronal), or ``2`` (Axial).
    slice_indices:
        Optional sequence of slice indices to display. Defaults to 8 evenly
        spaced slices across the selected axis.
    ncols:
        Number of columns in the subplot grid.
    title:
        Optional overall figure title.
    cmap:
        Matplotlib colormap name.
    """
    arr = np.asarray(data)
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D volume array, got {arr.ndim}D array.")
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1, or 2, got {axis}.")
    if ncols <= 0:
        raise ValueError(f"ncols must be a positive integer, got {ncols}.")

    dim_size = arr.shape[axis]
    if slice_indices is None:
        count = min(8, dim_size)
        indices_list = np.linspace(0, dim_size - 1, count, dtype=int).tolist()
    else:
        indices_list = [int(i) for i in slice_indices]
        if not indices_list:
            raise ValueError("slice_indices cannot be empty.")

    for idx in indices_list:
        if idx < 0 or idx >= dim_size:
            raise IndexError(
                f"Slice index {idx} is out of bounds for axis {axis} "
                f"with size {dim_size}."
            )

    nrows = math.ceil(len(indices_list) / ncols)
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.4 * ncols, 3.2 * nrows),
        constrained_layout=True,
    )
    axes_flat = np.atleast_1d(axes).ravel()

    im = None
    for ax, idx in zip(axes_flat, indices_list):
        if axis == 0:
            slice_2d = arr[idx, :, :]
        elif axis == 1:
            slice_2d = arr[:, idx, :]
        else:
            slice_2d = arr[:, :, idx]

        im = ax.imshow(slice_2d.T, cmap=cmap, origin="lower", vmin=vmin, vmax=vmax)
        ax.set_title(f"Slice {idx}")
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes_flat[len(indices_list) :]:
        ax.axis("off")

    default_title = (
        f"Synthetic 3D Volume — Multiple Slices: {AXIS_VIEW_NAMES[axis]} (Not Real MRI)"
    )
    fig.suptitle(title or default_title, fontsize=13, fontweight="bold")
    if im is not None:
        cbar = fig.colorbar(im, ax=axes_flat[: len(indices_list)], shrink=0.8, pad=0.02)
        cbar.set_label("Voxel Intensity (a.u.)")

    return fig
