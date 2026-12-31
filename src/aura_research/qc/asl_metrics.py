"""Descriptive ASL-specific QC metrics built on Phase 3 ASL context information.

Sign convention:
- Paired difference images are computed as ``control - label``.
- This is an explicitly documented demonstration convention matching standard
  positive-perfusion notation in BIDS ASL. Downstream pipelines may apply
  alternative scaling or ordering conventions.

Scientific rules:
- ``control`` and ``label`` volumes are always identified from ASL context
  labels (never assuming alternating ordering).
- ``m0scan``, ``cbf``, and ``deltam`` volumes are explicitly excluded from
  control-label pairing.
- Caller image arrays are never mutated.
- Synthetic 4D ASL data created by :func:`create_synthetic_4d_asl_dataset` is
  strictly artificial demonstration data and NOT real patient MRI.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import nibabel as nib
import numpy as np

from aura_research.data_processing.asl_metadata import (
    VALID_ASL_CONTEXT_TYPES,
    build_synthetic_asl_examples,
)
from aura_research.qc.intensity_metrics import (
    _validate_array,
    _validate_mask,
    calculate_mean_intensity,
    calculate_min_max_intensity,
    calculate_nonfinite_voxel_count,
    calculate_std_intensity,
)
from aura_research.qc.temporal_metrics import (
    _compute_temporal_stats,
    _prepare_4d_float,
    _summarize_3d_map,
)

DIFFERENCE_SIGN_CONVENTION = "control - label"
SYNTHETIC_4D_DESCRIPTION = b"SYNTHETIC 4D ASL DEMO - NOT REAL MRI DATA"


def _extract_volume_types(context: Any) -> list[str]:
    """Normalize ASL context input from either a Phase 3 dict or a sequence of labels."""
    if context is None:
        raise ValueError("ASL context information is required and cannot be None.")

    if isinstance(context, dict):
        if "has_volume_type_column" in context and not context["has_volume_type_column"]:
            raise ValueError("ASL context dictionary is missing the 'volume_type' column.")
        if "volume_types" not in context:
            raise ValueError("ASL context dictionary must contain a 'volume_types' key.")
        raw_labels = context["volume_types"]
    elif isinstance(context, (list, tuple)):
        raw_labels = context
    else:
        raise TypeError(
            f"Expected ASL context dict or sequence of volume_type strings, "
            f"got {type(context).__name__}."
        )

    labels = [str(item).strip() for item in raw_labels]
    if not labels:
        raise ValueError("ASL context volume_types list cannot be empty.")
    return labels


def identify_control_volumes(context: Any) -> list[int]:
    """Return 0-based volume indices labelled ``"control"`` in ASL context."""
    labels = _extract_volume_types(context)
    return [idx for idx, label in enumerate(labels) if label == "control"]


def identify_label_volumes(context: Any) -> list[int]:
    """Return 0-based volume indices labelled ``"label"`` in ASL context."""
    labels = _extract_volume_types(context)
    return [idx for idx, label in enumerate(labels) if label == "label"]


def extract_control_label_pairs(
    data: Any,
    context: Any,
) -> dict[str, Any]:
    """Match ``control`` and ``label`` volumes in acquisition order from context labels.

    Validates that ``data`` is 4D and that ``len(volume_types) == data.shape[-1]``.
    Volumes labelled ``m0scan``, ``cbf``, ``deltam``, or unrecognized strings are
    never treated as control-label pairs.
    """
    arr = _validate_array(data, allowed_ndims=(4,))
    labels = _extract_volume_types(context)

    if len(labels) != arr.shape[-1]:
        raise ValueError(
            f"ASL context length ({len(labels)}) does not match 4D image volume "
            f"count ({arr.shape[-1]})."
        )

    control_indices = identify_control_volumes(labels)
    label_indices = identify_label_volumes(labels)
    pair_count = min(len(control_indices), len(label_indices))

    pairs = [
        (control_indices[i], label_indices[i]) for i in range(pair_count)
    ]
    unmatched_controls = control_indices[pair_count:]
    unmatched_labels = label_indices[pair_count:]
    non_pair_indices = [
        idx
        for idx, label in enumerate(labels)
        if label not in ("control", "label")
    ]
    ignored_labels = {
        idx: labels[idx] for idx in non_pair_indices
    }
    unknown_labels = sorted(
        {label for label in labels if label not in VALID_ASL_CONTEXT_TYPES}
    )

    return {
        "num_volumes": int(arr.shape[-1]),
        "num_pairs": pair_count,
        "pairs": pairs,
        "control_indices": control_indices,
        "label_indices": label_indices,
        "unmatched_control_indices": unmatched_controls,
        "unmatched_label_indices": unmatched_labels,
        "ignored_non_pair_volumes": ignored_labels,
        "unknown_labels": unknown_labels,
        "sign_convention": DIFFERENCE_SIGN_CONVENTION,
    }


def calculate_pairwise_difference(
    data: Any,
    context: Any,
    mask: Any | None = None,
) -> dict[str, Any]:
    """Compute ``control - label`` difference volumes for each matched pair."""
    working = _prepare_4d_float(data)
    pair_info = extract_control_label_pairs(working, context)

    if pair_info["num_pairs"] == 0:
        raise ValueError(
            "No matched control-label pairs found in ASL context; "
            "cannot compute pairwise differences."
        )

    bool_mask = _validate_mask(mask, working.shape[:3]) if mask is not None else None
    diff_volumes: list[np.ndarray] = []
    pair_summaries: list[dict[str, Any]] = []

    for ctrl_idx, lbl_idx in pair_info["pairs"]:
        diff = working[..., ctrl_idx] - working[..., lbl_idx]
        diff_volumes.append(diff)
        selected = diff[bool_mask] if bool_mask is not None else diff.ravel()
        finite_vals = selected[np.isfinite(selected)]
        pair_summaries.append(
            {
                "control_index": ctrl_idx,
                "label_index": lbl_idx,
                "mean_diff": float(np.mean(finite_vals)) if finite_vals.size > 0 else None,
                "std_diff": float(np.std(finite_vals, ddof=0)) if finite_vals.size > 0 else None,
                "finite_voxel_count": int(finite_vals.size),
                "nonfinite_voxel_count": int(selected.size - finite_vals.size),
            }
        )

    diff_4d = np.stack(diff_volumes, axis=-1)
    return {
        "metric": "pairwise_asl_difference",
        "sign_convention": DIFFERENCE_SIGN_CONVENTION,
        "num_pairs": pair_info["num_pairs"],
        "pairs": pair_info["pairs"],
        "unmatched_control_indices": pair_info["unmatched_control_indices"],
        "unmatched_label_indices": pair_info["unmatched_label_indices"],
        "ignored_non_pair_volumes": pair_info["ignored_non_pair_volumes"],
        "difference_map_4d": diff_4d,
        "pair_summaries": pair_summaries,
        "excludes_nonfinite": True,
        "masked": bool_mask is not None,
    }


def calculate_mean_asl_difference(
    data: Any,
    context: Any,
    mask: Any | None = None,
) -> dict[str, Any]:
    """Compute the voxel-wise mean ``control - label`` difference map across pairs."""
    pw = calculate_pairwise_difference(data, context, mask=mask)
    _, mean_map, _ = _compute_temporal_stats(pw["difference_map_4d"], ddof=0)

    return {
        "metric": "mean_asl_difference",
        "formula": "mean_p(control_p - label_p)",
        "sign_convention": DIFFERENCE_SIGN_CONVENTION,
        "num_pairs": pw["num_pairs"],
        "map": mean_map,
        "summary": _summarize_3d_map(mean_map, mask=mask),
        "excludes_nonfinite": True,
        "masked": pw["masked"],
        "note": (
            "Difference convention is 'control - label' for demonstration only; "
            "other pipelines may invert the sign or apply scaling."
        ),
    }


def calculate_asl_difference_variability(
    data: Any,
    context: Any,
    mask: Any | None = None,
    ddof: int = 1,
) -> dict[str, Any]:
    """Compute voxel-wise standard deviation across paired ``control - label`` differences."""
    if not isinstance(ddof, int) or isinstance(ddof, bool) or ddof < 0:
        raise ValueError(f"ddof must be a non-negative integer, got {ddof!r}.")

    pw = calculate_pairwise_difference(data, context, mask=mask)
    _, _, std_map = _compute_temporal_stats(pw["difference_map_4d"], ddof=ddof)

    return {
        "metric": "asl_difference_variability",
        "formula": "std_p(control_p - label_p)",
        "sign_convention": DIFFERENCE_SIGN_CONVENTION,
        "num_pairs": pw["num_pairs"],
        "ddof": ddof,
        "map": std_map,
        "summary": _summarize_3d_map(std_map, mask=mask),
        "excludes_nonfinite": True,
        "masked": pw["masked"],
    }


def calculate_pairwise_signal_stability(
    data: Any,
    context: Any,
    mask: Any | None = None,
    ddof: int = 1,
) -> dict[str, Any]:
    """Summarize cross-pair stability of mean ``control - label`` difference signals."""
    if not isinstance(ddof, int) or isinstance(ddof, bool) or ddof < 0:
        raise ValueError(f"ddof must be a non-negative integer, got {ddof!r}.")

    pw = calculate_pairwise_difference(data, context, mask=mask)
    pair_means = np.array(
        [
            item["mean_diff"]
            for item in pw["pair_summaries"]
            if item["mean_diff"] is not None
        ],
        dtype=np.float64,
    )

    if pair_means.size == 0:
        mean_val = std_val = cv_val = tsnr_val = min_val = max_val = None
    else:
        mean_val = float(np.mean(pair_means))
        min_val = float(np.min(pair_means))
        max_val = float(np.max(pair_means))
        std_val = float(np.std(pair_means, ddof=ddof)) if pair_means.size > ddof else None
        cv_val = (
            float(std_val / mean_val)
            if std_val is not None and mean_val != 0.0
            else None
        )
        tsnr_val = (
            float(mean_val / std_val)
            if std_val is not None and std_val > 0.0
            else None
        )

    return {
        "metric": "pairwise_signal_stability",
        "sign_convention": DIFFERENCE_SIGN_CONVENTION,
        "num_pairs": pw["num_pairs"],
        "ddof": ddof,
        "pair_mean_differences": [item["mean_diff"] for item in pw["pair_summaries"]],
        "mean_across_pairs": mean_val,
        "std_across_pairs": std_val,
        "min_pair_mean": min_val,
        "max_pair_mean": max_val,
        "cv_across_pairs": cv_val,
        "difference_snr_across_pairs": tsnr_val,
        "excludes_nonfinite": True,
        "masked": pw["masked"],
        "note": (
            "Descriptive stability across synthetic/raw difference pairs only; "
            "not a calibrated cerebral blood flow (CBF) quality score."
        ),
    }


def calculate_m0_summary(
    m0_data: Any | None = None,
    asl_data: Any | None = None,
    context: Any | None = None,
    mask: Any | None = None,
) -> dict[str, Any]:
    """Summarize M0 calibration image statistics from a separate volume or ASL context.

    Parameters
    ----------
    m0_data:
        Optional separate 3D (or 4D) M0 calibration array.
    asl_data, context:
        Optional 4D ASL array and context info used to locate embedded ``m0scan``
        volumes if ``m0_data`` is not supplied.
    mask:
        Optional 3D boolean/binary mask matching the spatial shape.
    """
    source = None
    volume_3d: np.ndarray | None = None
    num_m0_volumes = 0

    if m0_data is not None:
        arr = _validate_array(m0_data, allowed_ndims=(3, 4))
        if arr.ndim == 3:
            volume_3d = np.array(arr, dtype=np.float64, copy=True)
            num_m0_volumes = 1
        else:
            working_m0 = _prepare_4d_float(arr)
            _, volume_3d, _ = _compute_temporal_stats(working_m0, ddof=0)
            num_m0_volumes = int(arr.shape[-1])
        source = "separate_m0_image"
    elif asl_data is not None and context is not None:
        working_asl = _prepare_4d_float(asl_data)
        labels = _extract_volume_types(context)
        if len(labels) != working_asl.shape[-1]:
            raise ValueError(
                f"ASL context length ({len(labels)}) does not match 4D image volume "
                f"count ({working_asl.shape[-1]})."
            )
        m0_indices = [idx for idx, label in enumerate(labels) if label == "m0scan"]
        if m0_indices:
            m0_stack = working_asl[..., m0_indices]
            _, volume_3d, _ = _compute_temporal_stats(m0_stack, ddof=0)
            num_m0_volumes = len(m0_indices)
            source = "embedded_m0scan_in_asl"

    if volume_3d is None:
        return {
            "metric": "m0_summary",
            "available": False,
            "source": None,
            "num_m0_volumes": 0,
            "reason": "No separate M0 image or embedded 'm0scan' volume was provided.",
            "role_and_limitations": (
                "M0 serves as an equilibrium magnetization calibration reference for "
                "CBF quantification; summary intensities alone do not verify calibration "
                "accuracy, coil sensitivity correction, or clinical image quality."
            ),
        }

    mean_info = calculate_mean_intensity(volume_3d, mask=mask)
    std_info = calculate_std_intensity(volume_3d, mask=mask, ddof=0)
    minmax_info = calculate_min_max_intensity(volume_3d, mask=mask)
    nonfinite_info = calculate_nonfinite_voxel_count(volume_3d, mask=mask)

    return {
        "metric": "m0_summary",
        "available": True,
        "source": source,
        "num_m0_volumes": num_m0_volumes,
        "shape": tuple(int(dim) for dim in volume_3d.shape),
        "mean": mean_info["value"],
        "std": std_info["value"],
        "min": minmax_info["min"],
        "max": minmax_info["max"],
        "finite_voxel_count": mean_info["finite_voxel_count"],
        "nonfinite_voxel_count": nonfinite_info["total_nonfinite_count"],
        "excludes_nonfinite": True,
        "masked": mask is not None,
        "role_and_limitations": (
            "M0 serves as an equilibrium magnetization calibration reference for "
            "CBF quantification; summary intensities alone do not verify calibration "
            "accuracy, coil sensitivity correction, or clinical image quality."
        ),
    }


def create_synthetic_4d_asl_dataset(
    shape: tuple[int, int, int] = (16, 16, 12),
    num_pairs: int = 4,
    voxel_spacing: tuple[float, float, float] = (2.0, 2.0, 2.5),
    include_m0: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a small **synthetic** 4D ASL-like dataset for testing and demos.

    .. warning::
       Strictly artificial geometric phantom data created with NumPy and NiBabel.
       It is **NOT** real patient MRI and must never be used to claim clinical or
       diagnostic performance.
    """
    if len(shape) != 3 or any(int(d) <= 0 or d != int(d) for d in shape):
        raise ValueError(f"shape must contain 3 positive integers, got {shape}.")
    if not isinstance(num_pairs, int) or isinstance(num_pairs, bool) or num_pairs <= 0:
        raise ValueError(f"num_pairs must be a positive integer, got {num_pairs!r}.")

    nx, ny, nz = (int(d) for d in shape)
    dx, dy, dz = (float(s) for s in voxel_spacing)
    rng = np.random.default_rng(seed)

    xs = np.linspace(-1.0, 1.0, nx, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, ny, dtype=np.float32)
    zs = np.linspace(-1.0, 1.0, nz, dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")

    outer = (gx / 0.72) ** 2 + (gy / 0.80) ** 2 + (gz / 0.70) ** 2 <= 1.0
    inner = (gx / 0.45) ** 2 + (gy / 0.50) ** 2 + (gz / 0.42) ** 2 <= 1.0

    # Base control and slightly lower label signal inside synthetic phantom
    control_base = np.zeros((nx, ny, nz), dtype=np.float32)
    control_base[outer] = 100.0
    control_base[inner] = 140.0

    label_offset = np.zeros((nx, ny, nz), dtype=np.float32)
    label_offset[outer] = 2.0
    label_offset[inner] = 4.5

    volumes: list[np.ndarray] = []
    volume_types: list[str] = []

    for pair_idx in range(num_pairs):
        # Small gentle temporal drift + Gaussian noise for realistic demonstration
        drift = np.float32(0.4 * pair_idx)
        ctrl = control_base + drift + rng.normal(0.0, 1.2, size=(nx, ny, nz)).astype(np.float32)
        lbl = (
            control_base
            - label_offset
            + drift
            + rng.normal(0.0, 1.2, size=(nx, ny, nz)).astype(np.float32)
        )
        volumes.append(np.clip(ctrl, 0.0, None))
        volume_types.append("control")
        volumes.append(np.clip(lbl, 0.0, None))
        volume_types.append("label")

    asl_4d = np.stack(volumes, axis=-1).astype(np.float32)
    affine = np.array(
        [
            [dx, 0.0, 0.0, -dx * nx / 2.0],
            [0.0, dy, 0.0, -dy * ny / 2.0],
            [0.0, 0.0, dz, -dz * nz / 2.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    asl_img = nib.Nifti1Image(asl_4d, affine)
    asl_img.header.set_zooms((dx, dy, dz, 4.2))
    asl_img.header.set_xyzt_units("mm", "sec")
    asl_img.header["descrip"] = SYNTHETIC_4D_DESCRIPTION

    m0_img: nib.Nifti1Image | None = None
    if include_m0:
        m0_vol = np.zeros((nx, ny, nz), dtype=np.float32)
        m0_vol[outer] = 1000.0
        m0_vol[inner] = 1300.0
        m0_vol = np.clip(
            m0_vol + rng.normal(0.0, 5.0, size=(nx, ny, nz)).astype(np.float32),
            0.0,
            None,
        )
        m0_img = nib.Nifti1Image(m0_vol, affine)
        m0_img.header.set_zooms((dx, dy, dz))
        m0_img.header.set_xyzt_units("mm")
        m0_img.header["descrip"] = b"SYNTHETIC M0 DEMO - NOT REAL MRI DATA"

    tsv_lines = ["volume_type", *volume_types]
    asl_context_tsv = "\n".join(tsv_lines) + "\n"

    base_meta = dict(build_synthetic_asl_examples()["complete_metadata"])
    base_meta["TotalAcquiredPairs"] = num_pairs
    base_meta["M0Type"] = "Separate" if include_m0 else "Absent"

    return {
        "asl_img": asl_img,
        "m0_img": m0_img,
        "volume_types": volume_types,
        "asl_context_tsv": asl_context_tsv,
        "metadata": base_meta,
        "mask": outer,
        "is_synthetic": True,
    }
