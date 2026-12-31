"""Unit tests for Phase 2 NIfTI inspection utilities using synthetic temp files."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np
import pytest

matplotlib.use("Agg")  # Non-interactive backend for headless test execution
import matplotlib.pyplot as plt

from aura_research.data_processing import (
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


@pytest.mark.parametrize("filename", ["synthetic.nii", "synthetic.nii.gz"])
def test_save_and_load_valid_nifti(tmp_path: Path, filename: str) -> None:
    """Loading a valid temporary .nii or .nii.gz synthetic file should succeed."""
    synthetic_img = create_synthetic_nifti_volume(
        shape=(16, 18, 12),
        voxel_spacing=(2.0, 2.5, 3.0),
    )
    file_path = save_nifti(synthetic_img, tmp_path / filename)
    assert file_path.exists()

    loaded = load_nifti(file_path)
    assert isinstance(loaded, nib.Nifti1Image)
    assert loaded.shape == (16, 18, 12)


def test_read_image_shape_and_voxel_spacing(tmp_path: Path) -> None:
    """Summary helper should report accurate shape, ndim, spacing, and affine."""
    expected_shape = (20, 16, 14)
    expected_spacing = (1.5, 2.0, 3.0)
    file_path = save_nifti(
        create_synthetic_nifti_volume(
            shape=expected_shape,
            voxel_spacing=expected_spacing,
            origin=(-15.0, -16.0, -21.0),
        ),
        tmp_path / "demo.nii.gz",
    )

    img = load_nifti(file_path)
    summary = get_nifti_summary(img)

    assert summary["shape"] == expected_shape
    assert summary["ndim"] == 3
    assert summary["dtype"] == "float32"
    assert summary["voxel_spacing"] == pytest.approx(expected_spacing)
    assert summary["spatial_units"] == "mm"
    assert summary["orientation"] == ("R", "A", "S")
    assert summary["affine"].shape == (4, 4)
    assert summary["min_value"] <= summary["mean_value"] <= summary["max_value"]

    formatted = format_nifti_summary(summary)
    assert "NIfTI Image Summary" in formatted
    assert str(expected_shape) in formatted


def test_extract_image_data(tmp_path: Path) -> None:
    """Extracted array should preserve synthetic volume shape and values."""
    original_img = create_synthetic_nifti_volume(shape=(12, 10, 8), seed=7)
    file_path = save_nifti(original_img, tmp_path / "extract_demo.nii.gz")

    loaded = load_nifti(file_path)
    data = extract_image_data(loaded)

    assert isinstance(data, np.ndarray)
    assert data.shape == (12, 10, 8)
    assert np.allclose(data, original_img.get_fdata())
    assert data.max() > 0.0

    data_f32 = extract_image_data(loaded, dtype=np.float32)
    assert data_f32.dtype == np.float32


def test_voxel_to_world_conversion() -> None:
    """Affine conversion should map voxel indices accurately to mm coordinates."""
    img = create_synthetic_nifti_volume(
        shape=(16, 16, 12),
        voxel_spacing=(2.0, 2.0, 2.5),
        origin=(-16.0, -16.0, -15.0),
    )

    origin_world = voxel_to_world((0, 0, 0), img.affine)
    assert np.allclose(origin_world, [-16.0, -16.0, -15.0])

    shifted_world = voxel_to_world((10, 5, 4), img.affine)
    assert np.allclose(shifted_world, [4.0, -6.0, -5.0])


def test_orthogonal_slices_and_plots() -> None:
    """Slicing and plotting helpers should return valid arrays and Figures."""
    data = extract_image_data(create_synthetic_nifti_volume(shape=(16, 14, 12)))

    slices = get_orthogonal_slices(data)
    assert slices["sagittal"][0] == 8
    assert slices["sagittal"][1].shape == (14, 12)
    assert slices["coronal"][0] == 7
    assert slices["coronal"][1].shape == (16, 12)
    assert slices["axial"][0] == 6
    assert slices["axial"][1].shape == (16, 14)

    fig_ortho = plot_orthogonal_views(data, indices=(8, 7, 6))
    fig_grid = plot_slice_grid(data, axis=2, slice_indices=[2, 4, 6, 8], ncols=2)

    try:
        assert len(fig_ortho.axes) >= 3
        assert len(fig_grid.axes) >= 4
    finally:
        plt.close(fig_ortho)
        plt.close(fig_grid)


def test_load_nifti_invalid_paths(tmp_path: Path) -> None:
    """Invalid, missing, directory, and non-NIfTI paths should raise clearly."""
    with pytest.raises(FileNotFoundError):
        load_nifti(tmp_path / "does_not_exist.nii.gz")

    with pytest.raises(ValueError, match="empty"):
        load_nifti("   ")

    with pytest.raises(ValueError, match=".nii or .nii.gz"):
        txt_file = tmp_path / "not_a_nifti.txt"
        txt_file.write_text("hello", encoding="utf-8")
        load_nifti(txt_file)

    fake_dir = tmp_path / "folder.nii"
    fake_dir.mkdir()
    with pytest.raises(ValueError, match="directory"):
        load_nifti(fake_dir)

    corrupt_file = tmp_path / "corrupt.nii"
    corrupt_file.write_bytes(b"not valid nifti bytes")
    with pytest.raises(ValueError, match="Failed to load"):
        load_nifti(corrupt_file)

    with pytest.raises(TypeError):
        load_nifti(None)  # type: ignore[arg-type]


def test_invalid_inputs_raise_errors() -> None:
    """Helper functions should validate image types, shapes, and indices."""
    with pytest.raises(TypeError):
        get_nifti_summary("not-an-image")  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        extract_image_data(np.zeros((4, 4, 4)))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="positive integers"):
        create_synthetic_nifti_volume(shape=(0, 10, 10))

    with pytest.raises(ValueError, match="positive numbers"):
        create_synthetic_nifti_volume(voxel_spacing=(2.0, -1.0, 2.0))

    with pytest.raises(ValueError, match="3-element"):
        voxel_to_world((1, 2), np.eye(4))

    with pytest.raises(ValueError, match="4x4"):
        voxel_to_world((1, 2, 3), np.eye(3))

    with pytest.raises(ValueError, match="3D"):
        get_orthogonal_slices(np.zeros((10, 10)))

    with pytest.raises(IndexError):
        get_orthogonal_slices(np.zeros((8, 8, 8)), indices=(8, 4, 4))

    with pytest.raises(ValueError, match="axis"):
        plot_slice_grid(np.zeros((8, 8, 8)), axis=3)
