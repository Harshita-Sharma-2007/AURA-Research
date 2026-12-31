# Phase 2: NIfTI MRI Data Exploration

> **Data Notice:** All Phase 2 demonstrations and automated tests use **synthetic 3D geometric phantom data** created with NumPy and saved temporarily with NiBabel. **No real patient MRI scans were used**, downloaded, or committed.

## What Was Implemented in Phase 2

Phase 2 adds reusable, beginner-friendly NIfTI inspection utilities, an interactive exploration notebook, automated tests, and documentation:

- [`src/aura_research/data_processing/nifti_inspection.py`](../src/aura_research/data_processing/nifti_inspection.py): Modular helper functions for loading NIfTI files, inspecting headers and voxel statistics, converting voxel coordinates to world coordinates, generating temporary synthetic 3D volumes, and plotting orthogonal views and multi-slice grids.
- [`src/aura_research/data_processing/__init__.py`](../src/aura_research/data_processing/__init__.py): Re-exports the Phase 2 public helper functions.
- [`notebooks/01_nifti_data_exploration.ipynb`](../notebooks/01_nifti_data_exploration.ipynb): Step-by-step interactive walkthrough of NIfTI concepts, loading, header/summary inspection, visualization, and affine transformations.
- [`tests/test_nifti_inspection.py`](../tests/test_nifti_inspection.py): Automated `pytest` suite using temporary synthetic files (`tmp_path`).
- `docs/nifti_data_exploration.md` (this document).

## Key Concepts

### What Is a NIfTI File?
**NIfTI** (Neuroimaging Informatics Technology Initiative) is a standard file format used in neuroimaging research to store 3D (and 4D) medical imaging arrays together with metadata about voxel dimensions, data type, units, and spatial orientation.

### `.nii` vs `.nii.gz`
| Extension | Format | Trade-offs |
| :--- | :--- | :--- |
| `.nii` | Uncompressed NIfTI | Larger file size on disk; slightly faster direct/memory-mapped reads. |
| `.nii.gz` | Gzip-compressed NIfTI | Much smaller file size (commonly used for storage and sharing); slightly more CPU time to decompress when loading. |

Both formats contain identical image data, header fields, and affine matrices.

### 3D Volumes and Voxels
- A **3D MRI volume** is represented in Python as a 3D NumPy array of shape `(nx, ny, nz)`.
- A **voxel** ("volumetric pixel") is a single 3D element at integer index `(i, j, k)` holding one intensity value (scalar number).

### Image Dimensions and Voxel Spacing
- **Image dimensions (`shape`)**: Number of voxels along each axis, e.g., `(64, 64, 48)`.
- **Voxel spacing (`zooms`)**: Physical size of each voxel in real-world units (typically millimetres), e.g., `(2.0, 2.0, 2.5) mm`.
- A volume's approximate physical field of view (FOV) is `shape * voxel_spacing` per axis (for example, `64 × 2.0 = 128 mm` along axis 0).

### Affine Matrix and Coordinate Systems
- **Voxel coordinates `(i, j, k)`**: Integer array indices locating a voxel inside the 3D NumPy array.
- **World coordinates `(x, y, z)`**: Physical coordinates in millimetres relative to a scanner or standard anatomical reference frame.
- **Affine matrix (`4×4`)**: Linear transformation (scaling, rotation, shearing, and translation) that maps voxel coordinates to world coordinates:

```text
[x, y, z, 1]^T = affine @ [i, j, k, 1]^T
```

The upper-left `3×3` block encodes voxel spacing and orientation (axis direction/rotation), and the rightmost column `[x0, y0, z0]` gives the world coordinate of voxel `(0, 0, 0)`.

## What NiBabel Does

**NiBabel** is the standard Python library for reading and writing neuroimaging file formats, including NIfTI (`.nii`, `.nii.gz`). It lets you:
- Load a file cleanly with `nib.load(path)` without immediately loading the entire array into memory.
- Inspect the header (`img.header`), spatial units (`header.get_xyzt_units()`), voxel spacing (`header.get_zooms()`), and affine (`img.affine`).
- Convert voxel data into a floating-point NumPy array with `img.get_fdata()` (applying intensity scaling slope/intercept if stored in the header).
- Save new or modified NIfTI images with `nib.save(img, path)`.

## How to Inspect a NIfTI Image (Quick Example)

```python
from aura_research.data_processing import (
    format_nifti_summary,
    get_nifti_summary,
    load_nifti,
    voxel_to_world,
)

img = load_nifti("path/to/volume.nii.gz")
summary = get_nifti_summary(img)
print(format_nifti_summary(summary))

world_xyz = voxel_to_world((32, 32, 24), summary["affine"])
print("Center voxel world coordinates (mm):", world_xyz)
```

For safe local experimentation without real imaging files:

```python
import tempfile
from pathlib import Path
from aura_research.data_processing import (
    create_synthetic_nifti_volume,
    load_nifti,
    save_nifti,
)

with tempfile.TemporaryDirectory() as tmpdir:
    demo_path = Path(tmpdir) / "synthetic_demo.nii.gz"
    save_nifti(create_synthetic_nifti_volume(), demo_path)
    img = load_nifti(demo_path)
```

## How to Run the Notebook

1. Activate the project virtual environment (`.venv`).
2. Ensure the notebook dependencies (`jupyter` / `ipykernel`) are installed in `.venv` (they are listed in `requirements.txt`):
   ```bash
   pip install jupyter ipykernel
   ```
3. Launch Jupyter:
   ```bash
   jupyter notebook notebooks/01_nifti_data_exploration.ipynb
   ```
   (Or open `notebooks/01_nifti_data_exploration.ipynb` in VS Code and select the `.venv` Python kernel.)
4. Run cells from top to bottom. The notebook creates its synthetic NIfTI file inside a temporary directory and cleans it up automatically, so no `.nii.gz` files are saved into the repository.

## What the Visualizations Demonstrate

1. **Orthogonal Views (`plot_orthogonal_views`)**: Displays three intersecting 2D cross-sections of the 3D volume side by side:
   - **Axial** (slice along axis 2, showing axes 0 & 1),
   - **Coronal** (slice along axis 1, showing axes 0 & 2),
   - **Sagittal** (slice along axis 0, showing axes 1 & 2).
2. **Changing Slice Indices**: Moving the slice index steps through different planes of the 3D array, causing the outer/inner ellipsoids and the off-center marker sphere to grow, shrink, shift, or disappear.
3. **Multiple Slices Grid (`plot_slice_grid`)**: Displays a sequence of evenly spaced 2D slices along one chosen axis with a shared intensity colorbar so the full 3D structure can be understood from 2D views.

## Limitations of Synthetic Data

- The synthetic phantom consists only of simple geometric shapes (two ellipsoids, one marker sphere, and mild Gaussian noise).
- It does **not** model real brain anatomy, skull/tissue boundaries, ASL label/control dynamics, blood flow physics, scanner noise, motion artifacts, susceptibility distortions, or clinical pathology.
- It must **never** be used to evaluate medical accuracy, train clinical models, or draw scientific conclusions about real MRI scans.

## What Has Not Yet Been Implemented

The following remain **planned work** and are intentionally excluded from Phase 2:
- Real ASL MRI dataset ingestion or BIDS parsing.
- Preprocessing pipelines (motion correction, registration, masking, CBF quantification).
- Quality control (QC) metrics or artifact detection algorithms.
- Feature extraction, machine learning models, or explainability tools.
- AI agent-based evaluation workflows or benchmarking harnesses.
- Medical diagnosis (out of scope for this research repository).
