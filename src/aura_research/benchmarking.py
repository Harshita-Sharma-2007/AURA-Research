"""Reproducible software benchmarking framework for the ASL MRI QC pipeline (Phase 8).

Uses the Python standard library (``time.perf_counter``, ``statistics``, ``json``,
``platform``, ``sys``, ``tempfile``) and reuses existing Phase 2–7 functions
without duplicating scientific calculations.

IMPORTANT:
- All built-in benchmark fixtures are **strictly synthetic**.
- Execution timings measure **software performance only** — they do **NOT**
  represent clinical accuracy, diagnostic speed, or real-world MRI findings.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import platform
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from aura_research import __version__ as AURA_VERSION
from aura_research.agents.qc_workflow_agent import WORKFLOW_VERSION, run_asl_qc_workflow
from aura_research.data_processing.asl_metadata import (
    load_json_metadata,
    read_asl_context,
)
from aura_research.data_processing.metadata_validation import validate_asl_metadata
from aura_research.data_processing.nifti_inspection import (
    extract_image_data,
    inspect_nifti_header,
    load_nifti,
    save_nifti,
)
from aura_research.features.qc_feature_table import (
    FEATURE_EXTRACTION_VERSION,
    extract_qc_features,
)
from aura_research.qc.asl_metrics import create_synthetic_4d_asl_dataset
from aura_research.qc.qc_reporting import build_qc_report

BENCHMARK_VERSION = "0.1.0"

BENCHMARK_DISCLAIMER = (
    "Synthetic software benchmark only. Timings and counts characterize pipeline "
    "execution on artificial demonstration data and do NOT represent real-world "
    "MRI data, ML accuracy, or clinical/diagnostic performance."
)


def _safe_package_version(package_name: str) -> str | None:
    """Return an installed package version string or ``None`` if unavailable."""
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def get_environment_info() -> dict[str, Any]:
    """Capture Python, OS, and key library versions for reproducible benchmarking."""
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "os": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "aura_research_version": AURA_VERSION,
        "workflow_version": WORKFLOW_VERSION,
        "feature_extraction_version": FEATURE_EXTRACTION_VERSION,
        "benchmark_version": BENCHMARK_VERSION,
        "packages": {
            "numpy": _safe_package_version("numpy"),
            "nibabel": _safe_package_version("nibabel"),
            "matplotlib": _safe_package_version("matplotlib"),
            "pytest": _safe_package_version("pytest"),
        },
    }


def summarize_timings(durations_seconds: Sequence[float]) -> dict[str, Any]:
    """Compute descriptive summary statistics for repeated timing measurements."""
    if isinstance(durations_seconds, (str, bytes)) or not durations_seconds:
        raise ValueError("durations_seconds must be a non-empty sequence of numbers.")

    values: list[float] = []
    for raw in durations_seconds:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise TypeError(
                f"Expected numeric timing duration, got {type(raw).__name__}."
            )
        val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Timing duration must be finite and >= 0, got {val!r}.")
        values.append(val)

    repeats = len(values)
    std_val = float(statistics.stdev(values)) if repeats >= 2 else 0.0

    return {
        "repeats": repeats,
        "min_seconds": float(min(values)),
        "max_seconds": float(max(values)),
        "mean_seconds": float(statistics.fmean(values)),
        "median_seconds": float(statistics.median(values)),
        "std_seconds": std_val,
        "total_seconds": float(sum(values)),
    }


def benchmark_callable(
    name: str,
    func: Callable[[], Any],
    repeats: int = 3,
    warmup: int = 0,
) -> tuple[dict[str, Any], Any]:
    """Benchmark a zero-argument callable with ``time.perf_counter()``.

    Returns ``(entry_dict, last_return_value)``. Exceptions are captured clearly
    in the benchmark entry rather than hidden.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Benchmark stage name must be a non-empty string.")
    if not callable(func):
        raise TypeError("func must be callable.")
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats <= 0:
        raise ValueError(f"repeats must be a positive integer, got {repeats!r}.")
    if not isinstance(warmup, int) or isinstance(warmup, bool) or warmup < 0:
        raise ValueError(f"warmup must be a non-negative integer, got {warmup!r}.")

    durations: list[float] = []
    last_result: Any = None
    error_info: dict[str, str] | None = None

    try:
        for _ in range(warmup):
            func()
        for _ in range(repeats):
            start = time.perf_counter()
            last_result = func()
            elapsed = time.perf_counter() - start
            durations.append(float(elapsed))
        status = "passed"
        timing_summary: dict[str, Any] | None = summarize_timings(durations)
    except Exception as exc:
        status = "failed"
        timing_summary = summarize_timings(durations) if durations else None
        error_info = {
            "error_type": type(exc).__name__,
            "message": str(exc),
        }

    entry: dict[str, Any] = {
        "stage": name.strip(),
        "status": status,
        "repeats": repeats,
        "warmup": warmup,
        "durations_seconds": durations,
        "timing_summary": timing_summary,
        "error": error_info,
    }
    return entry, last_result


def run_asl_qc_benchmark(
    shape: tuple[int, int, int] = (16, 16, 12),
    num_pairs: int = 4,
    repeats: int = 3,
    warmup: int = 0,
    seed: int = 42,
    include_m0: bool = True,
) -> dict[str, Any]:
    """Run deterministic synthetic benchmarks across all 5 ASL QC pipeline stages.

    Temporary NIfTI, JSON, and TSV files are created inside a
    :class:`tempfile.TemporaryDirectory` and deleted automatically on exit.
    """
    if len(shape) != 3 or any(
        isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in shape
    ):
        raise ValueError(f"shape must contain 3 positive integers, got {shape!r}.")
    if isinstance(num_pairs, bool) or not isinstance(num_pairs, int) or num_pairs <= 0:
        raise ValueError(f"num_pairs must be a positive integer, got {num_pairs!r}.")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats <= 0:
        raise ValueError(f"repeats must be a positive integer, got {repeats!r}.")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError(f"warmup must be a non-negative integer, got {warmup!r}.")

    config = {
        "shape": list(shape),
        "num_pairs": num_pairs,
        "num_volumes": num_pairs * 2,
        "repeats": repeats,
        "warmup": warmup,
        "seed": seed,
        "include_m0": include_m0,
    }

    stages: list[dict[str, Any]] = []
    feature_summary: dict[str, int | None] = {
        "total_features": None,
        "available_features": None,
        "missing_features": None,
    }

    with tempfile.TemporaryDirectory(prefix="aura_phase8_bench_") as tmpdir:
        perf_dir = Path(tmpdir) / "sub-bench01" / "perf"
        perf_dir.mkdir(parents=True, exist_ok=True)

        synth = create_synthetic_4d_asl_dataset(
            shape=shape,
            num_pairs=num_pairs,
            include_m0=include_m0,
            seed=seed,
        )
        asl_nii = save_nifti(synth["asl_img"], perf_dir / "sub-bench01_asl.nii.gz")
        asl_json = perf_dir / "sub-bench01_asl.json"
        asl_json.write_text(json.dumps(synth["metadata"]), encoding="utf-8")
        asl_tsv = perf_dir / "sub-bench01_aslcontext.tsv"
        asl_tsv.write_text(synth["asl_context_tsv"], encoding="utf-8")

        m0_nii: Path | None = None
        m0_json: Path | None = None
        m0_data = None
        if include_m0 and synth["m0_img"] is not None:
            m0_nii = save_nifti(synth["m0_img"], perf_dir / "sub-bench01_m0scan.nii.gz")
            m0_json = perf_dir / "sub-bench01_m0scan.json"
            m0_json.write_text(
                json.dumps({"RepetitionTimePreparation": 6.0, "MRAcquisitionType": "3D"}),
                encoding="utf-8",
            )
            m0_data = extract_image_data(load_nifti(m0_nii))

        # Stage 1: NIfTI loading and header inspection
        def _stage_nifti() -> tuple[Any, dict[str, Any]]:
            img = load_nifti(asl_nii)
            data = extract_image_data(img)
            header = inspect_nifti_header(img)
            return data, header

        s1, s1_out = benchmark_callable(
            "nifti_loading_and_inspection", _stage_nifti, repeats=repeats, warmup=warmup
        )
        stages.append(s1)
        asl_data = s1_out[0]

        # Stage 2: Metadata parsing & structural validation
        def _stage_metadata() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            ctx = read_asl_context(asl_tsv)
            meta = load_json_metadata(asl_json)
            val = validate_asl_metadata(
                meta,
                asl_context=ctx,
                asl_nifti_path=asl_nii,
                asl_json_path=asl_json,
                asl_context_path=asl_tsv,
                m0_nifti_path=m0_nii,
                m0_json_path=m0_json,
                nifti_num_volumes=int(asl_data.shape[-1]),
            )
            return ctx, meta, val

        s2, s2_out = benchmark_callable(
            "metadata_validation", _stage_metadata, repeats=repeats, warmup=warmup
        )
        stages.append(s2)
        ctx_info, metadata, _ = s2_out

        # Stage 3: Quantitative QC metric generation
        def _stage_qc() -> dict[str, Any]:
            return build_qc_report(
                asl_data,
                context=ctx_info,
                m0_data=m0_data,
                mask=synth["mask"],
                metadata=metadata,
                source_label=asl_nii.name,
                is_synthetic=True,
            )

        s3, qc_report = benchmark_callable(
            "qc_metric_generation", _stage_qc, repeats=repeats, warmup=warmup
        )
        stages.append(s3)

        # Stage 4: Feature extraction
        def _stage_features() -> dict[str, Any]:
            return extract_qc_features(
                qc_report,
                sample_id="bench-001",
                subject_id="sub-bench01",
            )

        s4, extracted = benchmark_callable(
            "feature_extraction", _stage_features, repeats=repeats, warmup=warmup
        )
        stages.append(s4)

        if extracted is not None:
            feature_summary = {
                "total_features": int(extracted["total_feature_count"]),
                "available_features": int(extracted["available_feature_count"]),
                "missing_features": int(extracted["missing_feature_count"]),
            }

        # Stage 5: Complete Phase 7 workflow execution
        def _stage_workflow() -> dict[str, Any]:
            return run_asl_qc_workflow(
                nifti_path=asl_nii,
                metadata_json_path=asl_json,
                asl_context_path=asl_tsv,
                m0_nifti_path=m0_nii,
                m0_json_path=m0_json,
                mask=synth["mask"],
                sample_id="bench-001",
                subject_id="sub-bench01",
                is_synthetic=True,
            )

        s5, _ = benchmark_callable(
            "complete_workflow_execution", _stage_workflow, repeats=repeats, warmup=warmup
        )
        stages.append(s5)

    overall_status = (
        "passed" if all(stage["status"] == "passed" for stage in stages) else "failed"
    )

    return {
        "benchmark_version": BENCHMARK_VERSION,
        "overall_status": overall_status,
        "is_synthetic": True,
        "disclaimer": BENCHMARK_DISCLAIMER,
        "configuration": config,
        "input_dimensions": list(asl_data.shape),
        "feature_summary": feature_summary,
        "environment": get_environment_info(),
        "stages": stages,
    }


def export_benchmark_json(
    benchmark_result: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Export a structured benchmark result dictionary to a UTF-8 JSON file."""
    if not isinstance(benchmark_result, dict):
        raise TypeError(
            f"Expected benchmark_result dict, got {type(benchmark_result).__name__}."
        )
    if not isinstance(output_path, (str, Path)):
        raise TypeError(
            f"Expected output_path str or Path, got {type(output_path).__name__}."
        )
    if not str(output_path).strip():
        raise ValueError("output_path cannot be empty.")

    path = Path(output_path)
    if path.suffix.lower() != ".json":
        raise ValueError(f"Expected a '.json' output path, got '{path.name}'.")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(benchmark_result, indent=2), encoding="utf-8")
    return path
