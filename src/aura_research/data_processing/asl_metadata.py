"""Beginner-friendly parsing utilities for ASL MRI JSON metadata and TSV context files.

Phase 3 scope:
- Loading JSON sidecar files and verifying that their root value is a dict.
- Extracting known ASL-related fields without inventing missing values.
- Identifying missing fields and unexpected data types against a reference schema.
- Reading and inspecting BIDS ``*_aslcontext.tsv`` files.
- Providing clearly labelled synthetic demonstration examples.

Parsing is kept strictly separate from structural validation
(:mod:`aura_research.data_processing.metadata_validation`).
No clinical rules, QC scoring, ML models, or AI agents are implemented here.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

BIDS_SPEC_VERSION = "BIDS stable (v1.11.x; ASL-BIDS introduced in v1.5.0)"

VALID_LABELING_TYPES = ("CASL", "PCASL", "PASL")
VALID_M0_TYPES = ("Separate", "Included", "Estimate", "Absent")
VALID_ACQUISITION_TYPES = ("2D", "3D")
VALID_ASL_CONTEXT_TYPES = ("control", "label", "m0scan", "deltam", "cbf")

# Reference metadata schema aligned with BIDS ASL documentation.
# Numeric ranges are intentionally NOT hardcoded as universal rules because
# valid values depend on acquisition protocol, field strength, and study design.
ASL_PARAMETER_SCHEMA: dict[str, dict[str, Any]] = {
    "ArterialSpinLabelingType": {
        "requirement": "required",
        "expected_types": ("str",),
        "allowed_values": VALID_LABELING_TYPES,
        "units": None,
        "description": "Labeling strategy used for ASL acquisition (CASL, PCASL, or PASL).",
    },
    "PostLabelingDelay": {
        "requirement": "required",
        "expected_types": ("number", "number_list"),
        "allowed_values": None,
        "units": "seconds",
        "description": "Time between labeling and excitation; scalar or list for multi-PLD.",
    },
    "LabelingDuration": {
        "requirement": "conditionally_required",
        "expected_types": ("number", "number_list"),
        "allowed_values": None,
        "units": "seconds",
        "description": "Duration of the labeling pulse train (required for CASL/PCASL).",
    },
    "M0Type": {
        "requirement": "required",
        "expected_types": ("str",),
        "allowed_values": VALID_M0_TYPES,
        "units": None,
        "description": "Indicates how M0 calibration information is provided.",
    },
    "M0Estimate": {
        "requirement": "conditionally_required",
        "expected_types": ("number",),
        "allowed_values": None,
        "units": "a.u.",
        "description": "Scalar whole-brain M0 value (required when M0Type is 'Estimate').",
    },
    "BackgroundSuppression": {
        "requirement": "required",
        "expected_types": ("bool",),
        "allowed_values": None,
        "units": None,
        "description": "Whether background suppression pulses were applied.",
    },
    "BackgroundSuppressionPulseTime": {
        "requirement": "recommended",
        "expected_types": ("number_list",),
        "allowed_values": None,
        "units": "seconds",
        "description": "Timing of background suppression pulses relative to labeling start.",
    },
    "MRAcquisitionType": {
        "requirement": "recommended",
        "expected_types": ("str",),
        "allowed_values": VALID_ACQUISITION_TYPES,
        "units": None,
        "description": "Spatial readout dimensionality (2D or 3D).",
    },
    "RepetitionTimePreparation": {
        "requirement": "required",
        "expected_types": ("number", "number_list"),
        "allowed_values": None,
        "units": "seconds",
        "description": "Interval between consecutive preparation pulse blocks.",
    },
    "TotalAcquiredPairs": {
        "requirement": "required",
        "expected_types": ("int",),
        "allowed_values": None,
        "units": "pairs",
        "description": "Total number of acquired control-label pairs.",
    },
    "AcquisitionDuration": {
        "requirement": "optional",
        "expected_types": ("number",),
        "allowed_values": None,
        "units": "seconds",
        "description": "Total scan acquisition time, if exported by the scanner.",
    },
    "MagneticFieldStrength": {
        "requirement": "recommended",
        "expected_types": ("number",),
        "allowed_values": None,
        "units": "tesla",
        "description": "Static magnetic field strength of the scanner.",
    },
    "SliceTiming": {
        "requirement": "optional",
        "expected_types": ("number_list",),
        "allowed_values": None,
        "units": "seconds",
        "description": "Per-slice acquisition timing (relevant for 2D readouts).",
    },
}


def _validate_file_path(file_path: str | Path, expected_suffix: str) -> Path:
    """Validate that ``file_path`` points to an existing file with the expected suffix."""
    if not isinstance(file_path, (str, Path)):
        raise TypeError(
            f"Expected a file path (str or pathlib.Path), got {type(file_path).__name__}."
        )

    raw = str(file_path).strip()
    if not raw:
        raise ValueError("File path cannot be empty.")

    path = Path(raw)
    if not path.name.lower().endswith(expected_suffix):
        raise ValueError(
            f"Expected a '{expected_suffix}' file, got '{path.name}'."
        )
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file path, not a directory: {path}")
    return path


def _is_real_number(value: Any) -> bool:
    """Return True for int/float values while strictly excluding booleans."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def matches_expected_type(value: Any, expected_types: Sequence[str]) -> bool:
    """Check whether ``value`` matches any symbolic type name in ``expected_types``.

    Supported type labels: ``"str"``, ``"bool"``, ``"int"``, ``"number"``,
    ``"number_list"``. Booleans are never accepted as ``"int"`` or ``"number"``.
    """
    for type_name in expected_types:
        if type_name == "str" and isinstance(value, str):
            return True
        if type_name == "bool" and isinstance(value, bool):
            return True
        if type_name == "int" and isinstance(value, int) and not isinstance(value, bool):
            return True
        if type_name == "number" and _is_real_number(value):
            return True
        if (
            type_name == "number_list"
            and isinstance(value, list)
            and all(_is_real_number(item) for item in value)
        ):
            return True
    return False


def validate_json_object(data: Any) -> dict[str, Any]:
    """Ensure parsed JSON content is a dictionary (JSON object).

    Raises
    ------
    ValueError
        If ``data`` is not a ``dict`` (for example, a JSON array, string, or null).
    """
    if not isinstance(data, dict):
        raise ValueError(
            f"Expected JSON root content to be an object (dict), got {type(data).__name__}."
        )
    return data


def load_json_metadata(file_path: str | Path) -> dict[str, Any]:
    """Load a JSON metadata sidecar file and verify its root is a dictionary.

    Parameters
    ----------
    file_path:
        Path to an existing ``.json`` file.

    Returns
    -------
    dict[str, Any]
        Parsed JSON object without modifying or inventing field values.
    """
    path = _validate_file_path(file_path, expected_suffix=".json")
    try:
        raw_text = path.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in '{path}': {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Could not read JSON file '{path}': {exc}") from exc

    return validate_json_object(parsed)


def extract_asl_fields(
    metadata: dict[str, Any],
    fields: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Extract ASL-related fields present in ``metadata`` without inventing defaults.

    Parameters
    ----------
    metadata:
        Dictionary loaded from a JSON sidecar file.
    fields:
        Optional sequence of field names to extract. Defaults to all keys in
        :data:`ASL_PARAMETER_SCHEMA`.
    """
    validate_json_object(metadata)
    target_fields = tuple(fields) if fields is not None else tuple(ASL_PARAMETER_SCHEMA)
    return {name: metadata[name] for name in target_fields if name in metadata}


def find_missing_fields(
    metadata: dict[str, Any],
    expected_fields: Sequence[str] | None = None,
) -> list[str]:
    """Return fields from ``expected_fields`` that are absent or set to ``None``."""
    validate_json_object(metadata)
    target_fields = (
        tuple(expected_fields)
        if expected_fields is not None
        else tuple(ASL_PARAMETER_SCHEMA)
    )
    return [
        name for name in target_fields if name not in metadata or metadata[name] is None
    ]


def find_unexpected_types(
    metadata: dict[str, Any],
    schema: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Identify present non-null fields whose value type disagrees with ``schema``."""
    validate_json_object(metadata)
    active_schema = schema if schema is not None else ASL_PARAMETER_SCHEMA
    mismatches: dict[str, dict[str, Any]] = {}

    for field_name, spec in active_schema.items():
        if field_name not in metadata or metadata[field_name] is None:
            continue
        value = metadata[field_name]
        expected_types = spec["expected_types"]
        if not matches_expected_type(value, expected_types):
            mismatches[field_name] = {
                "expected_types": list(expected_types),
                "actual_type": type(value).__name__,
                "value": value,
            }
    return mismatches


def build_normalized_metadata_summary(
    metadata: dict[str, Any],
    source_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build a normalized, non-inventive summary of parsed ASL JSON metadata."""
    validate_json_object(metadata)
    known_fields = extract_asl_fields(metadata)
    missing_fields = find_missing_fields(metadata)
    unexpected_types = find_unexpected_types(metadata)
    extra_fields = sorted(
        key for key in metadata if key not in ASL_PARAMETER_SCHEMA
    )

    return {
        "spec_version": BIDS_SPEC_VERSION,
        "source_path": str(source_path) if source_path is not None else None,
        "total_keys_in_file": len(metadata),
        "present_asl_fields": known_fields,
        "missing_asl_fields": missing_fields,
        "unexpected_types": unexpected_types,
        "extra_fields": extra_fields,
    }


def read_asl_context(file_path: str | Path) -> dict[str, Any]:
    """Read and inspect a BIDS ``*_aslcontext.tsv`` file.

    Returns a dictionary containing the header columns, raw ``volume_types``
    list (if present), total row count, value counts, and any unknown labels.
    Missing columns or unexpected labels are reported transparently rather than
    silently fixed.
    """
    path = _validate_file_path(file_path, expected_suffix=".tsv")
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = [row for row in csv.reader(handle, delimiter="\t") if any(row)]
    except OSError as exc:
        raise ValueError(f"Could not read TSV file '{path}': {exc}") from exc

    if not rows:
        return {
            "source_path": str(path),
            "columns": [],
            "has_volume_type_column": False,
            "num_volumes": 0,
            "volume_types": [],
            "value_counts": {},
            "unknown_volume_types": [],
        }

    columns = [col.strip() for col in rows[0]]
    data_rows = rows[1:]
    has_volume_type = "volume_type" in columns

    if has_volume_type:
        col_idx = columns.index("volume_type")
        volume_types = [
            row[col_idx].strip() if col_idx < len(row) else "" for row in data_rows
        ]
    else:
        volume_types = []

    counts = dict(Counter(volume_types))
    unknown_labels = sorted(
        label for label in counts if label not in VALID_ASL_CONTEXT_TYPES
    )

    return {
        "source_path": str(path),
        "columns": columns,
        "has_volume_type_column": has_volume_type,
        "num_volumes": len(volume_types) if has_volume_type else len(data_rows),
        "volume_types": volume_types,
        "value_counts": counts,
        "unknown_volume_types": unknown_labels,
    }


def build_synthetic_asl_examples() -> dict[str, Any]:
    """Return clearly labelled **synthetic** metadata and TSV examples for Phase 3 demos.

    These dictionaries and strings illustrate complete, missing, mistyped, and
    malformed metadata cases. They do **NOT** represent real patient scans.
    """
    notice = "SYNTHETIC DEMONSTRATION METADATA - NOT REAL PATIENT DATA"

    complete_metadata: dict[str, Any] = {
        "SyntheticDemoNotice": notice,
        "ArterialSpinLabelingType": "PCASL",
        "PostLabelingDelay": 1.8,
        "LabelingDuration": 1.8,
        "M0Type": "Separate",
        "BackgroundSuppression": True,
        "BackgroundSuppressionPulseTime": [1.85, 2.55],
        "MRAcquisitionType": "3D",
        "RepetitionTimePreparation": 4.2,
        "TotalAcquiredPairs": 2,
        "MagneticFieldStrength": 3.0,
        "AcquisitionDuration": 16.8,
    }

    missing_metadata: dict[str, Any] = {
        "SyntheticDemoNotice": notice,
        "ArterialSpinLabelingType": "PCASL",
        "BackgroundSuppression": True,
        "TotalAcquiredPairs": 2,
        # Intentionally omitting PostLabelingDelay, LabelingDuration, M0Type, RepetitionTimePreparation
    }

    incorrect_types_metadata: dict[str, Any] = {
        "SyntheticDemoNotice": notice,
        "ArterialSpinLabelingType": "PCASL",
        "PostLabelingDelay": "1.8s",          # string instead of number
        "LabelingDuration": 1.8,
        "M0Type": "Separate",
        "BackgroundSuppression": "yes",       # string instead of bool
        "RepetitionTimePreparation": 4.2,
        "TotalAcquiredPairs": True,           # bool instead of int
    }

    m0_metadata: dict[str, Any] = {
        "SyntheticDemoNotice": notice,
        "RepetitionTimePreparation": 6.0,
        "MRAcquisitionType": "3D",
        "MagneticFieldStrength": 3.0,
    }

    valid_context_tsv = "volume_type\ncontrol\nlabel\ncontrol\nlabel\n"
    inconsistent_context_tsv = "volume_type\ncontrol\nlabel\ncontrol\nunknown_vol\n"
    invalid_json_text = '{\n  "ArterialSpinLabelingType": "PCASL",\n  "PostLabelingDelay": \n}'

    return {
        "complete_metadata": complete_metadata,
        "missing_metadata": missing_metadata,
        "incorrect_types_metadata": incorrect_types_metadata,
        "m0_metadata": m0_metadata,
        "valid_context_tsv": valid_context_tsv,
        "inconsistent_context_tsv": inconsistent_context_tsv,
        "invalid_json_text": invalid_json_text,
    }
