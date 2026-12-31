"""Unit tests for Phase 6 feature interpretation metadata (no fake XAI scores)."""

from __future__ import annotations

from aura_research.explainability import (
    FEATURE_INTERPRETATION_VERSION,
    FEATURE_INTERPRETATIONS,
    get_feature_interpretation,
    get_interpretation_summary,
    list_features_by_group,
    validate_interpretation_coverage,
)
from aura_research.features import FEATURE_NAMES, FEATURE_SCHEMA

REQUIRED_KEYS = {
    "group",
    "unit",
    "meaning",
    "descriptive_interpretation",
    "descriptive_direction",
    "requires_clinical_context",
    "scientific_limitations",
    "caution",
}


def test_all_44_features_documented_and_match_phase5a() -> None:
    """Every Phase 5A feature must be documented 1:1 with matching group and unit."""
    assert len(FEATURE_NAMES) == 44
    assert len(set(FEATURE_NAMES)) == 44
    assert len(FEATURE_INTERPRETATIONS) == 44

    coverage = validate_interpretation_coverage()
    assert coverage["is_valid"] is True
    assert coverage["expected_count"] == 44
    assert coverage["documented_count"] == 44
    assert coverage["missing"] == []
    assert coverage["extra"] == []
    assert coverage["duplicates_in_schema"] == []
    assert coverage["mismatched_metadata"] == {}


def test_metadata_structure_is_consistent() -> None:
    """Every feature interpretation record must contain all required fields."""
    for spec in FEATURE_SCHEMA:
        name = spec["name"]
        entry = FEATURE_INTERPRETATIONS[name]
        assert REQUIRED_KEYS.issubset(entry.keys()), f"Missing keys for {name}"
        assert isinstance(entry["meaning"], str) and entry["meaning"].strip()
        assert isinstance(entry["descriptive_interpretation"], str) and entry[
            "descriptive_interpretation"
        ].strip()
        assert isinstance(entry["requires_clinical_context"], bool)
        assert isinstance(entry["scientific_limitations"], str) and entry[
            "scientific_limitations"
        ].strip()
        assert isinstance(entry["caution"], str) and entry["caution"].strip()

        fetched = get_feature_interpretation(name)
        assert fetched["found"] is True
        assert fetched["name"] == name
        assert fetched["version"] == FEATURE_INTERPRETATION_VERSION
        assert "disclaimer" in fetched


def test_unknown_and_invalid_feature_names_handled_safely() -> None:
    """Unknown or empty feature lookups return structured not-found dicts safely."""
    unknown = get_feature_interpretation("nonexistent_feature_xyz")
    assert unknown["found"] is False
    assert unknown["reason"] == "unknown_feature"
    assert "disclaimer" in unknown

    empty = get_feature_interpretation("   ")
    assert empty["found"] is False
    assert empty["reason"] == "invalid_or_empty_feature_name"

    bad_type = get_feature_interpretation(None)  # type: ignore[arg-type]
    assert bad_type["found"] is False


def test_group_filtering_and_summary() -> None:
    """Group counts must match the 9/15/9/6/5 breakdown summing to 44."""
    summary = get_interpretation_summary()
    assert summary["version"] == FEATURE_INTERPRETATION_VERSION
    assert summary["total_features"] == 44
    assert summary["group_counts"] == {
        "intensity": 9,
        "temporal": 15,
        "asl": 9,
        "m0": 6,
        "motion_indicator": 5,
    }
    assert len(list_features_by_group()) == 44
    assert len(list_features_by_group("motion_indicator")) == 5
    assert list_features_by_group("nonexistent_group") == []
