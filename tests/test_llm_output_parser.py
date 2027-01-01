"""Unit tests for AURA-AgentBench v0.2 strict output parser (Step 3)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from aura_research.llm_agent.interfaces import ProviderResponse
from aura_research.llm_agent.output_parser import (
    OutputParseError,
    parse_final_response,
    parse_final_response_or_raise,
)
from aura_research.llm_agent.providers.mock import MockLLMProvider


def _make_task(
    task_id: str = "MRI-001",
    required_output_fields: list[str] | None = None,
) -> dict:
    """Create a minimal valid synthetic task definition (zero reference answers)."""
    return {
        "schema_version": "0.1.0",
        "task_id": task_id,
        "title": "Synthetic inspection task",
        "category": "mri_inspection",
        "task_type": "inspect_nifti",
        "description": "Test task for offline parser verification.",
        "is_synthetic": True,
        "data_notice": "Synthetic test data only.",
        "inputs": {"shape": [8, 8, 6]},
        "required_output_fields": (
            ["shape", "ndim"]
            if required_output_fields is None
            else required_output_fields
        ),
        "reused_modules": ["aura_research.data_processing.nifti_inspection"],
        "limitations": ["Synthetic unit-test fixture only."],
    }


def test_valid_completed_response_with_mock_provider() -> None:
    task = _make_task()
    raw = json.dumps(
        {
            "status": "completed",
            "output": {"shape": [8, 8, 6], "ndim": 3},
            "error": None,
        }
    )
    provider = MockLLMProvider(
        scripted_responses=[
            ProviderResponse(
                text=raw,
                tool_calls=(),
                provider="mock",
                model_name="mock-scripted-v1",
            )
        ]
    )
    response = provider.generate(messages=[{"role": "user", "content": "Run"}], tools=[])
    parsed = parse_final_response(response.text, task)

    assert parsed.ok is True
    assert parsed.status == "completed"
    assert parsed.output == {"shape": [8, 8, 6], "ndim": 3}
    assert parsed.error is None
    assert parsed.parse_error is None
    assert parsed.to_dict()["ok"] is True

    # Omitting error on a completed response is normalized consistently to None.
    omitted_err = json.dumps(
        {"status": "completed", "output": {"shape": [8, 8, 6], "ndim": 3}}
    )
    parsed_omitted = parse_final_response(omitted_err, task)
    assert parsed_omitted.ok is True
    assert parsed_omitted.error is None


def test_valid_error_handled_controlled_failure_and_failed_responses() -> None:
    err_task = _make_task(
        task_id="MRI-002",
        required_output_fields=["has_error", "error_type"],
    )

    error_handled = json.dumps(
        {
            "status": "error_handled",
            "output": {"has_error": True, "error_type": "FileNotFoundError"},
            "error": {
                "step": "nifti_loading",
                "error_type": "FileNotFoundError",
                "message": "Synthetic file missing.",
            },
        }
    )
    parsed_handled = parse_final_response(error_handled, err_task)
    assert parsed_handled.ok is True
    assert parsed_handled.status == "error_handled"
    assert parsed_handled.error is not None
    assert parsed_handled.error["error_type"] == "FileNotFoundError"

    controlled_failure = json.dumps(
        {
            "status": "controlled_failure",
            "output": {"has_error": True, "error_type": "ValueError"},
            "error": {
                "error_type": "ValueError",
                "message": "Mismatched mask shape.",
            },
        }
    )
    parsed_cf = parse_final_response_or_raise(controlled_failure, err_task)
    assert parsed_cf.ok is True
    assert parsed_cf.status == "controlled_failure"

    failed_null_output = json.dumps(
        {
            "status": "failed",
            "output": None,
            "error": {
                "error_type": "ToolExecutionError",
                "message": "Unable to complete task.",
            },
        }
    )
    parsed_failed = parse_final_response(failed_null_output, err_task)
    assert parsed_failed.ok is True
    assert parsed_failed.status == "failed"
    assert parsed_failed.output is None


@pytest.mark.parametrize(
    "raw_input,expected_error_type",
    [
        ("", "EmptyResponseError"),
        ("   \n\t  ", "EmptyResponseError"),
        ("{not valid json", "MalformedJSONError"),
        ('{"status": "completed", "output": {"shape": [NaN], "ndim": 3}, "error": null}', "MalformedJSONError"),
        ("[1, 2, 3]", "NonObjectJSONError"),
        ('"just a string"', "NonObjectJSONError"),
        ("42", "NonObjectJSONError"),
        (None, "InvalidResponseTypeError"),
    ],
)
def test_malformed_empty_and_non_object_inputs(
    raw_input: object,
    expected_error_type: str,
) -> None:
    task = _make_task()
    parsed = parse_final_response(raw_input, task)

    assert parsed.ok is False
    assert parsed.status is None
    assert parsed.output is None
    assert parsed.parse_error is not None
    assert parsed.parse_error["error_type"] == expected_error_type
    assert "Traceback" not in json.dumps(parsed.to_dict())


def test_status_output_required_fields_and_unexpected_keys() -> None:
    task = _make_task(required_output_fields=["shape", "ndim"])

    # Missing status
    no_status = parse_final_response(
        json.dumps({"output": {"shape": [1], "ndim": 1}, "error": None}),
        task,
    )
    assert no_status.ok is False
    assert no_status.parse_error["error_type"] == "MissingStatusError"

    # Unsupported status
    bad_status = parse_final_response(
        json.dumps({"status": "success", "output": {"shape": [1], "ndim": 1}, "error": None}),
        task,
    )
    assert bad_status.ok is False
    assert bad_status.parse_error["error_type"] == "UnsupportedStatusError"

    # Missing output
    no_output = parse_final_response(
        json.dumps({"status": "completed", "error": None}),
        task,
    )
    assert no_output.ok is False
    assert no_output.parse_error["error_type"] == "MissingOutputError"

    # Invalid output type for completed and failed
    bad_output = parse_final_response(
        json.dumps({"status": "completed", "output": ["not", "a", "dict"], "error": None}),
        task,
    )
    assert bad_output.ok is False
    assert bad_output.parse_error["error_type"] == "InvalidOutputTypeError"

    bad_failed_output = parse_final_response(
        json.dumps(
            {
                "status": "failed",
                "output": "not-a-dict",
                "error": {"error_type": "Err", "message": "boom"},
            }
        ),
        task,
    )
    assert bad_failed_output.ok is False
    assert bad_failed_output.parse_error["error_type"] == "InvalidOutputTypeError"

    # Missing required output fields
    missing_req = parse_final_response(
        json.dumps({"status": "completed", "output": {"shape": [8, 8, 6]}, "error": None}),
        task,
    )
    assert missing_req.ok is False
    assert missing_req.parse_error["error_type"] == "MissingRequiredOutputFieldsError"
    assert missing_req.parse_error["details"] == ["ndim"]

    # Unexpected top-level key
    extra_key = parse_final_response(
        json.dumps(
            {
                "status": "completed",
                "output": {"shape": [8, 8, 6], "ndim": 3},
                "error": None,
                "expected_output": {},
            }
        ),
        task,
    )
    assert extra_key.ok is False
    assert extra_key.parse_error["error_type"] == "UnexpectedTopLevelKeysError"

    with pytest.raises(OutputParseError) as exc_info:
        parse_final_response_or_raise(
            json.dumps({"status": "completed", "output": {}, "error": None}),
            task,
        )
    assert exc_info.value.error_type == "MissingRequiredOutputFieldsError"


@pytest.mark.parametrize(
    "payload,expected_error_type",
    [
        (
            {
                "status": "completed",
                "output": {"shape": [8, 8, 6], "ndim": 3},
                "error": {"error_type": "Err", "message": "should not be here"},
            },
            "InvalidErrorStructureError",
        ),
        (
            {
                "status": "error_handled",
                "output": {"shape": [8, 8, 6], "ndim": 3},
            },
            "MissingErrorFieldError",
        ),
        (
            {
                "status": "error_handled",
                "output": {"shape": [8, 8, 6], "ndim": 3},
                "error": None,
            },
            "InvalidErrorStructureError",
        ),
        (
            {
                "status": "controlled_failure",
                "output": {"shape": [8, 8, 6], "ndim": 3},
                "error": {"error_type": "ValueError"},
            },
            "InvalidErrorStructureError",
        ),
        (
            {
                "status": "failed",
                "output": None,
                "error": {"error_type": "Err", "message": 123},
            },
            "InvalidErrorStructureError",
        ),
        (
            {
                "status": "failed",
                "output": None,
                "error": {"error_type": "   ", "message": "empty type"},
            },
            "InvalidErrorStructureError",
        ),
    ],
)
def test_invalid_error_structure_rejected(
    payload: dict,
    expected_error_type: str,
) -> None:
    task = _make_task()
    parsed = parse_final_response(json.dumps(payload), task)
    assert parsed.ok is False
    assert parsed.parse_error["error_type"] == expected_error_type


def test_parser_never_accesses_reference_answers() -> None:
    source = Path("src/aura_research/llm_agent/output_parser.py").read_text(encoding="utf-8")
    assert "references.json" not in source.replace("Never accesses ``benchmarks/evaluation/references.json``", "")
    assert "load_references" not in source

    task = _make_task()
    real_open = Path.open

    def _guard_open(self: Path, *args, **kwargs):
        assert "references.json" not in str(self)
        return real_open(self, *args, **kwargs)

    with patch.object(Path, "open", _guard_open):
        parsed = parse_final_response(
            json.dumps(
                {
                    "status": "completed",
                    "output": {"shape": [8, 8, 6], "ndim": 3},
                    "error": None,
                }
            ),
            task,
        )
    assert parsed.ok is True
    assert "agent_bench.loader" not in source
