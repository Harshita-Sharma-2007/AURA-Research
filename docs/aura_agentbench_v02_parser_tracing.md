# AURA-AgentBench v0.2 — Step 3: Output Parser and Execution Tracing

> **Scope notice:** The modules documented here validate final model outputs and safely record execution traces. **They do not themselves execute an AI agent**, do not connect to any LLM provider API, and operate strictly on **synthetic data**.

---

## 1. Files Implemented

- `src/aura_research/llm_agent/output_parser.py` — strict RFC 8259 JSON parser and schema validator for raw final LLM responses.
- `src/aura_research/llm_agent/tracing.py` — safe UTC-timestamped serialization, secret redaction, persistence, and loading for `AgentTrace` and `AgentStep`.
- `tests/test_llm_output_parser.py` — unit tests for valid statuses, malformed/empty JSON, missing fields, invalid errors, and reference isolation.
- `tests/test_llm_tracing.py` — unit tests for serialization, round-trip persistence, UTC validation, secret redaction, corrupted files, path traversal protection, and evaluation-directory protection.

---

## 2. Why an Agent Needs Output Parsing

An LLM produces raw text rather than guaranteed typed Python objects. Without strict parsing, an agent run could silently accept:

- truncated or malformed JSON,
- non-standard constants such as bare `NaN` or `Infinity`,
- missing required benchmark fields declared in `task["required_output_fields"]`,
- unexpected top-level keys, or
- an error payload disguised under `"status": "completed"`.

`output_parser.py` enforces the exact contract expected by `AgentResponse` and the task schema before results reach the independent evaluator.

---

## 3. Final Response Validation (`output_parser.py`)

Expected top-level JSON structure:

```json
{
  "status": "completed",
  "output": {},
  "error": null
}
```

### Public API

- `OutputParseError(ValueError)` — structured exception carrying `error_type`, `message`, and `details` (no tracebacks).
- `ParsedFinalResponse` — frozen dataclass containing `ok`, `status`, `output`, `error`, `raw_text`, and `parse_error`.
- `parse_final_response(raw_text, task) -> ParsedFinalResponse` — validates raw text without raising on bad model output.
- `parse_final_response_or_raise(raw_text, task) -> ParsedFinalResponse` — same validation, raising `OutputParseError` on failure.

### Validation Rules

1. `task` is validated through `aura_research.agent_bench.schema.validate_task_definition()`, ensuring `required_output_fields` is present and no answer-leakage keys exist.
2. `raw_text` must be a non-empty string containing strict JSON whose top-level value is an object (`dict`). Bare `NaN` / `Infinity` / `-Infinity` are rejected.
3. Top-level keys are restricted strictly to `{"status", "output", "error"}`.
4. `status` must match `VALID_AGENT_STATUSES` from `interfaces.py`: `completed`, `error_handled`, `controlled_failure`, or `failed`.
5. `output` must always be present:
   - `completed`, `error_handled`, `controlled_failure`: must be a `dict` containing every key in `task["required_output_fields"]`.
   - `failed`: must be a `dict` or `null`.
6. `error` handling is consistent across statuses:
   - `completed`: must be `null` (or omitted, normalized to `None`).
   - `error_handled`, `controlled_failure`, `failed`: must be present and a `dict[str, str]` containing non-empty `error_type` and `message` strings (optional string fields such as `step` are preserved).
7. `references.json` is never imported, opened, or referenced.

---

## 4. Execution Tracing (`tracing.py`)

Execution traces preserve an auditable record of how an agent run unfolded, supporting reproducibility and post-hoc debugging.

### Public API

- `utc_now_iso() -> str` — current UTC time in ISO 8601 format.
- `sanitize_trace_data(obj) -> Any` — recursive copy with secret redaction.
- `serialize_step(step: AgentStep) -> dict` — redacted JSON-serializable step dict.
- `serialize_trace(trace: AgentTrace) -> dict` — redacted JSON-serializable trace dict with `trace_schema_version` (`0.2.0`) and `recorded_at_utc`.
- `build_safe_trace_path(filename, base_dir=None) -> Path` — traversal-safe `.json` path under `experiments/agent_runs/` (or an explicit `base_dir`).
- `save_trace(trace, output_path=None, *, filename=None, base_dir=None) -> Path` — writes strict UTF-8 JSON (`allow_nan=False`).
- `load_trace(path) -> dict` — safely reads, validates structure, and re-redacts saved trace JSON without executing any loaded content.

### Information Recorded

- `trace_schema_version` and `recorded_at_utc` (UTC ISO 8601)
- `task_id`, `provider`, `model_name`, and normalized UTC `timestamp`
- `temperature` and `max_steps`
- `prompt_messages` (redacted)
- `steps` (`step_index`, model response text/tool calls, tool results, errors, `duration_seconds`)
- `stop_reason` and `usage` token counts
- `is_synthetic` and `is_mock` flags

---

## 5. Secret Redaction & Intentionally Excluded Data

`tracing.py` redacts:

- any dictionary key containing `API_KEY`, `SECRET`, `TOKEN`, or `PASSWORD` (case-insensitive), **except** non-boolean integer counts inside `usage` dicts (so `prompt_tokens`, `completion_tokens`, and `total_tokens` remain intact);
- any active environment-variable value whose variable name contains those four tags (length ≥ 8);
- inline credential assignments matching `<TAG>=...`, `<TAG>: ...`, or `Bearer <token>`.

Intentionally excluded:

- API keys, secrets, tokens, and passwords;
- raw Python stack traces;
- patient or clinical MRI data;
- benchmark reference answers (`benchmarks/evaluation/references.json`);
- any trace output targeting `benchmarks/evaluation/` (explicitly blocked).

---

## 6. Path Safety

- Default trace directory: `experiments/agent_runs/`.
- `build_safe_trace_path()` allows `.json` basenames only and rejects `/`, `\`, `..`, Windows drive letters, null bytes, and non-`.json` extensions.
- Any `output_path` or `base_dir` resolving inside `benchmarks/evaluation/` raises `ValueError`.

---

## 7. Current Limitations

- **Not an agent runner:** Parsing and tracing alone do not run tool loops or call any LLM.
- **Synthetic only:** All tests and fixtures are synthetic offline test artifacts, not real MRI experiments or real model outputs.
- **Heuristic redaction:** Pattern-based string redaction reduces credential-leak risk but is not a substitute for keeping secrets out of prompts in the first place.
- **Strict JSON constants:** `output_parser.py` and `save_trace()` reject bare `NaN`/`Infinity`; scientific callers should represent unavailable values as `null` (`None`).
- **Schema check only on load:** `load_trace()` validates required top-level and step keys structurally and returns a redacted dictionary rather than reconstructing live executable objects.
