# AURA-AgentBench v0.2 — Step 4: Multi-Step AI Agent Execution Loop

> **Scope notice:** Step 4 implements the bounded, provider-agnostic execution loop (`loop.py`) and verifies it offline with `MockLLMProvider`. **No real LLM model has been evaluated yet**, no network/API adapters are implemented, and all tasks operate strictly on **synthetic data**.

---

## 1. Key Distinction

It is important to keep three layers clearly separated:

1. **Deterministic Scientific Tools (`tools.py` + `registry.py`)**:
   Python wrappers around AURA-Research Phases 2–7 functions. Given the same inputs, they always return the exact same numbers.
2. **Mock LLM Provider (`providers/mock.py`)**:
   An offline test fixture that replays pre-scripted `ProviderResponse` objects. It makes **zero** network calls and **does not** represent real LLM reasoning.
3. **Agent Execution Loop (`loop.py`)**:
   The orchestrator that connects an `LLMProvider` (mock now, real adapters later) to the `ToolRegistry`, `output_parser.py`, and `tracing.py` within a strict `max_steps` limit.

---

## 2. How the Execution Loop Works (`run_agent_on_task`)

`run_agent_on_task(task, provider, registry, max_steps=6, temperature=0.0) -> AgentResponse`:

1. **Input & Task Validation**:
   - Validates `task` with `validate_task_definition()` (rejects missing fields, answer-leakage keys, and `is_synthetic != True`).
   - Validates `provider` (`LLMProvider` protocol), `registry` (`ToolRegistry`), `max_steps` (`int`, not `bool`, `1 <= max_steps <= 20`), and `temperature` (numeric, not `bool`, finite, `0.0 <= temperature <= 2.0`).
2. **Prompt Construction**:
   - `build_system_prompt()` describes the synthetic MRI/ASL QC role, lists allowed tool JSON schemas, requires tool use for calculations, prohibits invented numbers and clinical diagnoses, and specifies the required JSON output format.
   - `build_user_prompt()` passes the task metadata and inputs without any reference answers.
3. **Bounded Turn Loop (`0 .. max_steps - 1`)**:
   - Calls `provider.generate(messages, tools, temperature)`.
   - **Provider exception**: Caught immediately (no silent retries), secret values are redacted, and a `failed` `AgentResponse` is returned with the trace.
   - **Empty response**: Recorded and returned explicitly as `failed` (`EmptyProviderResponseError`).
   - **Tool calls (`response.has_tool_calls`)**: Each `ToolCall` is dispatched through `registry.dispatch(call)` (supporting multiple calls in one turn). Each `ToolResult` is matched by `call_id` and appended as a `role="tool"` message so the provider sees successes or structured errors on the next turn.
   - **Final text**: Validated with `parse_final_response(response.text, task)` from `output_parser.py`. Valid responses become `AgentResponse(status=parsed.status, ...)`; malformed/incomplete JSON becomes `AgentResponse(status="failed", ...)`.
4. **Infinite-Loop Prevention (`max_steps`)**:
   - If the loop exhausts `max_steps` without a final response, it stops and returns `AgentResponse(status="controlled_failure", error={"error_type": "MaxStepsExceededError", ...})` instead of looping indefinitely or faking completion.

---

## 3. Trace Integration & Security Controls

- Every run builds an `AgentTrace` recording `task_id`, `provider`, `model_name`, UTC ISO 8601 `timestamp`, `temperature`, `max_steps`, sanitized `prompt_messages`, every `AgentStep` (`ProviderResponse` + `ToolResult` + durations), `stop_reason`, cumulative `usage`, `is_synthetic=True`, and `is_mock`.
- Error messages and prompt snapshots pass through `sanitize_trace_data()` before trace assembly.
- `loop.py` has **no** shell execution, **no** arbitrary filesystem access, **no** network imports, and **no** access to `benchmarks/evaluation/references.json`.

---

## 4. Current Limitations

- **Offline mock testing only:** All Step 4 tests use `MockLLMProvider`; real LLM accuracy and tool-selection behavior are not yet measured.
- **No provider adapters yet:** Gemini / OpenAI-compatible adapters belong to Step 5.
- **Synthetic tasks only:** All benchmark inputs remain synthetic phantoms and synthetic ASL fixtures.
- **No evaluation integration yet:** Running `run_agent_on_task` across the full `agent_bench` suite and scoring with `evaluator.py` belongs to later integration steps.
