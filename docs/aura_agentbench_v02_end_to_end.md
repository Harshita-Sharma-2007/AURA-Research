# AURA-AgentBench v0.2 — Step 6: End-to-End Integration & Benchmark Execution

> **Scope notice:** All v0.2 end-to-end verification to date uses `MockLLMProvider` with deterministic scripted turns on **synthetic MRI/ASL data**. Mock pass/completion counts verify software integration only and **do not represent real LLM benchmark performance** or clinical validity.

---

## 1. Overall Architecture

AURA-AgentBench v0.2 connects six modular components inside `src/aura_research/llm_agent/`:

1. **Interfaces & Mock (`interfaces.py`, `providers/base.py`, `providers/mock.py`)**: Typed data contracts (`ToolCall`, `ToolResult`, `ProviderResponse`, `AgentStep`, `AgentTrace`, `AgentResponse`) and the provider-agnostic `LLMProvider` protocol.
2. **Scientific Tool Registry (`tools.py`, `registry.py`)**: Six sandboxed synthetic scientific wrappers (`inspect_synthetic_nifti`, `load_nifti_path`, `validate_asl_metadata`, `compute_intensity_qc`, `compute_temporal_qc`, `run_asl_qc_workflow`) dispatched through strict schema validation.
3. **Output Parser & Tracing (`output_parser.py`, `tracing.py`)**: Strict RFC 8259 JSON final-response validation and UTC-timestamped, secret-redacted execution trace persistence.
4. **Agent Execution Loop (`loop.py`)**: Bounded multi-turn `run_agent_on_task()` loop with `max_steps` and `temperature` guards.
5. **Provider Adapter (`providers/openai_compatible.py`)**: Stdlib-only Chat Completions HTTP adapter supporting local or remote endpoints via environment variables.
6. **End-to-End Benchmark Runner & CLI (`benchmark_runner.py`, `cli.py`)**: Multi-task orchestration, independent v0.1 evaluator integration, JSON report export, and safe CLI defaults.

---

## 2. How Execution & Evaluation Stay Separated

`run_agent_benchmark()` in `benchmark_runner.py` enforces strict two-phase isolation:

1. **Phase A (Execution):** Loads tasks via `load_all_tasks()`, initializes `build_default_tool_registry()`, and executes each task in deterministic order via `run_agent_on_task()`. Reference answers are **never** loaded or passed to the provider.
2. **Phase B (Independent Evaluation):** Only after all `AgentResponse` objects are collected (and when `evaluate=True`) does `run_agent_benchmark()` call `load_references()` and `evaluate_benchmark_suite()` from v0.1 `agent_bench/`.

---

## 3. Running the Offline Mock Benchmark (CLI)

The v0.2 CLI (`python -m aura_research.llm_agent.cli`) is separate from the v0.1 CLI (`python -m aura_research.agent_bench`) and **defaults to `MockLLMProvider`** (zero network calls, zero API keys):

```powershell
# List all available benchmark tasks
.\.venv\Scripts\python.exe -m aura_research.llm_agent.cli list

# Run selected tasks with the default offline mock provider
.\.venv\Scripts\python.exe -m aura_research.llm_agent.cli run --tasks MRI-001 QC-001

# Run all 8 tasks, save traces and a JSON report (outside benchmarks/evaluation/)
.\.venv\Scripts\python.exe -m aura_research.llm_agent.cli run --all --save-traces --output experiments/agent_runs/mock_v02_report.json
```

---

## 4. Configuring a Real OpenAI-Compatible Provider Later

To run against an external or local OpenAI-compatible server later, explicitly select `--provider openai_compatible` and configure:

- `AURA_LLM_BASE_URL` (or `--base-url`)
- `AURA_LLM_MODEL` (or `--model`)
- `AURA_LLM_API_KEY` (optional for local servers; read from environment only)
- `AURA_LLM_TIMEOUT` (optional, default `30.0` seconds)

---

## 5. Reports, Traces, and Security Safeguards

- JSON reports distinguish `"execution_mode": "mock_integration_verification"` from `"llm_provider_run"`, record `is_mock_provider` and `is_synthetic`, and pass through `sanitize_trace_data()` before writing.
- Saved traces go to `experiments/agent_runs/` (or an explicit `--trace-dir`), never into `benchmarks/evaluation/`.
- `write_v02_report()` blocks writing v0.2 reports into `benchmarks/evaluation/`.

---

## 6. Current Limitations

- **Mock verification only:** No live local or cloud LLM has been benchmarked yet.
- **Synthetic data only:** All 8 tasks operate solely on deterministic synthetic MRI/ASL fixtures.
- **No clinical claims:** Outputs verify software/workflow execution and structural correctness, not diagnostic accuracy or real-world MRI quality.
