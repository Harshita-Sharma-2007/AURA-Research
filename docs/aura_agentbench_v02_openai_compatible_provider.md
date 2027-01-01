# AURA-AgentBench v0.2 — Step 5: OpenAI-Compatible Provider Adapter

> **Scope notice:** This module implements an OpenAI-compatible HTTP adapter using Python's standard library. **No real LLM or external API has been tested** (all Step 5 tests use mocked HTTP responses offline), and actual compatibility depends on each server or provider's Chat Completions API implementation.

---

## 1. What the Adapter Does

`OpenAICompatibleProvider` in `src/aura_research/llm_agent/providers/openai_compatible.py` implements the `LLMProvider` protocol (`providers/base.py`), allowing `run_agent_on_task()` (`loop.py`) to communicate with any OpenAI-style `/v1/chat/completions` endpoint without modifying Steps 1–4.

It handles:

- converting internal loop messages (including `assistant` `tool_calls` and `tool` results) into OpenAI Chat Completions JSON;
- converting `ToolRegistry.schemas()` into OpenAI `"type": "function"` tool definitions;
- sending `POST` requests via `urllib.request` with configurable timeout and optional `Authorization: Bearer ...` header;
- parsing text responses, multiple `tool_calls`, `finish_reason`, and integer token `usage` counts into `ProviderResponse`;
- scrubbing API keys and secret environment-variable values from any error text.

---

## 2. Environment Variable Configuration

| Variable | Purpose | Required | Default |
| :--- | :--- | :--- | :--- |
| `AURA_LLM_BASE_URL` | Base URL or `/chat/completions` endpoint | Yes (or `base_url=` arg) | — |
| `AURA_LLM_MODEL` | Model identifier sent in request payload | Yes (or `model_name=` arg) | — |
| `AURA_LLM_API_KEY` | Bearer token for authenticated endpoints | No (optional for local servers) | `None` |
| `AURA_LLM_TIMEOUT` | HTTP request timeout in seconds (`> 0`) | No | `30.0` |

Never hardcode API keys in source files or commit them to Git.

---

## 3. Configuring Local vs. Cloud Endpoints

- **Local OpenAI-compatible server (no API key needed):**
  Set `AURA_LLM_BASE_URL=http://localhost:11434/v1` (or your local server port) and `AURA_LLM_MODEL=<your-local-model>`, leaving `AURA_LLM_API_KEY` unset.
- **Cloud OpenAI-compatible endpoint (future use with key):**
  Set `AURA_LLM_BASE_URL` to the provider's `/v1` base URL, `AURA_LLM_MODEL` to the target model name, and `AURA_LLM_API_KEY` in your shell environment only.

---

## 4. Running Tests (Offline)

All Step 5 tests mock `urllib.request.urlopen` and require **no internet access** and **no API key**:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_openai_compatible_provider.py -v
```

---

## 5. Current Limitations

- **Mocked verification only:** No live local or cloud LLM endpoint has been called or benchmarked.
- **Provider API differences:** Compatibility varies across third-party servers (some endpoints differ in `tool_calls` support, `finish_reason` values, or `usage` reporting).
- **No silent retries:** HTTP, connection, timeout, and malformed-JSON errors raise `OpenAICompatibleProviderError` immediately so `loop.py` records an explicit failure.
- **Synthetic tasks only:** Benchmark tasks remain synthetic phantoms and synthetic ASL fixtures.
