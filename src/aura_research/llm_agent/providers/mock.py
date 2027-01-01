"""Deterministic offline mock LLM provider for AURA-AgentBench v0.2 testing.

IMPORTANT:
- Performs **zero network calls** and reads **no API keys**.
- Replays pre-scripted :class:`ProviderResponse` objects in exact order so
  agent logic, error handling, and output parsing can be tested offline.
- Outputs from this provider are **test fixtures**, NOT real LLM results.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from aura_research.llm_agent.interfaces import ProviderResponse

MOCK_DISCLAIMER = (
    "Deterministic offline mock provider for software testing only. "
    "NOT a real LLM and produces NO real model outputs."
)


class MockLLMProvider:
    """Scripted, deterministic mock implementing :class:`LLMProvider`."""

    def __init__(
        self,
        scripted_responses: Sequence[ProviderResponse],
        provider_name: str = "mock",
        model_name: str = "mock-scripted-v1",
    ) -> None:
        if isinstance(scripted_responses, (str, bytes, dict)) or not isinstance(
            scripted_responses, Sequence
        ):
            raise TypeError(
                "scripted_responses must be a sequence of ProviderResponse objects, "
                f"got {type(scripted_responses).__name__}."
            )
        if not isinstance(provider_name, str) or not provider_name.strip():
            raise ValueError("provider_name must be a non-empty string.")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        validated: list[ProviderResponse] = []
        for idx, item in enumerate(scripted_responses):
            if not isinstance(item, ProviderResponse):
                raise TypeError(
                    f"scripted_responses[{idx}] must be a ProviderResponse, "
                    f"got {type(item).__name__}."
                )
            validated.append(item)

        self._responses: tuple[ProviderResponse, ...] = tuple(validated)
        self._cursor: int = 0
        self.provider_name: str = provider_name
        self.model_name: str = model_name
        self.calls: list[dict[str, Any]] = []

    @property
    def remaining(self) -> int:
        """Number of unconsumed scripted responses left."""
        return len(self._responses) - self._cursor

    def reset(self) -> None:
        """Rewind the response cursor and clear recorded call history."""
        self._cursor = 0
        self.calls.clear()

    def generate(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
        temperature: float = 0.0,
    ) -> ProviderResponse:
        """Return the next scripted :class:`ProviderResponse` without network access."""
        if isinstance(messages, (str, bytes, dict)) or not isinstance(messages, Sequence):
            raise TypeError(
                f"messages must be a sequence of dicts, got {type(messages).__name__}."
            )
        if isinstance(tools, (str, bytes, dict)) or not isinstance(tools, Sequence):
            raise TypeError(
                f"tools must be a sequence of dicts, got {type(tools).__name__}."
            )
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise TypeError(
                f"temperature must be a number, got {type(temperature).__name__}."
            )
        if not math.isfinite(float(temperature)) or temperature < 0.0:
            raise ValueError(
                f"temperature must be finite and >= 0, got {temperature!r}."
            )

        if self._cursor >= len(self._responses):
            raise IndexError(
                "MockLLMProvider has no more scripted responses to return "
                f"(consumed {self._cursor}/{len(self._responses)})."
            )

        self.calls.append(
            {
                "messages": [dict(msg) for msg in messages],
                "tools": [dict(tool) for tool in tools],
                "temperature": float(temperature),
            }
        )
        response = self._responses[self._cursor]
        self._cursor += 1
        return response
