"""Provider-agnostic protocol for LLM adapters in AURA-AgentBench v0.2."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from aura_research.llm_agent.interfaces import ProviderResponse


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal interface implemented by every LLM provider adapter.

    Any adapter (mock, Gemini, OpenAI-compatible, or local model) implements
    this protocol so the agent loop and evaluator stay provider-independent.
    """

    provider_name: str
    model_name: str

    def generate(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
        temperature: float = 0.0,
    ) -> ProviderResponse:
        """Generate the next normalized response from conversation messages and tools."""
        ...
