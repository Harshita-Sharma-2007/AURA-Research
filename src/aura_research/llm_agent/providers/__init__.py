"""LLM provider protocol and offline mock adapter for AURA-AgentBench v0.2.

External provider adapters (Gemini, OpenAI-compatible) are intentionally NOT
implemented in Step 1.
"""

from aura_research.llm_agent.providers.base import LLMProvider
from aura_research.llm_agent.providers.mock import MOCK_DISCLAIMER, MockLLMProvider

__all__ = [
    "LLMProvider",
    "MOCK_DISCLAIMER",
    "MockLLMProvider",
]
