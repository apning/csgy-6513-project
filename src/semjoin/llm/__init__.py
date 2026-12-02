"""The shared LLM client (vLLM, OpenAI-compatible) and an offline fake for tests."""
from .client import FakeLLM, LLMClient, LLMResponse

__all__ = ["FakeLLM", "LLMClient", "LLMResponse"]
