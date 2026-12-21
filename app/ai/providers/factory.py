from __future__ import annotations

from typing import Any

from app.ai.exceptions import ModelNotFoundError
from app.ai.interfaces.model_provider import BaseModelProvider
from app.ai.providers.mock_provider import MockModelProvider
from app.ai.providers.gemini_provider import GeminiModelProvider
from app.ai.providers.ollama_provider import OllamaModelProvider
from app.ai.providers.openai_provider import OpenAIModelProvider


def create_provider(name: str | None = None, **kwargs: Any) -> BaseModelProvider:
    """Create a provider instance by name while keeping mock behavior as the safe default."""
    provider_name = (name or "mock").strip().lower()
    if provider_name == "mock":
        return MockModelProvider(name="mock", **kwargs)
    if provider_name in {"openai", "openai-compatible", "gpt"}:
        return OpenAIModelProvider(
            api_key=kwargs.get("api_key"),
            model=kwargs.get("model", "gpt-4o-mini"),
            base_url=kwargs.get("base_url"),
        )
    if provider_name == "gemini":
        return GeminiModelProvider(
            api_key=kwargs.get("gemini_api_key", ""),
            model=kwargs.get("gemini_model", ""),
            timeout=float(kwargs.get("timeout", 10.0)),
        )
    if provider_name == "ollama":
        return OllamaModelProvider(
            base_url=kwargs.get("ollama_base_url", "http://127.0.0.1:11434"),
            model=kwargs.get("ollama_model", ""),
            timeout=float(kwargs.get("timeout", 10.0)),
        )
    raise ModelNotFoundError(f"Unsupported AI provider: {name}")
