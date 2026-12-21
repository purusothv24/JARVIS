from __future__ import annotations

from typing import Any, Dict

from app.ai.exceptions import ProviderError
from app.ai.interfaces.model_provider import BaseModelProvider
from app.ai.models import ModelRequest, ModelResponse, ModelMessage


class MockModelProvider(BaseModelProvider):
    """Deterministic provider that works without internet or credentials."""

    name = "mock"
    supports_async = True

    def __init__(self, name: str | None = None, **kwargs: Any) -> None:
        super().__init__(name=name, **kwargs)

    def generate(self, request: ModelRequest) -> ModelResponse:
        self.validate_request(request)
        last_message = request.messages[-1].content.strip() if request.messages else ""
        content = self._build_response(last_message)
        return ModelResponse(
            content=content,
            model=request.model,
            provider=self.name,
            usage={"prompt_tokens": len(last_message.split()), "completion_tokens": len(content.split())},
            finish_reason="stop",
            metadata={"provider": "mock", "response_type": "deterministic"},
        )

    async def generate_async(self, request: ModelRequest) -> ModelResponse:
        return self.generate(request)

    def get_status(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "implementation": type(self).__name__,
            "dependency_available": True,
            "credentials_required": False,
            "credentials_configured": None,
            "simulated": True,
            "live_connectivity_verified": False,
        }

    def _build_response(self, prompt: str) -> str:
        if not prompt:
            return "JARVIS mock response: Systems are operational."
        normalized = prompt.strip()
        if normalized.lower() in {"hello", "hello jarvis", "hi", "hi jarvis"}:
            return "JARVIS mock response: Hello. Systems are operational."
        return f"JARVIS mock response: {normalized}"
