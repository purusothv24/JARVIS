from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterable, Iterator, Optional

from app.ai.exceptions import ProviderError
from app.ai.models import ModelRequest, ModelResponse, ModelResponseChunk


class BaseModelProvider(ABC):
    """Common interface all model providers must implement."""

    name: str = "base_provider"
    supports_async: bool = False

    def __init__(self, name: str | None = None, **kwargs: Any) -> None:
        if name:
            self.name = name

    @abstractmethod
    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate a response from the configured model provider."""

    async def generate_async(self, request: ModelRequest) -> ModelResponse:
        """Optional async implementation for network-based providers."""
        return self.generate(request)

    def stream(self, request: ModelRequest) -> Iterable[ModelResponseChunk]:
        """Default single-chunk response for providers without native streaming."""
        response = self.generate(request)
        yield ModelResponseChunk(content_delta=response.content, metadata={"provider": response.provider, "model": response.model}, finish_reason=response.finish_reason)

    def validate_request(self, request: ModelRequest) -> None:
        if not request.model:
            raise ProviderError("Model name cannot be empty.")
        if not request.messages:
            raise ProviderError("At least one message is required.")

    def get_status(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "implementation": type(self).__name__,
            "dependency_available": None,
            "credentials_required": None,
            "credentials_configured": None,
            "simulated": False,
            "live_connectivity_verified": False,
        }

    @property
    def display_name(self) -> str:
        return self.name
