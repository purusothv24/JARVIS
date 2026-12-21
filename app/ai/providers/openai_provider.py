from __future__ import annotations

import asyncio
from typing import Any, Dict, List

from app.ai.exceptions import (
    AuthenticationError,
    InvalidRequestError,
    ProviderError,
    ProviderUnavailableError,
    RateLimitError,
    TimeoutError as AITimeoutError,
)
from app.ai.interfaces.model_provider import BaseModelProvider
from app.ai.models import ModelMessage, ModelRequest, ModelResponse, ToolCall

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore


class OpenAIModelProvider(BaseModelProvider):
    """Production OpenAI-compatible provider implementation behind the JARVIS model interface."""

    name = "openai"
    supports_async = True

    def __init__(self, api_key: str | None = None, model: str = "gpt-4o-mini", base_url: str | None = None, **kwargs: Any) -> None:
        super().__init__(name=self.name, **kwargs)
        self.api_key = api_key or ""
        self.model = model
        self.base_url = base_url
        self.client = (
            OpenAI(api_key=self.api_key, base_url=self.base_url)
            if OpenAI is not None and self.api_key
            else None
        )

    def get_status(self) -> dict[str, Any]:
        dependency_available = OpenAI is not None
        credentials_configured = bool(self.api_key)
        return {
            "provider": self.name,
            "implementation": type(self).__name__,
            "dependency_available": dependency_available,
            "credentials_required": True,
            "credentials_configured": credentials_configured,
            "available": dependency_available and credentials_configured,
            "simulated": False,
            "live_connectivity_verified": False,
        }

    def _translate_messages(self, messages: List[ModelMessage]) -> List[Dict[str, str]]:
        translated: List[Dict[str, str]] = []
        for message in messages:
            translated.append({"role": str(message.role.value).lower(), "content": message.content})
        return translated

    def _translate_tools(self, tools: List[ToolCall]) -> List[Dict[str, Any]] | None:
        if not tools:
            return None
        return [{"type": "function", "function": {"name": tool.name, "arguments": tool.arguments}} for tool in tools]

    def generate(self, request: ModelRequest) -> ModelResponse:
        self.validate_request(request)
        if not self.api_key:
            raise AuthenticationError("OpenAI API key is missing. Set AI_API_KEY in the environment.")
        if self.client is None:
            raise ProviderUnavailableError(
                "The OpenAI SDK is not installed. Install the optional openai dependency."
            )
        try:
            response = self.client.chat.completions.create(
                model=request.model or self.model,
                messages=self._translate_messages(request.messages),
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                timeout=request.timeout,
                tools=self._translate_tools(request.tools),
            )
        except Exception as exc:  # pragma: no cover - normalized by orchestrator
            self._raise_provider_error(exc)

        content = ""
        if response.choices:
            content = response.choices[0].message.content or ""

        tool_calls: List[ToolCall] = []
        if response.choices and getattr(response.choices[0].message, "tool_calls", None):
            for item in response.choices[0].message.tool_calls:
                tool_calls.append(ToolCall(name=item.function.name, arguments=item.function.arguments, call_id=getattr(item, "id", "")))

        usage = {}
        if getattr(response, "usage", None):
            usage = {
                "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                "completion_tokens": getattr(response.usage, "completion_tokens", 0),
                "total_tokens": getattr(response.usage, "total_tokens", 0),
            }

        finish_reason = response.choices[0].finish_reason if response.choices else None
        return ModelResponse(
            content=content,
            model=getattr(response.model, "__str__", lambda: self.model)(),
            provider=self.name,
            usage=usage,
            finish_reason=finish_reason,
            metadata={"request_id": getattr(response, "id", "")},
            tool_calls=tool_calls,
        )

    async def generate_async(self, request: ModelRequest) -> ModelResponse:
        return await asyncio.to_thread(self.generate, request)

    def _raise_provider_error(self, exc: Exception) -> None:
        message = str(exc)
        lowered = message.lower()
        if "api key" in lowered or "authentication" in lowered or "unauthorized" in lowered:
            raise AuthenticationError("OpenAI authentication failed.") from None
        if "rate limit" in lowered or "too many requests" in lowered:
            raise RateLimitError("OpenAI request rate limit exceeded.") from None
        if "timeout" in lowered:
            raise AITimeoutError("OpenAI request timed out.") from None
        if "not found" in lowered or "model" in lowered and "not" in lowered:
            raise InvalidRequestError("OpenAI model is unavailable or unknown.") from None
        if "connection" in lowered or "unavailable" in lowered:
            raise ProviderUnavailableError("OpenAI service is currently unavailable.") from None
        raise ProviderError("OpenAI provider request failed.") from None
