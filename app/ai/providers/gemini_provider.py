from __future__ import annotations

import asyncio
from typing import Any, Iterable

from app.ai.exceptions import (
    AuthenticationError,
    InvalidRequestError,
    ModelNotFoundError,
    ProviderError,
    ProviderUnavailableError,
    RateLimitError,
    TimeoutError as AITimeoutError,
)
from app.ai.interfaces.model_provider import BaseModelProvider
from app.ai.models import MessageRole, ModelRequest, ModelResponse, ModelResponseChunk

try:
    from google import genai
    from google.genai import types
except ImportError:  # pragma: no cover - optional dependency
    genai = None
    types = None


class GeminiModelProvider(BaseModelProvider):
    """Google Gemini Developer API adapter using the official google-genai SDK."""

    name = "gemini"
    supports_async = True

    def __init__(
        self,
        api_key: str = "",
        model: str = "",
        *,
        timeout: float = 10.0,
        client: Any = None,
    ) -> None:
        super().__init__(name=self.name)
        self.api_key = api_key
        self.model = model.strip()
        self.timeout = timeout
        self.client = client
        if self.client is None and self.api_key and genai is not None and types is not None:
            self.client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=max(1, int(timeout * 1000))),
            )

    def get_status(self) -> dict[str, Any]:
        dependency_available = genai is not None and types is not None
        credentials_configured = bool(self.api_key)
        return {
            "provider": self.name,
            "implementation": type(self).__name__,
            "model": self.model or None,
            "dependency_available": dependency_available,
            "credentials_required": True,
            "credentials_configured": credentials_configured,
            "model_configured": bool(self.model),
            "available": (
                dependency_available and credentials_configured and bool(self.model)
            ),
            "simulated": False,
            "live_connectivity_verified": False,
        }

    def generate(self, request: ModelRequest) -> ModelResponse:
        self.validate_request(request)
        model = request.model or self.model
        self._validate_configuration(model)
        input_steps, system_instruction = self._translate_messages(request)
        arguments = self._interaction_arguments(
            request,
            model,
            input_steps,
            system_instruction,
        )
        try:
            response = self.client.interactions.create(**arguments)
        except Exception as exc:
            self._raise_provider_error(exc)
        return self._response(response, model)

    async def generate_async(self, request: ModelRequest) -> ModelResponse:
        self.validate_request(request)
        model = request.model or self.model
        self._validate_configuration(model)
        input_steps, system_instruction = self._translate_messages(request)
        timeout = request.timeout or self.timeout
        arguments = self._interaction_arguments(
            request,
            model,
            input_steps,
            system_instruction,
        )
        arguments["timeout"] = timeout
        try:
            response = await asyncio.wait_for(
                self.client.aio.interactions.create(**arguments),
                timeout=timeout,
            )
        except asyncio.TimeoutError as exc:
            raise AITimeoutError("Gemini request timed out.") from exc
        except Exception as exc:
            self._raise_provider_error(exc)
        return self._response(response, model)

    def stream(self, request: ModelRequest) -> Iterable[ModelResponseChunk]:
        self.validate_request(request)
        model = request.model or self.model
        self._validate_configuration(model)
        input_steps, system_instruction = self._translate_messages(request)
        arguments = self._interaction_arguments(
            request, model, input_steps, system_instruction
        )
        arguments["stream"] = True
        arguments["timeout"] = request.timeout or self.timeout
        try:
            events = self.client.interactions.create(**arguments)
            completed = False
            for event in events:
                event_type = self._stream_event_value(event, "event_type")
                if event_type == "error":
                    raise ProviderUnavailableError("Gemini did not complete the streamed response.")
                if event_type == "interaction.completed":
                    completed = True
                delta = self._stream_text_delta(event)
                if delta:
                    yield ModelResponseChunk(
                        content_delta=delta,
                        metadata={"provider": self.name, "model": model},
                    )
                interaction = self._stream_event_value(event, "interaction")
                status = self._stream_event_value(event, "status")
                if interaction is not None:
                    status = self._stream_event_value(interaction, "status") or status
                if status in {"failed", "incomplete"}:
                    raise ProviderUnavailableError("Gemini did not complete the streamed response.")
                if status == "completed":
                    completed = True
            if not completed:
                raise ProviderUnavailableError("Gemini ended the stream before completion.")
        except Exception as exc:
            if isinstance(exc, ProviderError):
                raise
            self._raise_provider_error(exc)

    @classmethod
    def _stream_text_delta(cls, event: Any) -> str:
        delta = cls._stream_event_value(event, "delta")
        if isinstance(delta, str):
            return delta
        if delta is not None:
            text = cls._stream_event_value(delta, "text")
            if isinstance(text, str):
                return text
        for key in ("text_delta", "output_text_delta"):
            text = cls._stream_event_value(event, key)
            if isinstance(text, str):
                return text
        return ""

    @staticmethod
    def _stream_event_value(event: Any, key: str) -> Any:
        if isinstance(event, dict):
            return event.get(key)
        return getattr(event, key, None)

    def _validate_configuration(self, model: str) -> None:
        if not self.api_key:
            raise AuthenticationError("Gemini API key is missing. Set GEMINI_API_KEY.")
        if not self.model and not model:
            raise InvalidRequestError("Gemini model is not configured. Set GEMINI_MODEL.")
        if self.client is None:
            raise ProviderUnavailableError(
                "The google-genai SDK is unavailable. Install the optional Gemini dependency."
            )

    @staticmethod
    def _translate_messages(request: ModelRequest) -> tuple[list[dict[str, Any]], str]:
        system_parts: list[str] = []
        input_steps: list[dict[str, Any]] = []
        for message in request.messages:
            role = getattr(message.role, "value", message.role)
            normalized_role = str(role).casefold()
            if normalized_role == "system":
                system_parts.append(message.content)
                continue
            input_steps.append(
                {
                    "type": (
                        "model_output"
                        if normalized_role == "assistant"
                        else "user_input"
                    ),
                    "content": [{"type": "text", "text": message.content}],
                }
            )
        return input_steps, "\n\n".join(system_parts)

    @staticmethod
    def _interaction_arguments(
        request: ModelRequest,
        model: str,
        input_steps: list[dict[str, Any]],
        system_instruction: str,
    ) -> dict[str, Any]:
        generation_config: dict[str, Any] = {
            "temperature": request.temperature,
            "max_output_tokens": request.max_tokens,
        }
        arguments: dict[str, Any] = {
            "model": model,
            "input": input_steps,
            "generation_config": generation_config,
            "store": False,
        }
        if system_instruction:
            arguments["system_instruction"] = system_instruction
        if request.metadata.get("purpose") == "analysis_only_reasoning":
            arguments["response_format"] = {
                "type": "text",
                "mime_type": "application/json",
            }
        return arguments

    def _response(self, response: Any, requested_model: str) -> ModelResponse:
        usage_metadata = getattr(response, "usage_metadata", None)
        usage: dict[str, int] = {}
        if usage_metadata is not None:
            usage = {
                key: value
                for key, value in {
                    "prompt_tokens": getattr(usage_metadata, "total_input_tokens", 0),
                    "completion_tokens": getattr(usage_metadata, "total_output_tokens", 0),
                    "total_tokens": getattr(usage_metadata, "total_token_count", 0),
                }.items()
                if isinstance(value, int)
            }
        return ModelResponse(
            content=getattr(response, "output_text", "") or "",
            model=getattr(response, "model", None) or requested_model,
            provider=self.name,
            usage=usage,
            finish_reason=getattr(response, "status", "completed"),
            metadata={"response_id": getattr(response, "id", "")},
        )

    @staticmethod
    def _raise_provider_error(exc: Exception) -> None:
        status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        status_value = getattr(status, "value", status)
        name = type(exc).__name__.casefold()
        message = str(exc).casefold()
        if status_value in {401, 403} or any(
            item in name or item in message
            for item in ("unauthorized", "authentication", "permissiondenied")
        ):
            raise AuthenticationError("Gemini authentication failed.") from None
        if status_value == 429 or any(
            item in name or item in message
            for item in ("resourceexhausted", "ratelimit", "quota")
        ):
            raise RateLimitError("Gemini rate limit or quota was reached.") from None
        if status_value == 404 or "not_found" in name:
            raise ModelNotFoundError("Gemini model is unavailable or unknown.") from None
        if "timeout" in name or "deadline" in message:
            raise AITimeoutError("Gemini request timed out.") from None
        if any(
            item in name or item in message
            for item in ("connection", "unavailable", "serviceunavailable")
        ):
            raise ProviderUnavailableError("Gemini service is unavailable.") from None
        raise ProviderError("Gemini provider request failed.") from None
