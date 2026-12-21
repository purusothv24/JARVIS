from __future__ import annotations

import asyncio
import ipaddress
import json
import socket
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from app.ai.exceptions import (
    AIError,
    InvalidRequestError,
    ModelNotFoundError,
    ProviderError,
    ProviderUnavailableError,
    RateLimitError,
    TimeoutError as AITimeoutError,
)
from app.ai.interfaces.model_provider import BaseModelProvider
from app.ai.models import MessageRole, ModelRequest, ModelResponse, ModelResponseChunk

_MAX_RESPONSE_BYTES = 16 * 1024 * 1024


class _RejectRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def validate_ollama_base_url(value: str) -> str:
    try:
        parsed = urlsplit(value.strip())
        host = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ValueError("OLLAMA_BASE_URL must be a valid loopback URL.") from exc
    if (
        parsed.scheme != "http"
        or host is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("OLLAMA_BASE_URL must use HTTP and a loopback host.")
    is_loopback = host.casefold() == "localhost"
    if not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_loopback = False
    if not is_loopback:
        raise ValueError("OLLAMA_BASE_URL must resolve only to localhost or a loopback IP.")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("OLLAMA_BASE_URL port is invalid.")
    path = parsed.path.rstrip("/")
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


class OllamaModelProvider(BaseModelProvider):
    """Offline Ollama adapter restricted to the documented local HTTP API."""

    name = "ollama"
    supports_async = True

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "",
        *,
        timeout: float = 10.0,
    ) -> None:
        super().__init__(name=self.name)
        self.base_url = validate_ollama_base_url(base_url)
        self.model = model.strip()
        self.timeout = timeout
        self._last_availability: bool | None = None
        self._last_models: tuple[str, ...] = ()
        self._opener = build_opener(ProxyHandler({}), _RejectRedirectHandler())

    def get_status(self, *, probe: bool = False) -> dict[str, Any]:
        if probe:
            try:
                self.discover_models()
            except AIError:
                pass
        model_available = self.model in self._last_models if self.model else None
        if self._last_availability is None:
            is_available: bool | None = None
        else:
            is_available = self._last_availability and (
                model_available is True
                if self.model
                else bool(self._last_models)
            )
        return {
            "provider": self.name,
            "implementation": type(self).__name__,
            "model": self.model or None,
            "dependency_available": True,
            "credentials_required": False,
            "credentials_configured": None,
            "model_configured": bool(self.model),
            "available": is_available,
            "service_available": self._last_availability,
            "model_available": model_available,
            "installed_models": list(self._last_models),
            "simulated": False,
            "live_connectivity_verified": self._last_availability is True,
        }

    def discover_models(self) -> tuple[str, ...]:
        payload = self._request_json("GET", "/api/tags", None, self.timeout)
        self._last_availability = True
        models: list[str] = []
        for item in payload.get("models", []):
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("model")
            remote = item.get("remote_model") or item.get("remote_host")
            if not isinstance(name, str) or not name.strip() or remote:
                continue
            if self._is_cloud_model(name):
                continue
            models.append(name)
        self._last_models = tuple(sorted(set(models)))
        return self._last_models

    def stream(self, request: ModelRequest) -> Iterable[ModelResponseChunk]:
        self.validate_request(request)
        model = request.model or self.model
        if not model:
            raise InvalidRequestError("Ollama model is not configured. Set OLLAMA_MODEL.")
        if self._is_cloud_model(model):
            raise InvalidRequestError("Cloud-hosted Ollama models are not allowed in offline mode.")
        timeout = request.timeout or self.timeout
        if model not in self.discover_models():
            raise ModelNotFoundError("Configured Ollama model is not installed locally.")
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._translate_messages(request),
            "stream": True,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        }
        if request.metadata.get("purpose") == "analysis_only_reasoning":
            payload["format"] = "json"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        http_request = Request(
            self.base_url + "/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(http_request, timeout=timeout) as response:
                total_bytes = 0
                completed = False
                while True:
                    line = response.readline(_MAX_RESPONSE_BYTES + 1)
                    if not line:
                        break
                    total_bytes += len(line)
                    if total_bytes > _MAX_RESPONSE_BYTES:
                        raise ProviderError("Ollama response exceeded the size limit.")
                    try:
                        event = json.loads(line.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise ProviderError("Ollama returned an invalid streamed response.") from exc
                    if not isinstance(event, dict):
                        raise ProviderError("Ollama returned an invalid streamed response.")
                    if event.get("error"):
                        raise ProviderUnavailableError(
                            "Local Ollama service could not complete the response."
                        )
                    completed = bool(event.get("done"))
                    message = event.get("message", {})
                    delta = message.get("content", "") if isinstance(message, dict) else ""
                    if not isinstance(delta, str):
                        raise ProviderError("Ollama returned an invalid text chunk.")
                    if delta or event.get("done"):
                        yield ModelResponseChunk(
                            content_delta=delta,
                            metadata={"provider": self.name, "model": model},
                            finish_reason=event.get("done_reason") if event.get("done") else None,
                        )
                if not completed:
                    raise ProviderUnavailableError("Ollama ended the stream before completion.")
        except HTTPError as exc:
            self._raise_http_error(exc)
        except (URLError, socket.timeout, TimeoutError, OSError) as exc:
            self._last_availability = False
            if isinstance(exc, (socket.timeout, TimeoutError)):
                raise AITimeoutError("Ollama request timed out.") from None
            raise ProviderUnavailableError("Local Ollama service is unavailable.") from None

    def generate(self, request: ModelRequest) -> ModelResponse:
        self.validate_request(request)
        model = request.model or self.model
        if not model:
            raise InvalidRequestError("Ollama model is not configured. Set OLLAMA_MODEL.")
        if self._is_cloud_model(model):
            raise InvalidRequestError("Cloud-hosted Ollama models are not allowed in offline mode.")
        timeout = request.timeout or self.timeout
        installed_models = self.discover_models()
        if model not in installed_models:
            raise ModelNotFoundError("Configured Ollama model is not installed locally.")
        payload = {
            "model": model,
            "messages": self._translate_messages(request),
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        }
        if request.metadata.get("purpose") == "analysis_only_reasoning":
            payload["format"] = "json"
        response = self._request_json("POST", "/api/chat", payload, timeout)
        message = response.get("message", {})
        if not isinstance(message, dict):
            raise ProviderError("Ollama returned an invalid chat response.")
        usage = {
            "prompt_tokens": response.get("prompt_eval_count", 0),
            "completion_tokens": response.get("eval_count", 0),
        }
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        return ModelResponse(
            content=message.get("content", "") or "",
            model=response.get("model", model),
            provider=self.name,
            usage={key: value for key, value in usage.items() if isinstance(value, int)},
            finish_reason=response.get("done_reason", "stop"),
            metadata={"total_duration": response.get("total_duration")},
        )

    async def generate_async(self, request: ModelRequest) -> ModelResponse:
        timeout = request.timeout or self.timeout
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self.generate, request),
                timeout=timeout,
            )
        except asyncio.TimeoutError as exc:
            raise AITimeoutError("Ollama request timed out.") from exc

    @staticmethod
    def _translate_messages(request: ModelRequest) -> list[dict[str, str]]:
        return [
            {
                "role": str(getattr(message.role, "value", message.role)).casefold(),
                "content": message.content,
            }
            for message in request.messages
        ]

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None,
        timeout: float,
    ) -> dict[str, Any]:
        data = (
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if payload is not None
            else None
        )
        request = Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        try:
            with self._opener.open(request, timeout=timeout) as response:
                raw = response.read(_MAX_RESPONSE_BYTES + 1)
                if len(raw) > _MAX_RESPONSE_BYTES:
                    raise ProviderError("Ollama response exceeded the size limit.")
        except HTTPError as exc:
            self._raise_http_error(exc)
        except (URLError, socket.timeout, TimeoutError, OSError) as exc:
            self._last_availability = False
            if isinstance(exc, (socket.timeout, TimeoutError)):
                raise AITimeoutError("Ollama request timed out.") from None
            raise ProviderUnavailableError("Local Ollama service is unavailable.") from None
        try:
            result = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError("Ollama returned an invalid JSON response.") from exc
        if not isinstance(result, dict):
            raise ProviderError("Ollama returned an invalid response.")
        return result

    def _raise_http_error(self, exc: HTTPError) -> None:
        self._last_availability = True
        if exc.code == 404:
            try:
                details = json.loads(exc.read(4096).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError, OSError):
                details = {}
            message = str(details.get("error", "")).casefold()
            if "model" in message and "not found" in message:
                raise ModelNotFoundError(
                    "Configured Ollama model is not installed locally."
                ) from None
            raise ProviderUnavailableError("Local Ollama API endpoint is unavailable.") from None
        if exc.code == 429:
            raise RateLimitError("Local Ollama service is busy.") from None
        if exc.code >= 500:
            raise ProviderUnavailableError("Local Ollama service is unavailable.") from None
        raise ProviderError("Ollama request was rejected.") from None

    @staticmethod
    def _is_cloud_model(model: str) -> bool:
        return model.casefold().endswith(":cloud") or model.casefold().endswith("-cloud")
