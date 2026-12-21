from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from typing import Any, Callable, Dict, Optional, Sequence, Type

from app.ai.exceptions import (
    AIError,
    InvalidRequestError,
    ModelNotFoundError,
    ProviderError,
    ProviderUnavailableError,
    RateLimitError,
    TimeoutError,
)
from app.ai.interfaces.model_provider import BaseModelProvider
from app.ai.models import ModelRequest, ModelResponse, ModelResponseChunk
from app.ai.privacy import is_private_request
from app.ai.providers.factory import create_provider
from app.ai.providers.ollama_provider import OllamaModelProvider
from app.ai.registry import ProviderRegistry
from app.config.settings import Settings, get_settings


class _ProviderStreamFailure(Exception):
    def __init__(self, error: Exception, emitted: bool) -> None:
        super().__init__(type(error).__name__)
        self.error = error
        self.emitted = emitted


class AIOrchestrator:
    """Coordinates model requests and provider selection without coupling JARVIS Core to a provider."""

    def __init__(
        self,
        provider: Optional[BaseModelProvider] = None,
        registry: Optional[ProviderRegistry] = None,
        default_model: Optional[str] = None,
        retry_policy: Optional[Dict[str, Any]] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.logger = logging.getLogger("jarvis")
        self.registry = registry if registry is not None else ProviderRegistry()
        self._online_provider_name = (
            self.settings.ai_online_provider or self.settings.ai_provider
        ).strip().casefold()
        self._offline_provider_name = self.settings.ai_offline_provider
        self._online_provider: BaseModelProvider | None = None
        self._offline_provider: BaseModelProvider | None = None
        self._last_selected_provider: BaseModelProvider | None = None
        self._last_selected_model: str | None = None
        self._last_fallback_reason: str | None = None
        self.retry_policy = {
            "max_retries": 2,
            "retryable_exceptions": (ProviderUnavailableError, TimeoutError),
            **(retry_policy or {}),
        }

        if provider is not None:
            self.registry.set_active(provider)
            self.provider = provider
            if provider.name == "ollama":
                self._offline_provider = provider
            else:
                self._online_provider = provider
        else:
            if self.settings.ai_operating_mode == "offline":
                self.provider = self._get_offline_provider()
            else:
                self.provider = self._get_online_provider()
            self.registry.set_active(self.provider)
        self.default_model = default_model or self._model_for_provider(self.provider)

    def generate(
        self,
        request: ModelRequest,
        *,
        provider: Optional[BaseModelProvider] = None,
        retry_policy: Optional[Dict[str, Any]] = None,
    ) -> ModelResponse:
        selected_provider = self._route_provider(request, provider)
        used_general_timeout = self._uses_general_timeout(request.timeout)
        request = self._prepare_request(request, selected_provider)
        self._last_selected_provider = selected_provider
        self._last_selected_model = request.model
        self._last_fallback_reason = None
        can_fallback = self._can_fallback(request, selected_provider, provider)
        selected_retry_policy = {**self.retry_policy, **(retry_policy or {})}
        if can_fallback and retry_policy is None:
            selected_retry_policy["max_retries"] = 0
        try:
            return self._generate_with_retries(
                request,
                selected_provider,
                selected_retry_policy,
            )
        except Exception as exc:
            normalized = self._normalize_exception(exc)
            fallback_reason = self._fallback_reason(normalized)
            if not can_fallback or fallback_reason is None:
                raise normalized from exc

            local_provider = self._get_offline_provider()
            self._last_fallback_reason = fallback_reason
            self._last_selected_provider = local_provider
            request.model = self._model_for_provider(local_provider)
            if used_general_timeout:
                request.timeout = self._timeout_for_provider(local_provider)
            self._last_selected_model = request.model
            try:
                fallback_response = self._generate_with_retries(
                    request,
                    local_provider,
                    {**self.retry_policy, "max_retries": 0},
                )
            except Exception:
                raise ProviderUnavailableError(
                    "The configured online and local AI providers are unavailable. "
                    "Deterministic functionality remains available."
                ) from None
            return fallback_response

    def generate_stream(
        self,
        request: ModelRequest,
        on_chunk: Callable[[str], None],
    ) -> ModelResponse:
        """Stream safe conversational text without replaying partial provider output."""
        selected_provider = self._route_provider(request, None)
        used_general_timeout = self._uses_general_timeout(request.timeout)
        request = self._prepare_request(request, selected_provider)
        self._last_selected_provider = selected_provider
        self._last_selected_model = request.model
        self._last_fallback_reason = None

        if not self._stream_is_safe(request):
            return self.generate(request)

        can_fallback = self._can_fallback(request, selected_provider, None)
        try:
            return self._collect_stream(selected_provider, request, on_chunk)
        except _ProviderStreamFailure as failure:
            normalized = self._normalize_exception(failure.error)
            fallback_reason = self._fallback_reason(normalized)
            if (
                failure.emitted
                or not can_fallback
                or fallback_reason is None
            ):
                raise normalized from failure.error

            local_provider = self._get_offline_provider()
            local_request = self._prepare_request(request, local_provider)
            local_request.model = self._model_for_provider(local_provider)
            if used_general_timeout:
                local_request.timeout = self._timeout_for_provider(local_provider)
            self._last_fallback_reason = fallback_reason
            self._last_selected_provider = local_provider
            self._last_selected_model = local_request.model
            try:
                return self._collect_stream(local_provider, local_request, on_chunk)
            except _ProviderStreamFailure as local_failure:
                normalized_local = self._normalize_exception(local_failure.error)
                raise ProviderUnavailableError(
                    "The configured online and local AI providers are unavailable. "
                    "Deterministic functionality remains available."
                ) from normalized_local

    @staticmethod
    def _stream_is_safe(request: ModelRequest) -> bool:
        return (
            not request.tools
            and not is_private_request(request)
            and not request.metadata.get("purpose")
            and not any(
                request.metadata.get(key)
                for key in ("confirmation_token", "confirmation_required", "structured_output")
            )
        )

    def _collect_stream(
        self,
        provider: BaseModelProvider,
        request: ModelRequest,
        on_chunk: Callable[[str], None],
    ) -> ModelResponse:
        try:
            iterator = iter(provider.stream(request))
        except Exception as exc:
            raise _ProviderStreamFailure(exc, False) from exc

        content: list[str] = []
        emitted = False
        while True:
            try:
                chunk = next(iterator)
            except StopIteration:
                break
            except Exception as exc:
                raise _ProviderStreamFailure(exc, emitted) from exc
            if not isinstance(chunk, ModelResponseChunk):
                raise _ProviderStreamFailure(
                    ProviderError("Provider returned an invalid response chunk."),
                    emitted,
                )
            if not chunk.content_delta:
                continue
            content.append(chunk.content_delta)
            emitted = True
            on_chunk(chunk.content_delta)

        return ModelResponse(
            content="".join(content),
            model=request.model,
            provider=provider.name,
        )

    def _generate_with_retries(
        self,
        request: ModelRequest,
        selected_provider: BaseModelProvider,
        selected_retry_policy: Dict[str, Any],
    ) -> ModelResponse:
        attempts = 0
        max_retries = int(selected_retry_policy.get("max_retries", 0))
        retryable = tuple(selected_retry_policy.get("retryable_exceptions", ()))

        while True:
            try:
                self.logger.info("AI_REQUEST_STARTED provider=%s model=%s", selected_provider.name, request.model)
                start = time.monotonic()
                response = self._execute_with_timeout(request, provider=selected_provider)
                elapsed = time.monotonic() - start
                self.logger.info("AI_REQUEST_COMPLETED provider=%s model=%s elapsed=%.3fs", selected_provider.name, request.model, elapsed)
                return response
            except Exception as exc:  # pragma: no cover - normalized below
                if self._is_retryable(exc, retryable) and attempts < max_retries:
                    attempts += 1
                    self.logger.warning(
                        "AI_REQUEST_FAILED retrying provider=%s error_type=%s attempt=%d",
                        selected_provider.name,
                        type(exc).__name__,
                        attempts,
                    )
                    time.sleep(0.05 * attempts)
                    continue
                self.logger.error(
                    "AI_PROVIDER_ERROR provider=%s model=%s error_type=%s",
                    selected_provider.name,
                    request.model,
                    type(exc).__name__,
                )
                raise

    async def generate_async(self, request: ModelRequest) -> ModelResponse:
        selected_provider = self._route_provider(request, None)
        used_general_timeout = self._uses_general_timeout(request.timeout)
        request = self._prepare_request(request, selected_provider)
        self._last_selected_provider = selected_provider
        self._last_selected_model = request.model
        self._last_fallback_reason = None
        can_fallback = self._can_fallback(request, selected_provider, None)
        retry_policy = dict(self.retry_policy)
        if can_fallback:
            retry_policy["max_retries"] = 0
        try:
            return await self._generate_async_with_retries(
                request,
                selected_provider,
                retry_policy,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            normalized = self._normalize_exception(exc)
            fallback_reason = self._fallback_reason(normalized)
            if not can_fallback or fallback_reason is None:
                raise normalized from exc
            local_provider = self._get_offline_provider()
            self._last_fallback_reason = fallback_reason
            self._last_selected_provider = local_provider
            request.model = self._model_for_provider(local_provider)
            if used_general_timeout:
                request.timeout = self._timeout_for_provider(local_provider)
            self._last_selected_model = request.model
            try:
                return await self._generate_async_with_retries(
                    request,
                    local_provider,
                    {**self.retry_policy, "max_retries": 0},
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                raise ProviderUnavailableError(
                    "The configured online and local AI providers are unavailable. "
                    "Deterministic functionality remains available."
                ) from None

    async def _generate_async_with_retries(
        self,
        request: ModelRequest,
        provider: BaseModelProvider,
        retry_policy: Dict[str, Any],
    ) -> ModelResponse:
        attempts = 0
        max_retries = int(retry_policy.get("max_retries", 0))
        retryable = tuple(retry_policy.get("retryable_exceptions", ()))
        while True:
            try:
                if provider.supports_async:
                    return await asyncio.wait_for(
                        provider.generate_async(request),
                        timeout=request.timeout,
                    )
                return await asyncio.to_thread(
                    self._execute_with_timeout,
                    request,
                    provider=provider,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._is_retryable(exc, retryable) and attempts < max_retries:
                    attempts += 1
                    await asyncio.sleep(0.05 * attempts)
                    continue
                raise self._normalize_exception(exc) from exc

    def set_provider(self, name: str) -> BaseModelProvider:
        provider_name = name.strip().lower()
        if (
            self.settings.ai_operating_mode == "offline"
            and provider_name != self._offline_provider_name
        ):
            raise ProviderUnavailableError(
                "Offline mode cannot select an online AI provider."
            )
        try:
            provider = self.registry.get(provider_name)
        except ModelNotFoundError:
            provider = self._create_and_register_provider(provider_name)
        if provider.name == "ollama":
            self._offline_provider = provider
            self.settings.ai_operating_mode = "offline"
        else:
            self._online_provider = provider
            self._online_provider_name = provider.name
            self.settings.ai_online_provider = provider.name
            self.settings.ai_provider = provider.name
        self.provider = provider
        self.registry.set_active(provider)
        self.default_model = self._model_for_provider(provider)
        self._last_selected_provider = provider
        self._last_selected_model = self.default_model
        self._last_fallback_reason = None
        self.logger.info("AI_PROVIDER_SELECTED provider=%s", provider.name)
        return self.provider

    def get_status(self, *, probe_local: bool = False) -> Dict[str, Any]:
        selected_provider = self._last_selected_provider or self.provider
        if selected_provider.name == self._offline_provider_name:
            status = (
                selected_provider.get_status(probe=probe_local)
                if isinstance(selected_provider, OllamaModelProvider)
                else selected_provider.get_status()
            )
            local_status = status
        else:
            status = selected_provider.get_status()
            local_provider = self._get_offline_provider()
            local_status = (
                local_provider.get_status(probe=probe_local)
                if isinstance(local_provider, OllamaModelProvider)
                else local_provider.get_status()
            )
        selected_model = (
            self._last_selected_model
            or self._model_for_provider(selected_provider)
            or self.default_model
        )
        return {
            **status,
            "operating_mode": self.settings.ai_operating_mode,
            "configured_provider": self.settings.ai_provider,
            "configured_online_provider": self._online_provider_name,
            "configured_offline_provider": self._offline_provider_name,
            "selected_provider": selected_provider.name,
            "configured_model": selected_model,
            "last_fallback_reason": self._last_fallback_reason,
            "fallback_enabled": self.settings.ai_local_fallback_enabled,
            "offline_provider_status": local_status,
            "simulated": bool(status.get("simulated", False)),
            "live_connectivity_verified": bool(
                status.get("live_connectivity_verified", False)
            ),
        }

    def _create_and_register_provider(self, name: str) -> BaseModelProvider:
        provider = create_provider(
            name,
            api_key=self.settings.ai_api_key,
            model=self.settings.ai_model,
            base_url=self.settings.ai_base_url or None,
            gemini_api_key=self.settings.gemini_api_key,
            gemini_model=self.settings.gemini_model,
            ollama_base_url=self.settings.ollama_base_url,
            ollama_model=self.settings.ollama_model,
            timeout=self._timeout_for_provider_name(name),
        )
        self.registry.register(provider, aliases=(name,))
        return provider

    def _get_online_provider(self) -> BaseModelProvider:
        if self._online_provider is None:
            try:
                self._online_provider = self.registry.get(self._online_provider_name)
            except ModelNotFoundError:
                self._online_provider = self._create_and_register_provider(
                    self._online_provider_name
                )
        return self._online_provider

    def _get_offline_provider(self) -> BaseModelProvider:
        if self._offline_provider is None:
            try:
                self._offline_provider = self.registry.get(self._offline_provider_name)
            except ModelNotFoundError:
                self._offline_provider = self._create_and_register_provider(
                    self._offline_provider_name
                )
        return self._offline_provider

    def _route_provider(
        self,
        request: ModelRequest,
        explicit_provider: BaseModelProvider | None,
    ) -> BaseModelProvider:
        private_request = is_private_request(request)
        if self.settings.ai_operating_mode == "offline":
            selected = explicit_provider or self._get_offline_provider()
            if selected.name != self._offline_provider_name:
                raise ProviderUnavailableError(
                    "Offline mode prohibits external AI providers."
                )
            return selected
        if private_request and self.settings.ai_private_requests_local_only:
            if explicit_provider is not None:
                if explicit_provider.name == self._offline_provider_name:
                    return explicit_provider
                raise ProviderUnavailableError(
                    "Privacy policy prevents sending this request to an online provider."
                )
            return self._get_offline_provider()
        if private_request:
            raise ProviderUnavailableError(
                "Private requests are not sent online without an explicit local route."
            )
        if explicit_provider is not None:
            return explicit_provider
        if (
            self.provider is not self._online_provider
            and self.provider.name != self._offline_provider_name
        ):
            return self.provider
        return self._get_online_provider()

    def _can_fallback(
        self,
        request: ModelRequest,
        selected_provider: BaseModelProvider,
        explicit_provider: BaseModelProvider | None,
    ) -> bool:
        return (
            self.settings.ai_operating_mode == "hybrid"
            and self.settings.ai_local_fallback_enabled
            and explicit_provider is None
            and not is_private_request(request)
            and selected_provider.name != self._offline_provider_name
        )

    @staticmethod
    def _fallback_reason(exc: Exception) -> str | None:
        if isinstance(exc, RateLimitError):
            return "online_rate_limit_or_quota"
        if isinstance(exc, TimeoutError):
            return "online_request_timeout"
        if isinstance(exc, ProviderUnavailableError):
            return "online_provider_unavailable"
        return None

    def _model_for_provider(self, provider: BaseModelProvider) -> str:
        if provider.name == "gemini":
            return self.settings.gemini_model
        if provider.name == "ollama":
            return self.settings.ollama_model
        return self.settings.ai_model

    def request_timeout(self, provider: BaseModelProvider | None = None) -> float:
        selected = provider or self.provider
        return self._timeout_for_provider(selected)

    def _timeout_for_provider(self, provider: BaseModelProvider) -> float:
        return self._timeout_for_provider_name(provider.name)

    def _timeout_for_provider_name(self, provider_name: str) -> float:
        if provider_name == self._offline_provider_name:
            return float(self.settings.ai_offline_timeout)
        if self.settings.ai_online_timeout is not None:
            return float(self.settings.ai_online_timeout)
        return float(self.settings.ai_timeout)

    def _uses_general_timeout(self, timeout: float | None) -> bool:
        return timeout is None or timeout == self.settings.ai_timeout

    def _prepare_request(
        self,
        request: ModelRequest,
        provider: BaseModelProvider,
    ) -> ModelRequest:
        if not request.model or request.model == self.default_model:
            request.model = self._model_for_provider(provider)
        if self._uses_general_timeout(request.timeout):
            request.timeout = self._timeout_for_provider(provider)
        if request.temperature is None:
            request.temperature = float(self.settings.ai_temperature or 0.2)
        if request.max_tokens is None:
            request.max_tokens = int(self.settings.ai_max_tokens or 256)
        return request

    def _execute_with_timeout(
        self,
        request: ModelRequest,
        *,
        provider: Optional[BaseModelProvider] = None,
    ) -> ModelResponse:
        timeout = request.timeout if request.timeout is not None else float(self.settings.ai_timeout or 10.0)
        if timeout <= 0:
            raise InvalidRequestError("AI timeout must be greater than zero.")

        selected_provider = provider or self.provider
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(selected_provider.generate, request)
        try:
            response = future.result(timeout=timeout)
        except FutureTimeoutError as exc:
            future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            raise TimeoutError(f"AI provider request timed out after {timeout} seconds.") from exc
        except Exception:
            executor.shutdown(wait=True)
            raise
        executor.shutdown(wait=True)
        return response

    def _normalize_exception(self, exc: Exception) -> AIError:
        if isinstance(exc, AIError):
            return exc
        if isinstance(exc, TimeoutError):
            return exc
        if isinstance(exc, ValueError):
            return InvalidRequestError("Invalid AI request.")
        if isinstance(exc, FutureTimeoutError):
            return TimeoutError("AI provider request timed out.")
        if isinstance(exc, RuntimeError) and "timeout" in str(exc).lower():
            return TimeoutError("AI provider request timed out.")
        return ProviderError(f"Provider failed ({type(exc).__name__}).")

    def _is_retryable(self, exc: Exception, retryable: Sequence[Type[Exception]]) -> bool:
        return isinstance(exc, retryable)
