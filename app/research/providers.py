from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Optional, Sequence

from app.config.settings import (
    MAX_RESEARCH_RESPONSE_SIZE_BYTES,
    MAX_RESEARCH_RESULT_COUNT,
    MAX_RESEARCH_TIMEOUT_SECONDS,
)

from .models import (
    ResearchError,
    ResearchProviderStatus,
    ResearchRequest,
    ResearchResponse,
    ResearchSearchResult,
    _validate_provider_name,
)


class ResearchProviderError(Exception):
    """Expected provider failure that can be returned as a safe structured error."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = ResearchError(
            code=code,
            message="The research provider failed to complete the request.",
        ).code


class ResearchProvider(ABC):
    """Validated synchronous search boundary; implementations must not execute results."""

    name = "research_provider"

    def __init__(
        self,
        name: Optional[str] = None,
        *,
        max_search_results: int = 10,
        timeout_seconds: float = 15.0,
        max_response_size_bytes: int = 1024 * 1024,
        enabled: bool = True,
    ) -> None:
        provider_name = self.name if name is None else name
        if not isinstance(provider_name, str):
            raise ValueError("Research provider name is invalid.")
        normalized_name = provider_name.strip().lower()
        self.name = _validate_provider_name(normalized_name)
        if (
            isinstance(max_search_results, bool)
            or not isinstance(max_search_results, int)
            or not 1 <= max_search_results <= MAX_RESEARCH_RESULT_COUNT
        ):
            raise ValueError("Research result limit is invalid.")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or not 0 < timeout_seconds <= MAX_RESEARCH_TIMEOUT_SECONDS
        ):
            raise ValueError("Research provider timeout is invalid.")
        if (
            isinstance(max_response_size_bytes, bool)
            or not isinstance(max_response_size_bytes, int)
            or not 1
            <= max_response_size_bytes
            <= MAX_RESEARCH_RESPONSE_SIZE_BYTES
        ):
            raise ValueError("Research response-size limit is invalid.")
        if not isinstance(enabled, bool):
            raise ValueError("Research provider enabled flag must be a boolean.")
        self.max_search_results = max_search_results
        self.timeout_seconds = float(timeout_seconds)
        self.max_response_size_bytes = max_response_size_bytes
        self.enabled = enabled

    def search(self, request: ResearchRequest) -> ResearchResponse:
        if not isinstance(request, ResearchRequest):
            return self._failure(
                "invalid_request",
                "A valid research request is required.",
                available=self.available,
                status="invalid_request",
            )
        requested_limit = (
            request.max_results
            if request.max_results is not None
            else self.max_search_results
        )
        requested_timeout = (
            request.timeout_seconds
            if request.timeout_seconds is not None
            else self.timeout_seconds
        )
        if requested_limit > self.max_search_results:
            return self._failure(
                "invalid_request",
                "Requested result count exceeds the configured limit.",
                available=self.available,
                status="invalid_request",
            )
        if requested_timeout > self.timeout_seconds:
            return self._failure(
                "invalid_request",
                "Requested timeout exceeds the configured limit.",
                available=self.available,
                status="invalid_request",
            )
        if not self.enabled or not self.available:
            reason = self.reason if not self.available else "research_disabled"
            return self._failure(
                reason or "provider_unavailable",
                "The configured research provider is unavailable.",
                available=False,
                status="unavailable",
            )

        bounded_request = ResearchRequest(
            query=request.query,
            max_results=requested_limit,
            timeout_seconds=requested_timeout,
        )
        try:
            results = self._search(bounded_request)
        except TimeoutError:
            return self._failure(
                "timeout",
                "The research provider request timed out.",
                available=True,
                status="failed",
            )
        except ResearchProviderError as exc:
            return self._failure(
                exc.code,
                "The research provider failed to complete the request.",
                available=True,
                status="failed",
            )
        except (OSError, RuntimeError):
            return self._failure(
                "provider_error",
                "The research provider failed to complete the request.",
                available=True,
                status="failed",
            )
        except (TypeError, ValueError):
            return self._failure(
                "invalid_response",
                "The research provider returned malformed results.",
                available=True,
                status="failed",
            )

        if (
            not isinstance(results, (list, tuple))
            or len(results) > requested_limit
            or any(not isinstance(result, ResearchSearchResult) for result in results)
        ):
            return self._failure(
                "invalid_response",
                "The research provider returned malformed or over-limit results.",
                available=True,
                status="failed",
            )
        response = ResearchResponse(
            provider=self.name,
            success=True,
            available=True,
            status="completed",
            results=tuple(results),
        )
        try:
            response_size = len(
                json.dumps(
                    response.to_dict(),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
        except (TypeError, ValueError, UnicodeEncodeError):
            return self._failure(
                "invalid_response",
                "The research provider returned malformed results.",
                available=True,
                status="failed",
            )
        if response_size > self.max_response_size_bytes:
            return self._failure(
                "response_too_large",
                "Research results exceed the configured response-size limit.",
                available=True,
                status="failed",
            )
        return response

    @property
    def available(self) -> bool:
        return True

    @property
    def reason(self) -> Optional[str]:
        return None

    def get_status(self) -> ResearchProviderStatus:
        return ResearchProviderStatus(
            provider=self.name,
            enabled=self.enabled,
            available=self.available,
            max_search_results=self.max_search_results,
            timeout_seconds=self.timeout_seconds,
            max_response_size_bytes=self.max_response_size_bytes,
            reason=self.reason,
        )

    @abstractmethod
    def _search(self, request: ResearchRequest) -> Sequence[ResearchSearchResult]:
        """Return bounded search records without fetching pages or executing content."""

    def _failure(
        self,
        code: str,
        message: str,
        *,
        available: bool,
        status: str,
    ) -> ResearchResponse:
        return ResearchResponse(
            provider=self.name,
            success=False,
            available=available,
            status=status,
            error=ResearchError(code=code, message=message),
        )


class MockResearchProvider(ResearchProvider):
    """Deterministic sample provider; it performs no network access."""

    name = "mock"

    def _search(self, request: ResearchRequest) -> Sequence[ResearchSearchResult]:
        retrieved_at = datetime.now(timezone.utc)
        samples = (
            ("Mock search result 1", "https://example.com/mock/1"),
            ("Mock search result 2", "https://example.com/mock/2"),
            ("Mock search result 3", "https://example.com/mock/3"),
        )
        return tuple(
            ResearchSearchResult(
                title=title,
                url=url,
                snippet="Deterministic sample result; no live search was performed.",
                source_domain="example.com",
                retrieved_at=retrieved_at,
            )
            for title, url in samples[: request.max_results]
        )


class UnavailableResearchProvider(ResearchProvider):
    def __init__(
        self,
        name: str,
        reason: str,
        *,
        max_search_results: int = 10,
        timeout_seconds: float = 15.0,
        max_response_size_bytes: int = 1024 * 1024,
    ) -> None:
        super().__init__(
            name or "unavailable",
            max_search_results=max_search_results,
            timeout_seconds=timeout_seconds,
            max_response_size_bytes=max_response_size_bytes,
            enabled=False,
        )
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Unavailable research provider requires a reason.")
        self._reason = ResearchError(
            code=reason.strip().lower(),
            message="The configured research provider is unavailable.",
        ).code

    @property
    def available(self) -> bool:
        return False

    @property
    def reason(self) -> Optional[str]:
        return self._reason

    def _search(self, _request: ResearchRequest) -> Sequence[ResearchSearchResult]:
        raise RuntimeError("Unavailable research providers cannot search.")
