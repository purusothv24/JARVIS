from __future__ import annotations

import json
from typing import Any, Optional

from app.config.settings import (
    MAX_RESEARCH_RESPONSE_SIZE_BYTES,
    Settings,
    get_settings,
)
from app.core.permissions import PermissionLevel
from app.core.tooling import BaseTool, ToolResult

from .factory import create_research_provider
from .brave import BraveSearchProvider
from .models import ResearchError, ResearchRequest, ResearchResponse
from .providers import (
    MockResearchProvider,
    ResearchProvider,
    ResearchProviderError,
)
from .page_provider import ResearchResultURLRegistry


class ResearchSearchTool(BaseTool):
    permission_level = PermissionLevel.READ_ONLY
    surface_task_result_message = True
    surface_task_result_data = True
    _allowed_arguments = {
        "query",
        "max_results",
        "provider_timeout_seconds",
    }
    _safe_error_messages = {
        "invalid_request": "The search request is invalid or exceeds configured limits.",
        "invalid_response": "The research provider returned malformed results.",
        "provider_error": "The research provider failed to complete the search.",
        "connection_failed": "The research provider could not be reached.",
        "authentication_failed": "Brave Search rejected the configured credentials.",
        "access_denied": "Brave Search denied access for the configured credentials.",
        "invalid_credentials": "Brave Search credentials are invalid or unavailable.",
        "missing_credentials": "Brave Search credentials are not configured.",
        "rate_limited": "Brave Search rate limit was reached.",
        "upstream_server_error": "Brave Search is temporarily unavailable.",
        "redirect_rejected": "The research provider returned an unsupported redirect.",
        "http_error": "The research provider returned an HTTP error.",
        "invalid_result_url": "The research provider returned an invalid result URL.",
        "research_disabled": "Web research is disabled.",
        "response_too_large": "Search results exceeded the configured response limit.",
        "timeout": "The research provider request timed out.",
        "unsupported_provider": "The configured research provider is unsupported.",
    }

    def __init__(
        self,
        provider: Optional[ResearchProvider] = None,
        *,
        settings: Optional[Settings] = None,
        result_urls: Optional[ResearchResultURLRegistry] = None,
    ) -> None:
        super().__init__(
            "research_search",
            "Search using the configured, bounded research provider.",
        )
        self.parameters = {"query": "string"}
        self.settings = settings or get_settings()
        self.result_urls = result_urls
        supported_provider = isinstance(
            provider,
            (MockResearchProvider, BraveSearchProvider),
        )
        if provider is not None and not supported_provider:
            raise ValueError("The injected research provider is not supported.")
        if isinstance(provider, BraveSearchProvider) and (
            provider.api_key != self.settings.brave_search_api_key
            or provider.enabled != self.settings.research_enabled
            or provider.max_search_results
            != self.settings.research_max_search_results
            or provider.timeout_seconds != self.settings.research_timeout_seconds
            or provider.max_response_size_bytes
            != self.settings.research_max_response_size_bytes
        ):
            provider = None
        if (
            provider is not None
            and self.settings.research_enabled
            and provider.name == self.settings.research_provider
        ):
            self.provider = provider
        else:
            self.provider = create_research_provider(self.settings)

    def execute(self, **kwargs: Any) -> ToolResult:
        if set(kwargs) - self._allowed_arguments:
            return self._invalid_request("Unexpected search parameters.")
        try:
            requested_limit = (
                kwargs.get("max_results")
                if kwargs.get("max_results") is not None
                else self.settings.research_max_search_results
            )
            requested_timeout = (
                kwargs.get("provider_timeout_seconds")
                if kwargs.get("provider_timeout_seconds") is not None
                else self.settings.research_timeout_seconds
            )
            if (
                requested_limit > self.settings.research_max_search_results
                or requested_timeout > self.settings.research_timeout_seconds
            ):
                return self._invalid_request(
                    "Requested search limits exceed the configured limits."
                )
            request = ResearchRequest(
                query=kwargs.get("query"),
                max_results=requested_limit,
                timeout_seconds=requested_timeout,
            )
        except (TypeError, ValueError):
            return self._invalid_request("The search query or parameters are invalid.")

        try:
            response = self.provider.search(request)
        except TimeoutError:
            response = self._failed_response(
                "timeout",
                "The research provider request timed out.",
                available=self.provider.available,
            )
        except ResearchProviderError as exc:
            response = self._failed_response(
                exc.code,
                "The research provider failed to complete the request.",
                available=self.provider.available,
            )
        except (OSError, RuntimeError):
            response = self._failed_response(
                "provider_error",
                "The research provider failed to complete the request.",
                available=self.provider.available,
            )
        except (TypeError, ValueError):
            response = self._failed_response(
                "invalid_response",
                "The research provider returned malformed results.",
                available=self.provider.available,
            )

        if (
            not isinstance(response, ResearchResponse)
            or response.provider != self.provider.name
            or len(response.results) > request.max_results
        ):
            response = self._failed_response(
                "invalid_response",
                "The research provider returned malformed results.",
                available=self.provider.available,
            )
        else:
            try:
                response_size = len(
                    json.dumps(
                        response.to_dict(),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ).encode("utf-8")
                )
            except (TypeError, ValueError, UnicodeEncodeError):
                response_size = MAX_RESEARCH_RESPONSE_SIZE_BYTES + 1
            if response_size > self.settings.research_max_response_size_bytes:
                response = self._failed_response(
                    "response_too_large",
                    "Research results exceed the configured response-size limit.",
                    available=response.available,
                )

        if response.success and self.result_urls is not None:
            self.result_urls.register_results(response.results)
        response_data = response.to_dict()
        if response.error is not None:
            response_data["error"]["message"] = self._safe_error_message(
                response.error.code
            )
        data = {"research_response": response_data}
        if response.success:
            message = (
                f"The provider returned {len(response.results)} result(s); "
                "results are not independently verified."
            )
            return ToolResult(success=True, message=message, data=data)
        error = response.error
        return ToolResult(
            success=False,
            message=(
                self._safe_error_message(error.code)
                if error is not None
                else "The search could not be completed."
            ),
            data=data,
            error=error.code if error is not None else "RESEARCH_FAILED",
        )

    def _invalid_request(self, message: str) -> ToolResult:
        return self._tool_result(
            self._failed_response(
                "invalid_request",
                message,
                available=self.provider.available,
                status="invalid_request",
            )
        )

    def _failed_response(
        self,
        code: str,
        message: str,
        *,
        available: bool,
        status: str = "failed",
    ) -> ResearchResponse:
        return ResearchResponse(
            provider=self.provider.name,
            success=False,
            available=available,
            status=status,
            error=ResearchError(code=code, message=message),
        )

    @staticmethod
    def _tool_result(response: ResearchResponse) -> ToolResult:
        error = response.error
        response_data = response.to_dict()
        if error is not None:
            response_data["error"]["message"] = ResearchSearchTool._safe_error_message(
                error.code
            )
        return ToolResult(
            success=False,
            message=(
                ResearchSearchTool._safe_error_message(error.code)
                if error is not None
                else "The search request is invalid."
            ),
            data={"research_response": response_data},
            error=error.code if error is not None else "INVALID_REQUEST",
        )

    @classmethod
    def _safe_error_message(cls, code: str) -> str:
        return cls._safe_error_messages.get(
            code,
            "The research provider could not complete the search.",
        )
