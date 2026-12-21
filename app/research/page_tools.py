from __future__ import annotations

from typing import Any, Optional

from app.config.settings import Settings, get_settings
from app.core.permissions import PermissionLevel
from app.core.tooling import BaseTool, ToolResult

from .page_factory import create_page_retrieval_provider
from .page_models import PageFetchRequest, PageFetchResponse
from .models import ResearchError
from .page_provider import (
    PageRetrievalProvider,
    ResearchResultURLRegistry,
    SafeHTTPPageProvider,
    UnavailablePageRetrievalProvider,
)
from .source_registry import ResearchSourceRegistry


class ResearchFetchPageTool(BaseTool):
    permission_level = PermissionLevel.READ_ONLY
    surface_task_result_message = True
    surface_task_result_data = True
    _allowed_arguments = {"url"}
    _safe_error_messages = {
        "invalid_request": "The webpage URL is invalid.",
        "invalid_response": "The webpage returned malformed content.",
        "provider_unavailable": "The webpage retrieval provider is unavailable.",
        "research_disabled": "Web research is disabled.",
        "research_fetch_disabled": "Webpage retrieval is disabled.",
        "unsupported_provider": "The configured webpage retrieval provider is unsupported.",
        "url_not_from_research_result": (
            "Fetch is allowed only for a URL returned by a research search."
        ),
        "url_blocked": "The webpage URL is blocked by retrieval policy.",
        "destination_blocked": "The webpage resolves to a blocked network destination.",
        "dns_resolution_failed": "The webpage destination could not be validated.",
        "redirect_rejected": "The webpage redirected; redirects are not followed.",
        "unsupported_content": "The webpage content type is not supported.",
        "response_too_large": "The webpage exceeds the configured response-size limit.",
        "timeout": "The webpage request timed out.",
        "connection_failed": "The webpage could not be reached.",
        "http_error": "The webpage returned an HTTP error.",
    }

    def __init__(
        self,
        provider: Optional[PageRetrievalProvider] = None,
        *,
        settings: Optional[Settings] = None,
        result_urls: Optional[ResearchResultURLRegistry] = None,
    ) -> None:
        super().__init__(
            "research_fetch_page",
            "Retrieve readable text from a validated research-result URL.",
        )
        self.parameters = {"url": "string"}
        self.settings = settings or get_settings()
        self.result_urls = result_urls or ResearchResultURLRegistry()
        self.source_registry = (
            self.result_urls
            if isinstance(self.result_urls, ResearchSourceRegistry)
            else None
        )
        supported_provider = isinstance(
            provider,
            (SafeHTTPPageProvider, UnavailablePageRetrievalProvider),
        )
        if provider is not None and not supported_provider:
            raise ValueError("The injected page retrieval provider is unsupported.")
        if isinstance(provider, SafeHTTPPageProvider) and (
            provider.enabled
            != (
                self.settings.research_enabled
                and self.settings.research_fetch_enabled
            )
            or provider.timeout_seconds
            != self.settings.research_fetch_timeout_seconds
            or provider.max_response_size_bytes
            != self.settings.research_fetch_max_response_size_bytes
            or provider.max_text_length
            != self.settings.research_fetch_max_text_length
            or provider.allowed_content_types
            != self.settings.research_fetch_allowed_content_types
            or provider.allow_http != self.settings.research_fetch_allow_http
            or provider.result_urls is not self.result_urls
        ):
            provider = None
        if (
            provider is not None
            and provider.available
            and self.settings.research_enabled
            and self.settings.research_fetch_enabled
            and provider.name == self.settings.research_fetch_provider
        ):
            self.provider = provider
        else:
            self.provider = create_page_retrieval_provider(
                self.settings,
                result_urls=self.result_urls,
            )

    def execute(self, **kwargs: Any) -> ToolResult:
        if set(kwargs) != self._allowed_arguments:
            return self._invalid("invalid_request", None)
        try:
            request = PageFetchRequest(url=kwargs["url"])
        except (TypeError, ValueError):
            return self._invalid("invalid_request", None)

        try:
            response = self.provider.fetch(request)
        except TimeoutError:
            return self._invalid("timeout", request.url)
        except OSError:
            return self._invalid("connection_failed", request.url)
        except (AttributeError, TypeError, ValueError):
            return self._invalid("invalid_response", request.url)

        if (
            not isinstance(response, PageFetchResponse)
            or response.provider != self.provider.name
            or response.requested_url != request.url
            or len(response.text) > self.settings.research_fetch_max_text_length
        ):
            return self._invalid("invalid_response", request.url)
        if response.success and self.source_registry is not None:
            try:
                self.source_registry.register_page_response(response)
            except ValueError:
                return self._invalid("invalid_response", request.url)

        data = {"page_response": response.to_dict()}
        if response.error is not None:
            data["page_response"]["error"]["message"] = self._safe_message(
                response.error.code
            )
        return ToolResult(
            success=response.success,
            message=(
                "Webpage content retrieved; it is untrusted and not independently verified."
                if response.success
                else self._safe_message(
                    response.error.code if response.error is not None else ""
                )
            ),
            data=data,
            error=(
                None
                if response.success
                else response.error.code
                if response.error is not None
                else "PAGE_RETRIEVAL_FAILED"
            ),
        )

    def _invalid(self, code: str, url: Optional[str]) -> ToolResult:
        response = PageFetchResponse(
            provider=self.provider.name,
            success=False,
            available=self.provider.available,
            status="invalid_request" if code == "invalid_request" else "failed",
            requested_url=url,
            error=ResearchError(
                code=code,
                message="The webpage could not be retrieved safely.",
            ),
        )
        return ToolResult(
            success=False,
            message=self._safe_message(code),
            data={"page_response": response.to_dict()},
            error=code.upper(),
        )

    @classmethod
    def _safe_message(cls, code: str) -> str:
        return cls._safe_error_messages.get(
            code,
            "The webpage could not be retrieved safely.",
        )
