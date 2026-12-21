from __future__ import annotations

from typing import Optional

from app.config.settings import Settings, get_settings

from .page_provider import (
    PageRetrievalProvider,
    ResearchResultURLRegistry,
    SafeHTTPPageProvider,
    UnavailablePageRetrievalProvider,
)
from .page_registry import PageRetrievalProviderRegistry


def create_page_retrieval_provider_registry(
    settings: Optional[Settings] = None,
    *,
    result_urls: Optional[ResearchResultURLRegistry] = None,
) -> PageRetrievalProviderRegistry:
    settings = settings or get_settings()
    result_urls = result_urls or ResearchResultURLRegistry()
    return PageRetrievalProviderRegistry(
        [SafeHTTPPageProvider(settings, result_urls=result_urls)]
    )


def create_page_retrieval_provider(
    settings: Optional[Settings] = None,
    *,
    registry: Optional[PageRetrievalProviderRegistry] = None,
    result_urls: Optional[ResearchResultURLRegistry] = None,
) -> PageRetrievalProvider:
    settings = settings or get_settings()
    result_urls = result_urls or ResearchResultURLRegistry()
    limits = {
        "result_urls": result_urls,
        "timeout_seconds": settings.research_fetch_timeout_seconds,
        "max_response_size_bytes": (
            settings.research_fetch_max_response_size_bytes
        ),
        "max_text_length": settings.research_fetch_max_text_length,
        "allowed_content_types": settings.research_fetch_allowed_content_types,
        "allow_http": settings.research_fetch_allow_http,
    }
    if not settings.research_enabled:
        return UnavailablePageRetrievalProvider("research_disabled", **limits)
    if not settings.research_fetch_enabled:
        return UnavailablePageRetrievalProvider("research_fetch_disabled", **limits)
    providers = registry or create_page_retrieval_provider_registry(
        settings,
        result_urls=result_urls,
    )
    try:
        return providers.get(settings.research_fetch_provider)
    except KeyError:
        return UnavailablePageRetrievalProvider("unsupported_provider", **limits)
