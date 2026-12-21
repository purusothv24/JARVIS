from __future__ import annotations

from typing import Optional

from app.config.settings import Settings, get_settings

from .brave import BraveSearchProvider
from .providers import (
    MockResearchProvider,
    ResearchProvider,
    UnavailableResearchProvider,
)
from .registry import ResearchProviderRegistry


def create_research_provider_registry(
    settings: Optional[Settings] = None,
) -> ResearchProviderRegistry:
    settings = settings or get_settings()
    return ResearchProviderRegistry(
        [
            MockResearchProvider(
                max_search_results=settings.research_max_search_results,
                timeout_seconds=settings.research_timeout_seconds,
                max_response_size_bytes=settings.research_max_response_size_bytes,
                enabled=settings.research_enabled,
            ),
            BraveSearchProvider(settings),
        ]
    )


def create_research_provider(
    settings: Optional[Settings] = None,
    *,
    registry: Optional[ResearchProviderRegistry] = None,
) -> ResearchProvider:
    settings = settings or get_settings()
    provider_name = settings.research_provider
    limits = {
        "max_search_results": settings.research_max_search_results,
        "timeout_seconds": settings.research_timeout_seconds,
        "max_response_size_bytes": settings.research_max_response_size_bytes,
    }
    if settings.research_enabled is not True:
        return UnavailableResearchProvider(
            provider_name,
            "research_disabled",
            **limits,
        )
    providers = registry or create_research_provider_registry(settings)
    try:
        return providers.get(provider_name)
    except KeyError:
        return UnavailableResearchProvider(
            provider_name or "unknown",
            "unsupported_provider",
            **limits,
        )
