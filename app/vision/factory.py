from __future__ import annotations

from typing import Optional

from app.config.settings import Settings, get_settings

from .providers import (
    MockVisionProvider,
    UnavailableVisionProvider,
    VisionProvider,
    VisionProviderRegistry,
)
from .openai_provider import OpenAIVisionProvider


def create_vision_provider_registry(
    settings: Optional[Settings] = None,
) -> VisionProviderRegistry:
    settings = settings or get_settings()
    return VisionProviderRegistry(
        [
            MockVisionProvider(
                max_image_size_bytes=settings.vision_max_image_size_bytes,
                max_instruction_length=settings.vision_max_instruction_length,
            ),
            OpenAIVisionProvider(settings=settings),
        ]
    )


def create_vision_provider(
    settings: Optional[Settings] = None,
    *,
    registry: Optional[VisionProviderRegistry] = None,
) -> VisionProvider:
    settings = settings or get_settings()
    limits = {
        "max_image_size_bytes": settings.vision_max_image_size_bytes,
        "max_instruction_length": settings.vision_max_instruction_length,
    }
    if settings.vision_enabled is not True:
        return UnavailableVisionProvider(
            settings.vision_provider or "unknown",
            "vision_disabled",
            **limits,
        )
    providers = registry or create_vision_provider_registry(settings)
    provider_name = (settings.vision_provider or "").strip().lower()
    if provider_name not in providers.list_providers():
        return UnavailableVisionProvider(
            provider_name or "unknown",
            "unsupported_provider",
            **limits,
        )
    return providers.get(provider_name)
