from __future__ import annotations

from typing import Any, Callable, Optional

from app.config.settings import Settings, get_settings

from .providers import ComputerControlProvider, ComputerControlProviderRegistry, MockComputerControlProvider
from .windows import WindowsComputerControlProvider


def create_computer_control_provider_registry(
    settings: Optional[Settings] = None,
    *,
    mock_provider: Optional[MockComputerControlProvider] = None,
    platform_name: Optional[str] = None,
    windows_api: Optional[Any] = None,
    screenshot_capture: Optional[Callable[[], bytes]] = None,
) -> ComputerControlProviderRegistry:
    """Create the configured provider catalog without activating any provider."""
    settings = settings or get_settings()
    registry = ComputerControlProviderRegistry()
    registry.register(
        mock_provider
        if mock_provider is not None
        else MockComputerControlProvider(settings=settings)
    )
    registry.register(
        WindowsComputerControlProvider(
            settings=settings,
            platform_name=platform_name,
            windows_api=windows_api,
            screenshot_capture=screenshot_capture,
        )
    )
    return registry


def create_computer_control_provider(
    settings: Optional[Settings] = None,
    *,
    registry: Optional[ComputerControlProviderRegistry] = None,
) -> ComputerControlProvider:
    """Resolve the configured provider; callers must opt in explicitly to call it."""
    settings = settings or get_settings()
    providers = registry or create_computer_control_provider_registry(settings)
    return providers.get(settings.computer_control_provider)
