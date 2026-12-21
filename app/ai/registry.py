from __future__ import annotations

from typing import Dict, List, Optional

from app.ai.exceptions import ModelNotFoundError
from app.ai.interfaces.model_provider import BaseModelProvider


class ProviderRegistry:
    """Registers and retrieves model providers by name."""

    def __init__(self) -> None:
        self._providers: Dict[str, BaseModelProvider] = {}
        self._active_name: Optional[str] = None

    def register(
        self,
        provider: BaseModelProvider,
        *,
        aliases: tuple[str, ...] = (),
    ) -> None:
        self._providers[provider.name] = provider
        for alias in aliases:
            self._providers[alias] = provider
        if self._active_name is None:
            self._active_name = provider.name

    def get(self, name: str) -> BaseModelProvider:
        try:
            return self._providers[name]
        except KeyError as exc:
            raise ModelNotFoundError(f"Unknown provider: {name}") from exc

    def list_providers(self) -> List[str]:
        return sorted(self._providers)

    def set_active(self, provider: BaseModelProvider) -> None:
        self.register(provider)
        self._active_name = provider.name

    @property
    def active(self) -> Optional[BaseModelProvider]:
        if self._active_name is None:
            return None
        return self._providers.get(self._active_name)
