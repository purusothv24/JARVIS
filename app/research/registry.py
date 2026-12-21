from __future__ import annotations

from typing import Dict, Optional

from .providers import ResearchProvider


class ResearchProviderRegistry:
    def __init__(
        self,
        providers: Optional[list[ResearchProvider]] = None,
    ) -> None:
        self._providers: Dict[str, ResearchProvider] = {}
        for provider in providers or []:
            self.register(provider)

    def register(self, provider: ResearchProvider) -> ResearchProvider:
        if not isinstance(provider, ResearchProvider):
            raise TypeError("Only ResearchProvider instances can be registered.")
        existing = self._providers.get(provider.name)
        if existing is not None and existing is not provider:
            raise ValueError(
                f"Research provider {provider.name!r} is already registered."
            )
        self._providers[provider.name] = provider
        return provider

    def get(self, name: str) -> ResearchProvider:
        try:
            return self._providers[name]
        except KeyError as exc:
            raise KeyError(f"Unknown research provider: {name}") from exc

    def list_providers(self) -> list[str]:
        return sorted(self._providers)

    def get_status(self) -> dict[str, dict[str, object]]:
        return {
            name: provider.get_status().to_dict()
            for name, provider in self._providers.items()
        }
