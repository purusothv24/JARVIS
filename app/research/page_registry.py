from __future__ import annotations

from typing import Optional

from .page_provider import PageRetrievalProvider


class PageRetrievalProviderRegistry:
    def __init__(
        self,
        providers: Optional[list[PageRetrievalProvider]] = None,
    ) -> None:
        self._providers: dict[str, PageRetrievalProvider] = {}
        for provider in providers or []:
            self.register(provider)

    def register(self, provider: PageRetrievalProvider) -> PageRetrievalProvider:
        if not isinstance(provider, PageRetrievalProvider):
            raise TypeError("Only page retrieval providers can be registered.")
        existing = self._providers.get(provider.name)
        if existing is not None and existing is not provider:
            raise ValueError(
                f"Page retrieval provider {provider.name!r} is already registered."
            )
        self._providers[provider.name] = provider
        return provider

    def get(self, name: str) -> PageRetrievalProvider:
        try:
            return self._providers[name]
        except KeyError as exc:
            raise KeyError(f"Unknown page retrieval provider: {name}") from exc

    def list_providers(self) -> list[str]:
        return sorted(self._providers)
