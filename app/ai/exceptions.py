from __future__ import annotations


class AIError(Exception):
    """Base exception for JARVIS AI-layer failures."""


class ProviderError(AIError):
    """Raised when a model provider fails unexpectedly."""


class AuthenticationError(ProviderError):
    """Raised when provider credentials are invalid or missing."""


class RateLimitError(ProviderError):
    """Raised when a provider rate limit is exceeded."""


class TimeoutError(AIError):
    """Raised when a provider request exceeds the configured timeout."""


class InvalidRequestError(ProviderError):
    """Raised when the request cannot be processed by the provider."""


class ProviderUnavailableError(ProviderError):
    """Raised when a provider is temporarily unavailable."""


class ModelNotFoundError(AIError):
    """Raised when a requested model cannot be found in the provider registry."""
