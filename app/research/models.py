from __future__ import annotations

import ipaddress
import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Optional
from urllib.parse import urlsplit

from app.config.settings import (
    MAX_RESEARCH_RESPONSE_SIZE_BYTES,
    MAX_RESEARCH_RESULT_COUNT,
    MAX_RESEARCH_TIMEOUT_SECONDS,
)


MAX_RESEARCH_QUERY_LENGTH = 2000
MAX_RESEARCH_TITLE_LENGTH = 300
MAX_RESEARCH_URL_LENGTH = 2048
MAX_RESEARCH_SNIPPET_LENGTH = 2000
MAX_RESEARCH_DOMAIN_LENGTH = 253
MAX_RESEARCH_ERROR_MESSAGE_LENGTH = 500
_PROVIDER_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_ERROR_CODE_PATTERN = re.compile(r"^[a-z0-9_]{1,64}$")


def _validate_provider_name(value: str) -> str:
    if not isinstance(value, str) or not _PROVIDER_NAME_PATTERN.fullmatch(value):
        raise ValueError("Research provider name is invalid.")
    return value


def _canonical_host(value: str) -> str:
    if not isinstance(value, str) or not value or len(value) > MAX_RESEARCH_DOMAIN_LENGTH:
        raise ValueError("Research source domain is invalid.")
    value = value.rstrip(".").lower()
    try:
        return ipaddress.ip_address(value).compressed
    except ValueError:
        pass
    try:
        ascii_host = value.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise ValueError("Research source domain is invalid.") from exc
    if (
        len(ascii_host) > MAX_RESEARCH_DOMAIN_LENGTH
        or any(
            not label
            or len(label) > 63
            or label.startswith("-")
            or label.endswith("-")
            or not re.fullmatch(r"[a-z0-9-]+", label)
            for label in ascii_host.split(".")
        )
    ):
        raise ValueError("Research source domain is invalid.")
    return ascii_host


def _validate_result_url(value: str, source_domain: str) -> tuple[str, str]:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > MAX_RESEARCH_URL_LENGTH
        or value != value.strip()
        or any(character.isspace() or ord(character) < 32 for character in value)
    ):
        raise ValueError("Research result URL is invalid.")
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Research result URL is invalid.") from exc
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not parsed.netloc
        or not hostname
        or (port is not None and not 1 <= port <= 65535)
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError("Research result URL must use HTTP or HTTPS without credentials.")
    canonical_url_host = _canonical_host(hostname)
    canonical_source_domain = _canonical_host(source_domain)
    if canonical_url_host != canonical_source_domain:
        raise ValueError("Research source domain must match the result URL host.")
    return value, canonical_source_domain


@dataclass(frozen=True, slots=True)
class ResearchRequest:
    query: str
    max_results: Optional[int] = None
    timeout_seconds: Optional[float] = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.query, str)
            or not self.query.strip()
            or len(self.query) > MAX_RESEARCH_QUERY_LENGTH
        ):
            raise ValueError("Research query must be non-empty and bounded.")
        if self.max_results is not None and (
            isinstance(self.max_results, bool)
            or not isinstance(self.max_results, int)
            or not 1 <= self.max_results <= MAX_RESEARCH_RESULT_COUNT
        ):
            raise ValueError(
                f"Requested result count must be between 1 and "
                f"{MAX_RESEARCH_RESULT_COUNT}."
            )
        if self.timeout_seconds is not None and (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or not 0 < self.timeout_seconds <= MAX_RESEARCH_TIMEOUT_SECONDS
        ):
            raise ValueError(
                f"Request timeout must be greater than zero and at most "
                f"{MAX_RESEARCH_TIMEOUT_SECONDS} seconds."
            )


@dataclass(frozen=True, slots=True)
class ResearchSearchResult:
    title: str
    url: str
    source_domain: str
    retrieved_at: datetime
    snippet: Optional[str] = None
    publication_date: Optional[date] = None
    relevance_score: Optional[float] = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.title, str)
            or not self.title.strip()
            or len(self.title) > MAX_RESEARCH_TITLE_LENGTH
        ):
            raise ValueError("Research result title must be non-empty and bounded.")
        if self.snippet is not None and (
            not isinstance(self.snippet, str)
            or len(self.snippet) > MAX_RESEARCH_SNIPPET_LENGTH
        ):
            raise ValueError("Research result snippet exceeds the configured limit.")
        url, source_domain = _validate_result_url(self.url, self.source_domain)
        object.__setattr__(self, "url", url)
        object.__setattr__(self, "source_domain", source_domain)
        if (
            not isinstance(self.retrieved_at, datetime)
            or self.retrieved_at.tzinfo is None
            or self.retrieved_at.utcoffset() is None
        ):
            raise ValueError("Research retrieval timestamp must be timezone-aware.")
        object.__setattr__(
            self,
            "retrieved_at",
            self.retrieved_at.astimezone(timezone.utc),
        )
        if self.publication_date is not None and type(self.publication_date) is not date:
            raise ValueError("Research publication date must be a date when provided.")
        if self.relevance_score is not None and (
            isinstance(self.relevance_score, bool)
            or not isinstance(self.relevance_score, (int, float))
            or not math.isfinite(self.relevance_score)
            or not 0 <= self.relevance_score <= 1
        ):
            raise ValueError("Research relevance score must be between zero and one.")
        if self.relevance_score is not None:
            object.__setattr__(self, "relevance_score", float(self.relevance_score))

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "source_domain": self.source_domain,
            "publication_date": (
                self.publication_date.isoformat()
                if self.publication_date is not None
                else None
            ),
            "retrieved_at": self.retrieved_at.isoformat(),
            "relevance_score": self.relevance_score,
        }


@dataclass(frozen=True, slots=True)
class ResearchError:
    code: str
    message: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.code, str)
            or not _ERROR_CODE_PATTERN.fullmatch(self.code)
        ):
            raise ValueError("Research error code is invalid.")
        if (
            not isinstance(self.message, str)
            or not self.message.strip()
            or len(self.message) > MAX_RESEARCH_ERROR_MESSAGE_LENGTH
        ):
            raise ValueError("Research error message is invalid.")

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


@dataclass(frozen=True, slots=True)
class ResearchResponse:
    provider: str
    success: bool
    available: bool
    status: str
    results: tuple[ResearchSearchResult, ...] = ()
    error: Optional[ResearchError] = None

    def __post_init__(self) -> None:
        _validate_provider_name(self.provider)
        if not isinstance(self.success, bool) or not isinstance(self.available, bool):
            raise ValueError("Research response status flags must be booleans.")
        if (
            not isinstance(self.status, str)
            or self.status
            not in {"completed", "unavailable", "failed", "invalid_request"}
        ):
            raise ValueError("Research response status is invalid.")
        if (
            not isinstance(self.results, tuple)
            or len(self.results) > MAX_RESEARCH_RESULT_COUNT
            or any(not isinstance(result, ResearchSearchResult) for result in self.results)
        ):
            raise ValueError("Research response results are malformed or over limit.")
        if self.error is not None and not isinstance(self.error, ResearchError):
            raise ValueError("Research response error is malformed.")
        if self.success:
            if not self.available or self.status != "completed" or self.error is not None:
                raise ValueError("Successful research responses must be completed and available.")
        elif self.error is None or self.results:
            raise ValueError("Failed research responses require an error and no results.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "success": self.success,
            "available": self.available,
            "status": self.status,
            "results": [result.to_dict() for result in self.results],
            "error": self.error.to_dict() if self.error is not None else None,
        }


@dataclass(frozen=True, slots=True)
class ResearchProviderStatus:
    provider: str
    enabled: bool
    available: bool
    max_search_results: int
    timeout_seconds: float
    max_response_size_bytes: int
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        _validate_provider_name(self.provider)
        if not isinstance(self.enabled, bool) or not isinstance(self.available, bool):
            raise ValueError("Research provider status flags must be booleans.")
        if (
            isinstance(self.max_search_results, bool)
            or not isinstance(self.max_search_results, int)
            or not 1 <= self.max_search_results <= MAX_RESEARCH_RESULT_COUNT
        ):
            raise ValueError("Research provider result limit is invalid.")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or not 0 < self.timeout_seconds <= MAX_RESEARCH_TIMEOUT_SECONDS
        ):
            raise ValueError("Research provider timeout is invalid.")
        if (
            isinstance(self.max_response_size_bytes, bool)
            or not isinstance(self.max_response_size_bytes, int)
            or not 1
            <= self.max_response_size_bytes
            <= MAX_RESEARCH_RESPONSE_SIZE_BYTES
        ):
            raise ValueError("Research provider response-size limit is invalid.")
        if self.reason is not None and (
            not isinstance(self.reason, str)
            or not _ERROR_CODE_PATTERN.fullmatch(self.reason)
        ):
            raise ValueError("Research provider status reason is invalid.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "enabled": self.enabled,
            "available": self.available,
            "max_search_results": self.max_search_results,
            "timeout_seconds": self.timeout_seconds,
            "max_response_size_bytes": self.max_response_size_bytes,
            "reason": self.reason,
        }
