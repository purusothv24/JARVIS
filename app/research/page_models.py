from __future__ import annotations

import ipaddress
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import SplitResult, urlsplit

from app.config.settings import (
    MAX_RESEARCH_FETCH_BODY_BYTES,
    MAX_RESEARCH_FETCH_TEXT_LENGTH,
    MAX_RESEARCH_FETCH_TIMEOUT_SECONDS,
)

from .models import (
    MAX_RESEARCH_URL_LENGTH,
    ResearchError,
    _validate_provider_name,
)


MAX_PAGE_TITLE_LENGTH = 500
MAX_PAGE_DESCRIPTION_LENGTH = 2000
MAX_PAGE_CONTENT_TYPE_LENGTH = 128
MAX_PAGE_TEXT_LENGTH = 100_000


def parse_page_url(value: str, *, allow_http: bool = True) -> SplitResult:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > MAX_RESEARCH_URL_LENGTH
        or value != value.strip()
        or any(character.isspace() or ord(character) < 32 or ord(character) == 127 for character in value)
    ):
        raise ValueError("Webpage URL is invalid or exceeds the configured limit.")
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Webpage URL is invalid.") from exc
    supported_schemes = {"https", "http"} if allow_http else {"https"}
    if (
        parsed.scheme.lower() not in supported_schemes
        or not parsed.netloc
        or not hostname
        or parsed.username is not None
        or parsed.password is not None
        or (port is not None and not 1 <= port <= 65535)
        or (parsed.scheme.lower() == "https" and port not in (None, 443))
        or (parsed.scheme.lower() == "http" and port not in (None, 80))
    ):
        raise ValueError(
            "Webpage URL must use an allowed HTTP(S) scheme, standard port, and no credentials."
        )
    try:
        normalized_host = hostname.rstrip(".").encode("idna").decode("ascii").lower()
    except UnicodeError as exc:
        raise ValueError("Webpage hostname is invalid.") from exc
    try:
        ipaddress.ip_address(normalized_host)
    except ValueError:
        if (
            not normalized_host
            or len(normalized_host) > 253
            or any(
                not label
                or len(label) > 63
                or label.startswith("-")
                or label.endswith("-")
                or not re.fullmatch(r"[a-z0-9-]+", label)
                for label in normalized_host.split(".")
            )
        ):
            raise ValueError("Webpage hostname is invalid.")
    if normalized_host in {"localhost", "metadata", "metadata.google.internal"} or normalized_host.endswith(
        (".localhost", ".local", ".internal")
    ):
        raise ValueError("Local and internal webpage destinations are blocked.")
    return parsed


@dataclass(frozen=True, slots=True)
class PageFetchRequest:
    url: str

    def __post_init__(self) -> None:
        parse_page_url(self.url)


@dataclass(frozen=True, slots=True)
class PageFetchResponse:
    provider: str
    success: bool
    available: bool
    status: str
    requested_url: Optional[str]
    source_url: Optional[str] = None
    title: Optional[str] = None
    canonical_url: Optional[str] = None
    description: Optional[str] = None
    text: str = ""
    retrieved_at: Optional[datetime] = None
    content_type: Optional[str] = None
    content_truncated: Optional[bool] = None
    error: Optional[ResearchError] = None

    def __post_init__(self) -> None:
        _validate_provider_name(self.provider)
        if not isinstance(self.success, bool) or not isinstance(self.available, bool):
            raise ValueError("Page retrieval status flags must be booleans.")
        if self.status not in {
            "completed",
            "unavailable",
            "failed",
            "blocked",
            "unsupported_content",
            "invalid_request",
        }:
            raise ValueError("Page retrieval status is invalid.")
        if self.requested_url is not None:
            PageFetchRequest(self.requested_url)
        if self.source_url is not None:
            parse_page_url(self.source_url)
        if self.canonical_url is not None:
            parse_page_url(self.canonical_url)
        for value, name, limit in (
            (self.title, "title", MAX_PAGE_TITLE_LENGTH),
            (self.description, "description", MAX_PAGE_DESCRIPTION_LENGTH),
            (self.content_type, "content type", MAX_PAGE_CONTENT_TYPE_LENGTH),
        ):
            if value is not None and (
                not isinstance(value, str)
                or len(value) > limit
                or (name == "content type" and not value.strip())
            ):
                raise ValueError(f"Page {name} is invalid or exceeds its limit.")
        if not isinstance(self.text, str) or len(self.text) > MAX_PAGE_TEXT_LENGTH:
            raise ValueError("Extracted webpage text is invalid or exceeds its limit.")
        if self.content_truncated is not None and not isinstance(
            self.content_truncated,
            bool,
        ):
            raise ValueError("Page content truncation state must be a boolean or unknown.")
        if self.retrieved_at is not None:
            if (
                not isinstance(self.retrieved_at, datetime)
                or self.retrieved_at.tzinfo is None
                or self.retrieved_at.utcoffset() is None
            ):
                raise ValueError("Page retrieval timestamp must be timezone-aware.")
            object.__setattr__(
                self,
                "retrieved_at",
                self.retrieved_at.astimezone(timezone.utc),
            )
        if self.error is not None and not isinstance(self.error, ResearchError):
            raise ValueError("Page retrieval error is malformed.")
        if self.success:
            if (
                not self.available
                or self.status != "completed"
                or self.error is not None
                or self.source_url is None
                or self.requested_url is None
                or self.retrieved_at is None
                or self.content_type is None
            ):
                raise ValueError("Successful page responses require complete retrieval metadata.")
        elif self.error is None:
            raise ValueError("Failed page responses require a structured error.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "success": self.success,
            "available": self.available,
            "status": self.status,
            "requested_url": self.requested_url,
            "source_url": self.source_url,
            "title": self.title,
            "canonical_url": self.canonical_url,
            "description": self.description,
            "text": self.text,
            "retrieved_at": (
                self.retrieved_at.isoformat()
                if self.retrieved_at is not None
                else None
            ),
            "content_type": self.content_type,
            "content_truncated": self.content_truncated,
            "error": self.error.to_dict() if self.error is not None else None,
        }


def validate_page_provider_config(
    *,
    timeout_seconds: float,
    max_response_size_bytes: int,
    max_text_length: int,
) -> None:
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or not 0 < timeout_seconds <= MAX_RESEARCH_FETCH_TIMEOUT_SECONDS
    ):
        raise ValueError("Page retrieval timeout is invalid.")
    if (
        isinstance(max_response_size_bytes, bool)
        or not isinstance(max_response_size_bytes, int)
        or not 1
        <= max_response_size_bytes
        <= MAX_RESEARCH_FETCH_BODY_BYTES
    ):
        raise ValueError("Page retrieval body-size limit is invalid.")
    if (
        isinstance(max_text_length, bool)
        or not isinstance(max_text_length, int)
        or not 1 <= max_text_length <= MAX_RESEARCH_FETCH_TEXT_LENGTH
    ):
        raise ValueError("Page retrieval text limit is invalid.")
