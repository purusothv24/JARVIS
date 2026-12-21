from __future__ import annotations

import http.client
import ipaddress
import re
import socket
import ssl
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from html.parser import HTMLParser
from threading import Event, Lock, RLock, Thread
from time import monotonic
from typing import Any, Callable, Optional, Sequence
from urllib.parse import urljoin

from app.config.settings import Settings

from .models import ResearchError, ResearchSearchResult
from .page_models import (
    MAX_PAGE_DESCRIPTION_LENGTH,
    MAX_PAGE_TITLE_LENGTH,
    PageFetchRequest,
    PageFetchResponse,
    parse_page_url,
    validate_page_provider_config,
)


_BLOCKED_SUFFIXES = (".localhost", ".local", ".internal")
_BLOCKED_HOSTS = {"localhost", "metadata", "metadata.google.internal"}
_BLOCKED_IPS = {
    "168.63.129.16",
    "169.254.169.254",
    "fd00:ec2::254",
}
_NON_CONTENT_TAGS = {
    "aside",
    "button",
    "canvas",
    "footer",
    "form",
    "head",
    "iframe",
    "input",
    "nav",
    "noscript",
    "object",
    "script",
    "select",
    "style",
    "svg",
    "textarea",
    "template",
    "header",
    "video",
    "audio",
}
_VOID_TAGS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
_BLOCK_ELEMENTS = {
    "address",
    "article",
    "blockquote",
    "dd",
    "div",
    "dl",
    "dt",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "main",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "td",
    "th",
    "tr",
    "ul",
}
_HIDDEN_STYLE = re.compile(
    r"(?:display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0)",
    re.IGNORECASE,
)
_SPACE = re.compile(r"\s+")
_DNS_RESOLUTION_LOCK = Lock()


class PageRetrievalProviderError(Exception):
    def __init__(self, code: str, *, status: str = "failed") -> None:
        self.code = ResearchError(
            code=code,
            message="The webpage could not be retrieved safely.",
        ).code
        self.status = status
        super().__init__(self.code)


class ResearchResultURLRegistry:
    """Bounded in-memory allowlist of validated URLs returned by research search."""

    def __init__(self, max_urls: int = 100) -> None:
        if isinstance(max_urls, bool) or not isinstance(max_urls, int) or max_urls < 1:
            raise ValueError("Research result URL limit must be positive.")
        self._max_urls = max_urls
        self._urls: list[str] = []
        self._lock = RLock()

    def register_results(self, results: Sequence[ResearchSearchResult]) -> None:
        with self._lock:
            for result in results:
                if not isinstance(result, ResearchSearchResult):
                    raise TypeError("Only validated research results can be registered.")
                if result.url in self._urls:
                    self._urls.remove(result.url)
                self._urls.append(result.url)
            self._urls = self._urls[-self._max_urls :]

    def contains(self, url: str) -> bool:
        with self._lock:
            return url in self._urls


class PageRetrievalProvider(ABC):
    name = "page_provider"

    def __init__(
        self,
        *,
        enabled: bool,
        timeout_seconds: float,
        max_response_size_bytes: int,
        max_text_length: int,
        allowed_content_types: Sequence[str],
        allow_http: bool,
        result_urls: ResearchResultURLRegistry,
    ) -> None:
        validate_page_provider_config(
            timeout_seconds=timeout_seconds,
            max_response_size_bytes=max_response_size_bytes,
            max_text_length=max_text_length,
        )
        if not isinstance(enabled, bool) or not isinstance(allow_http, bool):
            raise ValueError("Page retrieval enablement settings are invalid.")
        if not isinstance(result_urls, ResearchResultURLRegistry):
            raise TypeError("A research result URL registry is required.")
        if tuple(allowed_content_types) != ("text/html",):
            raise ValueError("Only text/html page content is supported.")
        self.enabled = enabled
        self.timeout_seconds = float(timeout_seconds)
        self.max_response_size_bytes = max_response_size_bytes
        self.max_text_length = max_text_length
        self.allowed_content_types = ("text/html",)
        self.allow_http = allow_http
        self.result_urls = result_urls

    @property
    def available(self) -> bool:
        return True

    @abstractmethod
    def _fetch(self, request: PageFetchRequest) -> PageFetchResponse:
        raise NotImplementedError

    def fetch(self, request: PageFetchRequest) -> PageFetchResponse:
        if not isinstance(request, PageFetchRequest):
            return self._failure(
                None,
                "invalid_request",
                status="invalid_request",
                available=self.available,
            )
        if not self.available:
            code = getattr(self, "reason", None) or "provider_unavailable"
            return self._failure(
                request.url,
                code,
                status="unavailable",
                available=False,
            )
        if not self.enabled:
            return self._failure(
                request.url,
                "research_fetch_disabled",
                status="unavailable",
                available=False,
            )
        if not self.result_urls.contains(request.url):
            return self._failure(
                request.url,
                "url_not_from_research_result",
                status="blocked",
                available=True,
            )
        try:
            return self._fetch(request)
        except PageRetrievalProviderError as exc:
            return self._failure(
                request.url,
                exc.code,
                status=exc.status,
                available=self.available,
            )
        except (TimeoutError, socket.timeout) as exc:
            return self._failure(
                request.url,
                "timeout",
                status="failed",
                available=self.available,
            )
        except (OSError, http.client.HTTPException, ssl.SSLError):
            return self._failure(
                request.url,
                "connection_failed",
                status="failed",
                available=self.available,
            )
        except (AttributeError, TypeError, ValueError, UnicodeError):
            return self._failure(
                request.url,
                "invalid_response",
                status="failed",
                available=self.available,
            )

    def _failure(
        self,
        requested_url: Optional[str],
        code: str,
        *,
        status: str,
        available: bool,
    ) -> PageFetchResponse:
        safe_url = requested_url
        try:
            if safe_url is not None:
                parse_page_url(safe_url)
        except ValueError:
            safe_url = None
        return PageFetchResponse(
            provider=self.name,
            success=False,
            available=available,
            status=status,
            requested_url=safe_url,
            error=ResearchError(
                code=code,
                message="The webpage could not be retrieved safely.",
            ),
        )


class UnavailablePageRetrievalProvider(PageRetrievalProvider):
    name = "unavailable"

    def __init__(
        self,
        reason: str,
        *,
        result_urls: ResearchResultURLRegistry,
        timeout_seconds: float = 10.0,
        max_response_size_bytes: int = 1024 * 1024,
        max_text_length: int = 20_000,
        allowed_content_types: Sequence[str] = ("text/html",),
        allow_http: bool = False,
    ) -> None:
        super().__init__(
            enabled=False,
            timeout_seconds=timeout_seconds,
            max_response_size_bytes=max_response_size_bytes,
            max_text_length=max_text_length,
            allowed_content_types=allowed_content_types,
            allow_http=allow_http,
            result_urls=result_urls,
        )
        self.reason = ResearchError(
            code=reason,
            message="The webpage retrieval provider is unavailable.",
        ).code

    @property
    def available(self) -> bool:
        return False

    def _fetch(self, request: PageFetchRequest) -> PageFetchResponse:
        return self._failure(
            request.url,
            self.reason,
            status="unavailable",
            available=False,
        )


class _ReadableHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.description: Optional[str] = None
        self.canonical_href: Optional[str] = None
        self.text_parts: list[str] = []
        self._title_depth = 0
        self._skip_stack: list[str] = []

    @staticmethod
    def _hidden(attrs: dict[str, Optional[str]]) -> bool:
        return (
            "hidden" in attrs
            or (attrs.get("aria-hidden") or "").strip().lower() == "true"
            or bool(_HIDDEN_STYLE.search(attrs.get("style") or ""))
        )

    def handle_starttag(
        self,
        tag: str,
        attrs_list: list[tuple[str, Optional[str]]],
    ) -> None:
        tag = tag.lower()
        attrs = {key.lower(): value for key, value in attrs_list}
        if tag == "title":
            self._title_depth += 1
        if tag == "meta":
            name = (attrs.get("name") or attrs.get("property") or "").lower()
            if name in {"description", "og:description"} and self.description is None:
                content = attrs.get("content")
                if content:
                    self.description = content[:MAX_PAGE_DESCRIPTION_LENGTH]
        if tag == "link":
            rel = (attrs.get("rel") or "").lower().split()
            href = attrs.get("href")
            if "canonical" in rel and href and self.canonical_href is None:
                self.canonical_href = href[:2048]

        if self._skip_stack:
            if tag not in _VOID_TAGS:
                self._skip_stack.append(tag)
            return
        if tag in _NON_CONTENT_TAGS or self._hidden(attrs):
            if tag not in _VOID_TAGS:
                self._skip_stack.append(tag)
            return
        if tag in _BLOCK_ELEMENTS:
            self.text_parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "title" and self._title_depth:
            self._title_depth -= 1
        if self._skip_stack:
            try:
                index = len(self._skip_stack) - 1 - self._skip_stack[::-1].index(tag)
            except ValueError:
                return
            del self._skip_stack[index:]
            return
        if tag in _BLOCK_ELEMENTS:
            self.text_parts.append(" ")

    def handle_data(self, data: str) -> None:
        if self._title_depth:
            self.title_parts.append(data)
        elif not self._skip_stack:
            self.text_parts.append(data)


class SafeHTTPPageProvider(PageRetrievalProvider):
    """Fetches validated public HTML pages over a pinned, direct HTTP connection."""

    name = "safe_http"

    def __init__(
        self,
        settings: Settings,
        *,
        result_urls: ResearchResultURLRegistry,
        resolver: Optional[Callable[..., Any]] = None,
        connection_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        super().__init__(
            enabled=(
                settings.research_enabled
                and settings.research_fetch_enabled
            ),
            timeout_seconds=settings.research_fetch_timeout_seconds,
            max_response_size_bytes=settings.research_fetch_max_response_size_bytes,
            max_text_length=settings.research_fetch_max_text_length,
            allowed_content_types=settings.research_fetch_allowed_content_types,
            allow_http=settings.research_fetch_allow_http,
            result_urls=result_urls,
        )
        self._resolver = resolver or socket.getaddrinfo
        self._connection_factory = connection_factory or self._create_connection

    @staticmethod
    def _create_connection(
        scheme: str,
        hostname: str,
        port: int,
        address: str,
        timeout: float,
    ) -> http.client.HTTPConnection:
        if scheme == "https":
            return _PinnedHTTPSConnection(hostname, port, address, timeout)
        return _PinnedHTTPConnection(hostname, port, address, timeout)

    def _resolve_public_address(
        self,
        hostname: str,
        port: int,
        timeout_seconds: float,
    ) -> str:
        if not _DNS_RESOLUTION_LOCK.acquire(timeout=timeout_seconds):
            raise PageRetrievalProviderError("timeout")
        completed = Event()
        outcome: list[tuple[bool, Any]] = []

        def resolve() -> None:
            try:
                outcome.append(
                    (
                        True,
                        self._resolver(
                            hostname,
                            port,
                            type=socket.SOCK_STREAM,
                        ),
                    )
                )
            except Exception as exc:
                outcome.append((False, exc))
            finally:
                _DNS_RESOLUTION_LOCK.release()
                completed.set()

        worker = Thread(target=resolve, name="jarvis-page-dns", daemon=True)
        try:
            worker.start()
        except RuntimeError as exc:
            _DNS_RESOLUTION_LOCK.release()
            raise PageRetrievalProviderError("dns_resolution_failed") from exc
        if not completed.wait(timeout_seconds):
            raise PageRetrievalProviderError("timeout")
        succeeded, result = outcome[0]
        if not succeeded:
            if isinstance(result, (OSError, socket.gaierror)):
                raise PageRetrievalProviderError("dns_resolution_failed") from result
            raise PageRetrievalProviderError("invalid_response") from result
        records = result
        addresses: list[str] = []
        for record in records:
            try:
                address = ipaddress.ip_address(record[4][0])
            except (IndexError, TypeError, ValueError) as exc:
                raise PageRetrievalProviderError("destination_blocked", status="blocked") from exc
            if not address.is_global or address.compressed in _BLOCKED_IPS:
                raise PageRetrievalProviderError("destination_blocked", status="blocked")
            candidate = address.compressed
            if candidate not in addresses:
                addresses.append(candidate)
        if not addresses:
            raise PageRetrievalProviderError("dns_resolution_failed")
        return addresses[0]

    def _fetch(self, request: PageFetchRequest) -> PageFetchResponse:
        try:
            parsed = parse_page_url(request.url, allow_http=self.allow_http)
        except ValueError as exc:
            raise PageRetrievalProviderError(
                "url_blocked",
                status="blocked",
            ) from exc
        hostname = parsed.hostname
        if hostname is None:
            raise PageRetrievalProviderError("url_blocked", status="blocked")
        normalized_host = hostname.rstrip(".").encode("idna").decode("ascii").lower()
        if (
            normalized_host in _BLOCKED_HOSTS
            or normalized_host.endswith(_BLOCKED_SUFFIXES)
        ):
            raise PageRetrievalProviderError("destination_blocked", status="blocked")
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        deadline = monotonic() + self.timeout_seconds
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise PageRetrievalProviderError("timeout")
        address = self._resolve_public_address(normalized_host, port, remaining)
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise PageRetrievalProviderError("timeout")
        connection = self._connection_factory(
            parsed.scheme.lower(),
            normalized_host,
            port,
            address,
            remaining,
        )
        try:
            path = parsed.path or "/"
            if parsed.query:
                path += "?" + parsed.query
            host_header = (
                f"[{normalized_host}]"
                if ":" in normalized_host
                else normalized_host
            )
            connection.request(
                "GET",
                path,
                headers={
                    "Accept": "text/html",
                    "Accept-Encoding": "identity",
                    "Connection": "close",
                    "Host": host_header,
                    "User-Agent": "JARVIS-Research/1.0",
                },
            )
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise PageRetrievalProviderError("timeout")
            if getattr(connection, "sock", None) is not None:
                connection.sock.settimeout(remaining)
            response = connection.getresponse()
            if 300 <= response.status <= 399:
                raise PageRetrievalProviderError(
                    "redirect_rejected",
                    status="blocked",
                )
            if response.status < 200 or response.status >= 300:
                raise PageRetrievalProviderError("http_error")

            headers = response.headers
            content_length = headers.get("Content-Length")
            if content_length is not None:
                try:
                    declared_length = int(content_length)
                    if declared_length < 0:
                        raise ValueError("Invalid content length.")
                    if declared_length > self.max_response_size_bytes:
                        raise PageRetrievalProviderError("response_too_large")
                except ValueError as exc:
                    raise PageRetrievalProviderError("invalid_response") from exc
            content_encoding = (headers.get("Content-Encoding") or "identity").lower()
            if content_encoding not in {"", "identity"}:
                raise PageRetrievalProviderError("unsupported_content")
            content_type_header = headers.get("Content-Type") or ""
            content_type, charset = self._parse_content_type(content_type_header)
            if content_type not in self.allowed_content_types:
                raise PageRetrievalProviderError(
                    "unsupported_content",
                    status="unsupported_content",
                )
            body = self._read_bounded(response, connection, deadline)
            try:
                html_text = body.decode(charset, errors="replace")
            except LookupError as exc:
                raise PageRetrievalProviderError("invalid_response") from exc
        finally:
            connection.close()

        parser = _ReadableHTMLParser()
        parser.feed(html_text)
        parser.close()
        title = self._normalize_text(" ".join(parser.title_parts), MAX_PAGE_TITLE_LENGTH)
        description = self._normalize_text(
            parser.description or "",
            MAX_PAGE_DESCRIPTION_LENGTH,
        ) or None
        normalized_text = _SPACE.sub(" ", "".join(parser.text_parts)).strip()
        content_truncated = len(normalized_text) > self.max_text_length
        extracted = normalized_text[: self.max_text_length].rstrip()
        canonical_url = self._canonical_url(
            parser.canonical_href,
            request.url,
            allow_http=self.allow_http,
        )
        return PageFetchResponse(
            provider=self.name,
            success=True,
            available=True,
            status="completed",
            requested_url=request.url,
            source_url=request.url,
            title=title or None,
            canonical_url=canonical_url,
            description=description,
            text=extracted,
            retrieved_at=datetime.now(timezone.utc),
            content_type=content_type,
            content_truncated=content_truncated,
        )

    def _read_bounded(
        self,
        response: Any,
        connection: Any,
        deadline: float,
    ) -> bytes:
        body = bytearray()
        while True:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise PageRetrievalProviderError("timeout")
            if getattr(connection, "sock", None) is not None:
                connection.sock.settimeout(remaining)
            read_size = min(8192, self.max_response_size_bytes + 1 - len(body))
            chunk = response.read(read_size)
            if not chunk:
                return bytes(body)
            body.extend(chunk)
            if len(body) > self.max_response_size_bytes:
                raise PageRetrievalProviderError("response_too_large")

    @staticmethod
    def _parse_content_type(value: str) -> tuple[str, str]:
        if len(value) > 512 or any(ord(character) < 32 for character in value):
            raise PageRetrievalProviderError("invalid_response")
        parts = [part.strip() for part in value.split(";")]
        content_type = parts[0].lower()
        charset = "utf-8"
        for part in parts[1:]:
            key, separator, raw_value = part.partition("=")
            if separator and key.strip().lower() == "charset":
                charset = raw_value.strip().strip("\"'") or "utf-8"
        return content_type, charset

    @staticmethod
    def _normalize_text(value: str, limit: int) -> str:
        cleaned = _SPACE.sub(" ", value).strip()
        return cleaned[:limit].rstrip()

    @staticmethod
    def _canonical_url(
        candidate: Optional[str],
        source_url: str,
        *,
        allow_http: bool,
    ) -> Optional[str]:
        if not candidate:
            return None
        try:
            resolved = urljoin(source_url, candidate)
            candidate_parts = parse_page_url(resolved, allow_http=allow_http)
            source_parts = parse_page_url(source_url, allow_http=allow_http)
        except (TypeError, ValueError):
            return None
        if (
            candidate_parts.hostname is None
            or source_parts.hostname is None
            or candidate_parts.hostname.rstrip(".").lower()
            != source_parts.hostname.rstrip(".").lower()
            or candidate_parts.port != source_parts.port
        ):
            return None
        return resolved


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(
        self,
        host: str,
        port: int,
        address: str,
        timeout: float,
    ) -> None:
        super().__init__(host, port, timeout=timeout)
        self._validated_address = address

    def connect(self) -> None:
        self.sock = socket.create_connection(
            (self._validated_address, self.port),
            self.timeout,
            self.source_address,
        )


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(
        self,
        host: str,
        port: int,
        address: str,
        timeout: float,
    ) -> None:
        super().__init__(
            host,
            port,
            timeout=timeout,
            context=ssl.create_default_context(),
        )
        self._validated_address = address

    def connect(self) -> None:
        raw_socket = socket.create_connection(
            (self._validated_address, self.port),
            self.timeout,
            self.source_address,
        )
        try:
            self.sock = self._context.wrap_socket(
                raw_socket,
                server_hostname=self.host,
            )
        except BaseException:
            raw_socket.close()
            raise
