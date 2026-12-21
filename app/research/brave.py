from __future__ import annotations

import json
import socket
from datetime import date, datetime, timezone
from time import monotonic
from typing import Any, Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import (
    HTTPRedirectHandler,
    Request,
    build_opener,
)

from app.config.settings import Settings

from .models import ResearchRequest, ResearchSearchResult
from .providers import ResearchProvider, ResearchProviderError


BRAVE_WEB_SEARCH_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"
BRAVE_MAX_RESULTS_PER_PAGE = 20
BRAVE_MAX_PAGE_OFFSET = 9


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(
        self,
        req: Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        return None


class BraveSearchProvider(ResearchProvider):
    """Brave Search web-results adapter with a fixed HTTPS endpoint."""

    name = "brave"

    def __init__(
        self,
        settings: Settings,
        *,
        api_key: Optional[str] = None,
        opener: Optional[Any] = None,
    ) -> None:
        super().__init__(
            max_search_results=settings.research_max_search_results,
            timeout_seconds=settings.research_timeout_seconds,
            max_response_size_bytes=settings.research_max_response_size_bytes,
            enabled=settings.research_enabled,
        )
        self.api_key = settings.brave_search_api_key if api_key is None else api_key
        if not isinstance(self.api_key, str):
            raise ValueError("Brave Search API key configuration is invalid.")
        self.api_key = self.api_key.strip()
        self._opener = opener or build_opener(_RejectRedirects())

    @property
    def available(self) -> bool:
        return bool(self.api_key) and not any(
            ord(character) < 32 or ord(character) == 127
            for character in self.api_key
        )

    @property
    def reason(self) -> Optional[str]:
        if self.available:
            return None
        if self.api_key:
            return "invalid_credentials"
        return "missing_credentials"

    def _search(self, request: ResearchRequest) -> Sequence[ResearchSearchResult]:
        if len(request.query) > 600 or len(request.query.split()) > 75:
            raise ResearchProviderError("invalid_request")
        if not self.api_key.strip():
            raise ResearchProviderError("missing_credentials")

        wanted = request.max_results or self.max_search_results
        results: list[ResearchSearchResult] = []
        seen_urls: set[str] = set()
        offset = 0
        deadline = monotonic() + (request.timeout_seconds or self.timeout_seconds)
        total_response_bytes = 0

        while len(results) < wanted and offset <= BRAVE_MAX_PAGE_OFFSET:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise ResearchProviderError("timeout")
            remaining_response_bytes = (
                self.max_response_size_bytes - total_response_bytes
            )
            if remaining_response_bytes <= 0:
                raise ResearchProviderError("response_too_large")
            page_count = min(BRAVE_MAX_RESULTS_PER_PAGE, wanted - len(results))
            payload, response_bytes = self._request_page(
                request.query,
                page_count,
                offset,
                remaining,
                remaining_response_bytes,
            )
            total_response_bytes += response_bytes
            web = payload.get("web")
            if not isinstance(web, dict):
                raise ResearchProviderError("invalid_response")
            page_results = web.get("results")
            if not isinstance(page_results, list):
                raise ResearchProviderError("invalid_response")

            for item in page_results:
                result = self._parse_result(item)
                if result.url in seen_urls:
                    continue
                seen_urls.add(result.url)
                results.append(result)
                if len(results) >= wanted:
                    break

            query_info = payload.get("query")
            more_available = (
                query_info.get("more_results_available")
                if isinstance(query_info, dict)
                else None
            )
            if not page_results or len(page_results) < page_count or more_available is False:
                break
            offset += 1

        return results[:wanted]

    def _request_page(
        self,
        query: str,
        count: int,
        offset: int,
        timeout_seconds: float,
        max_body_size_bytes: int,
    ) -> tuple[dict[str, Any], int]:
        query_string = urlencode(
            {
                "q": query,
                "count": count,
                "offset": offset,
                "result_filter": "web",
                "text_decorations": "false",
            }
        )
        request = Request(
            f"{BRAVE_WEB_SEARCH_ENDPOINT}?{query_string}",
            headers={
                "Accept": "application/json",
                "Accept-Encoding": "identity",
                "X-Subscription-Token": self.api_key,
            },
            method="GET",
        )
        try:
            with self._opener.open(
                request,
                timeout=max(0.05, timeout_seconds),
            ) as response:
                status = getattr(response, "status", 200)
                if status < 200 or status >= 300:
                    raise self._http_error(status)
                content_length = response.headers.get("Content-Length")
                if content_length is not None:
                    try:
                        if int(content_length) > max_body_size_bytes:
                            raise ResearchProviderError("response_too_large")
                    except ValueError as exc:
                        raise ResearchProviderError("invalid_response") from exc
                body = response.read(max_body_size_bytes + 1)
        except HTTPError as exc:
            raise self._http_error(exc.code) from None
        except (TimeoutError, socket.timeout) as exc:
            raise ResearchProviderError("timeout") from exc
        except URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise ResearchProviderError("timeout") from exc
            raise ResearchProviderError("connection_failed") from exc
        except ResearchProviderError:
            raise
        except (OSError, ConnectionError) as exc:
            if isinstance(exc, (TimeoutError, socket.timeout)):
                raise ResearchProviderError("timeout") from exc
            raise ResearchProviderError("connection_failed") from exc

        if len(body) > max_body_size_bytes:
            raise ResearchProviderError("response_too_large")
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ResearchProviderError("invalid_response") from exc
        if not isinstance(payload, dict):
            raise ResearchProviderError("invalid_response")
        return payload, len(body)

    @staticmethod
    def _http_error(status: int) -> ResearchProviderError:
        if status == 401:
            return ResearchProviderError("authentication_failed")
        if status == 403:
            return ResearchProviderError("access_denied")
        if status == 422:
            return ResearchProviderError("invalid_credentials")
        if status == 429:
            return ResearchProviderError("rate_limited")
        if 500 <= status <= 599:
            return ResearchProviderError("upstream_server_error")
        if 300 <= status <= 399:
            return ResearchProviderError("redirect_rejected")
        return ResearchProviderError("http_error")

    @staticmethod
    def _parse_result(item: Any) -> ResearchSearchResult:
        if not isinstance(item, dict):
            raise ResearchProviderError("invalid_response")
        title = item.get("title")
        url = item.get("url")
        description = item.get("description")
        if not isinstance(title, str) or not title.strip() or not isinstance(url, str):
            raise ResearchProviderError("invalid_response")
        if description is not None and not isinstance(description, str):
            raise ResearchProviderError("invalid_response")

        try:
            parsed_url = urlsplit(url)
            url_host = parsed_url.hostname
        except ValueError as exc:
            raise ResearchProviderError("invalid_result_url") from exc
        if not url_host:
            raise ResearchProviderError("invalid_result_url")

        meta_url = item.get("meta_url")
        source_domain = (
            meta_url.get("hostname")
            if isinstance(meta_url, dict)
            else None
        )
        if source_domain is None:
            source_domain = url_host
        if not isinstance(source_domain, str) or not source_domain.strip():
            raise ResearchProviderError("invalid_result_url")

        publication_date = BraveSearchProvider._publication_date(item.get("page_age"))
        try:
            return ResearchSearchResult(
                title=title,
                url=url,
                source_domain=source_domain,
                snippet=description,
                publication_date=publication_date,
                retrieved_at=datetime.now(timezone.utc),
            )
        except (TypeError, ValueError) as exc:
            raise ResearchProviderError("invalid_result_url") from exc

    @staticmethod
    def _publication_date(value: Any) -> Optional[date]:
        if not isinstance(value, str):
            return None
        try:
            if len(value) == 10:
                return date.fromisoformat(value)
            parsed = datetime.fromisoformat(
                value[:-1] + "+00:00" if value.endswith("Z") else value
            )
            return parsed.date()
        except ValueError:
            return None
