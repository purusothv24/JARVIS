from __future__ import annotations

from typing import Optional, Sequence

from .models import ResearchSearchResult
from .page_models import MAX_PAGE_TEXT_LENGTH, PageFetchResponse
from .page_provider import ResearchResultURLRegistry


class ResearchSourceRegistry(ResearchResultURLRegistry):
    """Bounded process-local search references and successfully retrieved pages."""

    def __init__(self, max_urls: int = 100, max_pages: int = 5) -> None:
        super().__init__(max_urls=max_urls)
        if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1:
            raise ValueError("Research page cache limit must be positive.")
        self._max_pages = max_pages
        self._latest_search_urls: list[str] = []
        self._search_results: dict[str, ResearchSearchResult] = {}
        self._pages: dict[str, PageFetchResponse] = {}
        self._page_order: list[str] = []
        self._summary_responses: dict[str, object] = {}
        self._latest_summary_url: Optional[str] = None
        self._latest_synthesis_urls: tuple[str, ...] = ()
        self._latest_synthesis_report: Optional[object] = None

    def register_results(self, results: Sequence[ResearchSearchResult]) -> None:
        validated_results = tuple(results)
        with self._lock:
            super().register_results(validated_results)
            for result in validated_results:
                self._search_results[result.url] = result
            self._latest_search_urls = [
                result.url for result in validated_results
            ][-self._max_urls :]
            retained_urls = set(self._latest_search_urls)
            self._search_results = {
                url: result
                for url, result in self._search_results.items()
                if url in retained_urls
            }
            if self._latest_summary_url is not None and not self.contains(
                self._latest_summary_url
            ):
                self._summary_responses.pop(self._latest_summary_url, None)
                self._latest_summary_url = None
            if any(not self.contains(url) for url in self._latest_synthesis_urls):
                self._latest_synthesis_urls = ()
                self._latest_synthesis_report = None

    def register_page_response(self, response: PageFetchResponse) -> None:
        if (
            not isinstance(response, PageFetchResponse)
            or not response.success
            or response.source_url is None
            or response.requested_url != response.source_url
            or len(response.text) > MAX_PAGE_TEXT_LENGTH
        ):
            raise ValueError("Only successful validated page responses can be cached.")
        if not self.contains(response.source_url):
            raise ValueError("Page source is not present in the search-result allowlist.")
        with self._lock:
            self._pages[response.source_url] = response
            self._summary_responses.pop(response.source_url, None)
            if self._latest_summary_url == response.source_url:
                self._latest_summary_url = None
            if response.source_url in self._latest_synthesis_urls:
                self._latest_synthesis_urls = ()
                self._latest_synthesis_report = None
            if response.source_url in self._page_order:
                self._page_order.remove(response.source_url)
            self._page_order.append(response.source_url)
            while len(self._page_order) > self._max_pages:
                expired = self._page_order.pop(0)
                self._pages.pop(expired, None)
                self._summary_responses.pop(expired, None)
                if self._latest_summary_url == expired:
                    self._latest_summary_url = None

    def get_page(self, source_url: str) -> Optional[PageFetchResponse]:
        with self._lock:
            return self._pages.get(source_url)

    def has_page(self, source_url: str) -> bool:
        return self.get_page(source_url) is not None

    def get_latest_page_url(self) -> Optional[str]:
        with self._lock:
            return self._page_order[-1] if self._page_order else None

    def get_latest_page_urls(self, limit: int) -> tuple[str, ...]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            return ()
        with self._lock:
            return tuple(self._page_order[-limit:])

    def get_search_result_url(self, position: int) -> Optional[str]:
        if isinstance(position, bool) or not isinstance(position, int) or position < 1:
            return None
        with self._lock:
            if position > len(self._latest_search_urls):
                return None
            return self._latest_search_urls[position - 1]

    def get_search_result(self, source_url: str) -> Optional[ResearchSearchResult]:
        with self._lock:
            return self._search_results.get(source_url)

    def get_latest_search_urls(self, limit: int) -> tuple[str, ...]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            return ()
        with self._lock:
            return tuple(self._latest_search_urls[:limit])

    def register_summary_response(self, response: object) -> None:
        from .summary_models import ResearchSummaryResponse

        if (
            not isinstance(response, ResearchSummaryResponse)
            or not response.success
            or response.summary is None
            or not self.has_page(response.summary.source_url)
        ):
            raise ValueError("Only successful summaries of cached pages can be retained.")
        with self._lock:
            self._summary_responses[response.summary.source_url] = response
            self._latest_summary_url = response.summary.source_url

    def get_summary_response(self, source_url: str) -> Optional[object]:
        with self._lock:
            return self._summary_responses.get(source_url)

    def register_synthesis_report(
        self,
        source_urls: Sequence[str],
        report: object,
    ) -> None:
        from .synthesis_models import ResearchSynthesisReport

        urls = tuple(source_urls)
        if (
            not isinstance(report, ResearchSynthesisReport)
            or not report.success
            or tuple(source.url for source in report.sources) != urls
            or any(not self.contains(url) for url in urls)
        ):
            raise ValueError("Only successful reports for validated sources can be retained.")
        with self._lock:
            self._latest_synthesis_urls = urls
            self._latest_synthesis_report = report

    def get_synthesis_report(
        self,
        source_urls: Sequence[str],
    ) -> Optional[object]:
        urls = tuple(source_urls)
        with self._lock:
            if urls != self._latest_synthesis_urls:
                return None
            return self._latest_synthesis_report

    def get_latest_evaluation_urls(self, limit: int) -> tuple[str, ...]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            return ()
        with self._lock:
            if self._latest_synthesis_urls:
                return self._latest_synthesis_urls[:limit]
            if self._latest_summary_url is not None:
                return (self._latest_summary_url,)
            if self._latest_search_urls:
                return tuple(self._latest_search_urls[:limit])
            return tuple(self._page_order[-limit:])

    def resolve_summary_reference(
        self,
        reference: str,
        *,
        position: Optional[int] = None,
        source_url: Optional[str] = None,
    ) -> Optional[str]:
        if reference == "current_page":
            return self.get_latest_page_url()
        if reference == "search_result" and position is not None:
            return self.get_search_result_url(position)
        if reference == "explicit_url" and source_url is not None:
            return source_url if self.contains(source_url) else None
        return None
