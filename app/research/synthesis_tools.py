from __future__ import annotations

from dataclasses import replace
from typing import Any, Optional, Sequence
from urllib.parse import urlsplit

from app.config.settings import Settings, get_settings
from app.core.permissions import PermissionLevel
from app.core.tooling import BaseTool, ToolResult
from app.tool_execution_context import is_task_executor_invocation

from .models import ResearchError
from .evidence import assess_research_sources, assess_synthesis_evidence
from .page_models import PageFetchRequest, PageFetchResponse
from .page_provider import (
    PageRetrievalProvider,
    PageRetrievalProviderError,
    SafeHTTPPageProvider,
    UnavailablePageRetrievalProvider,
)
from .source_registry import ResearchSourceRegistry
from .synthesis import ResearchSynthesisEngine
from .synthesis_models import (
    ResearchSynthesisReport,
    ResearchSynthesisRequest,
    SynthesisSource,
)


class ResearchSynthesizeTool(BaseTool):
    surface_task_result_message = True
    surface_task_result_data = True
    _allowed_arguments = {"source_urls"}
    _bound_arguments = {
        "source_urls",
        "_synthesis_provider_identity",
        "_fetch_provider_identity",
        "_synthesis_config",
    }
    _safe_errors = {
        "direct_execution_denied": "Multi-source research must use the validated task path.",
        "research_disabled": "Web research is disabled.",
        "synthesis_disabled": "Multi-source research is disabled.",
        "provider_unavailable": "The configured synthesis provider is unavailable.",
        "sources_unavailable": "None of the selected sources could be retrieved.",
        "invalid_request": "The selected source request is invalid.",
        "invalid_response": "The synthesis provider returned an invalid report.",
        "timeout": "The synthesis request timed out.",
        "provider_error": "The synthesis provider failed.",
        "confirmation_required": "External research synthesis requires explicit approval.",
    }

    def __init__(
        self,
        engine: ResearchSynthesisEngine,
        page_provider: PageRetrievalProvider,
        source_registry: ResearchSourceRegistry,
        *,
        settings: Optional[Settings] = None,
    ) -> None:
        super().__init__(
            "research_synthesize",
            "Compare explicitly selected validated research-result webpages.",
        )
        if not isinstance(engine, ResearchSynthesisEngine):
            raise TypeError("A research synthesis engine is required.")
        if not isinstance(source_registry, ResearchSourceRegistry):
            raise TypeError("A shared research source registry is required.")
        if not isinstance(
            page_provider,
            (SafeHTTPPageProvider, UnavailablePageRetrievalProvider),
        ):
            raise TypeError("The configured page retrieval provider is required.")
        self.engine = engine
        self.page_provider = page_provider
        self.source_registry = source_registry
        self.settings = settings or get_settings()
        if (
            page_provider.timeout_seconds != self.settings.research_fetch_timeout_seconds
            or page_provider.max_response_size_bytes
            != self.settings.research_fetch_max_response_size_bytes
            or page_provider.max_text_length
            != self.settings.research_fetch_max_text_length
            or page_provider.allow_http != self.settings.research_fetch_allow_http
            or page_provider.allowed_content_types
            != self.settings.research_fetch_allowed_content_types
            or page_provider.result_urls is not source_registry
            or (
                isinstance(page_provider, SafeHTTPPageProvider)
                and page_provider.enabled
            != (
                self.settings.research_enabled
                and self.settings.research_fetch_enabled
            )
            )
        ):
            raise ValueError("The page provider does not match validated retrieval settings.")
        if self._configuration() != self._engine_configuration():
            raise ValueError("The synthesis engine and tool must use the same validated settings.")
        self.parameters = {
            "source_urls": "array[string]",
        }
        self.permission_level = (
            PermissionLevel.CONFIRM_REQUIRED
            if engine.external_provider
            else PermissionLevel.READ_ONLY
        )

    def bind_confirmation_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        keys = frozenset(arguments)
        if keys not in {frozenset(self._allowed_arguments), frozenset(self._bound_arguments)}:
            raise ValueError("Synthesis confirmation arguments are invalid.")
        request = ResearchSynthesisRequest(source_urls=tuple(arguments["source_urls"]))
        if len(request.source_urls) > self.settings.research_multi_source_max_sources:
            raise ValueError("Too many sources were selected.")
        for source_url in request.source_urls:
            if not self.source_registry.contains(source_url):
                raise ValueError("A selected source is no longer available.")
        synthesis_identity = self.engine.execution_identity
        fetch_identity = f"{self.page_provider.name}:{id(self.page_provider)}"
        configuration = self._configuration()
        if configuration != self._engine_configuration():
            raise ValueError("Synthesis settings changed.")
        return {
            "source_urls": request.source_urls,
            "_synthesis_provider_identity": synthesis_identity,
            "_fetch_provider_identity": fetch_identity,
            "_synthesis_config": configuration,
        }

    def confirmation_preview(self, arguments: dict[str, Any]) -> str:
        bound = self.bind_confirmation_arguments(arguments)
        domains = ", ".join(
            urlsplit(source_url).hostname or "unknown source"
            for source_url in bound["source_urls"]
        )
        return (
            f"External AI provider '{self.engine.name}' will receive up to "
            f"{self.settings.research_multi_source_max_input_length} combined "
            f"characters from {len(bound['source_urls'])} explicitly selected source(s) "
            f"({domains}) to create a comparative research report. "
            "Retrieved content is untrusted. Approve this transmission?"
        )

    def _configuration(self) -> tuple[Any, ...]:
        return (
            self.settings.research_enabled,
            self.settings.research_fetch_enabled,
            self.settings.research_multi_source_enabled,
            self.settings.research_multi_source_max_sources,
            self.settings.research_multi_source_max_input_length,
            self.settings.research_multi_source_max_output_length,
            self.settings.research_fetch_timeout_seconds,
            self.settings.research_fetch_max_response_size_bytes,
            self.settings.research_fetch_max_text_length,
            self.settings.research_fetch_allow_http,
        )

    def _engine_configuration(self) -> tuple[Any, ...]:
        settings = self.engine.settings
        return (
            settings.research_enabled,
            settings.research_fetch_enabled,
            settings.research_multi_source_enabled,
            settings.research_multi_source_max_sources,
            settings.research_multi_source_max_input_length,
            settings.research_multi_source_max_output_length,
            settings.research_fetch_timeout_seconds,
            settings.research_fetch_max_response_size_bytes,
            settings.research_fetch_max_text_length,
            settings.research_fetch_allow_http,
        )

    def execute(self, **kwargs: Any) -> ToolResult:
        if not is_task_executor_invocation():
            return self._failure((), "direct_execution_denied", "failed")
        if set(kwargs) != self._bound_arguments:
            return self._failure((), "invalid_request", "invalid_response")
        try:
            bound = self.bind_confirmation_arguments(kwargs)
            request = ResearchSynthesisRequest(tuple(kwargs["source_urls"]))
        except (TypeError, ValueError):
            return self._failure((), "invalid_request", "invalid_response")
        if bound != kwargs:
            return self._failure((), "invalid_request", "invalid_response")
        if not self.settings.research_enabled:
            return self._failure(self._source_refs(request.source_urls), "research_disabled", "disabled")
        if not self.settings.research_multi_source_enabled:
            return self._failure(self._source_refs(request.source_urls), "synthesis_disabled", "disabled")
        selected: list[tuple[SynthesisSource, Optional[PageFetchResponse]]] = []
        for reference, source_url in enumerate(request.source_urls, start=1):
            search_result = self.source_registry.get_search_result(source_url)
            cached_page = self.source_registry.get_page(source_url)
            title = cached_page.title if cached_page is not None else (
                search_result.title if search_result is not None else None
            )
            if cached_page is None:
                cached_page = self._fetch(source_url)
            retrieved = (
                cached_page is not None
                and cached_page.success
                and cached_page.source_url == source_url
                and cached_page.requested_url == source_url
            )
            error_code = None
            if not retrieved:
                error_code = (
                    cached_page.error.code
                    if cached_page is not None and cached_page.error is not None
                    else "retrieval_failed"
                )
            source = SynthesisSource(
                reference=reference,
                title=(cached_page.title if retrieved else title),
                url=source_url,
                retrieved=retrieved,
                error_code=None if retrieved else error_code,
            )
            selected.append((source, cached_page if retrieved else None))
        try:
            report = self.engine.synthesize(
                selected,
                expected_provider_identity=bound["_synthesis_provider_identity"],
            )
        except TimeoutError:
            return self._failure(tuple(item[0] for item in selected), "timeout", "failed")
        except (TypeError, ValueError):
            return self._failure(tuple(item[0] for item in selected), "invalid_response", "invalid_response")
        if (
            not isinstance(report, ResearchSynthesisReport)
            or report.provider != self.engine.name
            or tuple(report.sources) != tuple(item[0] for item in selected)
        ):
            return self._failure(tuple(item[0] for item in selected), "invalid_response", "invalid_response")
        source_assessments = assess_research_sources(
            request.source_urls,
            self.source_registry,
            synthesis_report=report,
            cached_pages=tuple(
                self.source_registry.get_page(source_url)
                for source_url in request.source_urls
            ),
        )
        report = replace(
            report,
            source_assessments=source_assessments,
            evidence_assessments=assess_synthesis_evidence(
                report,
                source_assessments,
                tuple(
                    self.source_registry.get_page(source_url)
                    for source_url in request.source_urls
                ),
            ),
        )
        if report.success:
            self.source_registry.register_synthesis_report(
                request.source_urls,
                report,
            )
        data = {"synthesis_report": report.to_dict()}
        if report.error is not None:
            data["synthesis_report"]["error"]["message"] = self._message(report.error.code)
        return ToolResult(
            success=report.success,
            message=(
                "Comparative report generated; it is not independently verified."
                if report.success
                else self._message(report.error.code if report.error else "")
            ),
            data=data,
            error=None if report.success else (
                report.error.code.upper() if report.error is not None else "SYNTHESIS_FAILED"
            ),
        )

    def _fetch(self, source_url: str) -> Optional[PageFetchResponse]:
        if not self.settings.research_fetch_enabled:
            return self._page_failure(source_url, "research_fetch_disabled", "unavailable")
        try:
            response = self.page_provider.fetch(PageFetchRequest(source_url))
        except PageRetrievalProviderError as exc:
            return self._page_failure(source_url, exc.code, exc.status)
        except TimeoutError:
            return self._page_failure(source_url, "timeout")
        except OSError:
            return self._page_failure(source_url, "connection_failed")
        except (AttributeError, TypeError, ValueError):
            return self._page_failure(source_url, "invalid_response")
        if (
            not isinstance(response, PageFetchResponse)
            or response.provider != self.page_provider.name
            or response.requested_url != source_url
            or len(response.text) > self.settings.research_fetch_max_text_length
        ):
            return self._page_failure(source_url, "invalid_response")
        if response.success:
            try:
                self.source_registry.register_page_response(response)
            except ValueError:
                return self._page_failure(source_url, "invalid_response")
        return response

    def _source_refs(self, urls: Sequence[str]) -> tuple[SynthesisSource, ...]:
        result = []
        for ref, url in enumerate(urls, start=1):
            search_result = self.source_registry.get_search_result(url)
            page = self.source_registry.get_page(url)
            retrieved = page is not None and page.success
            result.append(
                SynthesisSource(
                    reference=ref,
                    title=page.title if page is not None else (
                        search_result.title if search_result is not None else None
                    ),
                    url=url,
                    retrieved=retrieved,
                    error_code=None if retrieved else "retrieval_failed",
                )
            )
        return tuple(result)

    def _page_failure(
        self,
        source_url: str,
        code: str,
        status: str = "failed",
    ) -> PageFetchResponse:
        return PageFetchResponse(
            provider=self.page_provider.name,
            success=False,
            available=self.page_provider.available,
            status=status,
            requested_url=source_url,
            error=ResearchError(
                code=code,
                message="The webpage could not be retrieved safely.",
            ),
        )

    def _failure(
        self,
        sources: tuple[SynthesisSource, ...],
        code: str,
        status: str,
    ) -> ToolResult:
        report = ResearchSynthesisReport(
            provider=self.engine.name,
            success=False,
            status=status,
            combined_summary=None,
            key_findings=(),
            agreements=(),
            contradictions=(),
            source_findings=(),
            sources=sources,
            limitations=(),
            error=ResearchError(code=code, message=self._message(code)),
        )
        return ToolResult(
            success=False,
            message=self._message(code),
            data={"synthesis_report": report.to_dict()},
            error=code.upper(),
        )

    @classmethod
    def _message(cls, code: str) -> str:
        return cls._safe_errors.get(code, "The multi-source research report could not be generated.")
