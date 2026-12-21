from __future__ import annotations

from typing import Any, Optional

from app.config.settings import Settings, get_settings
from app.core.permissions import PermissionLevel
from app.core.tooling import BaseTool, ToolResult
from app.tool_execution_context import is_task_executor_invocation

from .evidence import (
    assess_research_sources,
    assess_summary_evidence,
    assess_synthesis_evidence,
)
from .evidence_models import (
    EvidenceAssessment,
    ResearchEvaluationRequest,
    ResearchEvidenceEvaluation,
)
from .models import ResearchError
from .source_registry import ResearchSourceRegistry
from .summary_models import ResearchSummaryResponse
from .synthesis_models import ResearchSynthesisReport


_LIMITATIONS = (
    "No external reputation or fact-checking service was used; no credibility score is assigned.",
    "Excerpt matching establishes attribution to cached text, not factual correctness.",
    "Duplicate and similar-content detection is heuristic and cannot establish editorial independence.",
)


class ResearchEvaluateTool(BaseTool):
    surface_task_result_message = True
    surface_task_result_data = True
    _allowed_arguments = {"source_urls"}

    def __init__(
        self,
        source_registry: ResearchSourceRegistry,
        *,
        settings: Optional[Settings] = None,
    ) -> None:
        super().__init__(
            "research_evaluate",
            "Assess cached research source metadata and evidence provenance.",
        )
        if not isinstance(source_registry, ResearchSourceRegistry):
            raise TypeError("A shared research source registry is required.")
        self.source_registry = source_registry
        self.settings = settings or get_settings()
        self.parameters = {"source_urls": "array[string]"}
        self.permission_level = PermissionLevel.READ_ONLY

    def execute(self, **kwargs: Any) -> ToolResult:
        if not is_task_executor_invocation():
            return self._failure("direct_execution_denied")
        if set(kwargs) != self._allowed_arguments:
            return self._failure("invalid_request")
        try:
            request = ResearchEvaluationRequest(tuple(kwargs["source_urls"]))
        except (TypeError, ValueError):
            return self._failure("invalid_request")
        if (
            not self.settings.research_enabled
            or any(not self.source_registry.contains(url) for url in request.source_urls)
        ):
            return self._failure("source_unavailable")

        pages = tuple(
            self.source_registry.get_page(url)
            for url in request.source_urls
        )
        report = self.source_registry.get_synthesis_report(request.source_urls)
        if not isinstance(report, ResearchSynthesisReport):
            report = None
        summary = (
            self.source_registry.get_summary_response(request.source_urls[0])
            if len(request.source_urls) == 1
            else None
        )
        if not isinstance(summary, ResearchSummaryResponse):
            summary = None

        sources = assess_research_sources(
            request.source_urls,
            self.source_registry,
            synthesis_report=report,
            summary_response=summary,
            cached_pages=pages,
        )
        if report is not None:
            claims = assess_synthesis_evidence(report, sources, pages)
        elif summary is not None:
            claims = assess_summary_evidence(summary, pages[0])
        else:
            claims = (
                EvidenceAssessment(
                    claim="No cached generated research report is associated with these sources.",
                    classification="insufficient_support",
                    source_refs=(),
                    validated_excerpt_count=0,
                    independent_source_count=0,
                    note="Evaluation did not retrieve pages or generate new claims.",
                ),
            )
        has_missing_pages = any(page is None or not page.success for page in pages)
        evaluation = ResearchEvidenceEvaluation(
            success=True,
            status="partial" if has_missing_pages else "completed",
            sources=sources,
            claims=claims,
            limitations=_LIMITATIONS,
        )
        return ToolResult(
            success=True,
            message=(
                "Cached research evidence evaluated; source quality and factual accuracy "
                "are not independently verified."
            ),
            data={"research_evaluation": evaluation.to_dict()},
        )

    def _failure(self, code: str) -> ToolResult:
        evaluation = ResearchEvidenceEvaluation(
            success=False,
            status="invalid_request" if code == "invalid_request" else "failed",
            sources=(),
            claims=(),
            limitations=(),
            error=ResearchError(
                code=code,
                message=(
                    "The cached research sources could not be evaluated."
                ),
            ),
        )
        return ToolResult(
            success=False,
            message=evaluation.error.message,
            data={"research_evaluation": evaluation.to_dict()},
            error=code.upper(),
        )
