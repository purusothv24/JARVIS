from __future__ import annotations

from dataclasses import replace
from typing import Any, Optional
from urllib.parse import urlsplit

from app.ai.exceptions import AIError
from app.config.settings import Settings, get_settings
from app.core.permissions import PermissionLevel
from app.core.tooling import BaseTool, ToolResult
from app.tool_execution_context import is_task_executor_invocation

from .models import ResearchError
from .evidence import assess_research_sources, assess_summary_evidence
from .source_registry import ResearchSourceRegistry
from .summarization import ResearchPageSummarizer
from .summary_models import ResearchSummaryRequest, ResearchSummaryResponse


class ResearchSummarizeTool(BaseTool):
    surface_task_result_message = True
    surface_task_result_data = True
    _allowed_arguments = {"source_url"}
    _bound_arguments = {
        "source_url",
        "_provider_identity",
        "_summary_config",
    }
    _safe_error_messages = {
        "direct_execution_denied": "Summarization must run through the validated task path.",
        "confirmation_required": "External webpage summarization requires explicit approval.",
        "research_disabled": "Web research is disabled.",
        "summarization_disabled": "Webpage summarization is disabled.",
        "provider_unavailable": "The configured summarization provider is unavailable.",
        "source_unavailable": "No successfully retrieved webpage is available for this source.",
        "invalid_request": "The webpage summary request is invalid.",
        "invalid_response": "The summarization provider returned an invalid response.",
        "input_too_large": "The webpage exceeds the configured summarization input limit.",
        "no_readable_content": "The webpage contains no readable text to summarize.",
        "timeout": "The summarization request timed out.",
        "provider_error": "The summarization provider failed.",
    }

    def __init__(
        self,
        summarizer: ResearchPageSummarizer,
        source_registry: ResearchSourceRegistry,
        *,
        settings: Optional[Settings] = None,
    ) -> None:
        super().__init__(
            "research_summarize",
            "Create a bounded, source-grounded summary of a retrieved research webpage.",
        )
        if not isinstance(summarizer, ResearchPageSummarizer):
            raise TypeError("A research page summarizer is required.")
        if not isinstance(source_registry, ResearchSourceRegistry):
            raise TypeError("A shared research source registry is required.")
        self.parameters = {"source_url": "string"}
        self.settings = settings or get_settings()
        self.summarizer = summarizer
        self.source_registry = source_registry
        if self._summary_configuration() != self._summarizer_configuration():
            raise ValueError(
                "The summarizer and tool must use the same validated settings."
            )
        self.permission_level = (
            PermissionLevel.CONFIRM_REQUIRED
            if summarizer.external_provider
            else PermissionLevel.LOW_RISK
        )

    def bind_confirmation_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        argument_names = frozenset(arguments)
        if argument_names not in {
            frozenset(self._allowed_arguments),
            frozenset(self._bound_arguments),
        }:
            raise ValueError("Summary confirmation arguments are invalid.")
        request = ResearchSummaryRequest(source_url=arguments["source_url"])
        identity = self.summarizer.execution_identity
        configuration = self._summary_configuration()
        if configuration != self._summarizer_configuration():
            raise ValueError(
                "The summarizer and tool settings no longer match."
            )
        if (
            "_provider_identity" in arguments
            and arguments["_provider_identity"] != identity
        ):
            raise ValueError("The summarization provider changed.")
        if (
            "_summary_config" in arguments
            and arguments["_summary_config"] != configuration
        ):
            raise ValueError("The summarization settings changed.")
        return {
            "source_url": request.source_url,
            "_provider_identity": identity,
            "_summary_config": configuration,
        }

    def confirmation_preview(self, arguments: dict[str, Any]) -> str:
        bound = self.bind_confirmation_arguments(arguments)
        if bound["_provider_identity"] != self.summarizer.execution_identity:
            raise ValueError("The summarization provider changed.")
        hostname = urlsplit(bound["source_url"]).hostname or "unknown source"
        return (
            f"External AI provider '{self.summarizer.name}' will receive up to "
            f"{self.settings.research_summarization_max_input_length} characters "
            f"from {hostname} solely to generate a webpage summary. "
            "Retrieved content is untrusted. Approve this transmission?"
        )

    def _summary_configuration(self) -> tuple[bool, bool, int, int, int]:
        return (
            self.settings.research_enabled,
            self.settings.research_summarization_enabled,
            self.settings.research_summarization_max_input_length,
            self.settings.research_summarization_max_output_length,
            self.settings.research_summarization_max_key_findings,
        )

    def _summarizer_configuration(self) -> tuple[bool, bool, int, int, int]:
        settings = self.summarizer.settings
        return (
            settings.research_enabled,
            settings.research_summarization_enabled,
            settings.research_summarization_max_input_length,
            settings.research_summarization_max_output_length,
            settings.research_summarization_max_key_findings,
        )

    def execute(self, **kwargs: Any) -> ToolResult:
        if not is_task_executor_invocation():
            return self._failure(
                "direct_execution_denied",
                "failed",
            )
        if set(kwargs) != self._bound_arguments:
            return self._failure("invalid_request", "invalid_request")
        try:
            bound_arguments = self.bind_confirmation_arguments(kwargs)
            request = ResearchSummaryRequest(source_url=kwargs["source_url"])
        except (TypeError, ValueError):
            return self._failure("invalid_request", "invalid_request")
        if bound_arguments != kwargs:
            return self._failure("invalid_request", "invalid_request")
        if not self.settings.research_enabled:
            return self._failure("research_disabled", "research_disabled")
        if not self.settings.research_summarization_enabled:
            return self._failure(
                "summarization_disabled",
                "summarization_disabled",
            )
        if self.summarizer.external_provider and self.permission_level not in {
            PermissionLevel.CONFIRM_REQUIRED,
            PermissionLevel.HIGH_RISK,
        }:
            return self._failure("confirmation_required", "failed")
        if not self.summarizer.available:
            return self._failure("provider_unavailable", "unavailable")
        page = self.source_registry.get_page(request.source_url)
        if page is None or not page.success:
            return self._failure("source_unavailable", "source_unavailable")
        try:
            response = self.summarizer.summarize(
                page,
                expected_provider_identity=bound_arguments["_provider_identity"],
            )
        except TimeoutError:
            return self._failure("timeout", "failed")
        except AIError:
            return self._failure("provider_error", "failed")
        except (TypeError, ValueError):
            return self._failure("invalid_response", "invalid_response")
        if (
            not isinstance(response, ResearchSummaryResponse)
            or response.provider != self.summarizer.name
        ):
            return self._failure("invalid_response", "invalid_response")
        if response.success:
            analysis_truncated_urls = (
                (request.source_url,)
                if len(page.text)
                > self.settings.research_summarization_max_input_length
                else ()
            )
            source_assessments = assess_research_sources(
                (request.source_url,),
                self.source_registry,
                summary_response=response,
                analysis_truncated_urls=analysis_truncated_urls,
            )
            response = replace(
                response,
                source_assessment=source_assessments[0],
                evidence_assessments=assess_summary_evidence(response, page),
            )
            self.source_registry.register_summary_response(response)

        data = {"summary_response": response.to_dict()}
        if response.error is not None:
            data["summary_response"]["error"]["message"] = (
                self._safe_message(response.error.code)
            )
        return ToolResult(
            success=response.success,
            message=(
                "Source-grounded summary generated; it is not independently verified."
                if response.success
                else self._safe_message(
                    response.error.code if response.error is not None else ""
                )
            ),
            data=data,
            error=(
                None
                if response.success
                else response.error.code
                if response.error is not None
                else "SUMMARY_FAILED"
            ),
        )

    def _failure(self, code: str, status: str) -> ToolResult:
        response = ResearchSummaryResponse(
            provider=self.summarizer.name,
            success=False,
            available=self.summarizer.available,
            status=status,
            error=ResearchError(
                code=code,
                message=self._safe_message(code),
            ),
        )
        return ToolResult(
            success=False,
            message=self._safe_message(code),
            data={"summary_response": response.to_dict()},
            error=code.upper(),
        )

    @classmethod
    def _safe_message(cls, code: str) -> str:
        return cls._safe_error_messages.get(
            code,
            "The webpage summary could not be generated.",
        )
