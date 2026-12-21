from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from app.config.settings import MAX_RESEARCH_SUMMARY_OUTPUT_LENGTH

from .models import ResearchError, _validate_provider_name
from .page_models import MAX_PAGE_TITLE_LENGTH, PageFetchRequest
from .evidence_models import EvidenceAssessment, SourceAssessment


MAX_SUMMARY_FIELD_LENGTH = 3000
MAX_SUMMARY_EXCERPT_LENGTH = 1000
MAX_SUMMARY_FINDINGS = 10
MAX_SUMMARY_LIMITATIONS = 10


@dataclass(frozen=True, slots=True)
class ResearchSummaryRequest:
    source_url: str

    def __post_init__(self) -> None:
        PageFetchRequest(self.source_url)


@dataclass(frozen=True, slots=True)
class ResearchPageSummary:
    source_title: Optional[str]
    source_url: str
    summary: str
    key_findings: tuple[str, ...]
    supporting_excerpts: tuple[str, ...]
    limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.source_title is not None and (
            not isinstance(self.source_title, str)
            or len(self.source_title) > MAX_PAGE_TITLE_LENGTH
        ):
            raise ValueError("Summary source title is invalid.")
        PageFetchRequest(self.source_url)
        if (
            not isinstance(self.summary, str)
            or not self.summary.strip()
            or len(self.summary) > MAX_SUMMARY_FIELD_LENGTH
        ):
            raise ValueError("Summary text is invalid or exceeds its limit.")
        self._validate_text_tuple(
            self.key_findings,
            "key findings",
            MAX_SUMMARY_FINDINGS,
            MAX_SUMMARY_FIELD_LENGTH,
            allow_empty=True,
        )
        self._validate_text_tuple(
            self.supporting_excerpts,
            "supporting excerpts",
            MAX_SUMMARY_FINDINGS,
            MAX_SUMMARY_EXCERPT_LENGTH,
            allow_empty=True,
        )
        self._validate_text_tuple(
            self.limitations,
            "limitations",
            MAX_SUMMARY_LIMITATIONS,
            MAX_SUMMARY_FIELD_LENGTH,
            allow_empty=True,
        )
        output_length = (
            len(self.summary)
            + sum(map(len, self.key_findings))
            + sum(map(len, self.supporting_excerpts))
            + sum(map(len, self.limitations))
        )
        if output_length > MAX_RESEARCH_SUMMARY_OUTPUT_LENGTH:
            raise ValueError("Structured summary exceeds the output limit.")

    @staticmethod
    def _validate_text_tuple(
        values: tuple[str, ...],
        field_name: str,
        max_count: int,
        max_length: int,
        *,
        allow_empty: bool,
    ) -> None:
        if (
            not isinstance(values, tuple)
            or len(values) > max_count
            or (not allow_empty and not values)
            or any(
                not isinstance(value, str)
                or not value.strip()
                or len(value) > max_length
                for value in values
            )
        ):
            raise ValueError(f"Summary {field_name} are invalid or exceed limits.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_title": self.source_title,
            "source_url": self.source_url,
            "summary": self.summary,
            "key_findings": list(self.key_findings),
            "supporting_excerpts": list(self.supporting_excerpts),
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True, slots=True)
class ResearchSummaryResponse:
    provider: str
    success: bool
    available: bool
    status: str
    summary: Optional[ResearchPageSummary] = None
    error: Optional[ResearchError] = None
    source_assessment: Optional[SourceAssessment] = None
    evidence_assessments: tuple[EvidenceAssessment, ...] = ()

    def __post_init__(self) -> None:
        _validate_provider_name(self.provider)
        if not isinstance(self.success, bool) or not isinstance(self.available, bool):
            raise ValueError("Summary response status flags must be booleans.")
        if not isinstance(self.status, str) or self.status not in {
            "completed",
            "disabled",
            "unavailable",
            "failed",
            "invalid_request",
            "invalid_response",
            "source_unavailable",
        }:
            raise ValueError("Summary response status is invalid.")
        if self.summary is not None and not isinstance(
            self.summary,
            ResearchPageSummary,
        ):
            raise ValueError("Summary response payload is malformed.")
        if self.error is not None and not isinstance(self.error, ResearchError):
            raise ValueError("Summary response error is malformed.")
        if self.source_assessment is not None and not isinstance(
            self.source_assessment,
            SourceAssessment,
        ):
            raise ValueError("Summary source assessment is malformed.")
        if not isinstance(self.evidence_assessments, tuple) or any(
            not isinstance(item, EvidenceAssessment)
            for item in self.evidence_assessments
        ):
            raise ValueError("Summary evidence assessments are malformed.")
        if self.success and self.source_assessment is not None and (
            self.summary is None
            or self.source_assessment.url != self.summary.source_url
        ):
            raise ValueError("Summary assessment does not match the summarized source.")
        if self.success and any(
            ref != 1
            for assessment in self.evidence_assessments
            for ref in assessment.source_refs
        ):
            raise ValueError("Summary evidence assessment has an invalid source reference.")
        if self.success:
            if (
                not self.available
                or self.status != "completed"
                or self.summary is None
                or self.error is not None
            ):
                raise ValueError("Successful summary responses require a result.")
        elif self.error is None or self.summary is not None:
            raise ValueError("Failed summary responses require a structured error.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "success": self.success,
            "available": self.available,
            "status": self.status,
            "summary": self.summary.to_dict() if self.summary is not None else None,
            "error": self.error.to_dict() if self.error is not None else None,
            "source_assessment": (
                self.source_assessment.to_dict()
                if self.source_assessment is not None
                else None
            ),
            "evidence_assessments": [
                item.to_dict() for item in self.evidence_assessments
            ],
        }
