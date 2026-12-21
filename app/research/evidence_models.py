from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Optional

from .models import ResearchError
from .page_models import MAX_PAGE_TITLE_LENGTH, PageFetchRequest


MAX_EVALUATION_WARNINGS = 12
MAX_EVALUATION_CLAIMS = 40
MAX_EVALUATION_REFS = 5


@dataclass(frozen=True, slots=True)
class SourceAssessment:
    source_ref: int
    title: Optional[str]
    url: str
    domain: Optional[str]
    publication_date: Optional[str]
    retrieval_status: str
    retrieved_at: Optional[str]
    content_completeness: str
    analysis_truncated: Optional[bool]
    evidence_availability: str
    duplicate_status: str
    duplicate_of_refs: tuple[int, ...]
    similar_to_refs: tuple[int, ...]
    domain_diversity: str
    warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            isinstance(self.source_ref, bool)
            or not isinstance(self.source_ref, int)
            or self.source_ref < 1
        ):
            raise ValueError("Source assessment reference is invalid.")
        if self.title is not None and (
            not isinstance(self.title, str) or len(self.title) > MAX_PAGE_TITLE_LENGTH
        ):
            raise ValueError("Source assessment title is invalid.")
        PageFetchRequest(self.url)
        if self.domain is not None and (
            not isinstance(self.domain, str)
            or not self.domain
            or len(self.domain) > 253
        ):
            raise ValueError("Source assessment domain is invalid.")
        if self.publication_date is not None and (
            not isinstance(self.publication_date, str)
            or len(self.publication_date) > 32
        ):
            raise ValueError("Source assessment publication date is invalid.")
        if self.publication_date is not None:
            try:
                date.fromisoformat(self.publication_date)
            except ValueError as exc:
                raise ValueError("Source assessment publication date is invalid.") from exc
        if not isinstance(self.retrieval_status, str) or self.retrieval_status not in {
            "completed",
            "not_cached",
            "failed",
            "blocked",
            "unavailable",
        }:
            raise ValueError("Source assessment retrieval status is invalid.")
        if self.retrieved_at is not None and (
            not isinstance(self.retrieved_at, str) or len(self.retrieved_at) > 64
        ):
            raise ValueError("Source assessment retrieval timestamp is invalid.")
        if self.retrieved_at is not None:
            try:
                timestamp = datetime.fromisoformat(self.retrieved_at)
            except ValueError as exc:
                raise ValueError("Source assessment retrieval timestamp is invalid.") from exc
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise ValueError("Source assessment retrieval timestamp must be timezone-aware.")
        if not isinstance(self.content_completeness, str) or self.content_completeness not in {
            "truncated",
            "complete",
            "unknown",
        }:
            raise ValueError("Source assessment completeness is invalid.")
        if self.analysis_truncated is not None and not isinstance(self.analysis_truncated, bool):
            raise ValueError("Source assessment analysis truncation is invalid.")
        if not isinstance(self.evidence_availability, str) or self.evidence_availability not in {"available", "unavailable", "unknown"}:
            raise ValueError("Source assessment evidence state is invalid.")
        if not isinstance(self.duplicate_status, str) or self.duplicate_status not in {
            "exact_duplicate",
            "substantially_similar",
            "no_match",
            "unknown",
        }:
            raise ValueError("Source duplicate status is invalid.")
        if not isinstance(self.domain_diversity, str) or self.domain_diversity not in {
            "unique_hostname",
            "shared_hostname",
            "unknown",
        }:
            raise ValueError("Source domain diversity is invalid.")
        for refs in (self.duplicate_of_refs, self.similar_to_refs):
            if (
                not isinstance(refs, tuple)
                or len(refs) > MAX_EVALUATION_REFS
                or any(
                    isinstance(ref, bool) or not isinstance(ref, int) or ref < 1
                    for ref in refs
                )
                or self.source_ref in refs
                or len(set(refs)) != len(refs)
            ):
                raise ValueError("Source assessment references are invalid.")
        if not isinstance(self.warnings, tuple) or len(self.warnings) > MAX_EVALUATION_WARNINGS:
            raise ValueError("Source assessment warnings are invalid.")
        if any(not isinstance(item, str) or len(item) > 500 for item in self.warnings):
            raise ValueError("Source assessment warning is invalid.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_ref": self.source_ref,
            "title": self.title,
            "url": self.url,
            "domain": self.domain,
            "publication_date": self.publication_date,
            "publication_date_status": (
                "known" if self.publication_date is not None else "unknown"
            ),
            "retrieval_status": self.retrieval_status,
            "retrieved_at": self.retrieved_at,
            "content_completeness": self.content_completeness,
            "analysis_truncated": self.analysis_truncated,
            "evidence_availability": self.evidence_availability,
            "duplicate_status": self.duplicate_status,
            "duplicate_of_refs": list(self.duplicate_of_refs),
            "similar_to_refs": list(self.similar_to_refs),
            "domain_diversity": self.domain_diversity,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class EvidenceAssessment:
    claim: str
    classification: str
    source_refs: tuple[int, ...]
    validated_excerpt_count: int
    independent_source_count: int
    note: str

    def __post_init__(self) -> None:
        if not isinstance(self.claim, str) or not self.claim.strip() or len(self.claim) > 3000:
            raise ValueError("Evidence assessment claim is invalid.")
        if not isinstance(self.classification, str) or self.classification not in {
            "validated_excerpt_attribution",
            "reported_by_multiple_sources",
            "conflicting_source_claims",
            "ai_generated_interpretation",
            "insufficient_support",
        }:
            raise ValueError("Evidence assessment classification is invalid.")
        if (
            not isinstance(self.source_refs, tuple)
            or len(self.source_refs) > MAX_EVALUATION_REFS
            or any(
                isinstance(ref, bool) or not isinstance(ref, int) or ref < 1
                for ref in self.source_refs
            )
            or len(set(self.source_refs)) != len(self.source_refs)
        ):
            raise ValueError("Evidence assessment references are invalid.")
        for count in (self.validated_excerpt_count, self.independent_source_count):
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("Evidence assessment count is invalid.")
        if (
            self.validated_excerpt_count > 100
            or self.independent_source_count > len(self.source_refs)
            or (self.validated_excerpt_count and not self.source_refs)
        ):
            raise ValueError("Evidence assessment counts are inconsistent.")
        if not isinstance(self.note, str) or not self.note.strip() or len(self.note) > 1000:
            raise ValueError("Evidence assessment note is invalid.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim,
            "classification": self.classification,
            "source_refs": list(self.source_refs),
            "validated_excerpt_count": self.validated_excerpt_count,
            "independent_source_count": self.independent_source_count,
            "note": self.note,
        }


@dataclass(frozen=True, slots=True)
class ResearchEvidenceEvaluation:
    success: bool
    status: str
    sources: tuple[SourceAssessment, ...]
    claims: tuple[EvidenceAssessment, ...]
    limitations: tuple[str, ...]
    error: Optional[ResearchError] = None

    def __post_init__(self) -> None:
        if not isinstance(self.success, bool) or not isinstance(self.status, str) or self.status not in {
            "completed",
            "partial",
            "failed",
            "disabled",
            "invalid_request",
        }:
            raise ValueError("Research evaluation status is invalid.")
        if not isinstance(self.sources, tuple) or len(self.sources) > MAX_EVALUATION_REFS:
            raise ValueError("Research evaluation sources are invalid.")
        if any(not isinstance(item, SourceAssessment) for item in self.sources):
            raise ValueError("Research evaluation source data is malformed.")
        source_refs = {item.source_ref for item in self.sources}
        if self.sources and source_refs != set(range(1, len(self.sources) + 1)):
            raise ValueError("Research evaluation source references must be sequential.")
        if any(
            ref not in source_refs
            for item in self.sources
            for ref in (*item.duplicate_of_refs, *item.similar_to_refs)
        ):
            raise ValueError("Research evaluation duplicate reference is invalid.")
        if not isinstance(self.claims, tuple) or len(self.claims) > MAX_EVALUATION_CLAIMS:
            raise ValueError("Research evaluation claims are invalid.")
        if any(not isinstance(item, EvidenceAssessment) for item in self.claims):
            raise ValueError("Research evaluation claim data is malformed.")
        if any(
            ref not in source_refs
            for claim in self.claims
            for ref in claim.source_refs
        ):
            raise ValueError("Research evaluation evidence reference is invalid.")
        if not isinstance(self.limitations, tuple) or len(self.limitations) > MAX_EVALUATION_WARNINGS:
            raise ValueError("Research evaluation limitations are invalid.")
        if any(not isinstance(item, str) or len(item) > 500 for item in self.limitations):
            raise ValueError("Research evaluation limitation is invalid.")
        if self.error is not None and not isinstance(self.error, ResearchError):
            raise ValueError("Research evaluation error is malformed.")
        if self.success and (self.error is not None or not self.sources):
            raise ValueError("Successful evaluations require source assessments.")
        if not self.success and self.error is None:
            raise ValueError("Failed evaluations require a structured error.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "status": self.status,
            "sources": [item.to_dict() for item in self.sources],
            "claims": [item.to_dict() for item in self.claims],
            "limitations": list(self.limitations),
            "error": self.error.to_dict() if self.error is not None else None,
        }


@dataclass(frozen=True, slots=True)
class ResearchEvaluationRequest:
    source_urls: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.source_urls, tuple)
            or not 1 <= len(self.source_urls) <= MAX_EVALUATION_REFS
        ):
            raise ValueError("Research evaluation source selection is invalid.")
        for source_url in self.source_urls:
            PageFetchRequest(source_url)
        if len(set(self.source_urls)) != len(self.source_urls):
            raise ValueError("Research evaluation sources must be unique.")
