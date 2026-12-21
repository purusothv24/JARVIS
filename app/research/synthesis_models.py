from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from .models import ResearchError
from .page_models import MAX_PAGE_TITLE_LENGTH, PageFetchRequest
from .evidence_models import EvidenceAssessment, SourceAssessment


MAX_SYNTHESIS_FIELD_LENGTH = 3000
MAX_SYNTHESIS_EVIDENCE_LENGTH = 1000
MAX_SYNTHESIS_ITEMS = 10
MAX_SYNTHESIS_SOURCES = 5


@dataclass(frozen=True, slots=True)
class ResearchSynthesisRequest:
    source_urls: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.source_urls, tuple)
            or not 2 <= len(self.source_urls) <= MAX_SYNTHESIS_SOURCES
            or len(set(self.source_urls)) != len(self.source_urls)
        ):
            raise ValueError("Selected synthesis sources are invalid.")
        for source_url in self.source_urls:
            PageFetchRequest(source_url)


@dataclass(frozen=True, slots=True)
class SynthesisSource:
    reference: int
    title: Optional[str]
    url: str
    retrieved: bool
    error_code: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.reference, bool) or not isinstance(self.reference, int) or self.reference < 1:
            raise ValueError("Synthesis source reference is invalid.")
        if self.title is not None and (
            not isinstance(self.title, str) or len(self.title) > MAX_PAGE_TITLE_LENGTH
        ):
            raise ValueError("Synthesis source title is invalid.")
        PageFetchRequest(self.url)
        if not isinstance(self.retrieved, bool):
            raise ValueError("Synthesis retrieval state is invalid.")
        if self.error_code is not None and (
            not isinstance(self.error_code, str)
            or not self.error_code.replace("_", "").isalnum()
            or len(self.error_code) > 64
        ):
            raise ValueError("Synthesis source error code is invalid.")
        if self.retrieved and self.error_code is not None:
            raise ValueError("Retrieved sources cannot contain retrieval errors.")
        if not self.retrieved and self.error_code is None:
            raise ValueError("Unavailable sources require a structured error.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference": self.reference,
            "title": self.title,
            "url": self.url,
            "retrieved": self.retrieved,
            "error_code": self.error_code,
        }


@dataclass(frozen=True, slots=True)
class SynthesisEvidence:
    source_ref: int
    excerpt: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.source_ref, bool)
            or not isinstance(self.source_ref, int)
            or self.source_ref < 1
            or not isinstance(self.excerpt, str)
            or not self.excerpt.strip()
            or len(self.excerpt) > MAX_SYNTHESIS_EVIDENCE_LENGTH
        ):
            raise ValueError("Synthesis evidence is invalid.")

    def to_dict(self) -> dict[str, Any]:
        return {"source_ref": self.source_ref, "excerpt": self.excerpt}


@dataclass(frozen=True, slots=True)
class SynthesisClaim:
    text: str
    source_refs: tuple[int, ...]
    evidence: tuple[SynthesisEvidence, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.text, str)
            or not self.text.strip()
            or len(self.text) > MAX_SYNTHESIS_FIELD_LENGTH
            or not isinstance(self.source_refs, tuple)
            or not self.source_refs
            or len(self.source_refs) > MAX_SYNTHESIS_SOURCES
            or any(
                isinstance(ref, bool) or not isinstance(ref, int) or ref < 1
                for ref in self.source_refs
            )
            or len(set(self.source_refs)) != len(self.source_refs)
            or not isinstance(self.evidence, tuple)
            or not self.evidence
            or any(not isinstance(item, SynthesisEvidence) for item in self.evidence)
        ):
            raise ValueError("Synthesis claim is invalid.")
        if any(item.source_ref not in self.source_refs for item in self.evidence):
            raise ValueError("Synthesis evidence references an unrelated source.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "source_refs": list(self.source_refs),
            "evidence": [item.to_dict() for item in self.evidence],
        }


@dataclass(frozen=True, slots=True)
class SourceSpecificFinding:
    source_ref: int
    text: str
    evidence: tuple[SynthesisEvidence, ...]

    def __post_init__(self) -> None:
        if (
            isinstance(self.source_ref, bool)
            or not isinstance(self.source_ref, int)
            or self.source_ref < 1
            or not isinstance(self.text, str)
            or not self.text.strip()
            or len(self.text) > MAX_SYNTHESIS_FIELD_LENGTH
            or not isinstance(self.evidence, tuple)
            or not self.evidence
            or any(
                not isinstance(item, SynthesisEvidence)
                or item.source_ref != self.source_ref
                for item in self.evidence
            )
        ):
            raise ValueError("Source-specific finding is invalid.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_ref": self.source_ref,
            "text": self.text,
            "evidence": [item.to_dict() for item in self.evidence],
        }


@dataclass(frozen=True, slots=True)
class ResearchSynthesisReport:
    provider: str
    success: bool
    status: str
    combined_summary: Optional[str]
    key_findings: tuple[SynthesisClaim, ...]
    agreements: tuple[SynthesisClaim, ...]
    contradictions: tuple[SynthesisClaim, ...]
    source_findings: tuple[SourceSpecificFinding, ...]
    sources: tuple[SynthesisSource, ...]
    limitations: tuple[str, ...]
    error: Optional[ResearchError] = None
    truncated_source_refs: tuple[int, ...] = ()
    source_assessments: tuple[SourceAssessment, ...] = ()
    evidence_assessments: tuple[EvidenceAssessment, ...] = ()

    def __post_init__(self) -> None:
        if (
            not isinstance(self.provider, str)
            or not self.provider
            or len(self.provider) > 64
            or not self.provider.replace("_", "").replace("-", "").isalnum()
        ):
            raise ValueError("Synthesis provider is invalid.")
        if not isinstance(self.success, bool) or not isinstance(self.status, str) or self.status not in {
            "completed",
            "partial",
            "disabled",
            "unavailable",
            "failed",
            "invalid_response",
        }:
            raise ValueError("Synthesis report status is invalid.")
        if not isinstance(self.sources, tuple) or len(self.sources) > MAX_SYNTHESIS_SOURCES:
            raise ValueError("Synthesis report sources are invalid.")
        if self.success and not 2 <= len(self.sources) <= MAX_SYNTHESIS_SOURCES:
            raise ValueError("Successful synthesis reports require multiple sources.")
        if any(not isinstance(item, SynthesisSource) for item in self.sources):
            raise ValueError("Synthesis report sources are malformed.")
        refs = {item.reference for item in self.sources}
        if self.sources and refs != set(range(1, len(self.sources) + 1)):
            raise ValueError("Synthesis source references must be sequential.")
        if not isinstance(self.limitations, tuple) or len(self.limitations) > MAX_SYNTHESIS_ITEMS:
            raise ValueError("Synthesis limitations are invalid.")
        if (
            not isinstance(self.truncated_source_refs, tuple)
            or len(self.truncated_source_refs) > MAX_SYNTHESIS_SOURCES
            or any(
                isinstance(ref, bool)
                or not isinstance(ref, int)
                or ref not in refs
                for ref in self.truncated_source_refs
            )
            or len(set(self.truncated_source_refs)) != len(self.truncated_source_refs)
            or not isinstance(self.source_assessments, tuple)
            or not isinstance(self.evidence_assessments, tuple)
            or any(not isinstance(item, SourceAssessment) for item in self.source_assessments)
            or any(not isinstance(item, EvidenceAssessment) for item in self.evidence_assessments)
        ):
            raise ValueError("Synthesis evidence assessments are malformed.")
        if self.source_assessments and (
            tuple(item.source_ref for item in self.source_assessments)
            != tuple(item.reference for item in self.sources)
        ):
            raise ValueError("Synthesis source assessments do not match report sources.")
        if any(
            ref not in refs
            for assessment in self.source_assessments
            for ref in (*assessment.duplicate_of_refs, *assessment.similar_to_refs)
        ):
            raise ValueError("Synthesis source duplicate reference is invalid.")
        if self.evidence_assessments and any(
            ref not in refs
            for assessment in self.evidence_assessments
            for ref in assessment.source_refs
        ):
            raise ValueError("Synthesis evidence assessment has invalid source references.")
        if any(
            not isinstance(items, tuple)
            for items in (
                self.key_findings,
                self.agreements,
                self.contradictions,
                self.source_findings,
            )
        ):
            raise ValueError("Synthesis report sections are malformed.")
        if any(
            len(items) > MAX_SYNTHESIS_ITEMS
            for items in (
                self.key_findings,
                self.agreements,
                self.contradictions,
                self.source_findings,
            )
        ):
            raise ValueError("Synthesis report sections exceed configured limits.")
        if any(
            not isinstance(item, str)
            or not item.strip()
            or len(item) > MAX_SYNTHESIS_FIELD_LENGTH
            for item in self.limitations
        ):
            raise ValueError("Synthesis limitations are invalid.")
        if self.success:
            if (
                self.status not in {"completed", "partial"}
                or not isinstance(self.combined_summary, str)
                or not self.combined_summary.strip()
                or len(self.combined_summary) > MAX_SYNTHESIS_FIELD_LENGTH
                or self.error is not None
                or not isinstance(self.key_findings, tuple)
                or not isinstance(self.agreements, tuple)
                or not isinstance(self.contradictions, tuple)
                or not isinstance(self.source_findings, tuple)
                or any(
                    not isinstance(claim, SynthesisClaim)
                    for claim in (*self.key_findings, *self.agreements, *self.contradictions)
                )
                or any(
                    not isinstance(finding, SourceSpecificFinding)
                    for finding in self.source_findings
                )
            ):
                raise ValueError("Successful synthesis report is malformed.")
            if any(
                ref not in refs
                for claim in (*self.key_findings, *self.agreements, *self.contradictions)
                for ref in claim.source_refs
            ) or any(finding.source_ref not in refs for finding in self.source_findings):
                raise ValueError("Synthesis report contains invalid source references.")
        elif self.error is None or self.combined_summary is not None:
            raise ValueError("Failed synthesis reports require a structured error.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "success": self.success,
            "status": self.status,
            "combined_summary": self.combined_summary,
            "key_findings": [item.to_dict() for item in self.key_findings],
            "agreements": [item.to_dict() for item in self.agreements],
            "contradictions": [item.to_dict() for item in self.contradictions],
            "source_findings": [item.to_dict() for item in self.source_findings],
            "sources": [item.to_dict() for item in self.sources],
            "limitations": list(self.limitations),
            "error": self.error.to_dict() if self.error is not None else None,
            "truncated_source_refs": list(self.truncated_source_refs),
            "source_assessments": [item.to_dict() for item in self.source_assessments],
            "evidence_assessments": [item.to_dict() for item in self.evidence_assessments],
        }
