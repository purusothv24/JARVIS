from __future__ import annotations

import re
from typing import Optional, Sequence
from urllib.parse import urlsplit

from .evidence_models import EvidenceAssessment, SourceAssessment
from .page_models import PageFetchResponse
from .source_registry import ResearchSourceRegistry
from .summary_models import ResearchSummaryResponse
from .synthesis_models import (
    ResearchSynthesisReport,
    SourceSpecificFinding,
    SynthesisClaim,
)


_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_NO_RELIABILITY_INFERENCE = (
    "Domain name and HTTPS do not establish source reliability or editorial independence."
)
_ATTRIBUTION_NOTE = (
    "A validated excerpt establishes that text is present in this retrieved source, "
    "not that the claim is factually correct."
)


def assess_research_sources(
    source_urls: Sequence[str],
    registry: ResearchSourceRegistry,
    *,
    synthesis_report: Optional[ResearchSynthesisReport] = None,
    summary_response: Optional[ResearchSummaryResponse] = None,
    analysis_truncated_urls: Sequence[str] = (),
    cached_pages: Optional[Sequence[Optional[PageFetchResponse]]] = None,
) -> tuple[SourceAssessment, ...]:
    pages = tuple(registry.get_page(url) for url in source_urls)
    if cached_pages is not None and len(cached_pages) == len(source_urls):
        pages = tuple(cached_pages)
    duplicates = _find_duplicates(pages)
    report_context = synthesis_report is not None or summary_response is not None
    cited_refs = _cited_source_refs(synthesis_report, pages)
    if summary_response is not None and summary_response.success and len(source_urls) == 1:
        summary = summary_response.summary
        page = pages[0]
        if (
            summary is not None
            and page is not None
            and page.success
            and any(excerpt in page.text for excerpt in summary.supporting_excerpts)
        ):
            cited_refs.add(1)

    hostnames: list[Optional[str]] = []
    results = [registry.get_search_result(url) for url in source_urls]
    for url in source_urls:
        try:
            hostnames.append(urlsplit(url).hostname)
        except ValueError:
            hostnames.append(None)
    counts = {
        host: sum(1 for candidate in hostnames if candidate == host)
        for host in hostnames
        if host is not None
    }

    assessments: list[SourceAssessment] = []
    truncated_urls = set(analysis_truncated_urls)
    synthesis_truncated = (
        set(synthesis_report.truncated_source_refs)
        if synthesis_report is not None
        else set()
    )
    for index, (url, page, result, duplicate) in enumerate(
        zip(source_urls, pages, results, duplicates),
        start=1,
    ):
        hostname = hostnames[index - 1]
        title = (
            page.title
            if page is not None and page.title is not None
            else result.title
            if result is not None
            else None
        )
        domain = result.source_domain if result is not None else hostname
        publication_date = (
            result.publication_date.isoformat()
            if result is not None and result.publication_date is not None
            else None
        )
        if page is not None and page.success:
            retrieval_status = page.status
            completeness = (
                "truncated"
                if page.content_truncated is True
                else "complete"
                if page.content_truncated is False
                else "unknown"
            )
            retrieved_at = page.retrieved_at.isoformat() if page.retrieved_at else None
        else:
            retrieval_status = "not_cached"
            completeness = "unknown"
            retrieved_at = None
        analysis_truncated = (
            url in truncated_urls
            or index in synthesis_truncated
            if page is not None and page.success
            else None
        )
        duplicate_status, duplicate_refs, similar_refs = duplicate
        warnings: list[str] = []
        if publication_date is None:
            warnings.append("Publication or update date is unknown.")
        if page is None or not page.success:
            warnings.append("No successful validated page retrieval is cached.")
        if completeness == "unknown":
            warnings.append("Content completeness is unknown.")
        elif completeness == "truncated":
            warnings.append("Retrieved text was truncated at the configured extraction limit.")
        if analysis_truncated is True:
            warnings.append("Analysis used only a bounded portion of retrieved text.")
        if duplicate_status == "exact_duplicate":
            warnings.append(
                "Content duplicates source(s) "
                + ", ".join(map(str, duplicate_refs))
                + "; do not count it as independent corroboration."
            )
        elif duplicate_status == "substantially_similar":
            warnings.append(
                "Content substantially overlaps source(s) "
                + ", ".join(map(str, similar_refs))
                + "; independence is uncertain."
            )
        if counts.get(hostname, 0) > 1:
            diversity = "shared_hostname"
            warnings.append("Selected sources share a hostname.")
        elif hostname is None or len(source_urls) < 2:
            diversity = "unknown"
        else:
            diversity = "unique_hostname"
            warnings.append(
                "Distinct hostnames do not establish distinct ownership or editorial independence."
            )
        warnings.append(_NO_RELIABILITY_INFERENCE)
        evidence_availability = (
            "available"
            if index in cited_refs
            else "unavailable"
            if report_context
            else "unknown"
        )
        if evidence_availability == "unavailable":
            warnings.append("No validated report excerpt is associated with this source.")
        assessments.append(
            SourceAssessment(
                source_ref=index,
                title=title,
                url=url,
                domain=domain,
                publication_date=publication_date,
                retrieval_status=retrieval_status,
                retrieved_at=retrieved_at,
                content_completeness=completeness,
                analysis_truncated=analysis_truncated,
                evidence_availability=evidence_availability,
                duplicate_status=duplicate_status,
                duplicate_of_refs=duplicate_refs,
                similar_to_refs=similar_refs,
                domain_diversity=diversity,
                warnings=tuple(warnings[:12]),
            )
        )
    return tuple(assessments)


def assess_synthesis_evidence(
    report: ResearchSynthesisReport,
    sources: tuple[SourceAssessment, ...],
    pages: Sequence[Optional[PageFetchResponse]],
) -> tuple[EvidenceAssessment, ...]:
    duplicate_refs = {
        assessment.source_ref: set(assessment.duplicate_of_refs)
        | set(assessment.similar_to_refs)
        for assessment in sources
    }
    assessments: list[EvidenceAssessment] = []

    page_by_ref = {
        index: page
        for index, page in enumerate(pages, start=1)
    }

    def add_claim(claim: SynthesisClaim, classification: str) -> None:
        validated_evidence = tuple(
            evidence
            for evidence in claim.evidence
            if evidence.source_ref in claim.source_refs
            and evidence.source_ref in page_by_ref
            and page_by_ref[evidence.source_ref] is not None
            and page_by_ref[evidence.source_ref].success
            and evidence.excerpt in page_by_ref[evidence.source_ref].text
        )
        cited_refs = tuple(dict.fromkeys(item.source_ref for item in validated_evidence))
        if not cited_refs:
            assessments.append(
                EvidenceAssessment(
                    claim=claim.text,
                    classification="insufficient_support",
                    source_refs=(),
                    validated_excerpt_count=0,
                    independent_source_count=0,
                    note="No supporting excerpt could be validated against currently cached source content.",
                )
            )
            return
        independent_refs = _independent_refs(cited_refs, duplicate_refs)
        effective_classification = classification
        if classification == "reported_by_multiple_sources" and len(independent_refs) < 2:
            effective_classification = "validated_excerpt_attribution"
        if classification == "conflicting_source_claims" and len(independent_refs) < 2:
            effective_classification = "validated_excerpt_attribution"
        note = (
            _ATTRIBUTION_NOTE
            if effective_classification == "validated_excerpt_attribution"
            else "Reported across distinct selected content; this is not independent verification."
            if effective_classification == "reported_by_multiple_sources"
            else "Selected sources contain conflicting statements; neither is independently verified."
        )
        if cited_refs and len(independent_refs) < len(cited_refs):
            note += " Duplicate or substantially similar content was not counted as independent corroboration."
        assessments.append(
            EvidenceAssessment(
                claim=claim.text,
                classification=effective_classification,
                source_refs=cited_refs,
                validated_excerpt_count=len(validated_evidence),
                independent_source_count=len(independent_refs),
                note=note,
            )
        )

    for claim in report.key_findings:
        add_claim(
            claim,
            "reported_by_multiple_sources"
            if len(claim.source_refs) > 1
            else "validated_excerpt_attribution",
        )
    for claim in report.agreements:
        add_claim(claim, "reported_by_multiple_sources")
    for claim in report.contradictions:
        add_claim(claim, "conflicting_source_claims")
    for finding in report.source_findings:
        assessment = _assess_source_finding(
            finding,
            duplicate_refs,
            page_by_ref,
        )
        assessments.append(assessment)
    if report.combined_summary:
        assessments.append(
            EvidenceAssessment(
                claim=report.combined_summary,
                classification="ai_generated_interpretation",
                source_refs=tuple(
                    source.source_ref
                    for source in sources
                    if source.retrieval_status == "completed"
                    and source.source_ref in page_by_ref
                    and page_by_ref[source.source_ref] is not None
                    and page_by_ref[source.source_ref].success
                ),
                validated_excerpt_count=0,
                independent_source_count=0,
                note="The combined summary is generated interpretation; the report's separately listed excerpts are source-attributed, not proof of correctness.",
            )
        )
    return tuple(assessments[:40])


def assess_summary_evidence(
    response: ResearchSummaryResponse,
    page: Optional[PageFetchResponse],
) -> tuple[EvidenceAssessment, ...]:
    if not response.success or response.summary is None:
        return ()
    summary = response.summary
    excerpts = tuple(
        excerpt
        for excerpt in summary.supporting_excerpts
        if page is not None and page.success and excerpt in page.text
    )
    assessments = [
        EvidenceAssessment(
            claim=summary.summary,
            classification="ai_generated_interpretation",
            source_refs=(1,),
            validated_excerpt_count=0,
            independent_source_count=0,
            note="The summary is generated interpretation. Source-grounded excerpts are not a guarantee of factual correctness.",
        )
    ]
    for finding in summary.key_findings:
        assessments.append(
            EvidenceAssessment(
                claim=finding,
                classification="insufficient_support",
                source_refs=(1,),
                validated_excerpt_count=0,
                independent_source_count=0,
                note=(
                    f"{len(excerpts)} excerpt(s) were validated against the page, but the summary model did not bind each excerpt to this specific finding."
                    if excerpts
                    else "No supporting excerpts were provided for this finding."
                ),
            )
        )
    assessments.append(
        EvidenceAssessment(
            claim=(
                f"{len(excerpts)} verbatim excerpt(s) occur in the retrieved source."
                if excerpts
                else "No supporting excerpt could be validated against currently cached source content."
            ),
            classification=(
                "validated_excerpt_attribution"
                if excerpts
                else "insufficient_support"
            ),
            source_refs=(1,) if excerpts else (),
            validated_excerpt_count=len(excerpts),
            independent_source_count=1 if excerpts else 0,
            note=_ATTRIBUTION_NOTE if excerpts else (
                "The summary's supporting evidence is unavailable or no longer matches cached content."
            ),
        )
    )
    return tuple(assessments[:40])


def _assess_source_finding(
    finding: SourceSpecificFinding,
    duplicate_refs: dict[int, set[int]],
    pages: dict[int, Optional[PageFetchResponse]],
) -> EvidenceAssessment:
    page = pages.get(finding.source_ref)
    evidence = tuple(
        item
        for item in finding.evidence
        if item.source_ref == finding.source_ref
        and page is not None
        and page.success
        and item.excerpt in page.text
    )
    if not evidence:
        return EvidenceAssessment(
            claim=finding.text,
            classification="insufficient_support",
            source_refs=(),
            validated_excerpt_count=0,
            independent_source_count=0,
            note="No supporting excerpt could be validated against currently cached source content.",
        )
    independent_refs = _independent_refs((finding.source_ref,), duplicate_refs)
    return EvidenceAssessment(
        claim=finding.text,
        classification="validated_excerpt_attribution",
        source_refs=(finding.source_ref,),
        validated_excerpt_count=len(evidence),
        independent_source_count=len(independent_refs),
        note=_ATTRIBUTION_NOTE,
    )


def _cited_source_refs(
    report: Optional[ResearchSynthesisReport],
    pages: Sequence[Optional[PageFetchResponse]],
) -> set[int]:
    if report is None:
        return set()
    refs: set[int] = set()
    def valid_excerpt(source_ref: int, excerpt: str) -> bool:
        if not 1 <= source_ref <= len(pages):
            return False
        page = pages[source_ref - 1]
        return page is not None and page.success and excerpt in page.text

    for claim in (*report.key_findings, *report.agreements, *report.contradictions):
        refs.update(
            item.source_ref
            for item in claim.evidence
            if valid_excerpt(item.source_ref, item.excerpt)
        )
    for finding in report.source_findings:
        refs.update(
            item.source_ref
            for item in finding.evidence
            if valid_excerpt(item.source_ref, item.excerpt)
        )
    return refs


def _independent_refs(
    source_refs: Sequence[int],
    duplicates: dict[int, set[int]],
) -> tuple[int, ...]:
    independent: list[int] = []
    for ref in source_refs:
        if any(ref in duplicates.get(existing, set()) or existing in duplicates.get(ref, set()) for existing in independent):
            continue
        independent.append(ref)
    return tuple(independent)


def _find_duplicates(
    pages: Sequence[Optional[PageFetchResponse]],
) -> tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...]:
    result: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    prior_texts: list[tuple[int, str, list[str], set[tuple[str, ...]]]] = []
    for ref, page in enumerate(pages, start=1):
        if page is None or not page.success or not page.text.strip():
            result.append(("unknown", (), ()))
            continue
        normalized = " ".join(page.text.casefold().split())
        tokens = _WORD.findall(normalized[:100_000])
        width = 4 if len(tokens) >= 4 else max(1, len(tokens))
        shingles = {
            tuple(tokens[index : index + width])
            for index in range(max(0, len(tokens) - width + 1))
        }
        exact_refs: list[int] = []
        similar_refs: list[int] = []
        for previous_ref, previous_text, previous_tokens, previous_shingles in prior_texts:
            if normalized == previous_text:
                exact_refs.append(previous_ref)
            elif shingles and previous_shingles:
                overlap = len(shingles & previous_shingles) / len(shingles | previous_shingles)
                length_ratio = min(len(tokens), len(previous_tokens)) / max(
                    1,
                    max(len(tokens), len(previous_tokens)),
                )
                if overlap >= 0.82 and length_ratio >= 0.8:
                    similar_refs.append(previous_ref)
        if exact_refs:
            result.append(("exact_duplicate", tuple(exact_refs), ()))
        elif similar_refs:
            result.append(("substantially_similar", (), tuple(similar_refs)))
        else:
            result.append(("no_match", (), ()))
        prior_texts.append((ref, normalized, tokens, shingles))
    return tuple(result)
