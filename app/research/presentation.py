from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit

from app.config.settings import MAX_RESEARCH_RESULT_COUNT
from .page_models import PageFetchRequest
from .summary_models import MAX_SUMMARY_FINDINGS, MAX_SUMMARY_FIELD_LENGTH, MAX_SUMMARY_EXCERPT_LENGTH
from .synthesis_models import (
    MAX_SYNTHESIS_EVIDENCE_LENGTH,
    MAX_SYNTHESIS_FIELD_LENGTH,
    MAX_SYNTHESIS_ITEMS,
    MAX_SYNTHESIS_SOURCES,
)
from .evidence_models import MAX_EVALUATION_CLAIMS, MAX_EVALUATION_REFS


_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_SAFE_ERROR_MESSAGES = {
    "invalid_request": "The search request is invalid or exceeds configured limits.",
    "invalid_response": "The research provider returned malformed results.",
    "provider_error": "The research provider failed to complete the search.",
    "provider_unavailable": "The configured research provider is unavailable.",
    "connection_failed": "The research provider could not be reached.",
    "authentication_failed": "Brave Search rejected the configured credentials.",
    "access_denied": "Brave Search denied access for the configured credentials.",
    "invalid_credentials": "Brave Search credentials are invalid or unavailable.",
    "missing_credentials": "Brave Search credentials are not configured.",
    "rate_limited": "Brave Search rate limit was reached.",
    "upstream_server_error": "Brave Search is temporarily unavailable.",
    "redirect_rejected": "The research provider returned an unsupported redirect.",
    "http_error": "The research provider returned an HTTP error.",
    "invalid_result_url": "The research provider returned an invalid result URL.",
    "research_disabled": "Web research is disabled.",
    "response_too_large": "Search results exceeded the configured response limit.",
    "timeout": "The research provider request timed out.",
    "unsupported_provider": "The configured research provider is unsupported.",
}
_SAFE_PAGE_ERROR_MESSAGES = {
    "invalid_request": "The webpage URL is invalid.",
    "invalid_response": "The webpage returned malformed content.",
    "provider_unavailable": "The webpage retrieval provider is unavailable.",
    "research_disabled": "Web research is disabled.",
    "research_fetch_disabled": "Webpage retrieval is disabled.",
    "unsupported_provider": "The configured webpage retrieval provider is unsupported.",
    "url_not_from_research_result": (
        "Fetch is allowed only for a URL returned by a research search."
    ),
    "url_blocked": "The webpage URL is blocked by retrieval policy.",
    "destination_blocked": "The webpage resolves to a blocked network destination.",
    "dns_resolution_failed": "The webpage destination could not be validated.",
    "redirect_rejected": "The webpage redirected; redirects are not followed.",
    "unsupported_content": "The webpage content type is not supported.",
    "response_too_large": "The webpage exceeds the configured response-size limit.",
    "timeout": "The webpage request timed out.",
    "connection_failed": "The webpage could not be reached.",
    "http_error": "The webpage returned an HTTP error.",
}
_SAFE_SUMMARY_ERROR_MESSAGES = {
    "direct_execution_denied": "Summarization must use the validated task path.",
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
_SAFE_SYNTHESIS_ERROR_MESSAGES = {
    "direct_execution_denied": "Multi-source research must use the validated task path.",
    "research_disabled": "Web research is disabled.",
    "synthesis_disabled": "Multi-source research is disabled.",
    "provider_unavailable": "The configured synthesis provider is unavailable.",
    "sources_unavailable": "None of the selected sources could be retrieved.",
    "invalid_request": "The selected source request is invalid.",
    "invalid_response": "The synthesis provider returned an invalid report.",
    "timeout": "The synthesis request timed out.",
    "provider_error": "The synthesis provider failed.",
}


def _format_evidence_assessments(
    source_assessments: Any,
    evidence_assessments: Any,
    *,
    voice: bool,
) -> Optional[list[str]]:
    if not isinstance(source_assessments, list) or not isinstance(evidence_assessments, list):
        return None
    if (
        len(source_assessments) > MAX_EVALUATION_REFS
        or len(evidence_assessments) > MAX_EVALUATION_CLAIMS
    ):
        return None
    source_lines: list[str] = []
    duplicate_found = False
    source_refs_seen: set[int] = set()
    for item in source_assessments:
        if not isinstance(item, dict):
            return None
        ref = item.get("source_ref")
        url = item.get("url")
        try:
            PageFetchRequest(url)
        except (TypeError, ValueError):
            return None
        values = (
            item.get("publication_date_status"),
            item.get("retrieval_status"),
            item.get("content_completeness"),
            item.get("evidence_availability"),
            item.get("duplicate_status"),
            item.get("domain_diversity"),
            item.get("warnings"),
        )
        title = item.get("title")
        domain = item.get("domain")
        publication_date = item.get("publication_date")
        retrieved_at = item.get("retrieved_at")
        analysis_truncated = item.get("analysis_truncated")
        if (
            isinstance(ref, bool)
            or not isinstance(ref, int)
            or ref < 1
            or any(not isinstance(value, str) for value in values[:6])
            or values[0] not in {"known", "unknown"}
            or values[1] not in {"completed", "not_cached", "failed", "blocked", "unavailable"}
            or values[2] not in {"complete", "truncated", "unknown"}
            or values[3] not in {"available", "unavailable", "unknown"}
            or values[4] not in {"exact_duplicate", "substantially_similar", "no_match", "unknown"}
            or values[5] not in {"unique_hostname", "shared_hostname", "unknown"}
            or (title is not None and not isinstance(title, str))
            or (domain is not None and not isinstance(domain, str))
            or (publication_date is not None and not isinstance(publication_date, str))
            or (retrieved_at is not None and not isinstance(retrieved_at, str))
            or (
                analysis_truncated is not None
                and not isinstance(analysis_truncated, bool)
            )
            or not isinstance(values[6], list)
            or len(values[6]) > 12
            or any(not isinstance(warning, str) or len(warning) > 500 for warning in values[6])
        ):
            return None
        source_refs_seen.add(ref)
        duplicate_found = duplicate_found or values[4] in {
            "exact_duplicate",
            "substantially_similar",
        }
        source_lines.append(
            f"[{ref}] {_clean(title, 300, 'Untitled source')} "
            f"({_clean(domain, 253, 'domain unknown')}) "
            f"{_clean(url, 2048, 'URL unknown')}; publication date "
            f"{_clean(publication_date, 32, 'unknown')}; retrieved "
            f"{_clean(retrieved_at, 64, 'unknown')}; status {values[1]}; "
            f"content {values[2]} (analysis truncated: {analysis_truncated}); "
            f"evidence {values[3]}; "
            f"duplicate status {values[4]}; hostname diversity {values[5]}."
        )
        source_lines.extend(
            f"  Warning: {_clean(warning, 500, 'Not provided')}"
            for warning in values[6]
        )
    evidence_lines: list[str] = []
    classes: set[str] = set()
    for item in evidence_assessments:
        if not isinstance(item, dict):
            return None
        claim = item.get("claim")
        classification = item.get("classification")
        refs = item.get("source_refs")
        count = item.get("validated_excerpt_count")
        independent_count = item.get("independent_source_count")
        note = item.get("note")
        if (
            not isinstance(claim, str)
            or len(claim) > 3000
            or not isinstance(classification, str)
            or classification not in {
                "validated_excerpt_attribution",
                "reported_by_multiple_sources",
                "conflicting_source_claims",
                "ai_generated_interpretation",
                "insufficient_support",
            }
            or not isinstance(refs, list)
            or len(refs) > MAX_EVALUATION_REFS
            or any(isinstance(ref, bool) or not isinstance(ref, int) or ref < 1 for ref in refs)
            or any(ref not in source_refs_seen for ref in refs)
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
            or isinstance(independent_count, bool)
            or not isinstance(independent_count, int)
            or independent_count < 0
            or not isinstance(note, str)
            or len(note) > 1000
        ):
            return None
        classes.add(classification)
        evidence_lines.append(
            f"- [{classification}] {_clean(claim, 3000, 'Not provided')} "
            f"(sources {', '.join(map(str, refs)) or 'none'}; "
            f"{count} validated excerpt(s); {independent_count} distinct-content source(s)). "
            f"{_clean(note, 1000, 'No note provided')}"
        )
    if voice:
        if duplicate_found:
            return [
                "Some selected sources contain duplicate or substantially similar content; "
                "they are not counted as independent corroboration."
            ]
        if "insufficient_support" in classes:
            return ["Some claims have insufficient currently cached supporting evidence."]
        return []
    lines = ["Source assessments:"]
    lines.extend(f"- {line}" for line in source_lines)
    if not source_lines:
        lines.append("- Not available.")
    lines.append("Evidence assessments:")
    lines.extend(evidence_lines or ["- No claims were available to assess."])
    return lines


def present_research_synthesis_response(
    response: Any,
    *,
    voice: bool = False,
    max_output_length: int = 6000,
) -> str:
    if not isinstance(response, dict):
        return "I couldn't safely interpret the comparative research report."
    if response.get("success") is not True:
        error = response.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        return _SAFE_SYNTHESIS_ERROR_MESSAGES.get(
            code if isinstance(code, str) else "",
            "The comparative research report could not be generated.",
        )
    if (
        isinstance(max_output_length, bool)
        or not isinstance(max_output_length, int)
        or not 1 <= max_output_length <= 20_000
    ):
        return "I couldn't safely interpret the comparative research report."
    sources = response.get("sources")
    summary = response.get("combined_summary")
    findings = response.get("key_findings")
    agreements = response.get("agreements")
    contradictions = response.get("contradictions")
    source_findings = response.get("source_findings")
    limitations = response.get("limitations")
    source_assessments = response.get("source_assessments", [])
    evidence_assessments = response.get("evidence_assessments", [])
    if (
        not isinstance(sources, list)
        or not 2 <= len(sources) <= MAX_SYNTHESIS_SOURCES
        or not isinstance(summary, str)
        or not summary.strip()
        or len(summary) > MAX_SYNTHESIS_FIELD_LENGTH
        or any(
            not isinstance(items, list) or len(items) > MAX_SYNTHESIS_ITEMS
            for items in (findings, agreements, contradictions, source_findings, limitations)
        )
        or any(not isinstance(item, dict) for item in sources)
    ):
        return "I couldn't safely interpret the comparative research report."
    source_refs = {
        item.get("reference")
        for item in sources
        if isinstance(item.get("reference"), int)
        and not isinstance(item.get("reference"), bool)
    }
    if source_refs != set(range(1, len(sources) + 1)):
        return "I couldn't safely interpret the comparative research report."

    def format_claim(item: Any) -> Optional[str]:
        if not isinstance(item, dict):
            return None
        text = item.get("text")
        refs = item.get("source_refs")
        evidence = item.get("evidence")
        if (
            not isinstance(text, str)
            or not text.strip()
            or len(text) > MAX_SYNTHESIS_FIELD_LENGTH
            or not isinstance(refs, list)
            or not refs
            or any(ref not in source_refs for ref in refs)
            or not isinstance(evidence, list)
            or not evidence
            or any(
                not isinstance(entry, dict)
                or entry.get("source_ref") not in refs
                or not isinstance(entry.get("excerpt"), str)
                or not entry["excerpt"].strip()
                or len(entry["excerpt"]) > MAX_SYNTHESIS_EVIDENCE_LENGTH
                for entry in evidence
            )
        ):
            return None
        return f"{_clean(text, MAX_SYNTHESIS_FIELD_LENGTH, 'Not provided')} [Sources: {', '.join(map(str, refs))}]"

    formatted_claims: dict[str, list[str]] = {}
    for label, items in (
        ("Key findings", findings),
        ("Agreements", agreements),
        ("Contradictions", contradictions),
    ):
        formatted = [format_claim(item) for item in items]
        if any(item is None for item in formatted):
            return "I couldn't safely interpret the comparative research report."
        formatted_claims[label] = [item for item in formatted if item is not None]

    source_lines: list[str] = []
    for item in sources:
        url = item.get("url")
        title = item.get("title")
        retrieved = item.get("retrieved")
        try:
            PageFetchRequest(url)
        except (TypeError, ValueError):
            return "I couldn't safely interpret the comparative research report."
        if not isinstance(retrieved, bool) or (
            title is not None and not isinstance(title, str)
        ):
            return "I couldn't safely interpret the comparative research report."
        state = "retrieved" if retrieved else "not retrieved"
        error_code = item.get("error_code")
        if not retrieved and isinstance(error_code, str):
            state = f"not retrieved ({_clean(error_code, 64, 'retrieval_failed')})"
        source_lines.append(
            f"[{item['reference']}] {_clean(title, 300, 'Untitled source')} "
            f"({state}): {_clean(url, 2048, 'Not provided')}"
        )
    clean_summary = _clean(summary, max_output_length, "No combined summary.")
    assessment_lines = _format_evidence_assessments(
        source_assessments,
        evidence_assessments,
        voice=voice,
    )
    if assessment_lines is None:
        return "I couldn't safely interpret the comparative research report."
    if voice:
        first_finding = (
            _clean(findings[0].get("text"), 160, "")
            if findings and isinstance(findings[0], dict)
            else ""
        )
        first_disagreement = (
            _clean(contradictions[0].get("text"), 160, "")
            if contradictions and isinstance(contradictions[0], dict)
            else ""
        )
        detail = (
            f" A key finding is {first_finding}."
            if first_finding
            else ""
        )
        if first_disagreement:
            detail += f" A disagreement is {first_disagreement}."
        if assessment_lines:
            detail += " " + " ".join(assessment_lines)
        status = "partially retrieved" if response.get("status") == "partial" else "compared"
        return (
            f"I {status} {len(sources)} selected sources. "
            f"{_clean(clean_summary, 240, 'No summary provided.')}"
            f"{detail} This report is AI-generated and not independently verified."
        )

    lines = [
        "AI-generated comparative research report (not independently verified):",
        f"Status: {_clean(response.get('status'), 32, 'unknown')}",
        f"Combined summary: {clean_summary}",
    ]
    for label in ("Key findings", "Agreements", "Contradictions"):
        lines.append(label + ":")
        lines.extend(f"- {item}" for item in formatted_claims[label])
        if not formatted_claims[label]:
            lines.append("- None reported.")
    lines.append("Source-specific findings:")
    if not isinstance(source_findings, list):
        return "I couldn't safely interpret the comparative research report."
    for finding in source_findings:
        if not isinstance(finding, dict):
            return "I couldn't safely interpret the comparative research report."
        ref = finding.get("source_ref")
        text = finding.get("text")
        evidence = finding.get("evidence")
        if (
            ref not in source_refs
            or not isinstance(text, str)
            or not text.strip()
            or len(text) > MAX_SYNTHESIS_FIELD_LENGTH
            or not isinstance(evidence, list)
            or not evidence
            or any(
                not isinstance(entry, dict)
                or entry.get("source_ref") != ref
                or not isinstance(entry.get("excerpt"), str)
                or len(entry["excerpt"]) > MAX_SYNTHESIS_EVIDENCE_LENGTH
                for entry in evidence
            )
        ):
            return "I couldn't safely interpret the comparative research report."
        lines.append(f"- [Source {ref}] {_clean(text, MAX_SYNTHESIS_FIELD_LENGTH, 'Not provided')}")
        lines.extend(
            f'  Evidence: "{_clean(entry["excerpt"], MAX_SYNTHESIS_EVIDENCE_LENGTH, "Not provided")}"'
            for entry in evidence
        )
    lines.append("Sources:")
    lines.extend(source_lines)
    lines.append("Limitations:")
    if any(not isinstance(item, str) or len(item) > MAX_SYNTHESIS_FIELD_LENGTH for item in limitations):
        return "I couldn't safely interpret the comparative research report."
    lines.extend(f"- {_clean(item, MAX_SYNTHESIS_FIELD_LENGTH, 'Not provided')}" for item in limitations)
    lines.extend(assessment_lines)
    output = "\n".join(lines)
    return output[:max_output_length]


def _clean(value: Any, limit: int, fallback: str) -> str:
    if not isinstance(value, str):
        return fallback
    return _CONTROL_CHARACTERS.sub(" ", value)[:limit].strip() or fallback


def present_research_response(
    response: Any,
    *,
    voice: bool = False,
    max_results: int = 10,
) -> str:
    if not isinstance(response, dict):
        return "I couldn't safely interpret the research results."
    if response.get("success") is not True:
        error = response.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        if not isinstance(code, str):
            code = ""
        return _SAFE_ERROR_MESSAGES.get(
            code,
            "The research provider could not complete the search.",
        )
    results = response.get("results")
    if (
        not isinstance(results, list)
        or isinstance(max_results, bool)
        or not isinstance(max_results, int)
        or not 1 <= max_results <= MAX_RESEARCH_RESULT_COUNT
        or len(results) > MAX_RESEARCH_RESULT_COUNT
        or any(not isinstance(result, dict) for result in results)
    ):
        return "I couldn't safely interpret the research results."
    results = results[:max_results]
    provider = _clean(response.get("provider"), 64, "unknown")
    if not results:
        return (
            "The provider returned no results. Results are not independently verified."
            if not voice
            else "The search returned no results."
        )
    if voice:
        first = results[0]
        title = _clean(first.get("title"), 120, "Untitled result")
        domain = _clean(first.get("source_domain"), 253, "source domain not provided")
        if provider == "mock":
            return (
                f"The mock provider returned {len(results)} sample result(s). "
                f"The first is {title} from {domain}. These are not verified facts."
            )
        return (
            f"The provider returned {len(results)} result(s). "
            f"The first is {title} from {domain}. These are not verified facts."
        )

    lines = [
        f"Search results from {provider} (provider content; not independently verified):"
    ]
    for index, result in enumerate(results, start=1):
        title = _clean(result.get("title"), 300, "Untitled result")
        domain = _clean(result.get("source_domain"), 253, "Not provided")
        snippet = _clean(result.get("snippet"), 2000, "Not provided")
        url = _clean(result.get("url"), 2048, "Not provided")
        publication_date = _clean(
            result.get("publication_date"),
            32,
            "Not provided",
        )
        lines.extend(
            [
                f"{index}. {title}",
                f"   Domain: {domain}",
                f"   Snippet: {snippet}",
                f"   URL: {url}",
                f"   Publication date: {publication_date}",
            ]
        )
    return "\n".join(lines)


def present_page_fetch_response(
    response: Any,
    *,
    voice: bool = False,
    max_text_length: int = 20_000,
) -> str:
    if not isinstance(response, dict):
        return "I couldn't safely interpret the webpage retrieval result."
    if response.get("success") is not True:
        error = response.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        if not isinstance(code, str):
            code = ""
        return _SAFE_PAGE_ERROR_MESSAGES.get(
            code,
            "The webpage could not be retrieved safely.",
        )
    text = response.get("text")
    if (
        not isinstance(text, str)
        or isinstance(max_text_length, bool)
        or not isinstance(max_text_length, int)
        or not 1 <= max_text_length <= 100_000
    ):
        return "I couldn't safely interpret the webpage retrieval result."
    title = _clean(response.get("title"), 500, "Title not provided")
    content_type = _clean(response.get("content_type"), 128, "Not provided")
    status = _clean(response.get("status"), 32, "unknown")
    source_url = response.get("source_url")
    try:
        parsed_url = urlsplit(source_url) if isinstance(source_url, str) else None
        domain = (
            _clean(parsed_url.hostname, 253, "Not provided")
            if parsed_url is not None
            else "Not provided"
        )
    except ValueError:
        domain = "Not provided"
    safe_url = _clean(source_url, 2048, "Not provided")
    preview = _clean(text, max_text_length, "No readable page text was extracted.")
    if voice:
        concise = _clean(preview, 240, "No readable text was extracted.")
        return (
            f"Page retrieval {status} for {domain}. "
            f"Preview: {concise}. Page content is untrusted."
        )
    canonical = _clean(response.get("canonical_url"), 2048, "Not provided")
    description = _clean(
        response.get("description"),
        2000,
        "Not provided",
    )
    return "\n".join(
        [
            "Retrieved webpage content (untrusted; not independently verified):",
            f"Title: {title}",
            f"Source domain: {domain}",
            f"Validated URL: {safe_url}",
            f"Canonical URL: {canonical}",
            f"Retrieval status: {status}",
            f"Content type: {content_type}",
            f"Description: {description}",
            "Readable text:",
            preview,
        ]
    )


def present_research_summary_response(
    response: Any,
    *,
    voice: bool = False,
    max_output_length: int = 3000,
) -> str:
    if not isinstance(response, dict):
        return "I couldn't safely interpret the webpage summary."
    if response.get("success") is not True:
        error = response.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        if not isinstance(code, str):
            code = ""
        return _SAFE_SUMMARY_ERROR_MESSAGES.get(
            code,
            "The webpage summary could not be generated.",
        )
    if (
        isinstance(max_output_length, bool)
        or not isinstance(max_output_length, int)
        or not 1 <= max_output_length <= 10_000
    ):
        return "I couldn't safely interpret the webpage summary."
    summary_data = response.get("summary")
    if not isinstance(summary_data, dict):
        return "I couldn't safely interpret the webpage summary."
    title = summary_data.get("source_title")
    source_url = summary_data.get("source_url")
    summary = summary_data.get("summary")
    findings = summary_data.get("key_findings")
    excerpts = summary_data.get("supporting_excerpts")
    limitations = summary_data.get("limitations")
    source_assessment = response.get("source_assessment")
    evidence_assessments = response.get("evidence_assessments", [])
    try:
        PageFetchRequest(source_url)
    except (TypeError, ValueError):
        return "I couldn't safely interpret the webpage summary."
    if (
        (title is not None and not isinstance(title, str))
        or not isinstance(summary, str)
        or not summary.strip()
        or len(summary) > MAX_SUMMARY_FIELD_LENGTH
        or not isinstance(findings, list)
        or len(findings) > MAX_SUMMARY_FINDINGS
        or not isinstance(excerpts, list)
        or len(excerpts) > MAX_SUMMARY_FINDINGS
        or not isinstance(limitations, list)
        or len(limitations) > MAX_SUMMARY_FINDINGS
        or any(
            not isinstance(item, str) or len(item) > MAX_SUMMARY_FIELD_LENGTH
            for item in [*findings, *limitations]
        )
        or any(
            not isinstance(item, str) or len(item) > MAX_SUMMARY_EXCERPT_LENGTH
            for item in excerpts
        )
    ):
        return "I couldn't safely interpret the webpage summary."
    source_domain = urlsplit(source_url).hostname or "Not provided"
    clean_title = _clean(title, 500, "Title not provided")
    clean_summary = _clean(summary, max_output_length, "No summary was provided.")
    if source_assessment is not None and not isinstance(source_assessment, dict):
        return "I couldn't safely interpret the webpage summary."
    assessment_lines = _format_evidence_assessments(
        [source_assessment] if source_assessment is not None else [],
        evidence_assessments,
        voice=voice,
    )
    if assessment_lines is None:
        return "I couldn't safely interpret the webpage summary."
    if voice:
        preview = _clean(clean_summary, 240, "No summary was provided.")
        evidence_note = " " + " ".join(assessment_lines) if assessment_lines else ""
        return (
            f"Summary of {clean_title} from {source_domain}: {preview}. "
            "This is AI-generated and not independently verified."
            f"{evidence_note}"
        )

    lines = [
        "AI-generated, source-grounded summary (not independently verified):",
        f"Source title: {clean_title}",
        f"Source domain: {_clean(source_domain, 253, 'Not provided')}",
        f"Validated source URL: {_clean(source_url, 2048, 'Not provided')}",
        f"Summary: {clean_summary}",
        "Key findings:",
    ]
    lines.extend(
        f"- {_clean(item, MAX_SUMMARY_FIELD_LENGTH, 'Not provided')}"
        for item in findings
    )
    if excerpts:
        lines.append("Supporting excerpts (verbatim from retrieved content):")
        lines.extend(
            f'- "{_clean(item, MAX_SUMMARY_EXCERPT_LENGTH, "Not provided")}"'
            for item in excerpts
        )
    if limitations:
        lines.append("Limitations:")
        lines.extend(
            f"- {_clean(item, MAX_SUMMARY_FIELD_LENGTH, 'Not provided')}"
            for item in limitations
        )
    lines.extend(assessment_lines)
    return "\n".join(lines)


_SAFE_EVALUATION_ERROR_MESSAGES = {
    "direct_execution_denied": "Research evaluation must use the validated task path.",
    "invalid_request": "The research evaluation request is invalid.",
    "source_unavailable": "The selected validated research sources are unavailable.",
}


def present_research_evaluation_response(
    response: Any,
    *,
    voice: bool = False,
) -> str:
    if not isinstance(response, dict):
        return "I couldn't safely interpret the research source evaluation."
    if response.get("success") is not True:
        error = response.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        return _SAFE_EVALUATION_ERROR_MESSAGES.get(
            code if isinstance(code, str) else "",
            "The research source evaluation could not be completed.",
        )
    sources = response.get("sources")
    claims = response.get("claims")
    limitations = response.get("limitations")
    if (
        not isinstance(sources, list)
        or not 1 <= len(sources) <= MAX_EVALUATION_REFS
        or not isinstance(claims, list)
        or len(claims) > MAX_EVALUATION_CLAIMS
        or not isinstance(limitations, list)
        or len(limitations) > 12
        or any(not isinstance(item, str) or len(item) > 500 for item in limitations)
    ):
        return "I couldn't safely interpret the research source evaluation."
    formatted = _format_evidence_assessments(
        sources,
        claims,
        voice=voice,
    )
    if formatted is None:
        return "I couldn't safely interpret the research source evaluation."
    if voice:
        duplicate = any(
            item.get("duplicate_status") in {"exact_duplicate", "substantially_similar"}
            for item in sources
            if isinstance(item, dict)
        )
        unsupported = any(
            item.get("classification") == "insufficient_support"
            for item in claims
            if isinstance(item, dict)
        )
        notes: list[str] = []
        if duplicate:
            notes.append("Some content is duplicated or substantially similar.")
        if unsupported:
            notes.append("Some claims lack currently cached supporting evidence.")
        notes.append("Attribution does not establish factual accuracy; no credibility score was assigned.")
        return f"Evaluated {len(sources)} cached source(s). " + " ".join(notes)
    if not isinstance(formatted, list):
        return "I couldn't safely interpret the research source evaluation."
    lines = [
        "Deterministic research source and evidence assessment "
        "(not a credibility rating or independent fact-check):",
        f"Status: {_clean(response.get('status'), 32, 'unknown')}",
        *formatted,
        "Limitations:",
        *(
            f"- {_clean(item, 500, 'Not provided')}"
            for item in limitations
        ),
    ]
    return "\n".join(lines)
