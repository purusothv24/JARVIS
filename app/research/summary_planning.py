from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .page_models import PageFetchRequest


_SUMMARY_VERB = re.compile(
    r"\b(?:summari[sz](?:e|es|ed|ing))\b",
    re.IGNORECASE,
)
_SYNTHESIS_CUE = re.compile(
    r"\b(?:compare|comparing|comparison|together|disagree|disagreement|"
    r"contradict(?:ion|ions|ory)?|combined\s+(?:research\s+)?report|"
    r"these\s+sources)\b",
    re.IGNORECASE,
)
_SYNTHESIS_SOURCE_WORD = re.compile(
    r"\b(?:sources?|results?|webpages?|pages?)\b",
    re.IGNORECASE,
)
_SYNTHESIS_POSITION = re.compile(
    r"\b(?P<position>first|1st|one|second|2nd|two|third|3rd|three|"
    r"fourth|4th|four|fifth|5th|five|[1-9][0-9]*)\b",
    re.IGNORECASE,
)
_SYNTHESIS_COUNT = re.compile(
    r"\b(?P<count>two|three|four|five|2|3|4|5)\s+"
    r"(?:selected\s+)?sources?\b",
    re.IGNORECASE,
)
_SUMMARY_OF_SOURCE = re.compile(
    r"\bsummary\s+(?:of|for)\s+"
    r"(?:(?:this|that|current|the)\s+)?"
    r"(?:(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|"
    r"tenth|1st|2nd|3rd|4th|5th|6th|7th|8th|9th|10th|one|two|three|"
    r"four|five|six|seven|eight|nine|ten)\s+)?"
    r"(?:webpage|web\s+page|page|source|search\s+result|result)\b",
    re.IGNORECASE,
)
_KEY_FINDINGS = re.compile(r"\bkey\s+findings?\b", re.IGNORECASE)
_URL_TOKEN = re.compile(r"(?P<url>https?://\S+)", re.IGNORECASE)
_POSITION = re.compile(
    r"\b(?P<position>first|1st|one|second|2nd|two|third|3rd|three|"
    r"fourth|4th|four|fifth|5th|five|sixth|6th|six|seventh|7th|seven|"
    r"eighth|8th|eight|ninth|9th|nine|tenth|10th|ten)\s+"
    r"(?:search\s+)?results?\b",
    re.IGNORECASE,
)
_CURRENT_SOURCE = re.compile(
    r"\b(?:this|that|current)\s+(?:(?:web)?page|webpage|source)\b",
    re.IGNORECASE,
)
_POSITIONS = {
    "first": 1,
    "1st": 1,
    "one": 1,
    "second": 2,
    "2nd": 2,
    "two": 2,
    "third": 3,
    "3rd": 3,
    "three": 3,
    "fourth": 4,
    "4th": 4,
    "four": 4,
    "fifth": 5,
    "5th": 5,
    "five": 5,
    "sixth": 6,
    "6th": 6,
    "six": 6,
    "seventh": 7,
    "7th": 7,
    "seven": 7,
    "eighth": 8,
    "8th": 8,
    "eight": 8,
    "ninth": 9,
    "9th": 9,
    "nine": 9,
    "tenth": 10,
    "10th": 10,
    "ten": 10,
}


@dataclass(frozen=True, slots=True)
class ResearchSummaryIntent:
    reference: str
    position: Optional[int] = None
    source_url: Optional[str] = None


@dataclass(frozen=True, slots=True)
class ResearchSynthesisIntent:
    reference: str
    positions: tuple[int, ...] = ()


def is_research_summarization_request(text: str) -> bool:
    return isinstance(text, str) and any(
        pattern.search(text) is not None
        for pattern in (_SUMMARY_VERB, _SUMMARY_OF_SOURCE, _KEY_FINDINGS)
    )


def parse_research_summary_request(text: str) -> ResearchSummaryIntent:
    if not is_research_summarization_request(text):
        raise ValueError("This is not a supported webpage-summary request.")
    url_matches = list(_URL_TOKEN.finditer(text))
    if url_matches:
        url_match = url_matches[-1]
        source_url = url_match.group("url").rstrip(".,!?;:)]}\"'")
        try:
            PageFetchRequest(source_url)
        except ValueError as exc:
            raise ValueError("The webpage URL is invalid or unsupported.") from exc
        return ResearchSummaryIntent("explicit_url", source_url=source_url)
    position_match = _POSITION.search(text)
    if position_match is not None:
        position = _POSITIONS[position_match.group("position").lower()]
        return ResearchSummaryIntent("search_result", position=position)
    if _CURRENT_SOURCE.search(text):
        return ResearchSummaryIntent("current_page")
    return ResearchSummaryIntent("ambiguous")


def is_research_synthesis_request(text: str) -> bool:
    return (
        isinstance(text, str)
        and _SYNTHESIS_CUE.search(text) is not None
        and _SYNTHESIS_SOURCE_WORD.search(text) is not None
    )


def parse_research_synthesis_request(text: str) -> ResearchSynthesisIntent:
    if not is_research_synthesis_request(text):
        raise ValueError("This is not a supported multi-source research request.")
    count_match = _SYNTHESIS_COUNT.search(text)
    if count_match is not None:
        count = _POSITIONS[count_match.group("count").lower()]
        return ResearchSynthesisIntent("search_results", tuple(range(1, count + 1)))
    positions = tuple(
        dict.fromkeys(
            _POSITIONS[match.group("position").lower()]
            if match.group("position").lower() in _POSITIONS
            else int(match.group("position"))
            for match in _SYNTHESIS_POSITION.finditer(text)
        )
    )
    if positions:
        return ResearchSynthesisIntent("search_results", positions)
    if re.search(r"\b(?:these|those|selected)\s+sources?\b", text, re.IGNORECASE):
        return ResearchSynthesisIntent("current_pages")
    return ResearchSynthesisIntent("ambiguous")
