from __future__ import annotations

import re
from dataclasses import dataclass


_EVALUATION_CUE = re.compile(
    r"\b(?:evaluat(?:e|es|ed|ing)|assess(?:ment|ments)?|supported|support|"
    r"independent|independence|limitations?|evidence\s+quality)\b",
    re.IGNORECASE,
)
_SOURCE_CUE = re.compile(
    r"\b(?:sources?|results?|webpages?|pages?|research\s+report)\b",
    re.IGNORECASE,
)
_EXPLICIT_POSITIONS = re.compile(
    r"\b(?:results?|sources?)\s*(?:number\s*)?(?P<number>[1-9][0-9]*)"
    r"(?:\s*(?:,|and|&)\s*(?:results?\s*)?(?P<more>[1-9][0-9]*))*",
    re.IGNORECASE,
)
_POSITION_LIST = re.compile(
    r"\b(?P<positions>(?:first|1st|one|second|2nd|two|third|3rd|three|"
    r"fourth|4th|four|fifth|5th|five)"
    r"(?:\s*(?:,|and|&)\s*(?:the\s+)?"
    r"(?:first|1st|one|second|2nd|two|third|3rd|three|fourth|4th|four|fifth|5th|five))*)"
    r"\s+(?:search\s+)?(?:results?|sources?|pages?)\b",
    re.IGNORECASE,
)
_POSITION_MAP = {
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
}


@dataclass(frozen=True, slots=True)
class ResearchEvaluationIntent:
    reference: str
    positions: tuple[int, ...] = ()
    source_count: int | None = None


def is_research_evaluation_request(text: str) -> bool:
    return (
        isinstance(text, str)
        and _EVALUATION_CUE.search(text) is not None
        and _SOURCE_CUE.search(text) is not None
    )


def parse_research_evaluation_request(text: str) -> ResearchEvaluationIntent:
    if not is_research_evaluation_request(text):
        raise ValueError("This is not a supported research-evaluation request.")

    count_match = re.search(
        r"\b(?:these|those|selected)\s+(two|three|four|five|2|3|4|5)\s+sources?\b",
        text,
        re.IGNORECASE,
    )
    source_count = (
        int(count_match.group(1))
        if count_match and count_match.group(1).isdigit()
        else _POSITION_MAP[count_match.group(1).lower()]
        if count_match
        else None
    )
    if count_match and re.search(
        r"\b(?:these|those|selected)\s+(?:two|three|four|five|2|3|4|5)\s+sources?\b",
        text,
        re.I,
    ):
        return ResearchEvaluationIntent("current_sources", source_count=source_count)

    positions: list[int] = []
    for match in _EXPLICIT_POSITIONS.finditer(text):
        matched_text = match.group(0)
        positions.append(int(match.group("number")))
        positions.extend(
            int(value)
            for value in re.findall(
                r"(?:,|and|&)\s*(?:results?\s*)?([1-9][0-9]*)",
                matched_text,
                re.I,
            )
        )
    if not positions:
        for match in _POSITION_LIST.finditer(text):
            positions.extend(
                _POSITION_MAP[item.lower()]
                for item in re.findall(
                    r"first|1st|one|second|2nd|two|third|3rd|three|fourth|4th|four|fifth|5th|five",
                    match.group("positions"),
                    re.I,
                )
            )
    positions = list(dict.fromkeys(positions))
    if positions:
        return ResearchEvaluationIntent("search_results", tuple(positions))
    if re.search(
        r"\b(?:these|those|selected|current)\s+(?:research\s+)?sources?\b",
        text,
        re.I,
    ):
        return ResearchEvaluationIntent("current_sources", source_count=source_count)
    if re.search(r"\b(?:this|that|current|latest)\s+(?:research\s+)?report\b", text, re.I):
        return ResearchEvaluationIntent("current_report")
    if re.search(r"\b(?:these|those)\s+results?\b", text, re.I):
        return ResearchEvaluationIntent("current_sources", source_count=source_count)
    return ResearchEvaluationIntent("ambiguous")
