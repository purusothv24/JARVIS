from __future__ import annotations

import re

from .models import ResearchRequest
from .page_models import PageFetchRequest


_SEARCH_PREFIX = re.compile(
    r"^\s*(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?"
    r"(?:search(?:\s+(?:the\s+)?web)?|look\s+up|find)\b"
    r"(?:\s+for)?\s*(?P<query>.*?)\s*$",
    re.IGNORECASE,
)
_RESULT_COUNT = re.compile(
    r"\b(?P<count>\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?P<label>sources?|results?|websites?|pages?)\b",
    re.IGNORECASE,
)
_COUNT_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
_FETCH_PREFIX = re.compile(
    r"^\s*(?:please\s+)?(?:fetch|retrieve|read)\s+(?:the\s+)?"
    r"(?:(?:web\s*)?page|page\s+content|webpage\s+content)\b",
    re.IGNORECASE,
)
_URL_TOKEN = re.compile(r"(?P<url>[a-z][a-z0-9+.-]*://\S+)", re.IGNORECASE)


def is_research_search_request(text: str) -> bool:
    return isinstance(text, str) and _SEARCH_PREFIX.match(text) is not None


def parse_research_search_request(text: str) -> ResearchRequest:
    match = _SEARCH_PREFIX.match(text) if isinstance(text, str) else None
    if match is None:
        raise ValueError("This is not a supported web-search request.")

    query = match.group("query").strip()
    max_results = None
    count_match = _RESULT_COUNT.search(query)
    if count_match is not None:
        count_value = count_match.group("count").lower()
        max_results = _COUNT_WORDS.get(count_value)
        if max_results is None:
            max_results = int(count_value)
        query = (
            query[: count_match.start()]
            + " "
            + query[count_match.end() :]
        )

    query = query.strip()
    query = re.sub(
        r"^(?:(?:information|details|sources?|results?)\s+)?"
        r"(?:about|on|for)\s+",
        "",
        query,
        flags=re.IGNORECASE,
    )
    query = re.sub(r"^(?:information|details)\s+about\s+", "", query, flags=re.IGNORECASE)
    query = re.sub(r"\s+(?:and\s+)?(?:show|give|return)\s+me\s*$", "", query, flags=re.IGNORECASE)
    query = re.sub(r"\s+", " ", query).strip(" \t\r\n.,?!;:")
    if not query:
        raise ValueError("What would you like me to search for?")
    try:
        return ResearchRequest(query=query, max_results=max_results)
    except ValueError as exc:
        raise ValueError(f"That search request is invalid: {exc}") from exc


def is_research_fetch_page_request(text: str) -> bool:
    return isinstance(text, str) and _FETCH_PREFIX.match(text) is not None


def parse_research_fetch_page_request(text: str) -> PageFetchRequest:
    match = _FETCH_PREFIX.match(text) if isinstance(text, str) else None
    if match is None:
        raise ValueError("This is not a supported webpage retrieval request.")
    remainder = text[match.end() :].strip()
    remainder = re.sub(r"^(?:at|from|url)\s+", "", remainder, flags=re.IGNORECASE)
    url_match = _URL_TOKEN.search(remainder)
    if url_match is None:
        raise ValueError("Which research-result webpage should I retrieve?")
    url = url_match.group("url").rstrip(".,!?;:)]}\"'")
    if not url:
        raise ValueError("Which research-result webpage should I retrieve?")
    try:
        return PageFetchRequest(url=url)
    except ValueError as exc:
        raise ValueError("That webpage URL is invalid or unsupported.") from exc
