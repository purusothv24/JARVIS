from __future__ import annotations

import re
from typing import Any


_ORDINALS = {
    "first": 1,
    "1st": 1,
    "1": 1,
    "second": 2,
    "2nd": 2,
    "2": 2,
    "third": 3,
    "3rd": 3,
    "3": 3,
    "fourth": 4,
    "4th": 4,
    "4": 4,
    "fifth": 5,
    "5th": 5,
    "5": 5,
    "sixth": 6,
    "6th": 6,
    "6": 6,
    "seventh": 7,
    "7th": 7,
    "7": 7,
    "eighth": 8,
    "8th": 8,
    "8": 8,
    "ninth": 9,
    "9th": 9,
    "9": 9,
    "tenth": 10,
    "10th": 10,
    "10": 10,
}
_TYPE_TERMS = {
    "button": {"button", "buttons"},
    "text_field": {"search bar", "search box", "text field", "input field"},
    "menu": {"menu", "menus"},
    "icon": {"icon", "icons"},
    "link": {"link", "links"},
    "checkbox": {"checkbox", "checkboxes"},
    "tab": {"tab", "tabs"},
    "text": {"error message"},
}
_IGNORED_TERMS = {
    "a", "an", "are", "at", "button", "buttons", "did", "display",
    "exactly", "element", "elements", "find", "found", "here", "is",
    "it", "its", "location", "me", "of", "on", "other", "position",
    "previous", "screen", "show", "tell", "that", "the", "this", "those",
    "these", "them", "there", "what", "where", "you", "appear",
    "appears", "enabled", "disabled", "selected", "unselected",
    "checked", "unchecked", "focused", "focus", "expanded", "collapsed",
    "loading", "loaded", "validation", "error", "errors", "invalid",
    "visibly", "still", "show", "any", "does", "do", "is", "are",
}
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def resolve_visual_follow_up(
    text: str,
    elements: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Return matching stored elements and whether the reference is ambiguous."""
    normalized = " ".join((text or "").casefold().split())
    type_filter = _requested_type(normalized)
    candidates = list(elements)
    if type_filter is not None:
        candidates = [
            item
            for item in candidates
            if item.get("element_type") == type_filter
        ]

    ordinal_match = re.search(
        r"\b(first|1st|1|second|2nd|2|third|3rd|3|fourth|4th|4|"
        r"fifth|5th|5|sixth|6th|6|seventh|7th|7|eighth|8th|8|"
        r"ninth|9th|9|tenth|10th|10)\s+(?:visual\s+)?"
        r"(?:element|one|button|text\s+field|search\s+bar|menu|icon|link|tab)\b",
        normalized,
    )
    if ordinal_match:
        index = _ORDINALS[ordinal_match.group(1)] - 1
        return ([candidates[index]] if index < len(candidates) else []), False

    named_matches = []
    for item in candidates:
        label = _normalized_words(item.get("label"))
        if label and _contains_phrase(normalized, label):
            named_matches.append(item)
    if named_matches:
        candidates = named_matches
    elif type_filter is None:
        query_terms = {
            token
            for token in _TOKEN_PATTERN.findall(normalized)
            if token not in _IGNORED_TERMS and token not in _ORDINALS
        }
        if query_terms:
            candidates = [
                item
                for item in candidates
                if query_terms.intersection(
                    _TOKEN_PATTERN.findall(
                        f"{item.get('label') or ''} {item.get('element_type') or ''}"
                    )
                )
            ]

    is_collection_request = bool(
        re.search(r"\bwhat\s+did\s+you\s+find\b|\bwhat\s+other\b", normalized)
        or re.search(r"\b(?:all|each|every)\b", normalized)
    )
    ambiguous = len(candidates) > 1 and not is_collection_request
    return candidates, ambiguous


def resolve_text_follow_up(
    text: str,
    text_blocks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    normalized = " ".join((text or "").casefold().split())
    ordinal_match = re.search(
        r"\b(first|1st|1|second|2nd|2|third|3rd|3|fourth|4th|4|"
        r"fifth|5th|5|sixth|6th|6|seventh|7th|7|eighth|8th|8|"
        r"ninth|9th|9|tenth|10th|10)\s+"
        r"(?:text\s+)?(?:block|line|message|paragraph|word)\b",
        normalized,
    )
    if ordinal_match:
        index = _ORDINALS[ordinal_match.group(1)] - 1
        ordered = sorted(text_blocks, key=lambda item: item["reading_order"])
        return ([ordered[index]] if index < len(ordered) else []), False

    phrases = []
    quoted = re.findall(r"['\"“”]([^'\"“”]{1,200})['\"“”]", normalized)
    if quoted:
        phrases.extend(_normalized_words(value) for value in quoted)
    else:
        target_match = re.search(
            r"\b(?:says|reads|word|phrase)\s+(.+?)(?:\s+on\s+"
            r"(?:my\s+|the\s+)?screen\b|\s+in\s+(?:the\s+)?"
            r"(?:window|dialog)\b|[?.!]|$)",
            normalized,
        )
        if target_match:
            target = _normalized_words(target_match.group(1))
            if target and target not in {"on my screen", "on screen"}:
                phrases.append(target)

    matches = [
        block
        for block in text_blocks
        if any(
            _contains_phrase(_normalized_words(block.get("text")), phrase)
            for phrase in phrases
        )
    ]
    collection_request = bool(
        re.search(
            r"\bwhat\s+(?:other\s+)?(?:text|words?|phrases?)\b.*"
            r"\b(?:find|see|showed|previous|last)\b",
            normalized,
        )
        or re.search(
            r"\bwhat\s+(?:did|does)\s+(?:it|that|this|the\s+text|"
            r"the\s+dialog|the\s+message)\s+"
            r"(?:say|read)\b",
            normalized,
        )
        or re.search(r"\b(?:all|each|every)\s+(?:visible\s+)?text\b", normalized)
    )
    if not phrases and not matches:
        matches = list(text_blocks)
    ambiguous = len(matches) > 1 and not collection_request
    return matches, ambiguous


def resolve_region_follow_up(
    text: str,
    regions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    normalized = " ".join((text or "").casefold().split())
    ordinal_match = re.search(
        r"\b(first|1st|1|second|2nd|2|third|3rd|3|fourth|4th|4|"
        r"fifth|5th|5|sixth|6th|6|seventh|7th|7|eighth|8th|8|"
        r"ninth|9th|9|tenth|10th|10)\s+(?:visual\s+)?"
        r"(?:region|section|dialog|form|toolbar|panel|menu|table)\b",
        normalized,
    )
    if ordinal_match:
        index = _ORDINALS[ordinal_match.group(1)] - 1
        return ([regions[index]] if index < len(regions) else []), False

    type_terms = {
        "navigation area": "navigation_area",
        "dialog": "dialog",
        "form": "form",
        "toolbar": "toolbar",
        "panel": "panel",
        "menu": "menu",
        "table": "table",
        "section": None,
        "region": None,
    }
    requested_type = next(
        (
            region_type
            for term, region_type in type_terms.items()
            if re.search(rf"\b{re.escape(term)}s?\b", normalized)
        ),
        None,
    )
    candidates = [
        region
        for region in regions
        if requested_type is None or region.get("region_type") == requested_type
    ]
    named_matches = []
    for region in candidates:
        label = _normalized_words(region.get("label"))
        if label and _contains_phrase(normalized, label):
            named_matches.append(region)
    if named_matches:
        candidates = named_matches

    collection_request = bool(
        re.search(r"\b(?:all|each|every|sections?|regions?)\b", normalized)
        and re.search(r"\b(?:show|list|describe|what|which|visible)\b", normalized)
    )
    ambiguous = len(candidates) > 1 and not collection_request
    return candidates, ambiguous


def resolve_ui_state_follow_up(
    text: str,
    elements: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool, str | None]:
    normalized = " ".join((text or "").casefold().split())
    category = None
    category_patterns = (
        ("enabled", r"\b(?:enabled|disabled)\b"),
        ("selected", r"\b(?:selected|unselected)\b"),
        ("checked", r"\b(?:checked|unchecked)\b"),
        ("focused", r"\b(?:focused|focus)\b"),
        ("expanded", r"\b(?:expanded|collapsed)\b"),
        ("loading", r"\b(?:loading|loaded)\b"),
        ("validation_error", r"\b(?:validation|error|errors|invalid)\b"),
    )
    for candidate, pattern in category_patterns:
        if re.search(pattern, normalized):
            category = candidate
            break
    if category is None:
        return [], False, None

    matches, ambiguous = resolve_visual_follow_up(normalized, elements)
    if not matches:
        matches = [
            item
            for item in elements
            if any(
                isinstance(state, dict) and state.get("category") == category
                for state in item.get("states", [])
            )
        ]
    collection_request = bool(
        re.search(r"\b(?:which|what|all|each|every|any)\b", normalized)
        or (
            category == "validation_error"
            and re.search(r"\b(?:form|fields?|controls?)\b", normalized)
        )
    )
    if collection_request:
        ambiguous = False
    return matches, ambiguous, category


def _requested_type(text: str) -> str | None:
    for element_type, phrases in _TYPE_TERMS.items():
        if any(re.search(rf"\b{re.escape(phrase)}\b", text) for phrase in phrases):
            return element_type
    return None


def _normalized_words(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(_TOKEN_PATTERN.findall(value.casefold()))


def _contains_phrase(text: str, phrase: str) -> bool:
    return bool(re.search(rf"\b{re.escape(phrase)}\b", text))
