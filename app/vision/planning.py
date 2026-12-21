from __future__ import annotations

import re


_VISUAL_ELEMENT_PATTERN = (
    r"\b(?:button|buttons|search\s+(?:bar|box)|text\s+field|input\s+field|"
    r"error\s+message|menu|menus|icon|icons|link|links|checkbox|tab|tabs|"
    r"toolbar|dropdown|dialog|window)\b"
)
_SCREEN_ANALYSIS_PATTERNS = (
    r"\b(?:look at|analy[sz]e|examine|inspect|describe|explain)\s+"
    r"(?:what is happening on\s+)?(?:my\s+|the\s+)?(?:current\s+)?"
    r"(?:screen|desktop)\b",
    r"\bwhat(?:\s+is|'s)\s+(?:happening|displayed|shown)\s+"
    r"(?:on|in)\s+(?:my\s+|the\s+)?(?:screen|desktop|active application)\b",
    r"\b(?:what is displayed|explain what is displayed)\b",
    r"\bwhat(?:\s+is|'s)\s+on\s+(?:my\s+|the\s+)?screen\b",
    r"\b(?:analy[sz]e|look at|describe|explain)\s+"
    r"(?:my\s+|the\s+)?(?:current\s+)?desktop\b",
    r"\bwhat is displayed in my active application\b",
)
_SCREEN_COMPARISON_PATTERNS = (
    r"\bwhat\s+changed\b",
    r"\bcompare\b.*\b(?:screen|desktop|window)\b",
    r"\bwhat\s+(?:appeared|disappeared)\b",
    r"\bwhich\s+elements?\s+disappeared\b",
    r"\b(?:did|has|have)\b.*\b(?:change|changed|move|moved|appear|disappear)\b",
    r"\bwhat\s+(?:is|has)\s+different\b",
)
_TEXT_EXTRACTION_PATTERNS = (
    r"\b(?:read|extract)\b.*\b(?:text|words?|phrase|message)\b",
    r"\b(?:find|locate)\b.*\b(?:word|phrase|text|message)\b",
    r"\b(?:what|where)\b.*\b(?:text|words?|phrase|message|error\s+message)\b"
    r".*\b(?:displayed|visible|says|reads|on|in|inside)\b",
    r"\bwhere\b.*\b(?:message|word|phrase|text)\b.*\bsays\b",
    r"\bwhat\s+text\s+is\s+visible\b",
    r"\bwhere\b.*\b(?:text|word|phrase|message)\b",
)
_VISUAL_REGION_PATTERNS = (
    r"\bwhere(?:'s| is)\b.*"
    r"\b(?:dialog|form|toolbar|panel|menu|table|navigation\s+area|sections?)\b",
    r"\b(?:describe|find|locate|identify|show)\b.*"
    r"\b(?:dialog|form|toolbar|panel|menu|table|navigation\s+area|sections?)\b",
    r"\bwhat(?:\s+is|'s)\s+(?:inside|in)\b.*"
    r"\b(?:dialog|form|toolbar|panel|menu|table|navigation\s+area)\b",
    r"\bwhich\b.*\b(?:belong\s+to|are\s+in|inside)\b.*"
    r"\b(?:dialog|form|toolbar|panel|menu|table|navigation\s+area)\b",
    r"\b(?:sections?|regions?)\b.*\b(?:visible|shown|on\s+(?:my\s+)?screen)\b",
)
_UI_STATE_PATTERNS = (
    r"\b(?:is|are|which|what|does|do|has|have)\b.*\b"
    r"(?:enabled|disabled|selected|unselected|checked|unchecked|"
    r"focused|focus|expanded|collapsed|loading|loaded|invalid)\b",
    r"\b(?:which|what)\b.*\b(?:fields?|controls?|tabs?|buttons?)\b"
    r".*\b(?:state|enabled|disabled|selected|checked|focused|"
    r"expanded|collapsed|loading|error|invalid)\b",
    r"\b(?:form|fields?|controls?|validation)\b.*"
    r"\b(?:errors?|invalid)\b|\b(?:show|have|display)\b.*"
    r"\b(?:errors?|invalid fields?)\b",
)


def is_visual_element_request(text: str) -> bool:
    value = re.sub(r"\s+", " ", (text or "").strip().casefold())
    if not value:
        return False
    has_target = re.search(_VISUAL_ELEMENT_PATTERN, value) is not None
    has_locator = re.search(
        r"\b(?:find|locate|identify|where(?:'s| is))\b",
        value,
    ) is not None
    return has_target and has_locator


def is_text_extraction_request(text: str) -> bool:
    value = re.sub(r"\s+", " ", (text or "").strip().casefold())
    return bool(value) and any(
        re.search(pattern, value) for pattern in _TEXT_EXTRACTION_PATTERNS
    )


def is_screen_comparison_request(text: str) -> bool:
    value = re.sub(r"\s+", " ", (text or "").strip().casefold())
    return bool(value) and any(
        re.search(pattern, value) for pattern in _SCREEN_COMPARISON_PATTERNS
    )


def is_visual_region_request(text: str) -> bool:
    value = re.sub(r"\s+", " ", (text or "").strip().casefold())
    return bool(value) and any(
        re.search(pattern, value) for pattern in _VISUAL_REGION_PATTERNS
    )


def is_ui_state_request(text: str) -> bool:
    value = re.sub(r"\s+", " ", (text or "").strip().casefold())
    from app.computer.planning import is_computer_state_query

    if is_computer_state_query(value):
        return False
    return bool(value) and any(
        re.search(pattern, value) for pattern in _UI_STATE_PATTERNS
    )


def text_extraction_needs_clarification(text: str) -> bool:
    value = re.sub(r"\s+", " ", (text or "").strip().casefold())
    if not is_text_extraction_request(value):
        return False
    if is_visual_element_request(value):
        return False
    if re.search(r"\b(?:read|what\s+text|all\s+visible\s+text)\b", value):
        return False
    if re.search(
        r"\b(?:all|any)\b.*\btext\b|\btext\b.*\b(?:inside|in)\s+"
        r"(?:the\s+)?(?:dialog|window)\b",
        value,
    ):
        return False
    if not re.search(r"\b(?:find|locate|where)\b", value):
        return False
    if re.search(r"['\"“”][^'\"“”]{1,200}['\"“”]", value):
        return False
    target_match = re.search(
        r"\b(?:word|phrase|says|reads)\s+(?P<target>[a-z0-9][a-z0-9 _'-]{1,100})",
        value,
    )
    if target_match is None:
        return True
    target = target_match.group("target").strip()
    return target in {
        "on my screen",
        "on screen",
        "in the window",
        "in this window",
        "inside the dialog",
        "in the dialog",
        "in this dialog",
        "on my desktop",
        "on the screen",
    }


def is_explicit_current_screen_request(text: str) -> bool:
    value = re.sub(r"\s+", " ", (text or "").strip().casefold())
    return bool(
        re.search(
            r"\b(?:current|currently|now|on my screen|on the screen|"
            r"this screen|this window|this dialog|on screen|active window|take another|"
            r"new screenshot)\b",
            value,
        )
    )


def is_visual_follow_up_request(text: str) -> bool:
    value = re.sub(r"\s+", " ", (text or "").strip().casefold())
    if not value:
        return False
    if is_ui_state_request(value):
        return True
    if re.search(r"\bwhat\s+did\s+you\s+find\b", value):
        return True
    if re.search(
        r"\bwhat\s+(?:other\s+)?(?:text|words?|phrases?)\b.*"
        r"\b(?:find|see|showed|previous|last)\b",
        value,
    ):
        return True
    if re.search(
        r"\bwhat\s+(?:does|did)\s+(?:it|that|this|the\s+text)\s+"
        r"(?:say|read)\b",
        value,
    ):
        return True
    if re.search(r"\b(?:does|did)\s+(?:it|that)\s+(?:say|read)\b", value):
        return True
    if re.search(r"\bwhat\s+does\s+(?:the\s+)?(?:dialog|message|error)\s+say\b", value):
        return True
    if re.search(r"\bwhat\s+other\b", value) and re.search(
        _VISUAL_ELEMENT_PATTERN, value
    ):
        return True
    if re.search(r"\b(?:previous|last|prior)\s+(?:screen|analysis)\b", value):
        return True
    reference_text = re.sub(
        r"\bthat\s+(?=says|reads|contains|shows)\b",
        "",
        value,
    )
    has_reference = re.search(
        r"\b(?:that|those|this|these|it|them|first|second|third|fourth|"
        r"fifth|sixth|seventh|eighth|ninth|tenth|\d+(?:st|nd|rd|th)?)\b",
        reference_text,
    )
    asks_location = re.search(
        r"\bwhere\b|\b(?:show|tell)\s+me\b.*\b(?:location|position)\b",
        value,
    )
    return bool(asks_location and (has_reference or re.search(r"\bexactly\b", value)))


def is_screen_analysis_request(text: str) -> bool:
    value = re.sub(r"\s+", " ", (text or "").strip().casefold())
    return bool(value) and (
        is_visual_element_request(value)
        or is_text_extraction_request(value)
        or is_visual_region_request(value)
        or is_ui_state_request(value)
        or is_screen_comparison_request(value)
        or any(re.search(pattern, value) for pattern in _SCREEN_ANALYSIS_PATTERNS)
    )
