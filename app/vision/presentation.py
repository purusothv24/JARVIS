from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Optional

from .coordinates import PixelBoundingBox, normalized_box_to_pixels
from .models import (
    MAX_DETECTED_TEXT_LENGTH,
    MAX_TEXT_BLOCKS,
    MAX_VISUAL_ELEMENTS,
    MAX_VISUAL_REGIONS,
    MAX_VISUAL_REGION_LABEL_LENGTH,
    MAX_UI_STATES_PER_ELEMENT,
    MAX_UI_STATE_EVIDENCE_LENGTH,
    NormalizedBoundingBox,
    TEXT_BLOCK_CLASSIFICATIONS,
    UI_STATE_VALUES,
    VISUAL_REGION_TYPES,
    VISUAL_ELEMENT_TYPES,
)


_MAX_PRESENTED_TEXT = 100
_MAX_FALLBACK_TEXT = 1200
_VOICE_ELEMENT_LIMIT = 3
_ANSI_ESCAPE_PATTERN = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_CREDENTIAL_PATTERN = re.compile(
    r"(?i)(?:sk-[a-z0-9_-]{16,}|(?:bearer\s+)?"
    r"(?:api[_ -]?key|access[_ -]?token|secret)\s*[:=]\s*\S+|"
    r"bearer\s+[a-z0-9._~+/-]+=*)"
)
_SAFE_FAILURE_MESSAGES = {
    "computer_control_disabled": "Computer control is disabled.",
    "dependency_unavailable": "The configured vision provider is unavailable.",
    "missing_credentials": "The configured vision provider credentials are unavailable.",
    "provider_not_selected": "The configured vision provider is not selected.",
    "provider_unavailable": "The configured vision provider is unavailable.",
    "screenshot_disabled": "Screenshot capture is disabled.",
    "unsupported_provider": "The configured vision provider is unsupported.",
    "vision_disabled": "Vision analysis is disabled.",
    "windows_inspection_disabled": "Windows desktop inspection is disabled.",
    "windows_provider_not_selected": "Windows screenshot capture is not selected.",
    "windows_provider_unavailable": "The Windows screenshot provider is unavailable.",
}


def present_vision_response(
    response: Any,
    *,
    voice: bool = False,
    fallback: str = "",
    previous_analysis: bool = False,
) -> str:
    if not isinstance(response, dict):
        return _clean_text(fallback, _MAX_FALLBACK_TEXT)
    if response.get("success") is not True:
        error = response.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        if not isinstance(code, str):
            code = ""
        return _SAFE_FAILURE_MESSAGES.get(
            code,
            "I couldn't complete the screen analysis.",
        )
    if (
        response.get("localization_requested") is not True
        and response.get("text_extraction_requested") is not True
        and response.get("region_detection_requested") is not True
        and response.get("ui_state_requested") is not True
    ):
        return _clean_text(fallback, _MAX_FALLBACK_TEXT)

    sanitized = sanitize_visual_context(response)
    if sanitized is None:
        return "I couldn't safely interpret the visual-location results."
    elements = sanitized["visual_elements"]
    text_blocks = sanitized["text_blocks"]
    regions = sanitized["visual_regions"]
    ui_state_requested = sanitized["ui_state_requested"]
    if not elements and not text_blocks and not regions:
        if ui_state_requested:
            return "I couldn't determine a visible UI state from the screenshot."
        if response.get("region_detection_requested") is True:
            return "I couldn't identify any visual regions in the screenshot."
        if response.get("text_extraction_requested") is True:
            return "I couldn't read any text in the screenshot."
        return "I couldn't identify any matching visual elements in the screenshot."

    dimensions_data = sanitized.get("image_dimensions")
    dimensions = (
        (dimensions_data["width"], dimensions_data["height"])
        if isinstance(dimensions_data, dict)
        else None
    )
    findings: list[
        tuple[
            str,
            str,
            str,
            Optional[float],
            Optional[PixelBoundingBox],
            NormalizedBoundingBox,
        ]
    ] = []
    try:
        for item in elements:
            label = item["label"] or ""
            element_type = (item["element_type"] or "unknown type").replace("_", " ")
            box_data = item["bounding_box"]
            box = NormalizedBoundingBox(
                x=box_data["x"],
                y=box_data["y"],
                width=box_data["width"],
                height=box_data["height"],
            )
            confidence = item.get("confidence")
            normalized_confidence = (
                float(confidence) if confidence is not None else None
            )
            location = _approximate_location(box)
            pixels = (
                normalized_box_to_pixels(box, dimensions[0], dimensions[1])
                if dimensions is not None
                else None
            )
            findings.append(
                (label, element_type, location, normalized_confidence, pixels, box)
            )
    except (TypeError, ValueError, OverflowError):
        return "I couldn't safely interpret the visual-location results."

    parts = []
    if findings and not (voice and regions):
        parts.append(
            _voice_summary(findings)
            if voice
            else _terminal_details(findings, dimensions)
        )
    if text_blocks and not (voice and regions):
        parts.append(
            _voice_text_summary(text_blocks)
            if voice
            else _terminal_text_details(text_blocks, dimensions)
        )
    if regions:
        parts.append(
            _voice_region_summary(regions, elements, text_blocks)
            if voice
            else _terminal_region_details(regions, elements, text_blocks, dimensions)
        )
    if ui_state_requested:
        state_details = (
            _voice_state_summary(elements)
            if voice
            else _terminal_state_details(elements)
        )
        if state_details:
            parts.append(state_details)
        else:
            parts.append("I couldn't determine a visible UI state from the screenshot.")
    message = " ".join(parts)
    if previous_analysis:
        message += (
            " These findings describe the previous screenshot and may no longer "
            "match the current screen."
        )
    return message


def present_screen_comparison(
    comparison: Any,
    *,
    voice: bool = False,
) -> str:
    if not isinstance(comparison, dict):
        return "I couldn't safely compare the screenshot findings."
    categories = (
        ("visual_added", "Visual elements added"),
        ("visual_removed", "Visual elements no longer detected"),
        ("visual_moved", "Visual elements with changed approximate positions"),
        ("visual_changed", "Visual element labels changed"),
        ("text_added", "Text newly detected"),
        ("text_removed", "Text no longer detected"),
        ("text_changed", "Text content changed"),
        ("text_moved", "Text blocks with changed approximate positions"),
        ("visual_uncertain", "Uncertain visual matches"),
        ("text_uncertain", "Uncertain text matches"),
    )
    normalized: list[tuple[str, list[Any]]] = []
    for key, title in categories:
        value = comparison.get(key, [])
        if not isinstance(value, list):
            return "I couldn't safely compare the screenshot findings."
        normalized.append((title, value))
    changed_count = sum(len(items) for _, items in normalized[:8])
    uncertain_count = sum(len(items) for _, items in normalized[8:])
    basis = (
        "Comparison uses approximate visual detections and normalized positions; "
        "different image dimensions are accounted for. It does not establish that "
        "the entire screen is identical."
    )
    if voice:
        if changed_count == 0 and uncertain_count == 0:
            return (
                "I found no changes in the visual findings I could detect. "
                "That doesn't mean the entire screen is identical."
            )
        return (
            f"I found {changed_count} detectable change"
            f"{'' if changed_count == 1 else 's'}"
            + (
                f" and {uncertain_count} uncertain match"
                f"{'' if uncertain_count == 1 else 'es'}"
                if uncertain_count
                else ""
            )
            + ". The comparison is approximate and based on the two screenshots."
        )
    if changed_count == 0 and uncertain_count == 0:
        return (
            "No changes were detected in the compared visual findings. "
            "This does not establish that the entire screen is identical.\n"
            + basis
        )
    lines = ["Screen comparison (approximate visual detections):"]
    for title, items in normalized:
        if not items:
            continue
        lines.append(title + ":")
        for item in items:
            description = _comparison_item_description(item)
            if description:
                lines.append(f"- {description}")
    dimensions_changed = comparison.get("dimensions_changed")
    if dimensions_changed is True:
        lines.append(
            "Screenshot dimensions differ; positions were compared in normalized "
            "image coordinates, not raw pixels."
        )
    elif dimensions_changed is None:
        lines.append(
            "One or both screenshot dimensions were unavailable; pixel-level "
            "comparison is not available."
        )
    lines.append(basis)
    return "\n".join(lines)


def _comparison_item_description(value: Any) -> str:
    if isinstance(value, str):
        return _clean_text(value, _MAX_PRESENTED_TEXT)
    if not isinstance(value, dict):
        return ""
    if "reason" in value:
        before = _clean_text(value.get("previous"), _MAX_PRESENTED_TEXT)
        after = _clean_text(value.get("current"), _MAX_PRESENTED_TEXT)
        match = f"{before or 'an unlabeled finding'}"
        if after and after != before:
            match += f" may correspond to {after}"
        reason = _clean_text(value.get("reason"), 160)
        return f"{match}; {reason}" if reason else match
    before = _clean_text(value.get("before"), _MAX_PRESENTED_TEXT)
    after = _clean_text(value.get("after"), _MAX_PRESENTED_TEXT)
    if before or after:
        if before and after:
            detail = f"{before} -> {after}"
        else:
            detail = before or after
        before_box = value.get("before_box")
        after_box = value.get("after_box")
        if before_box is not None or after_box is not None:
            detail += (
                f" (approximate normalized positions: "
                f"{_format_box(before_box)} -> {_format_box(after_box)})"
            )
        return detail
    detail = _clean_text(
        value.get("label") or value.get("text"),
        _MAX_PRESENTED_TEXT,
    )
    box = value.get("bounding_box")
    if detail and box is not None:
        detail += f" (approximate normalized position: {_format_box(box)})"
    return detail


def _format_box(value: Any) -> str:
    if not isinstance(value, dict):
        return "unknown"
    try:
        box = NormalizedBoundingBox(
            x=value.get("x"),
            y=value.get("y"),
            width=value.get("width"),
            height=value.get("height"),
        )
    except (TypeError, ValueError):
        return "unknown"
    return (
        f"x={box.x:.3f}, y={box.y:.3f}, "
        f"width={box.width:.3f}, height={box.height:.3f}"
    )


def sanitize_visual_context(response: Any) -> Optional[dict[str, Any]]:
    if (
        not isinstance(response, dict)
        or response.get("success") is not True
        or (
            response.get("localization_requested") is not True
            and response.get("text_extraction_requested") is not True
            and response.get("region_detection_requested") is not True
            and response.get("ui_state_requested") is not True
        )
    ):
        return None
    region_requested = response.get("region_detection_requested") is True
    ui_state_requested = response.get("ui_state_requested") is True
    elements = response.get("visual_elements")
    if not isinstance(elements, list) or len(elements) > MAX_VISUAL_ELEMENTS:
        return None

    sanitized_elements: list[dict[str, Any]] = []
    try:
        for item in elements:
            if not isinstance(item, dict):
                return None
            element_identifier = item.get("identifier")
            if region_requested and (
                not isinstance(element_identifier, str)
                or not element_identifier.strip()
                or len(element_identifier) > 100
            ):
                return None
            box_data = item.get("bounding_box")
            if not isinstance(box_data, dict):
                return None
            box = NormalizedBoundingBox(
                x=box_data.get("x"),
                y=box_data.get("y"),
                width=box_data.get("width"),
                height=box_data.get("height"),
            )
            raw_type = item.get("element_type")
            element_type = (
                raw_type if isinstance(raw_type, str) and raw_type in VISUAL_ELEMENT_TYPES else None
            )
            confidence = item.get("confidence")
            if confidence is not None and (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not math.isfinite(confidence)
                or not 0 <= confidence <= 1
            ):
                return None
            raw_states = item.get("states", [])
            if (
                not isinstance(raw_states, list)
                or len(raw_states) > MAX_UI_STATES_PER_ELEMENT
            ):
                return None
            sanitized_states: list[dict[str, Any]] = []
            seen_categories: set[str] = set()
            for state in raw_states:
                if not isinstance(state, dict):
                    return None
                category = state.get("category")
                state_value = state.get("value")
                if (
                    not isinstance(category, str)
                    or category not in UI_STATE_VALUES
                    or not isinstance(state_value, str)
                    or state_value not in UI_STATE_VALUES[category]
                    or category in seen_categories
                ):
                    return None
                seen_categories.add(category)
                state_confidence = state.get("confidence")
                if state_confidence is not None and (
                    isinstance(state_confidence, bool)
                    or not isinstance(state_confidence, (int, float))
                    or not math.isfinite(state_confidence)
                    or not 0 <= state_confidence <= 1
                ):
                    return None
                evidence = state.get("evidence")
                if evidence is not None and (
                    not isinstance(evidence, str)
                    or len(evidence) > MAX_UI_STATE_EVIDENCE_LENGTH
                ):
                    return None
                sanitized_states.append(
                    {
                        "category": category,
                        "value": state_value,
                        "confidence": (
                            float(state_confidence)
                            if state_confidence is not None
                            else None
                        ),
                        "evidence": (
                            _clean_text(evidence, MAX_UI_STATE_EVIDENCE_LENGTH)
                            or None
                            if evidence is not None
                            else None
                        ),
                    }
                )
            sanitized_elements.append(
                {
                    "label": _clean_text(item.get("label"), _MAX_PRESENTED_TEXT) or None,
                    **(
                        {
                            "identifier": (
                                element_identifier
                            )
                        }
                        if region_requested
                        else {}
                    ),
                    "element_type": element_type,
                    "bounding_box": box.to_dict(),
                    "confidence": float(confidence) if confidence is not None else None,
                    **(
                        {"states": sanitized_states}
                        if ui_state_requested
                        else {}
                    ),
                }
            )
    except (TypeError, ValueError, OverflowError):
        return None

    raw_text_blocks = response.get("text_blocks", [])
    if not isinstance(raw_text_blocks, list) or len(raw_text_blocks) > MAX_TEXT_BLOCKS:
        return None
    sanitized_text_blocks: list[dict[str, Any]] = []
    try:
        for item in raw_text_blocks:
            if not isinstance(item, dict):
                return None
            text_identifier = item.get("identifier")
            if region_requested and (
                not isinstance(text_identifier, str)
                or not text_identifier.strip()
                or len(text_identifier) > 100
            ):
                return None
            box_data = item.get("bounding_box")
            if not isinstance(box_data, dict):
                return None
            box = NormalizedBoundingBox(
                x=box_data.get("x"),
                y=box_data.get("y"),
                width=box_data.get("width"),
                height=box_data.get("height"),
            )
            text = _clean_text(item.get("text"), MAX_DETECTED_TEXT_LENGTH)
            reading_order = item.get("reading_order")
            if (
                not text
                or isinstance(reading_order, bool)
                or not isinstance(reading_order, int)
                or not 1 <= reading_order <= MAX_TEXT_BLOCKS
            ):
                return None
            confidence = item.get("confidence")
            if confidence is not None and (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not math.isfinite(confidence)
                or not 0 <= confidence <= 1
            ):
                confidence = None
            classification = item.get("classification")
            if (
                not isinstance(classification, str)
                or classification not in TEXT_BLOCK_CLASSIFICATIONS
            ):
                classification = None
            sanitized_text_blocks.append(
                {
                    "text": text,
                    **(
                        {
                            "identifier": (
                                text_identifier
                            )
                        }
                        if region_requested
                        else {}
                    ),
                    "bounding_box": box.to_dict(),
                    "reading_order": reading_order,
                    "confidence": (
                        float(confidence) if confidence is not None else None
                    ),
                    "classification": classification,
                }
            )
    except (TypeError, ValueError, OverflowError):
        return None
    reading_orders = [item["reading_order"] for item in sanitized_text_blocks]
    if len(set(reading_orders)) != len(reading_orders):
        return None
    if region_requested:
        if (
            len({item["identifier"] for item in sanitized_elements})
            != len(sanitized_elements)
            or len({item["identifier"] for item in sanitized_text_blocks})
            != len(sanitized_text_blocks)
        ):
            return None
    sanitized_text_blocks.sort(key=lambda item: item["reading_order"])

    raw_regions = response.get("visual_regions", [])
    if not isinstance(raw_regions, list) or len(raw_regions) > MAX_VISUAL_REGIONS:
        return None
    sanitized_regions: list[dict[str, Any]] = []
    try:
        for item in raw_regions:
            if not isinstance(item, dict):
                return None
            identifier = item.get("identifier")
            label = item.get("label")
            region_type = item.get("region_type")
            box_data = item.get("bounding_box")
            element_ids = item.get("element_ids", [])
            text_block_ids = item.get("text_block_ids", [])
            if (
                not isinstance(identifier, str)
                or not identifier.strip()
                or len(identifier) > 100
                or (label is not None and not isinstance(label, str))
                or not isinstance(box_data, dict)
                or not isinstance(element_ids, list)
                or len(element_ids) > MAX_VISUAL_ELEMENTS
                or not isinstance(text_block_ids, list)
                or len(text_block_ids) > MAX_TEXT_BLOCKS
                or any(
                    not isinstance(value, str) or not value.strip() or len(value) > 100
                    for value in element_ids
                )
                or any(
                    not isinstance(value, str) or not value.strip() or len(value) > 100
                    for value in text_block_ids
                )
                or len(set(element_ids)) != len(element_ids)
                or len(set(text_block_ids)) != len(text_block_ids)
            ):
                return None
            box = NormalizedBoundingBox(
                x=box_data.get("x"),
                y=box_data.get("y"),
                width=box_data.get("width"),
                height=box_data.get("height"),
            )
            confidence = item.get("confidence")
            if confidence is not None and (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not math.isfinite(confidence)
                or not 0 <= confidence <= 1
            ):
                return None
            sanitized_regions.append(
                {
                    "identifier": identifier.strip(),
                    "region_type": (
                        region_type
                        if isinstance(region_type, str)
                        and region_type in VISUAL_REGION_TYPES
                        else "unknown"
                    ),
                    "label": _clean_text(label, MAX_VISUAL_REGION_LABEL_LENGTH) or None,
                    "bounding_box": box.to_dict(),
                    "confidence": float(confidence) if confidence is not None else None,
                    "element_ids": list(element_ids),
                    "text_block_ids": list(text_block_ids),
                }
            )
    except (TypeError, ValueError, OverflowError):
        return None
    if len({item["identifier"] for item in sanitized_regions}) != len(
        sanitized_regions
    ):
        return None
    if sanitized_regions:
        if not region_requested:
            return None
        element_ids = {item["identifier"] for item in sanitized_elements}
        text_ids = {item["identifier"] for item in sanitized_text_blocks}
        if any(
            not set(region["element_ids"]).issubset(element_ids)
            or not set(region["text_block_ids"]).issubset(text_ids)
            for region in sanitized_regions
        ):
            return None

    sanitized_response: dict[str, Any] = {
        "success": True,
        "localization_requested": response.get("localization_requested") is True,
        "text_extraction_requested": response.get("text_extraction_requested") is True,
        "region_detection_requested": region_requested,
        "ui_state_requested": ui_state_requested,
        "visual_elements": sanitized_elements,
        "text_blocks": sanitized_text_blocks,
        "visual_regions": sanitized_regions,
    }
    dimensions = _image_dimensions(response.get("image_dimensions"))
    if dimensions is not None:
        sanitized_response["image_dimensions"] = {
            "width": dimensions[0],
            "height": dimensions[1],
        }
    return sanitized_response


def _state_value_label(value: str) -> str:
    labels = {
        "not_visibly_focused": "not visibly focused",
        "not_visibly_loading": "not visibly loading",
        "no_visible_validation_error": "no visible validation error",
        "validation_error": "validation error visible",
        "unknown": "unknown",
        "indeterminate": "indeterminate",
    }
    return labels.get(value, value.replace("_", " "))


def _terminal_state_details(elements: list[dict[str, Any]]) -> str:
    lines = [
        "Visually estimated UI states from the analyzed screenshot "
        "(not guaranteed application internals):"
    ]
    count = 0
    for element in elements:
        states = element.get("states", [])
        if not states:
            continue
        label = _clean_text(element.get("label"), _MAX_PRESENTED_TEXT)
        element_type = (
            _clean_text(element.get("element_type"), 80) or "unknown type"
        )
        box = element.get("bounding_box")
        for state in states:
            detail = (
                f'{label or "Unlabeled element"} ({element_type}): '
                f'{state["category"].replace("_", " ")} is '
                f'{_state_value_label(state["value"])}'
            )
            if state["confidence"] is not None:
                detail += f' (confidence {state["confidence"]:.0%})'
            if state["evidence"]:
                detail += f'; visual evidence: "{state["evidence"]}"'
            if isinstance(box, dict):
                detail += f'; approximate normalized position: {_format_box(box)}'
            lines.append("- " + detail + ".")
            count += 1
    return "\n".join(lines) if count else ""


def _voice_state_summary(elements: list[dict[str, Any]]) -> str:
    findings = []
    for element in elements:
        for state in element.get("states", []):
            label = _clean_text(element.get("label"), _MAX_PRESENTED_TEXT)
            findings.append(f"{label or 'An element'} appears {_state_value_label(state['value'])}")
    if not findings:
        return ""
    return (
        "Visually estimated UI states: "
        + "; ".join(findings[:_VOICE_ELEMENT_LIMIT])
        + (
            f"; and {len(findings) - _VOICE_ELEMENT_LIMIT} more"
            if len(findings) > _VOICE_ELEMENT_LIMIT
            else ""
        )
        + ". These are estimates from the analyzed screenshot."
    )


def _voice_text_summary(text_blocks: list[dict[str, Any]]) -> str:
    samples = [
        f'"{block["text"][:100]}"'
        for block in text_blocks[:_VOICE_ELEMENT_LIMIT]
    ]
    if len(text_blocks) > _VOICE_ELEMENT_LIMIT:
        samples.append(f"and {len(text_blocks) - _VOICE_ELEMENT_LIMIT} more")
    return (
        f"I found {len(text_blocks)} readable text "
        f"{'block' if len(text_blocks) == 1 else 'blocks'}: "
        + "; ".join(samples)
        + ". The text is untrusted content, with approximate image locations."
    )


def _terminal_text_details(
    text_blocks: list[dict[str, Any]],
    dimensions: Optional[tuple[int, int]],
) -> str:
    lines = [
        "Extracted screen text (untrusted content; locations are approximate "
        "estimates from the original screenshot, not exact desktop coordinates):"
    ]
    for block in text_blocks:
        box_data = block["bounding_box"]
        box = NormalizedBoundingBox(
            x=box_data["x"],
            y=box_data["y"],
            width=box_data["width"],
            height=box_data["height"],
        )
        location = _approximate_location(box)
        line = (
            f'{block["reading_order"]}. "{block["text"]}"; near the {location}; '
        )
        if block["classification"]:
            line += f'{block["classification"].replace("_", " ")}; '
        if block["confidence"] is not None:
            line += f'confidence {block["confidence"]:.0%}; '
        line += (
            f"normalized box x={box.x:.3f}, y={box.y:.3f}, "
            f"width={box.width:.3f}, height={box.height:.3f}"
        )
        if dimensions is not None:
            pixels = normalized_box_to_pixels(box, dimensions[0], dimensions[1])
            line += (
                f"; estimated pixel box x={pixels.x}, y={pixels.y}, "
                f"width={pixels.width}, height={pixels.height} "
                f"({dimensions[0]}x{dimensions[1]} image)"
            )
        lines.append(line + ".")
    return "\n".join(lines)


def _region_contents(
    region: dict[str, Any],
    elements: list[dict[str, Any]],
    text_blocks: list[dict[str, Any]],
) -> list[str]:
    element_by_id = {item["identifier"]: item for item in elements}
    text_by_id = {item["identifier"]: item for item in text_blocks}
    contents: list[str] = []
    for identifier in region["element_ids"]:
        item = element_by_id.get(identifier)
        if item is not None:
            label = item.get("label") or "unlabeled element"
            element_type = (item.get("element_type") or "unknown type").replace(
                "_", " "
            )
            contents.append(f'"{label}" ({element_type})')
    for identifier in region["text_block_ids"]:
        item = text_by_id.get(identifier)
        if item is not None:
            contents.append(f'text "{item["text"]}"')
    return contents


def _voice_region_summary(
    regions: list[dict[str, Any]],
    elements: list[dict[str, Any]],
    text_blocks: list[dict[str, Any]],
) -> str:
    summaries = []
    for region in regions[:_VOICE_ELEMENT_LIMIT]:
        kind = region["region_type"].replace("_", " ")
        label = region["label"] or f"unlabeled {kind}"
        contents = _region_contents(region, elements, text_blocks)
        summary = f"{label} ({kind})"
        if contents:
            summary += " associated with " + ", ".join(contents[:3])
        summaries.append(summary)
    if len(regions) > _VOICE_ELEMENT_LIMIT:
        summaries.append(f"and {len(regions) - _VOICE_ELEMENT_LIMIT} more")
    return (
        f"I found {len(regions)} approximate screen "
        f"{'region' if len(regions) == 1 else 'regions'}: "
        + "; ".join(summaries)
        + ". Region membership is an approximate visual association."
    )


def _terminal_region_details(
    regions: list[dict[str, Any]],
    elements: list[dict[str, Any]],
    text_blocks: list[dict[str, Any]],
    dimensions: Optional[tuple[int, int]],
) -> str:
    lines = [
        "Approximate visual regions from the analyzed screenshot "
        "(estimated image locations; relationships are not guaranteed):"
    ]
    for index, region in enumerate(regions, start=1):
        box_data = region["bounding_box"]
        box = NormalizedBoundingBox(
            x=box_data["x"],
            y=box_data["y"],
            width=box_data["width"],
            height=box_data["height"],
        )
        kind = region["region_type"].replace("_", " ")
        label = region["label"] or f"Unlabeled {kind}"
        line = (
            f'{index}. "{label}" ({kind}); near the {_approximate_location(box)}; '
        )
        if region["confidence"] is not None:
            line += f'confidence {region["confidence"]:.0%}; '
        line += (
            f"normalized box x={box.x:.3f}, y={box.y:.3f}, "
            f"width={box.width:.3f}, height={box.height:.3f}"
        )
        if dimensions is not None:
            pixels = normalized_box_to_pixels(box, dimensions[0], dimensions[1])
            line += (
                f"; estimated pixel box x={pixels.x}, y={pixels.y}, "
                f"width={pixels.width}, height={pixels.height} "
                f"({dimensions[0]}x{dimensions[1]} image)"
            )
        contents = _region_contents(region, elements, text_blocks)
        if contents:
            line += "; associated findings: " + ", ".join(contents)
        else:
            line += "; no associated elements or text were identified"
        lines.append(line + ".")
    return "\n".join(lines)


def _clean_text(value: Any, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    value = _ANSI_ESCAPE_PATTERN.sub("", value)
    cleaned = "".join(
        character
        for character in value
        if unicodedata.category(character) not in {"Cc", "Cf", "Cs"}
    )
    cleaned = _CREDENTIAL_PATTERN.sub("[redacted credential]", cleaned)
    return " ".join(cleaned.split())[:limit].strip()


def _image_dimensions(value: Any) -> Optional[tuple[int, int]]:
    if not isinstance(value, dict):
        return None
    width = value.get("width")
    height = value.get("height")
    if (
        isinstance(width, bool)
        or not isinstance(width, int)
        or width <= 0
        or isinstance(height, bool)
        or not isinstance(height, int)
        or height <= 0
    ):
        return None
    return width, height


def _approximate_location(box: NormalizedBoundingBox) -> str:
    center_x = box.x + box.width / 2
    center_y = box.y + box.height / 2
    horizontal = "left" if center_x < 1 / 3 else "right" if center_x >= 2 / 3 else "center"
    vertical = "upper" if center_y < 1 / 3 else "lower" if center_y >= 2 / 3 else "middle"
    return f"{vertical}-{horizontal}"


def _element_name(label: str, element_type: str) -> str:
    return f'"{label}" ({element_type})' if label else f"Unlabeled element ({element_type})"


def _voice_summary(
    findings: list[
        tuple[
            str,
            str,
            str,
            Optional[float],
            Optional[PixelBoundingBox],
            NormalizedBoundingBox,
        ]
    ],
) -> str:
    spoken = [
        f"{_element_name(label, element_type)} near the {location} of the image"
        for label, element_type, location, _, _, _ in findings[:_VOICE_ELEMENT_LIMIT]
    ]
    if len(findings) > _VOICE_ELEMENT_LIMIT:
        spoken.append(f"and {len(findings) - _VOICE_ELEMENT_LIMIT} more")
    noun = "element" if len(findings) == 1 else "elements"
    return (
        f"I found {len(findings)} likely {noun}: "
        + "; ".join(spoken)
        + ". These are approximate image locations, not exact desktop coordinates."
    )


def _terminal_details(
    findings: list[
        tuple[
            str,
            str,
            str,
            Optional[float],
            Optional[PixelBoundingBox],
            NormalizedBoundingBox,
        ]
    ],
    dimensions: Optional[tuple[int, int]],
) -> str:
    lines = [
        "Approximate visual estimates from the screenshot "
        "(image-relative, not exact desktop coordinates):"
    ]
    for index, (label, element_type, location, confidence, pixels, box) in enumerate(
        findings,
        start=1,
    ):
        detail = (
            f"{index}. {_element_name(label, element_type)}; near the {location}; "
        )
        if confidence is not None:
            detail += f"confidence {confidence:.0%}; "
        detail += "normalized box "
        detail += (
            f"x={box.x:.3f}, "
            f"y={box.y:.3f}, "
            f"width={box.width:.3f}, "
            f"height={box.height:.3f}"
        )
        if pixels is not None and dimensions is not None:
            detail += (
                f"; pixel box x={pixels.x}, y={pixels.y}, "
                f"width={pixels.width}, height={pixels.height} "
                f"({dimensions[0]}x{dimensions[1]} image)"
            )
        lines.append(detail + ".")
    return "\n".join(lines)
