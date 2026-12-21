from __future__ import annotations

import re
from typing import Any, Optional


_ELEMENT_IOU_THRESHOLD = 0.45
_TEXT_IOU_THRESHOLD = 0.4
_POSITION_TOLERANCE = 0.035
_AMBIGUITY_MARGIN = 0.04


def compare_visual_snapshots(
    previous: dict[str, Any],
    current: dict[str, Any],
) -> dict[str, Any]:
    """Compare sanitized findings without inferring changes from uncertain matches."""
    previous_elements = previous.get("visual_elements", [])
    current_elements = current.get("visual_elements", [])
    previous_text = previous.get("text_blocks", [])
    current_text = current.get("text_blocks", [])

    element_changes = _compare_collection(
        previous_elements,
        current_elements,
        kind="element",
    )
    text_changes = _compare_collection(
        previous_text,
        current_text,
        kind="text",
    )
    previous_dimensions = _valid_dimensions(previous.get("image_dimensions"))
    current_dimensions = _valid_dimensions(current.get("image_dimensions"))
    return {
        "previous_operation_id": _safe_operation_id(previous.get("operation_id")),
        "current_operation_id": _safe_operation_id(current.get("operation_id")),
        "previous_dimensions": previous_dimensions,
        "current_dimensions": current_dimensions,
        "dimensions_changed": (
            previous_dimensions != current_dimensions
            if previous_dimensions is not None and current_dimensions is not None
            else None
        ),
        **element_changes,
        **text_changes,
        "comparison_basis": (
            "Normalized positions are relative to each screenshot; pixel dimensions "
            "do not change the normalized comparison."
        ),
    }


def _compare_collection(
    previous_items: list[dict[str, Any]],
    current_items: list[dict[str, Any]],
    *,
    kind: str,
) -> dict[str, Any]:
    old_items = list(previous_items)
    new_items = list(current_items)
    matched_old: set[int] = set()
    matched_new: set[int] = set()
    changed: list[dict[str, Any]] = []
    moved: list[dict[str, Any]] = []
    uncertain: list[dict[str, Any]] = []

    old_signatures = [_signature(item, kind) for item in old_items]
    new_signatures = [_signature(item, kind) for item in new_items]
    processed_signatures: set[tuple[str, ...]] = set()
    for old_index, signature in enumerate(old_signatures):
        if not signature:
            continue
        if signature in processed_signatures:
            continue
        old_same = [index for index, value in enumerate(old_signatures) if value == signature]
        new_same = [index for index, value in enumerate(new_signatures) if value == signature]
        if len(old_same) == len(new_same) == 1:
            new_index = new_same[0]
            matched_old.add(old_index)
            matched_new.add(new_index)
            _append_match_changes(
                old_items[old_index],
                new_items[new_index],
                kind,
                moved,
                changed,
            )
        elif len(old_same) > 1 or len(new_same) > 1:
            processed_signatures.add(signature)
            uncertain.append(
                _uncertain_item(
                    kind,
                    old_items[old_index],
                    new_items[new_same[0]] if new_same else None,
                    "Repeated matching labels or text make identity uncertain.",
                )
            )
            matched_old.update(old_same)
            matched_new.update(new_same)

    remaining_old = [
        index for index in range(len(old_items)) if index not in matched_old
    ]
    remaining_new = [
        index for index in range(len(new_items)) if index not in matched_new
    ]
    candidate_pairs: dict[int, list[tuple[float, int]]] = {}
    reverse_pairs: dict[int, list[tuple[float, int]]] = {}
    for old_index in remaining_old:
        for new_index in remaining_new:
            if not _compatible_type(old_items[old_index], new_items[new_index], kind):
                continue
            similarity = _box_iou(
                old_items[old_index].get("bounding_box"),
                new_items[new_index].get("bounding_box"),
            )
            if similarity >= (_ELEMENT_IOU_THRESHOLD if kind == "element" else _TEXT_IOU_THRESHOLD):
                candidate_pairs.setdefault(old_index, []).append((similarity, new_index))
                reverse_pairs.setdefault(new_index, []).append((similarity, old_index))

    for old_index in remaining_old:
        choices = sorted(candidate_pairs.get(old_index, []), reverse=True)
        if not choices:
            continue
        best_score, new_index = choices[0]
        reverse = sorted(reverse_pairs.get(new_index, []), reverse=True)
        if len(choices) > 1 and choices[0][0] - choices[1][0] < _AMBIGUITY_MARGIN:
            uncertain.append(
                _uncertain_item(
                    kind,
                    old_items[old_index],
                    new_items[new_index],
                    "Several current findings are similarly plausible matches.",
                )
            )
            matched_old.add(old_index)
            matched_new.update(index for _, index in choices)
            continue
        if len(reverse) > 1 and reverse[0][0] - reverse[1][0] < _AMBIGUITY_MARGIN:
            uncertain.append(
                _uncertain_item(
                    kind,
                    old_items[old_index],
                    new_items[new_index],
                    "Several previous findings are similarly plausible matches.",
                )
            )
            matched_old.update(index for _, index in reverse)
            matched_new.add(new_index)
            continue
        if reverse[0][1] != old_index:
            uncertain.append(
                _uncertain_item(
                    kind,
                    old_items[old_index],
                    new_items[new_index],
                    "The strongest candidate is matched more closely to another finding.",
                )
            )
            matched_old.add(old_index)
            matched_old.add(reverse[0][1])
            matched_new.add(new_index)
            continue
        matched_old.add(old_index)
        matched_new.add(new_index)
        old_item = old_items[old_index]
        new_item = new_items[new_index]
        _append_match_changes(old_item, new_item, kind, moved, changed)

    added_key = "visual_added" if kind == "element" else "text_added"
    removed_key = "visual_removed" if kind == "element" else "text_removed"
    moved_key = "visual_moved" if kind == "element" else "text_moved"
    changed_key = "visual_changed" if kind == "element" else "text_changed"
    uncertain_key = "visual_uncertain" if kind == "element" else "text_uncertain"
    return {
        added_key: [
            new_items[index]
            for index in range(len(new_items))
            if index not in matched_new
        ],
        removed_key: [
            old_items[index]
            for index in range(len(old_items))
            if index not in matched_old
        ],
        moved_key: moved,
        changed_key: changed,
        uncertain_key: uncertain,
    }


def _append_match_changes(
    previous: dict[str, Any],
    current: dict[str, Any],
    kind: str,
    moved: list[dict[str, Any]],
    changed: list[dict[str, Any]],
) -> None:
    if kind == "text":
        if _normalized_text(previous.get("text")) != _normalized_text(current.get("text")):
            changed.append(_changed_text(previous, current))
        elif _position_changed(
            previous.get("bounding_box"),
            current.get("bounding_box"),
        ):
            moved.append(_moved_item(previous, current, kind))
    else:
        if _normalized_text(previous.get("label")) != _normalized_text(
            current.get("label")
        ):
            changed.append(_changed_element(previous, current))
        if _position_changed(
            previous.get("bounding_box"),
            current.get("bounding_box"),
        ):
            moved.append(_moved_item(previous, current, kind))


def _signature(item: dict[str, Any], kind: str) -> Optional[tuple[str, ...]]:
    if kind == "text":
        text = _normalized_text(item.get("text"))
        return ("text", text) if text else None
    label = _normalized_text(item.get("label"))
    element_type = item.get("element_type")
    if not label and not isinstance(element_type, str):
        return None
    return ("element", label, element_type or "")


def _compatible_type(
    previous: dict[str, Any],
    current: dict[str, Any],
    kind: str,
) -> bool:
    if kind == "text":
        return True
    old_type = previous.get("element_type")
    new_type = current.get("element_type")
    return old_type is not None and old_type == new_type


def _box_iou(first: Any, second: Any) -> float:
    if not isinstance(first, dict) or not isinstance(second, dict):
        return 0.0
    try:
        left = max(float(first["x"]), float(second["x"]))
        top = max(float(first["y"]), float(second["y"]))
        right = min(
            float(first["x"]) + float(first["width"]),
            float(second["x"]) + float(second["width"]),
        )
        bottom = min(
            float(first["y"]) + float(first["height"]),
            float(second["y"]) + float(second["height"]),
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return 0.0
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = float(first["width"]) * float(first["height"])
    second_area = float(second["width"]) * float(second["height"])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _position_changed(first: Any, second: Any) -> bool:
    if not isinstance(first, dict) or not isinstance(second, dict):
        return False
    try:
        return any(
            abs(float(first[key]) - float(second[key])) > _POSITION_TOLERANCE
            for key in ("x", "y", "width", "height")
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def _moved_item(
    previous: dict[str, Any],
    current: dict[str, Any],
    kind: str,
) -> dict[str, Any]:
    return {
        "before": _item_description(previous, kind),
        "after": _item_description(current, kind),
        "before_box": dict(previous["bounding_box"]),
        "after_box": dict(current["bounding_box"]),
    }


def _changed_text(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    return {
        "before": previous["text"],
        "after": current["text"],
        "before_box": dict(previous["bounding_box"]),
        "after_box": dict(current["bounding_box"]),
    }


def _changed_element(
    previous: dict[str, Any],
    current: dict[str, Any],
) -> dict[str, Any]:
    return {
        "before": _item_description(previous, "element"),
        "after": _item_description(current, "element"),
    }


def _uncertain_item(
    kind: str,
    previous: dict[str, Any],
    current: Optional[dict[str, Any]],
    reason: str,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "previous": _item_description(previous, kind),
        "current": _item_description(current, kind) if current is not None else None,
        "reason": reason,
    }


def _item_description(item: Optional[dict[str, Any]], kind: str) -> Optional[str]:
    if item is None:
        return None
    value = item.get("text") if kind == "text" else item.get("label")
    if not isinstance(value, str) or not value:
        value = item.get("element_type") if kind == "element" else "Unlabeled text"
    return value if isinstance(value, str) else None


def _normalized_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(re.findall(r"\w+", value.casefold()))


def _valid_dimensions(value: Any) -> Optional[dict[str, int]]:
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
    return {"width": width, "height": height}


def _safe_operation_id(value: Any) -> Optional[str]:
    return value[:128] if isinstance(value, str) else None
