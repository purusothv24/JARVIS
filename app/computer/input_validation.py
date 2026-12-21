from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Optional

MOCK_SCREEN_WIDTH = 1920
MOCK_SCREEN_HEIGHT = 1080

MODIFIER_KEYS = frozenset({"alt", "ctrl", "shift", "win"})
VALID_KEY_NAMES = frozenset(
    {
        "backspace",
        "delete",
        "down",
        "end",
        "enter",
        "esc",
        "home",
        "insert",
        "left",
        "pagedown",
        "pageup",
        "right",
        "space",
        "tab",
        "up",
        *MODIFIER_KEYS,
    }
)
ALLOWED_SHORTCUTS = frozenset(
    {
        frozenset(("ctrl", "a")),
        frozenset(("ctrl", "c")),
        frozenset(("ctrl", "f")),
        frozenset(("ctrl", "s")),
        frozenset(("ctrl", "v")),
        frozenset(("ctrl", "x")),
        frozenset(("ctrl", "y")),
        frozenset(("ctrl", "z")),
        frozenset(("ctrl", "shift", "s")),
    }
)
_APPLICATION_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")


def normalize_key(key: Any) -> Optional[str]:
    if not isinstance(key, str):
        return None
    normalized = key.strip().casefold()
    if not normalized:
        return None
    if normalized in VALID_KEY_NAMES or (len(normalized) == 1 and normalized.isalnum()):
        return normalized
    if normalized.startswith("f") and normalized[1:].isdigit():
        return normalized if 1 <= int(normalized[1:]) <= 12 else None
    return None


def is_pressable_key(key: Any) -> bool:
    normalized = normalize_key(key)
    return normalized is not None and normalized not in MODIFIER_KEYS


def normalize_shortcut(keys: Any) -> Optional[list[str]]:
    if isinstance(keys, (str, bytes)) or not isinstance(keys, Sequence) or not keys:
        return None
    normalized: list[str] = []
    for key in keys:
        normalized_key = normalize_key(key)
        if normalized_key is None:
            return None
        normalized.append(normalized_key)
    if len(set(normalized)) != len(normalized):
        return None
    return normalized


def is_allowed_shortcut(keys: Any) -> bool:
    normalized = normalize_shortcut(keys)
    return normalized is not None and frozenset(normalized) in ALLOWED_SHORTCUTS


def is_valid_application_id(application_id: Any) -> bool:
    return (
        isinstance(application_id, str)
        and _APPLICATION_ID_PATTERN.fullmatch(application_id.strip()) is not None
    )
