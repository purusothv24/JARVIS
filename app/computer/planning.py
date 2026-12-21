from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from .input_validation import (
    MOCK_SCREEN_HEIGHT,
    MOCK_SCREEN_WIDTH,
    is_allowed_shortcut,
    is_pressable_key,
    is_valid_application_id,
    normalize_shortcut,
)


@dataclass(frozen=True, slots=True)
class ComputerActionRequest:
    recognized: bool
    tool_name: Optional[str] = None
    arguments: Optional[dict[str, Any]] = None
    issue: Optional[str] = None
    clarification: Optional[str] = None
    operation: Optional[str] = None


def is_computer_state_query(text: str) -> bool:
    value = re.sub(r"\s+", " ", (text or "").strip().casefold())
    if not value:
        return False
    queries = (
        r"\bwhere(?:'s| is)\s+(?:the\s+)?(?:simulated\s+)?(?:mouse|pointer)\b",
        r"\b(?:which|what)\s+(?:is\s+)?(?:the\s+)?application\b.*\b(?:selected|active|current)\b",
        r"\bwhich\s+application\b.*\b(?:using|use)\b",
        r"\bwhat\s+is\s+(?:the\s+)?foreground\s+application\b",
        r"\bwhich\s+process\b.*\b(?:active|foreground|running)\b",
        r"\b(?:active|foreground)\s+process\b",
        r"\b(?:selected|active|current)\s+application\b",
        r"\b(?:what|which)\b.*\brunning\b.*\bforeground\b",
        r"\bforeground\b.*\b(?:application|process|running)\b",
        r"\b(?:screen|display)\b.*\b(?:resolution|dimensions|size)\b",
        r"\bcomputer\s+control\b.*\b(?:enabled|disabled|status|state)\b",
        r"\bwindows?\b.*\b(?:provider|desktop|inspection)\b.*\b(?:available|enabled|status)\b",
        r"\b(?:emergency\s+stop|e-stop)\b.*\b(?:active|status|on|off|enabled|disabled)\b",
        r"\b(?:supported|available)\b.*\b(?:computer|simulated)\b.*\b(?:actions|capabilities|operations)\b",
        r"\b(?:computer|simulated)\b.*\b(?:actions|capabilities|operations)\b.*\b(?:supported|available)\b",
        r"\b(?:recent|recently)\b.*\b(?:computer|simulated|mouse|pointer)\b.*\bactions?\b",
        r"\b(?:computer|simulated|mouse|pointer)\b.*\bactions?\b.*\b(?:recent|recently)\b",
        r"\b(?:computer|simulated)\s+(?:control\s+)?(?:state|status|capabilities)\b",
    )
    return any(re.search(pattern, value) for pattern in queries)


def _application_clause(
    text: str,
    allowed_applications: Sequence[str],
) -> tuple[str, Optional[str]]:
    explicit = re.search(
        r"\s+(?:in|for)\s+(?:the\s+)?(?:application|app)\s+([A-Za-z0-9][A-Za-z0-9._:-]{0,127})\s*[.!?]*$",
        text,
        re.IGNORECASE,
    )
    if explicit:
        application_id = explicit.group(1).rstrip(".!?")
        return text[: explicit.start()].strip(), application_id

    plain = re.search(
        r"\s+(?:in|for)\s+(?:the\s+)?([A-Za-z0-9][A-Za-z0-9._:-]{0,127})\s*[.!?]*$",
        text,
        re.IGNORECASE,
    )
    if plain:
        application_id = plain.group(1).rstrip(".!?")
        if any(application_id.casefold() == item.casefold() for item in allowed_applications):
            return text[: plain.start()].strip(), application_id

    trailing = re.search(r"\s+([A-Za-z0-9][A-Za-z0-9._:-]{0,127})\s*[.!?]*$", text)
    if trailing:
        application_id = trailing.group(1).rstrip(".!?")
        if any(application_id.casefold() == item.casefold() for item in allowed_applications):
            return text[: trailing.start()].strip(), application_id
    return text.strip(), None


def parse_computer_action(
    text: str,
    *,
    allowed_applications: Sequence[str] = (),
    max_text_length: int = 10000,
    screen_width: int = MOCK_SCREEN_WIDTH,
    screen_height: int = MOCK_SCREEN_HEIGHT,
) -> ComputerActionRequest:
    value = re.sub(r"\s+", " ", (text or "").strip())
    if not value:
        return ComputerActionRequest(False)
    without_application, application_id = _application_clause(value, allowed_applications)
    command = re.sub(r"^(?:please\s+)?", "", without_application, flags=re.IGNORECASE).strip()
    lowered = command.casefold()

    def finish(
        tool_name: str,
        arguments: dict[str, Any],
        *,
        issue: Optional[str] = None,
        clarification: Optional[str] = None,
        operation: str,
    ) -> ComputerActionRequest:
        if issue is None and application_id is not None:
            if not is_valid_application_id(application_id) or not any(
                application_id.casefold() == allowed.casefold()
                for allowed in allowed_applications
            ):
                issue = f"Application {application_id!r} is not in the configured allowlist."
        if issue is None and application_id is None:
            clarification = "Which configured application ID should I use?"
        elif issue is None:
            arguments["application_id"] = application_id
        return ComputerActionRequest(
            True,
            tool_name=tool_name,
            arguments=arguments,
            issue=issue,
            clarification=clarification,
            operation=operation,
        )

    move_match = re.fullmatch(
        r"(?:move|position)\s+(?:the\s+)?mouse\s+(?:to|at)\s+(?:the\s+)?coordinates?\s*[:=]?\s*(-?\d+)\s*[, ]\s*(-?\d+)[.!?]*",
        command,
        re.IGNORECASE,
    )
    if not move_match:
        move_match = re.fullmatch(
            r"(?:move|position)\s+(?:the\s+)?mouse\s+(?:to|at)\s+(-?\d+)\s*[, ]\s*(-?\d+)[.!?]*",
            command,
            re.IGNORECASE,
        )
    if re.match(r"^(?:move|position)\s+(?:the\s+)?mouse\b", lowered):
        if not move_match:
            return finish(
                "computer_mouse_move",
                {},
                clarification="What screen coordinates should I move the mouse to? Use x, y.",
                operation="move_mouse",
            )
        x, y = int(move_match.group(1)), int(move_match.group(2))
        if not (0 <= x < screen_width and 0 <= y < screen_height):
            return finish(
                "computer_mouse_move",
                {"x": x, "y": y},
                issue=f"Coordinates must be within 0..{screen_width - 1} by 0..{screen_height - 1}.",
                operation="move_mouse",
            )
        return finish("computer_mouse_move", {"x": x, "y": y}, operation="move_mouse")

    click_match = re.fullmatch(
        r"(?:(left|right|double)\s+)?click(?:\s+(?:at|on)\s+(-?\d+)\s*[, ]\s*(-?\d+))?[.!?]*",
        command,
        re.IGNORECASE,
    )
    if click_match or re.search(r"\bclick\b", lowered):
        if click_match is None:
            return finish(
                "computer_mouse_click",
                {},
                clarification="Should I left-click, right-click, or double-click?",
                operation="click",
            )
        click_type = (click_match.group(1) or "").casefold()
        if not click_type:
            return finish(
                "computer_mouse_click",
                {},
                clarification="Should I left-click, right-click, or double-click?",
                operation="click",
            )
        arguments: dict[str, Any] = {"click_type": click_type}
        x_value, y_value = click_match.group(2), click_match.group(3)
        if (x_value is None) != (y_value is None):
            return finish(
                "computer_mouse_click",
                arguments,
                clarification="Please provide both x and y coordinates, or omit both to use the simulated pointer position.",
                operation="click",
            )
        if x_value is not None and y_value is not None:
            x, y = int(x_value), int(y_value)
            if not (0 <= x < screen_width and 0 <= y < screen_height):
                return finish(
                    "computer_mouse_click",
                    {**arguments, "x": x, "y": y},
                    issue=f"Coordinates must be within 0..{screen_width - 1} by 0..{screen_height - 1}.",
                    operation="click",
                )
            arguments.update({"x": x, "y": y})
        return finish("computer_mouse_click", arguments, operation="click")

    if re.fullmatch(r"scroll(?:\s+(?:down|up))?[.!?]*", command, re.IGNORECASE):
        direction_match = re.search(r"\b(up|down)\b", command, re.IGNORECASE)
        if not direction_match:
            return finish(
                "computer_vertical_scroll",
                {},
                clarification="Should I scroll up or down?",
                operation="scroll",
            )
        amount = -1 if direction_match.group(1).casefold() == "down" else 1
        return finish("computer_vertical_scroll", {"amount": amount}, operation="scroll")

    typing_match = re.fullmatch(r"type(?:\s+text)?(?:\s+(.+))?[.!?]*", command, re.IGNORECASE)
    if typing_match and re.match(r"^type(?:\s|$)", lowered):
        typed_text = (typing_match.group(1) or "").strip()
        if not typed_text:
            return finish(
                "computer_type_text",
                {},
                clarification="What text should I simulate typing?",
                operation="type_text",
            )
        if len(typed_text) > max_text_length:
            return finish(
                "computer_type_text",
                {"text": typed_text},
                issue=f"Text exceeds the configured limit of {max_text_length} characters.",
                operation="type_text",
            )
        return finish("computer_type_text", {"text": typed_text}, operation="type_text")

    press_match = re.fullmatch(r"(?:press|hit|tap)\s+(.+?)[.!?]*", command, re.IGNORECASE)
    if press_match:
        key_text = press_match.group(1).strip()
        key_text = re.sub(r"\bcontrol\b", "ctrl", key_text, flags=re.IGNORECASE)
        key_text = re.sub(r"\bescape\b", "esc", key_text, flags=re.IGNORECASE)
        key_text = re.sub(r"\breturn\b", "enter", key_text, flags=re.IGNORECASE)
        parts = [
            part.strip().casefold()
            for part in re.split(r"\s*(?:\+|/)\s*|\s+and\s+|\s+", key_text)
            if part.strip()
        ]
        if len(parts) == 1 and is_pressable_key(parts[0]):
            return finish(
                "computer_key_input",
                {"key": parts[0]},
                operation="press_key",
            )
        normalized = normalize_shortcut(parts)
        if normalized is not None and is_allowed_shortcut(normalized):
            return finish(
                "computer_key_input",
                {"keys": normalized},
                operation="press_shortcut",
            )
        if len(parts) == 1 and not is_pressable_key(parts[0]):
            return finish(
                "computer_key_input",
                {"key": parts[0]},
                issue=f"Unsupported key {parts[0]!r}.",
                operation="press_key",
            )
        return finish(
            "computer_key_input",
            {"keys": parts},
            issue="That key combination is not supported.",
            operation="press_shortcut",
        )

    return ComputerActionRequest(False)
