from __future__ import annotations

import re
from typing import Any


_AI_STATUS_REQUEST = re.compile(
    r"(?i)(?:\bwhich ai model\b|\bwhat (?:ai )?(?:model|provider)\b|"
    r"\bare you (?:online|offline)\b|\bis local ai available\b|"
    r"\bwhy did you switch to offline ai\b|\bshow (?:me )?(?:your )?"
    r"ai provider status\b|\bshow (?:me )?your ai status\b)"
)


def is_ai_status_request(text: str) -> bool:
    return bool(_AI_STATUS_REQUEST.search(text))


def present_ai_status(status: dict[str, Any]) -> str:
    provider = status.get("selected_provider", "unknown")
    model = status.get("configured_model") or "not configured"
    mode = str(status.get("operating_mode", "online")).upper()
    simulated = bool(status.get("simulated", False))
    availability = status.get("available")
    if availability is True:
        readiness = "configured and locally verified as available"
    elif availability is False:
        readiness = "not ready from current configuration"
    else:
        readiness = "connectivity not verified"
    response = (
        f"AI mode: {mode}. Current provider: {provider}; model: {model}. "
        f"Provider status: {readiness}."
    )
    if simulated:
        response += " This provider is simulated, not a real AI model."

    offline_status = status.get("offline_provider_status", {})
    if isinstance(offline_status, dict):
        local_availability = offline_status.get("available")
        if local_availability is True:
            response += " Local Ollama is available."
        elif local_availability is False:
            response += " Local Ollama is unavailable or its configured model is missing."
        else:
            response += " Local Ollama availability has not been checked."

    fallback_reason = status.get("last_fallback_reason")
    if fallback_reason:
        response += f" The last offline switch was due to {fallback_reason.replace('_', ' ')}."
    return response
