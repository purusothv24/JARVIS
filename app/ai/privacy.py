from __future__ import annotations

import json
import re
from collections.abc import Mapping

from app.ai.models import MessageRole, ModelRequest


_PRIVATE_TEXT = re.compile(
    r"(?i)\b(?:keep\s+(?:this|it)\s+(?:private|offline|local)|"
    r"(?:private|confidential|sensitive|personal)\s+(?:information|data|details|"
    r"conversation|document|file|message)|local[- ]only|do\s+not\s+send|"
    r"don't\s+send|password|passphrase|api[_ -]?key|access[_ -]?token|"
    r"credit\s+card|bank\s+account|social\s+security|medical\s+record|"
    r"form\s+draft|browser\s+session|screenshot|local\s+document)\b"
)
_CREDENTIAL = re.compile(
    r"(?i)(?:\bBearer\s+[A-Za-z0-9._~+/-]+=*|"
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{20,}|"
    r"xox[baprs]-[A-Za-z0-9-]{16,}|AKIA[0-9A-Z]{16})\b)"
)
_EMAIL_ADDRESS = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_PRIVATE_METADATA_KEYS = {
    "private",
    "sensitive",
    "contains_personal_memory",
    "contains_private_data",
    "local_only",
    "contains_form_draft",
    "contains_screenshot",
    "contains_local_document",
    "contains_browser_session",
    "contains_credentials",
}
_PRIVATE_PURPOSES = {
    "private_form_draft",
    "local_document",
    "screen_analysis",
    "browser_session",
    "personal_memory",
}


def is_private_request(request: ModelRequest) -> bool:
    """Conservatively identify requests that must not be sent to online providers."""
    metadata = request.metadata
    if _has_private_markers(metadata, _PRIVATE_METADATA_KEYS):
        return True
    purpose = metadata.get("purpose")
    if isinstance(purpose, str) and purpose.casefold() in _PRIVATE_PURPOSES:
        return True

    for message in request.messages:
        if _has_private_markers(message.metadata, _PRIVATE_METADATA_KEYS):
            return True
        if message.role == MessageRole.SYSTEM:
            continue
        text = _reasoning_objective_for_privacy_scan(message.content, purpose)
        if (
            _PRIVATE_TEXT.search(text)
            or _CREDENTIAL.search(text)
            or _EMAIL_ADDRESS.search(text)
            or _has_private_markers(
                message.metadata,
                {"image", "screenshot", "form_draft", "document", "browser_session"},
            )
        ):
            return True
    return False


def _reasoning_objective_for_privacy_scan(content: str, purpose: object) -> str:
    if purpose != "analysis_only_reasoning":
        return content
    try:
        payload = json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return content
    if (
        isinstance(payload, dict)
        and set(payload) == {"objective", "allowed_capabilities"}
        and isinstance(payload.get("objective"), str)
        and isinstance(payload.get("allowed_capabilities"), list)
    ):
        return payload["objective"]
    return content


def has_private_metadata(metadata: Mapping[str, object]) -> bool:
    return _has_private_markers(metadata, _PRIVATE_METADATA_KEYS)


def _has_private_markers(
    metadata: Mapping[str, object],
    keys: set[str],
) -> bool:
    return any(key in metadata and metadata[key] is not False for key in keys)
