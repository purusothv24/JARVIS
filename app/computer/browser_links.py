from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

from app.core.permissions import PermissionLevel
from app.core.tooling import BaseTool, ToolResult
from app.tool_execution_context import is_task_executor_invocation

from .browser_navigation import validate_browser_url
from .models import ComputerControlResult


_LINK_REQUEST = re.compile(
    r"^(?:please\s+)?(?:open|follow|navigate\s+to)\s+(?P<reference>.+?)(?:\s+link)?[.!?]*$",
    re.IGNORECASE,
)
_BACK_REQUEST = re.compile(
    r"^(?:please\s+)?(?:go\s+back|back\s+to\s+(?:the\s+)?previous\s+(?:webpage|page))[.!?]*$",
    re.IGNORECASE,
)
_ORDINAL = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}


@dataclass(frozen=True, slots=True)
class BrowserLinkReference:
    link_id: str
    label: str
    url: str
    session_id: str
    tab_id: str
    page_identity: str
    inspected_at: float


@dataclass(frozen=True, slots=True)
class BrowserLinkRequest:
    recognized: bool
    operation: str = "link"
    reference: Optional[str] = None
    error: Optional[str] = None


class BrowserLinkRegistry:
    def __init__(self, *, max_references: int = 100, ttl_seconds: float = 900.0) -> None:
        if isinstance(max_references, bool) or not isinstance(max_references, int) or not 1 <= max_references <= 500:
            raise ValueError("Link reference limit is invalid.")
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int | float) or not 0 < ttl_seconds <= 7200:
            raise ValueError("Link reference TTL is invalid.")
        self.max_references = max_references
        self.ttl_seconds = float(ttl_seconds)
        self._references: dict[str, BrowserLinkReference] = {}
        self._order: list[str] = []
        self._page_reference_ids: dict[tuple[str, str, str], list[str]] = {}
        self._lock = threading.Lock()

    def register_page_links(
        self,
        *,
        session_id: str,
        tab_id: str,
        page_identity: str,
        links: list[dict[str, str]],
    ) -> tuple[BrowserLinkReference, ...]:
        now = time.monotonic()
        registered: list[BrowserLinkReference] = []
        with self._lock:
            for key in list(self._page_reference_ids):
                if key[:2] == (session_id, tab_id) and key[2] != page_identity:
                    for stale_id in self._page_reference_ids.pop(key, []):
                        self._references.pop(stale_id, None)
                        if stale_id in self._order:
                            self._order.remove(stale_id)
            for link_id in self._page_reference_ids.pop((session_id, tab_id, page_identity), []):
                self._references.pop(link_id, None)
                if link_id in self._order:
                    self._order.remove(link_id)
            ids: list[str] = []
            for index, link in enumerate(links, 1):
                label = str(link.get("label", "")).strip()
                url = str(link.get("url", "")).strip()
                try:
                    url = validate_browser_url(url)
                except ValueError:
                    continue
                link_id = f"{session_id}:{tab_id}:{index}"
                reference = BrowserLinkReference(
                    link_id=link_id,
                    label=label or url,
                    url=url,
                    session_id=session_id,
                    tab_id=tab_id,
                    page_identity=page_identity,
                    inspected_at=now,
                )
                self._references[link_id] = reference
                if link_id not in self._order:
                    self._order.append(link_id)
                ids.append(link_id)
                registered.append(reference)
                while len(self._order) > self.max_references:
                    expired = self._order.pop(0)
                    self._references.pop(expired, None)
            self._page_reference_ids[(session_id, tab_id, page_identity)] = ids
        self.invalidate_expired()
        return tuple(registered)

    def invalidate_expired(self) -> None:
        cutoff = time.monotonic() - self.ttl_seconds
        with self._lock:
            expired = [
                link_id
                for link_id, reference in self._references.items()
                if reference.inspected_at < cutoff
            ]
            for link_id in expired:
                self._references.pop(link_id, None)
                if link_id in self._order:
                    self._order.remove(link_id)

    def invalidate_page(self, session_id: str, tab_id: str, page_identity: str) -> None:
        with self._lock:
            for link_id in self._page_reference_ids.pop((session_id, tab_id, page_identity), []):
                self._references.pop(link_id, None)
                if link_id in self._order:
                    self._order.remove(link_id)

    def invalidate_session(self, session_id: str) -> None:
        with self._lock:
            for link_id, reference in list(self._references.items()):
                if reference.session_id == session_id:
                    self._references.pop(link_id, None)
                    if link_id in self._order:
                        self._order.remove(link_id)
            for key in [key for key in self._page_reference_ids if key[0] == session_id]:
                self._page_reference_ids.pop(key, None)

    def resolve(self, reference: str) -> tuple[Optional[BrowserLinkReference], str]:
        self.invalidate_expired()
        normalized = " ".join(reference.casefold().split())
        with self._lock:
            candidates = list(self._references.values())
        if normalized in _ORDINAL:
            position = _ORDINAL[normalized]
            if position <= len(candidates):
                return candidates[position - 1], "resolved"
            return None, "expired"
        if normalized.isdigit():
            position = int(normalized)
            if position >= 1 and position <= len(candidates):
                return candidates[position - 1], "resolved"
            return None, "expired"
        normalized = normalized.replace("link", "").strip()
        matches = [
            item for item in candidates
            if normalized == item.label.casefold()
            or normalized in item.label.casefold()
        ]
        if len(matches) == 1:
            return matches[0], "resolved"
        if len(matches) > 1:
            return None, "ambiguous"
        return None, "expired"


def parse_browser_link_request(text: str) -> BrowserLinkRequest:
    if not isinstance(text, str):
        return BrowserLinkRequest(False)
    normalized = " ".join(text.strip().split())
    if _BACK_REQUEST.fullmatch(normalized):
        return BrowserLinkRequest(True, operation="back")
    lowered = normalized.casefold()
    if "navigate to that link" in lowered:
        return BrowserLinkRequest(True, reference="that")
    if " link" not in f" {lowered}":
        return BrowserLinkRequest(False)
    match = _LINK_REQUEST.fullmatch(normalized)
    if match is None:
        return BrowserLinkRequest(False)
    reference = match.group("reference").strip()
    reference = re.sub(r"\s+link$", "", reference, flags=re.IGNORECASE).strip()
    if reference.casefold() in {"that", "this"}:
        reference = "that"
    return BrowserLinkRequest(True, reference=reference)


class ManagedBrowserLinkNavigationTool(BaseTool):
    surface_task_result_data = True
    surface_task_result_message = True
    permission_level = PermissionLevel.HIGH_RISK

    def __init__(self, provider: Any, links: BrowserLinkRegistry, settings: Any) -> None:
        super().__init__("computer_managed_browser_link_navigation", "Navigate a managed browser tab to an inspected link.")
        self.provider = provider
        self.links = links
        self.settings = settings
        self.parameters = {"reference": "string"}
        self.permission_level = (
            PermissionLevel.HIGH_RISK
            if getattr(provider, "name", "") == "real"
            else PermissionLevel.LOW_RISK
        )

    def bind_confirmation_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        reference = arguments.get("reference")
        if not isinstance(reference, str):
            raise ValueError("Browser link reference is invalid.")
        resolved, status = self.links.resolve(reference)
        if status != "resolved" or resolved is None:
            raise ValueError("That browser link reference is missing or expired.")
        sessions = getattr(self.provider, "sessions", None) or getattr(self.provider, "_sessions", None)
        if not isinstance(sessions, dict) or resolved.session_id not in sessions:
            self.links.invalidate_session(resolved.session_id)
            raise ValueError("The originating managed browser session is no longer available.")
        bound = {
            "reference": reference,
            "_link_id": resolved.link_id,
            "_session_id": resolved.session_id,
            "_tab_id": resolved.tab_id,
            "_page_identity": resolved.page_identity,
            "_destination": resolved.url,
        }
        if any(arguments.get(key) != value for key, value in bound.items() if key.startswith("_") and key in arguments):
            raise ValueError("The approved browser link changed.")
        return bound

    def confirmation_preview(self, arguments: dict[str, Any]) -> str:
        bound = self.bind_confirmation_arguments(arguments)
        resolved, _ = self.links.resolve(arguments["reference"])
        if resolved is None:
            raise ValueError("The browser link is no longer available.")
        return (
            f"JARVIS will navigate to {bound['_destination']} from originating page "
            f"{bound['_page_identity']} in managed session {bound['_session_id']}. "
            "Do you approve?"
        )

    def execute(self, **kwargs: Any) -> ToolResult:
        if not is_task_executor_invocation():
            return ToolResult(False, "Managed browser link navigation must use TaskExecutor.", error="TASK_EXECUTOR_REQUIRED")
        try:
            bound = self.bind_confirmation_arguments(kwargs)
        except (TypeError, ValueError) as exc:
            return ToolResult(False, str(exc), error="LINK_UNAVAILABLE")
        if bound != kwargs:
            return ToolResult(False, "The approved browser link changed.", error="LINK_CHANGED")
        navigate = getattr(self.provider, "navigate", None)
        if not callable(navigate):
            return ToolResult(False, "Managed browser navigation is unavailable.", error="PROVIDER_UNAVAILABLE")
        result = navigate(bound["_session_id"], bound["_destination"])
        if not isinstance(result, ComputerControlResult) or not result.success:
            error = result.error if isinstance(result, ComputerControlResult) else None
            return ToolResult(False, error.message if error else "Link navigation failed.", error=(error.code if error else "NAVIGATION_FAILED").upper())
        return ToolResult(True, "Managed browser link navigation submitted.", data={"browser_link_navigation": result.data})


class ManagedBrowserBackNavigationTool(BaseTool):
    surface_task_result_data = True
    surface_task_result_message = True

    def __init__(self, provider: Any, settings: Any) -> None:
        super().__init__("computer_managed_browser_back", "Navigate an owned managed browser tab back.")
        self.provider = provider
        self.settings = settings
        self.permission_level = (
            PermissionLevel.HIGH_RISK
            if getattr(provider, "name", "") == "real"
            else PermissionLevel.LOW_RISK
        )

    def execute(self, **kwargs: Any) -> ToolResult:
        if not is_task_executor_invocation():
            return ToolResult(False, "Managed browser back navigation must use TaskExecutor.", error="TASK_EXECUTOR_REQUIRED")
        sessions = getattr(self.provider, "sessions", None) or getattr(self.provider, "_sessions", None)
        if not isinstance(sessions, dict) or len(sessions) != 1:
            return ToolResult(False, "Managed browser back navigation requires one active session.", error="AMBIGUOUS_SESSION")
        session_id = next(iter(sessions))
        back = getattr(self.provider, "back", None)
        if not callable(back):
            return ToolResult(False, "Managed browser back navigation is unavailable.", error="PROVIDER_UNAVAILABLE")
        result = back(session_id)
        if not isinstance(result, ComputerControlResult) or not result.success:
            error = result.error if isinstance(result, ComputerControlResult) else None
            return ToolResult(False, error.message if error else "Back navigation failed.", error=(error.code if error else "NAVIGATION_FAILED").upper())
        return ToolResult(True, "Managed browser back navigation submitted.", data={"browser_back_navigation": result.data})
