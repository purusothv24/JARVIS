from __future__ import annotations

import re
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Optional

from app.core.permissions import PermissionLevel
from app.core.tooling import BaseTool, ToolResult
from app.tool_execution_context import is_task_executor_invocation

from .browser_navigation import validate_browser_url
from .models import ComputerControlError, ComputerControlResult


_TAB_REQUEST = re.compile(
    r"^(?:please\s+)?(?:(?:open|create)\s+(?:a\s+)?new tab|"
    r"switch to (?:the )?(?P<switch>.+?)(?: tab)?|"
    r"close (?:the )?(?P<close_current>current) tab|"
    r"close (?:the )?(?P<close_numbered>(?:first|second|third|fourth|fifth|\d+)) tab|"
    r"close (?:the )?(?P<close_title>.+) tab|"
    r"refresh (?:this|the) page|go forward|go back(?: to the previous page)?|"
    r"show (?:me )?(?:the )?(?:managed )?tabs|list tabs)[.!?]*$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ManagedTabReference:
    tab_id: str
    title: str
    url: str
    ordinal: int


class ManagedTabRegistry:
    def __init__(self, max_tabs: int = 10) -> None:
        if isinstance(max_tabs, bool) or not isinstance(max_tabs, int) or not 1 <= max_tabs <= 50:
            raise ValueError("Managed tab limit is invalid.")
        self.max_tabs = max_tabs
        self._tabs: dict[str, dict[str, dict[str, Any]]] = {}

    def set_tabs(self, session_id: str, tabs: list[dict[str, Any]], selected_tab_id: Optional[str] = None) -> None:
        kept = tabs[: self.max_tabs]
        self._tabs[session_id] = {
            tab["tab_id"]: {"tab": dict(tab), "selected": tab["tab_id"] == (selected_tab_id or (kept[0]["tab_id"] if kept else None))}
            for tab in kept
        }

    def resolve(self, session_id: str, reference: str) -> tuple[Optional[ManagedTabReference], str]:
        entries = self._tabs.get(session_id, {})
        if not entries:
            return None, "missing"
        ordered = [value["tab"] for value in entries.values()]
        normalized = " ".join(reference.casefold().split())
        ordinals = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
        position = ordinals.get(normalized)
        if position is None and normalized.isdigit():
            position = int(normalized)
        if position is not None:
            if position < 1 or position > len(ordered):
                return None, "missing"
            tab = ordered[position - 1]
            return ManagedTabReference(tab["tab_id"], str(tab.get("title", "")), str(tab.get("observed_url", "")), position), "resolved"
        for tab in ordered:
            if normalized == str(tab["tab_id"]).casefold():
                return ManagedTabReference(tab["tab_id"], str(tab.get("title", "")), str(tab.get("observed_url", "")), ordered.index(tab) + 1), "resolved"
        matches = [tab for tab in ordered if normalized and normalized in str(tab.get("title", "")).casefold()]
        if not matches:
            from urllib.parse import urlsplit
            matches = []
            for tab in ordered:
                try:
                    host = urlsplit(str(tab.get("observed_url", ""))).hostname or ""
                except ValueError:
                    host = ""
                if normalized and (normalized in host or host in normalized):
                    matches.append(tab)
        if len(matches) == 1:
            tab = matches[0]
            return ManagedTabReference(tab["tab_id"], str(tab.get("title", "")), str(tab.get("observed_url", "")), ordered.index(tab) + 1), "resolved"
        if len(matches) > 1:
            return None, "ambiguous"
        return None, "missing"

    def invalidate_session(self, session_id: str) -> None:
        self._tabs.pop(session_id, None)

    def reconcile(self, session_id: str, tabs: list[dict[str, Any]], selected_tab_id: Optional[str]) -> tuple[bool, str]:
        previous = self._tabs.get(session_id, {})
        previous_ids = set(previous)
        current_ids = {tab["tab_id"] for tab in tabs}
        if previous_ids and not previous_ids.issubset(current_ids):
            removed = previous_ids - current_ids
            if removed:
                self.set_tabs(session_id, tabs, selected_tab_id)
                return True, "external_tab_change"
        self.set_tabs(session_id, tabs, selected_tab_id)
        if selected_tab_id not in current_ids:
            return True, "invalid_selected_tab"
        return False, "synchronized"


class MockManagedTabHistory:
    def __init__(self) -> None:
        self.entries: list[str] = []
        self.index = -1

    def navigate(self, url: str) -> None:
        self.entries = self.entries[: self.index + 1]
        self.entries.append(url)
        self.index = len(self.entries) - 1

    def back(self) -> Optional[str]:
        if self.index <= 0:
            return None
        self.index -= 1
        return self.entries[self.index]

    def forward(self) -> Optional[str]:
        if self.index >= len(self.entries) - 1:
            return None
        self.index += 1
        return self.entries[self.index]


def parse_tab_request(text: str) -> Optional[tuple[str, Optional[str]]]:
    if not isinstance(text, str):
        return None
    normalized = " ".join(text.strip().split()).rstrip(".!?")
    match = _TAB_REQUEST.fullmatch(normalized)
    if match is None:
        return None
    lowered = normalized.casefold()
    if lowered in {"open a new tab", "open new tab", "create a new tab"}:
        return "create", None
    if lowered.startswith("switch to "):
        reference = re.sub(r"^switch to(?: the)?\s*", "", normalized, flags=re.I)
        reference = re.sub(r"\s+tab$", "", reference, flags=re.I).strip()
        if reference.casefold() in {"previous"}:
            return "switch_previous", None
        return "switch", reference
    if "refresh" in lowered:
        return "refresh", None
    if "go forward" in lowered:
        return "forward", None
    if "go back" in lowered:
        return "back", None
    if lowered.startswith("close "):
        reference = re.sub(r"^close(?: the)?\s*", "", normalized, flags=re.I)
        reference = re.sub(r"\s+tab$", "", reference, flags=re.I).strip()
        if " tab" not in lowered:
            return None
        return "close", reference or "current"
    if "tabs" in lowered:
        return "list", None
    return None


class ManagedTabTool(BaseTool):
    surface_task_result_data = True
    surface_task_result_message = True

    def __init__(self, provider: Any, tab_registry: ManagedTabRegistry, settings: Any) -> None:
        super().__init__("computer_managed_browser_tabs", "Manage tabs in JARVIS-owned managed browser sessions.")
        self.provider = provider
        self.tab_registry = tab_registry
        self.settings = settings
        self.permission_level = (
            PermissionLevel.HIGH_RISK
            if getattr(provider, "name", "") == "real"
            else PermissionLevel.LOW_RISK
        )
        self._bound_arguments = {
            "operation",
            "reference",
            "_session_id",
            "_tab_id",
            "_page_identity",
            "_destination",
            "_provider_identity",
            "_tab_config",
        }

    def _owned_session(self) -> tuple[Optional[str], Optional[dict[str, Any]]]:
        sessions = getattr(self.provider, "_sessions", None) or getattr(self.provider, "sessions", None)
        if not isinstance(sessions, dict) or len(sessions) != 1:
            return None, None
        session_id = next(iter(sessions))
        return session_id, sessions[session_id]

    def bind_confirmation_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        operation = arguments.get("operation")
        if operation not in {"create", "list", "switch", "switch_previous", "refresh", "forward", "back", "close"}:
            raise ValueError("Managed tab operation is invalid.")
        session_id, session = self._owned_session()
        if session_id is None or session is None:
            raise ValueError("Managed tab operations require exactly one active owned session.")
        if getattr(self.provider, "available", True) is not True:
            raise ValueError("Managed browser provider is unavailable.")
        tab_id = None
        page_identity = None
        destination = None
        if isinstance(session, dict):
            tab = session.get("tabs")
            if isinstance(tab, dict):
                tab_id = tab.get("tab_id")
                page_identity = tab.get("observed_url") or tab.get("requested_url")
                destination = tab.get("observed_url")
        else:
            tabs = getattr(session, "tabs", ())
            if tabs:
                tab_id = tabs[0].tab_id
                page_identity = tabs[0].observed_url or tabs[0].requested_url
                destination = tabs[0].observed_url
        reference = arguments.get("reference")
        if operation not in {"create", "list"} and tab_id is None:
            raise ValueError("The selected managed tab is unavailable.")
        config = (
            getattr(self.settings, "computer_managed_browser_sessions_enabled", False),
            getattr(self.settings, "computer_managed_browser_sessions_provider", None),
            getattr(self.settings, "computer_managed_browser_session_max_sessions", None),
        )
        identity = f"{getattr(self.provider, 'name', 'unknown')}:{id(self.provider)}"
        bound = {
            "operation": operation,
            "reference": reference,
            "_session_id": session_id,
            "_tab_id": tab_id,
            "_page_identity": page_identity,
            "_destination": destination,
            "_provider_identity": identity,
            "_tab_config": config,
        }
        if any(arguments.get(key) != value for key, value in bound.items() if key.startswith("_") and key in arguments):
            raise ValueError("Managed tab authorization changed.")
        return bound

    def confirmation_preview(self, arguments: dict[str, Any]) -> str:
        bound = self.bind_confirmation_arguments(arguments)
        return (
            f"JARVIS will {bound['operation']} managed browser tab "
            f"{bound['_tab_id'] or 'new-tab'} in session {bound['_session_id']} "
            f"on page {bound['_page_identity'] or 'none'}. "
            "Do you approve?"
        )

    def execute(self, operation: str, reference: Optional[str] = None, **kwargs: Any) -> ToolResult:
        if not is_task_executor_invocation():
            return ToolResult(False, "Managed tab operations must use TaskExecutor.", error="TASK_EXECUTOR_REQUIRED")
        if not getattr(self.settings, "computer_managed_browser_sessions_enabled", False):
            return ToolResult(False, "Managed browser sessions are disabled.", error="MANAGED_BROWSER_DISABLED")
        sessions = getattr(self.provider, "_sessions", None) or getattr(self.provider, "sessions", None)
        if not isinstance(sessions, dict) or len(sessions) != 1:
            return ToolResult(False, "Managed tab operations require exactly one active owned session.", error="AMBIGUOUS_SESSION")
        session_id = next(iter(sessions))
        if getattr(self.provider, "name", "") == "real":
            bound = self.bind_confirmation_arguments({"operation": operation, "reference": reference})
            if bound["_session_id"] != session_id:
                return ToolResult(False, "Managed tab authorization changed.", error="TAB_CHANGED")
        tabs_method = getattr(self.provider, "manage_tabs", None)
        if not callable(tabs_method):
            return ToolResult(False, "Managed tab operations are unavailable.", error="PROVIDER_UNAVAILABLE")
        result = tabs_method(session_id, operation, reference)
        if not isinstance(result, ComputerControlResult) or not result.success:
            error = result.error if isinstance(result, ComputerControlResult) else None
            return ToolResult(False, error.message if error else "Managed tab operation failed.", error=(error.code if error else "TAB_FAILED").upper())
        return ToolResult(True, f"Managed tab operation {operation} completed.", data={"managed_tabs": result.data})


class ManagedTabNavigationTool(BaseTool):
    surface_task_result_data = True
    permission_level = PermissionLevel.HIGH_RISK
    _base_arguments = frozenset({"session_id", "tab_id", "destination"})
    _bound_arguments = frozenset({
        "_tab_identity",
        "_provider_identity",
        "_navigation_config",
    })

    def __init__(self, provider: Any, settings: Any) -> None:
        super().__init__(
            "computer_managed_browser_tab_navigation",
            "Navigate a specific JARVIS-owned managed browser tab to a validated HTTPS destination.",
        )
        self.provider = provider
        self.settings = settings
        self.permission_level = (
            PermissionLevel.HIGH_RISK
            if getattr(provider, "name", "") == "real"
            else PermissionLevel.LOW_RISK
        )
        self.parameters = {
            "session_id": "string",
            "tab_id": "string",
            "destination": "string",
        }

    def _resolve_tab(self, session_id: str, tab_id: str) -> dict[str, Any]:
        sessions = getattr(self.provider, "_sessions", None)
        if sessions is None:
            sessions = getattr(self.provider, "sessions", None)
        if not isinstance(sessions, dict):
            raise ValueError("Managed browser session ownership is unavailable.")
        session = sessions.get(session_id)
        if session is None:
            raise ValueError("The managed browser session is unavailable.")
        if isinstance(session, dict):
            if session.get("active", True) is not True:
                raise ValueError("The managed browser session is inactive.")
            records = session.get("tab_records")
            tab = records.get(tab_id) if isinstance(records, dict) else None
            page = session.get("pages", {}).get(tab_id) if isinstance(session.get("pages"), dict) else None
            if (
                not isinstance(records, dict)
                and tab is None
                and isinstance(session.get("tabs"), dict)
                and session["tabs"].get("tab_id") == tab_id
            ):
                tab = session["tabs"]
            if tab is None or page is None:
                raise ValueError("The managed browser tab is unavailable.")
            if callable(getattr(page, "is_closed", None)) and page.is_closed():
                raise ValueError("The managed browser tab is closed.")
            observed_url = getattr(page, "url", tab.get("observed_url", ""))
            if isinstance(observed_url, str) and observed_url:
                tab["observed_url"] = observed_url
            return {
                "tab_id": tab_id,
                "requested_url": tab.get("requested_url", ""),
                "observed_url": observed_url,
                "title": tab.get("title", ""),
            }
        tabs = getattr(session, "tabs", ())
        tab = next((item for item in tabs if item.tab_id == tab_id), None)
        if tab is None or not getattr(session, "active", True):
            raise ValueError("The managed browser tab is unavailable.")
        return {
            "tab_id": tab_id,
            "requested_url": tab.requested_url,
            "observed_url": tab.observed_url,
            "title": tab.title,
        }

    def bind_confirmation_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        allowed = self._base_arguments | self._bound_arguments
        if not isinstance(arguments, dict) or set(arguments) - allowed:
            raise ValueError("Managed tab navigation arguments are invalid.")
        session_id = arguments.get("session_id")
        tab_id = arguments.get("tab_id")
        destination = arguments.get("destination")
        if (
            not isinstance(session_id, str)
            or not session_id
            or not isinstance(tab_id, str)
            or not tab_id
            or not isinstance(destination, str)
        ):
            raise ValueError("Managed tab navigation requires a session, tab and destination.")
        if not getattr(self.settings, "computer_managed_browser_sessions_enabled", False):
            raise ValueError("Managed browser sessions are disabled.")
        if getattr(self.provider, "available", True) is not True:
            raise ValueError("Managed browser provider is unavailable.")
        configured_provider = getattr(
            self.settings,
            "computer_managed_browser_sessions_provider",
            None,
        )
        if configured_provider and configured_provider != getattr(self.provider, "name", None):
            raise ValueError("Managed browser provider does not match configuration.")
        try:
            destination = validate_browser_url(destination)
        except ValueError as exc:
            raise ValueError("Managed tab destination is invalid.") from exc
        tab = self._resolve_tab(session_id, tab_id)
        config = (
            getattr(self.settings, "computer_managed_browser_sessions_enabled", False),
            getattr(self.settings, "computer_managed_browser_sessions_provider", None),
            getattr(self.settings, "computer_managed_browser_session_max_sessions", None),
            getattr(self.settings, "computer_browser_workflow_max_steps", None),
            getattr(self.settings, "computer_browser_workflow_timeout_seconds", None),
            getattr(self.provider, "timeout_seconds", None),
        )
        bound = {
            "session_id": session_id,
            "tab_id": tab_id,
            "destination": destination,
            "_tab_identity": (
                tab["tab_id"],
                tab["requested_url"],
                tab["observed_url"],
                tab["title"],
            ),
            "_provider_identity": f"{getattr(self.provider, 'name', 'unknown')}:{id(self.provider)}",
            "_navigation_config": config,
        }
        if any(arguments.get(key) != value for key, value in bound.items() if key.startswith("_") and key in arguments):
            raise ValueError("Managed tab navigation authorization changed.")
        return bound

    def confirmation_preview(self, arguments: dict[str, Any]) -> str:
        bound = self.bind_confirmation_arguments(arguments)
        return (
            f"JARVIS will navigate tab {bound['tab_id']} in managed session "
            f"{bound['session_id']} to {bound['destination']}. Do you approve?"
        )

    def execute(
        self,
        session_id: str,
        tab_id: str,
        destination: str,
        **kwargs: Any,
    ) -> ToolResult:
        if not is_task_executor_invocation():
            return ToolResult(False, "Managed tab navigation must use TaskExecutor.", error="TASK_EXECUTOR_REQUIRED")
        if not getattr(self.settings, "computer_managed_browser_sessions_enabled", False):
            return ToolResult(False, "Managed browser sessions are disabled.", error="MANAGED_BROWSER_DISABLED")
        try:
            bound = self.bind_confirmation_arguments({
                "session_id": session_id,
                "tab_id": tab_id,
                "destination": destination,
                **kwargs,
            })
        except ValueError as exc:
            return ToolResult(False, str(exc), error="TAB_AUTHORIZATION_FAILED")
        if bound != {
            "session_id": session_id,
            "tab_id": tab_id,
            "destination": destination,
            **kwargs,
        }:
            return ToolResult(False, "Managed tab navigation authorization changed.", error="TAB_CHANGED")
        navigate = getattr(self.provider, "navigate_tab", None)
        if not callable(navigate):
            return ToolResult(False, "Managed tab navigation is unavailable.", error="PROVIDER_UNAVAILABLE")
        result = navigate(session_id, tab_id, destination)
        if not isinstance(result, ComputerControlResult) or not result.success:
            error = result.error if isinstance(result, ComputerControlResult) else None
            return ToolResult(
                False,
                error.message if error else "Managed tab navigation failed.",
                error=(error.code if error else "TAB_NAVIGATION_FAILED").upper(),
            )
        return ToolResult(
            True,
            "Managed browser tab navigated to the approved destination.",
            data={"browser_tab_navigation": result.data},
        )
