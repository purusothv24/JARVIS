from __future__ import annotations

import re
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import urljoin

from app.config.settings import Settings, get_settings
from app.core.permissions import PermissionLevel
from app.core.tooling import BaseTool, ToolResult
from app.tool_execution_context import is_task_executor_invocation

from .browser_navigation import validate_browser_url
from .models import ComputerControlError, ComputerControlResult


_STATUS_REQUEST = re.compile(
    r"^(?:what (?:website|webpage|page) is (?:open|active)|"
    r"has the webpage loaded|show me (?:my )?(?:jarvis )?browser tabs|"
    r"show (?:me )?(?:my )?(?:jarvis )?browser tabs|"
    r"what is the title of (?:this|the) (?:webpage|page)|"
    r"is (?:the )?(?:browser session|jarvis browser) active)[.!?]*$",
    re.IGNORECASE,
)
_CREATE_REQUEST = re.compile(
    r"^(?:please\s+)?(?:(?:create|open)\s+(?:a\s+)?(?:managed\s+)?(?:jarvis\s+)?browser\s+session"
    r"(?:\s+(?:at|to|for)\s+(?P<url1>.+))?|"
    r"open\s+(?P<open_target>.+?)\s+in\s+(?:a\s+)?(?:managed\s+)?(?:jarvis\s+)?browser"
    r"|navigate\s+to\s+(?P<nav_url>.+))[.!?]*$",
    re.IGNORECASE,
)
_CLOSE_REQUEST = re.compile(
    r"^(?:please\s+)?close\s+(?:the\s+)?(?:jarvis\s+)?(?:managed\s+)?browser\s+session[.!?]*$",
    re.IGNORECASE,
)
_INSPECTION_REQUEST = re.compile(
    r"^(?:please\s+)?(?:read(?:\s+this)?\s+(?:webpage|page|website)"
    r"|what is on this page"
    r"|show me (?:the )?links (?:on this website|on this page)"
    r"|list (?:the )?headings (?:on this page|here)"
    r"|find (?:the )(.+?) link (?:on this page|on this website))[.!?]*$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ManagedBrowserTab:
    tab_id: str
    requested_url: str
    observed_url: str
    title: str
    loading_status: str


@dataclass(frozen=True, slots=True)
class ManagedBrowserSession:
    session_id: str
    tabs: tuple[ManagedBrowserTab, ...]
    active: bool
    provider: str
    simulated: bool


@dataclass(frozen=True, slots=True)
class BrowserSessionRequest:
    recognized: bool
    operation: Optional[str] = None
    url: Optional[str] = None
    error: Optional[str] = None


@dataclass(frozen=True, slots=True)
class BrowserPageInspection:
    title: str
    url: str
    text: str
    headings: tuple[str, ...]
    links: tuple[tuple[str, str], ...]
    truncated: bool
    content_available: bool


def parse_browser_session_request(text: str) -> BrowserSessionRequest:
    if not isinstance(text, str):
        return BrowserSessionRequest(False)
    normalized = " ".join(text.strip().split())
    if _STATUS_REQUEST.fullmatch(normalized):
        lowered = normalized.casefold()
        if "title" in lowered:
            operation = "title"
        elif "tabs" in lowered:
            operation = "tabs"
        elif "loaded" in lowered:
            operation = "load_status"
        elif "active" in lowered:
            operation = "active"
        else:
            operation = "state"
        return BrowserSessionRequest(True, operation=operation)
    if _CLOSE_REQUEST.fullmatch(normalized):
        return BrowserSessionRequest(True, operation="close")
    inspection = _INSPECTION_REQUEST.fullmatch(normalized)
    if inspection is not None:
        lowered = normalized.casefold()
        operation = "find_link" if "find " in lowered and " link " in lowered else (
            "links" if "links" in lowered else "headings" if "headings" in lowered else "read"
        )
        return BrowserSessionRequest(True, operation=f"inspect_{operation}")
    create = _CREATE_REQUEST.fullmatch(normalized)
    if create is not None:
        raw_url = (
            create.group("url1")
            or create.group("open_target")
            or create.group("nav_url")
        )
        if raw_url is not None:
            raw_url = raw_url.strip().rstrip(".!?")
            if (
                "://" not in raw_url
                and "/" not in raw_url
                and "." not in raw_url
                and raw_url
            ):
                raw_url = f"{raw_url}.com"
            if "://" not in raw_url:
                raw_url = f"https://{raw_url}"
            try:
                raw_url = validate_browser_url(raw_url)
            except ValueError as exc:
                return BrowserSessionRequest(True, operation="create", error=str(exc))
        return BrowserSessionRequest(True, operation="create", url=raw_url)
    return BrowserSessionRequest(False)


class ManagedBrowserSessionProvider:
    name = "managed_provider"
    simulated = False
    available = True

    def create(self, url: Optional[str]) -> ComputerControlResult:
        raise NotImplementedError

    def inspect(self) -> ComputerControlResult:
        raise NotImplementedError

    def close(self, session_id: str) -> ComputerControlResult:
        raise NotImplementedError

    def _invalidate_form_drafts(
        self,
        session_id: str,
        tab_id: Optional[str] = None,
        page_identity: Optional[str] = None,
    ) -> None:
        registry = getattr(self, "_form_draft_registry", None)
        if registry is not None:
            registry.invalidate_source(
                session_id=session_id,
                tab_id=tab_id,
                page_identity=page_identity,
            )
        field_registry = getattr(self, "_form_field_registry", None)
        if field_registry is not None:
            field_registry.invalidate_source(
                session_id=session_id,
                tab_id=tab_id,
                page_identity=page_identity,
            )

    def inspect_page(self, session_id: str, tab_id: Optional[str] = None) -> ComputerControlResult:
        return _session_failure("page_inspection_unavailable", "Page inspection is unavailable.")

    def navigate_tab(
        self,
        session_id: str,
        tab_id: str,
        url: str,
    ) -> ComputerControlResult:
        return _session_failure("tab_navigation_unavailable", "Managed tab navigation is unavailable.")


class RealManagedBrowserSessionProvider(ManagedBrowserSessionProvider):
    name = "real"
    simulated = False

    def __init__(
        self,
        *,
        sync_playwright_factory: Any = None,
        timeout_seconds: float = 30.0,
        max_sessions: int = 5,
        settings: Optional[Settings] = None,
    ) -> None:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not 0 < timeout_seconds <= 300
        ):
            raise ValueError("Managed-browser timeout is invalid.")
        if (
            isinstance(max_sessions, bool)
            or not isinstance(max_sessions, int)
            or not 1 <= max_sessions <= 20
        ):
            raise ValueError("Managed-browser session limit is invalid.")
        self._sync_playwright_factory = sync_playwright_factory
        self.timeout_seconds = float(timeout_seconds)
        self.max_sessions = max_sessions
        self.settings = settings or get_settings()
        self.available = True
        self._lock = threading.Lock()
        self._playwright: Any = None
        self._browser: Any = None
        self._sessions: dict[str, dict[str, Any]] = {}

    def _start(self) -> Optional[str]:
        if self._browser is not None:
            return None
        try:
            if self._sync_playwright_factory is not None:
                sync_playwright = self._sync_playwright_factory
            else:
                from playwright.sync_api import sync_playwright

                sync_playwright = sync_playwright
            self._playwright = sync_playwright().start()
            self._browser = self._playwright.chromium.launch(headless=True)
        except ImportError:
            self.available = False
            return "playwright_dependency_missing"
        except Exception as exc:
            self.available = False
            message = str(exc).casefold()
            if "executable" in message or "browser" in message:
                return "browser_binary_missing"
            return "browser_provider_initialization_failed"
        return None

    def create(self, url: Optional[str]) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _session_failure("task_executor_required", "Managed browser sessions require TaskExecutor.")
        if url is not None:
            try:
                validate_browser_url(url)
            except ValueError as exc:
                return _session_failure("invalid_url", str(exc))
        if len(self._sessions) >= self.max_sessions:
            return _session_failure("session_limit_reached", "Managed browser-session limit reached.")
        error = self._start()
        if error is not None:
            return _session_failure(error, "The real managed-browser provider is unavailable.")
        try:
            context = self._browser.new_context(
                accept_downloads=False,
                permissions=[],
            )
            page = context.new_page()
            loading_status = "idle"
            observed_url = url or ""
            title = ""
            if url is not None:
                response = page.goto(
                    url,
                    wait_until="domcontentloaded",
                    timeout=int(self.timeout_seconds * 1000),
                )
                final_url = page.url
                validate_browser_url(final_url)
                observed_url = final_url
                title = page.title()
                loading_status = "loaded" if response is not None else "unknown"
            session_id = f"jarvis-real-{uuid.uuid4().hex[:12]}"
            tab = {
                "tab_id": f"{session_id}-tab-1",
                "requested_url": url or "",
                "observed_url": observed_url,
                "title": title,
                "loading_status": loading_status,
            }
            self._sessions[session_id] = {
                "browser_context": context,
                "pages": {tab["tab_id"]: page},
                "tabs": tab,
                "tab_records": {tab["tab_id"]: tab},
            }
        except Exception as exc:
            if "timeout" in str(exc).casefold():
                return _session_failure("navigation_timeout", "Managed browser navigation timed out.")
            if isinstance(exc, ValueError):
                return _session_failure("redirect_restricted", "The navigation redirect is prohibited.")
            message = str(exc).casefold()
            if "redirect" in message or "unsupported" in message or "invalid" in message:
                return _session_failure("redirect_restricted", "The navigation redirect is prohibited.")
            return _session_failure("browser_provider_error", "The real managed-browser provider failed.")
        return ComputerControlResult(True, "create_managed_browser_session", data={
            "session_id": session_id,
            "tabs": [tab],
            "active": True,
            "provider": self.name,
            "simulated": False,
        })

    def navigate(self, session_id: str, url: str) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _session_failure("task_executor_required", "Managed browser navigation requires TaskExecutor.")
        try:
            validate_browser_url(url)
        except ValueError as exc:
            return _session_failure("invalid_url", str(exc))
        session = self._sessions.get(session_id)
        if session is None:
            return _session_failure("session_not_found", "Managed browser session was not found.")
        tab = session["tabs"]
        self._invalidate_form_drafts(
            session_id,
            tab.get("tab_id"),
            tab.get("observed_url"),
        )
        page = session["pages"][tab["tab_id"]]
        try:
            response = page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=int(self.timeout_seconds * 1000),
            )
            final_url = page.url
            validate_browser_url(final_url)
            tab.update({
                "requested_url": url,
                "observed_url": final_url,
                "title": page.title(),
                "loading_status": "loaded" if response is not None else "unknown",
            })
        except Exception as exc:
            if "timeout" in str(exc).casefold():
                tab["loading_status"] = "timeout"
                return _session_failure("navigation_timeout", "Managed browser navigation timed out.")
            if isinstance(exc, ValueError):
                tab["loading_status"] = "redirect_restricted"
                return _session_failure("redirect_restricted", "The navigation redirect is prohibited.")
            return _session_failure("browser_provider_error", "The real managed-browser provider failed.")
        return ComputerControlResult(True, "navigate_managed_browser", data={"session_id": session_id, "tab": tab})

    def navigate_tab(
        self,
        session_id: str,
        tab_id: str,
        url: str,
    ) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _session_failure("task_executor_required", "Managed tab navigation requires TaskExecutor.")
        if not self.available or self._browser is None:
            return _session_failure("provider_unavailable", "Managed browser provider is unavailable.")
        try:
            validate_browser_url(url)
        except ValueError as exc:
            return _session_failure("invalid_url", str(exc))
        session = self._sessions.get(session_id)
        if session is None:
            return _session_failure("session_not_found", "Managed browser session was not found.")
        tab = session.get("tab_records", {}).get(tab_id)
        page = session.get("pages", {}).get(tab_id)
        if not isinstance(tab, dict) or page is None:
            return _session_failure("tab_not_found", "The managed browser tab was not found.")
        if callable(getattr(page, "is_closed", None)) and page.is_closed():
            return _session_failure("tab_closed", "The managed browser tab is closed.")
        self._invalidate_form_drafts(session_id, tab_id, tab.get("observed_url"))
        try:
            response = page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=int(self.timeout_seconds * 1000),
            )
            final_url = page.url
            validate_browser_url(final_url)
            tab.update({
                "requested_url": url,
                "observed_url": final_url,
                "title": page.title(),
                "loading_status": "loaded" if response is not None else "unknown",
            })
        except Exception as exc:
            if "timeout" in str(exc).casefold():
                tab["loading_status"] = "timeout"
                return _session_failure("navigation_timeout", "Managed tab navigation timed out.")
            if isinstance(exc, ValueError):
                tab["loading_status"] = "redirect_restricted"
                return _session_failure("redirect_restricted", "The navigation redirect is prohibited.")
            return _session_failure("browser_provider_error", "Managed tab navigation failed.")
        session["tabs"] = tab
        session.setdefault("tab_records", {})[tab_id] = tab
        return ComputerControlResult(
            True,
            "navigate_managed_browser_tab",
            data={"session_id": session_id, "tab": dict(tab)},
        )

    def back(self, session_id: str) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _session_failure("task_executor_required", "Managed browser back navigation requires TaskExecutor.")
        session = self._sessions.get(session_id)
        if session is None:
            return _session_failure("session_not_found", "Managed browser session was not found.")
        tab = session["tabs"]
        self._invalidate_form_drafts(
            session_id,
            tab.get("tab_id"),
            tab.get("observed_url"),
        )
        page = session["pages"][tab["tab_id"]]
        try:
            response = page.go_back(timeout=int(self.timeout_seconds * 1000))
            final_url = page.url
            validate_browser_url(final_url)
            tab.update({
                "observed_url": final_url,
                "title": page.title(),
                "loading_status": "loaded" if response is not None else "unknown",
            })
        except Exception as exc:
            if "timeout" in str(exc).casefold():
                return _session_failure("navigation_timeout", "Managed browser back navigation timed out.")
            if isinstance(exc, ValueError):
                return _session_failure("redirect_restricted", "The navigation redirect is prohibited.")
            return _session_failure("browser_provider_error", "Managed browser back navigation failed.")
        return ComputerControlResult(True, "back_managed_browser", data={"session_id": session_id, "tab": tab})

    def inspect(self) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _session_failure("task_executor_required", "Managed browser inspection requires TaskExecutor.")
        sessions = []
        for session_id, session in self._sessions.items():
            tab = session["tabs"]
            page = session["pages"][tab["tab_id"]]
            try:
                tab["observed_url"] = page.url
                tab["title"] = page.title()
            except Exception:
                tab["loading_status"] = "unknown"
            sessions.append({
                "session_id": session_id,
                "tabs": [tab],
                "active": True,
                "provider": self.name,
                "simulated": False,
            })
        return ComputerControlResult(True, "inspect_managed_browser_sessions", data={
            "sessions": sessions,
            "provider_available": self.available,
        })

    def inspect_page(self, session_id: str, tab_id: Optional[str] = None) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _session_failure("task_executor_required", "Managed webpage inspection requires TaskExecutor.")
        session = self._sessions.get(session_id)
        if session is None:
            return _session_failure("session_not_found", "Managed browser session was not found.")
        selected = session.get("tabs", {})
        tab_id = tab_id or selected.get("tab_id")
        tab = session.get("tab_records", {}).get(tab_id)
        page = session.get("pages", {}).get(tab_id)
        if not isinstance(tab, dict) or page is None:
            return _session_failure("tab_not_found", "The managed browser tab was not found.")
        if callable(getattr(page, "is_closed", None)) and page.is_closed():
            return _session_failure("tab_closed", "The managed browser tab is closed.")
        try:
            page.wait_for_load_state(
                "domcontentloaded",
                timeout=int(getattr(self, "timeout_seconds", 30) * 1000),
            )
            url = page.url
            validate_browser_url(url)
            title = page.title()
            main = page.locator("main, article, [role=main]").first
            text = (
                main.inner_text(timeout=int(getattr(self, "timeout_seconds", 30) * 1000))
                if main.count() > 0
                else page.locator("body").inner_text(
                    timeout=int(getattr(self, "timeout_seconds", 30) * 1000)
                )
            )
            heading_locator = page.locator("h1, h2, h3, h4, h5, h6")
            headings = []
            for index in range(min(heading_locator.count(), 500)):
                headings.append(heading_locator.nth(index).inner_text(
                    timeout=int(getattr(self, "timeout_seconds", 30) * 1000)
                ))
            link_locator = page.locator("a[href]")
            links = []
            for index in range(min(link_locator.count(), 500)):
                link = link_locator.nth(index)
                href = link.get_attribute("href")
                if not isinstance(href, str) or not href:
                    continue
                absolute = urljoin(url, href)
                try:
                    absolute = validate_browser_url(absolute)
                except ValueError:
                    continue
                label = link.inner_text(timeout=int(getattr(self, "timeout_seconds", 30) * 1000)).strip()
                links.append((label or absolute, absolute))
        except Exception as exc:
            if "timeout" in str(exc).casefold():
                return _session_failure("inspection_timeout", "Managed webpage inspection timed out.")
            return _session_failure("page_inspection_failed", "Managed webpage inspection failed.")
        settings = self.settings
        text_limit = settings.computer_browser_inspection_max_text_length
        heading_limit = settings.computer_browser_inspection_max_headings
        link_limit = settings.computer_browser_inspection_max_links
        truncated = (
            len(text) > text_limit
            or len(headings) > heading_limit
            or len(links) > link_limit
        )
        text = text[:text_limit]
        headings = headings[:heading_limit]
        links = links[:link_limit]
        inspection = {
            "session_id": session_id,
            "tab_id": tab_id,
            "title": title,
            "url": url,
            "text": text,
            "headings": headings,
            "links": [{"label": label, "url": destination} for label, destination in links],
            "truncated": truncated,
            "content_available": bool(text or headings or links),
        }
        tab.update({"observed_url": url, "title": title})
        session["tab_records"][tab_id] = tab
        if session.get("tabs", {}).get("tab_id") == tab_id:
            session["tabs"] = tab
        return ComputerControlResult(True, "inspect_managed_browser_page", data=inspection)

    def inspect_form(self, session_id: str) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _session_failure("task_executor_required", "Managed form inspection requires TaskExecutor.")
        session = self._sessions.get(session_id)
        if session is None:
            return _session_failure("session_not_found", "Managed browser session was not found.")
        tab = session["tabs"]
        page = session["pages"][tab["tab_id"]]
        sensitive = re.compile(r"password|passwd|payment|card number|cvv|cvc|secret|token|authentication", re.I)
        fields = []
        try:
            for selector, kind in (
                ("button:not([type=hidden])", "button"),
                ("input:not([type=hidden]):not([type=password])", "input"),
                ("textarea", "textarea"),
                ("select", "select"),
            ):
                locator = page.locator(selector)
                for index in range(min(locator.count(), 100)):
                    element = locator.nth(index)
                    try:
                        if not element.is_visible():
                            continue
                    except Exception:
                        continue
                    input_type = element.get_attribute("type") or kind
                    field_name = element.get_attribute("name") or ""
                    element_id = element.get_attribute("id") or ""
                    if sensitive.search(f"{input_type} {field_name} {element_id}"):
                        continue
                    label = element.get_attribute("aria-label") or ""
                    association_uncertain = not bool(label)
                    if not label and element_id and '"' not in element_id and "'" not in element_id:
                        explicit = page.locator(f'label[for="{element_id}"]')
                        if explicit.count():
                            label = explicit.first.inner_text(timeout=1000)
                            association_uncertain = False
                    if not label:
                        labelled_by = element.get_attribute("aria-labelledby") or ""
                        for referenced_id in labelled_by.split():
                            if referenced_id and '"' not in referenced_id and "'" not in referenced_id:
                                reference = page.locator(f'[id="{referenced_id}"]')
                                if reference.count():
                                    label = reference.first.inner_text(timeout=1000)
                                    association_uncertain = False
                                    break
                    if not label:
                        try:
                            label = element.inner_text(timeout=1000)
                        except Exception:
                            label = element.get_attribute("placeholder") or ""
                    if not label:
                        association_uncertain = True
                    required = element.get_attribute("required") is not None
                    disabled = element.is_disabled() or element.get_attribute("disabled") is not None
                    readonly = element.get_attribute("readonly") is not None
                    constraints = []
                    for attribute in ("min", "max", "pattern", "minlength", "maxlength"):
                        value = element.get_attribute(attribute)
                        if value:
                            constraints.append(f"{attribute}={value}")
                    options = []
                    if kind == "select":
                        options_locator = element.locator("option")
                        for option_index in range(min(options_locator.count(), 100)):
                            option = options_locator.nth(option_index)
                            option_label = option.inner_text(timeout=1000)
                            option_value = option.get_attribute("value")
                            if option_label or option_value:
                                options.append(option_value or option_label)
                    fields.append({
                        "field_id": f"{kind}-{index}",
                        "kind": kind,
                        "input_type": input_type,
                        "label": str(label).strip()[:200],
                        "association_uncertain": association_uncertain,
                        "required": required,
                        "disabled": disabled,
                        "readonly": readonly,
                        "constraints": constraints,
                        "options": options,
                        "group": (
                            element.get_attribute("name")
                            if input_type in {"radio", "checkbox"}
                            else None
                        ),
                    })
        except Exception:
            return _session_failure("form_inspection_failed", "Managed form inspection failed.")
        return ComputerControlResult(True, "inspect_managed_browser_form", data={
            "session_id": session_id,
            "tab_id": tab["tab_id"],
            "page_identity": tab.get("observed_url") or tab.get("requested_url") or "",
            "form_identity": f"{tab.get('observed_url') or tab.get('requested_url') or ''}#form-1",
            "fields": fields,
            "content_available": bool(fields),
        })

    def manage_tabs(self, session_id: str, operation: str, reference: Optional[str] = None) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _session_failure("task_executor_required", "Managed tab operations require TaskExecutor.")
        session = self._sessions.get(session_id)
        if session is None:
            return _session_failure("session_not_found", "Managed browser session was not found.")
        tab = session["tabs"]
        if operation != "list":
            self._invalidate_form_drafts(
                session_id,
                tab.get("tab_id"),
                tab.get("observed_url"),
            )
        tab_id = tab["tab_id"]
        pages = session["pages"]
        try:
            if operation == "create":
                page = session["browser_context"].new_page()
                tab_id = f"{session_id}-tab-{len(pages)+1}"
                session["tabs"] = {"tab_id": tab_id, "requested_url": "", "observed_url": "", "title": "", "loading_status": "idle"}
                pages[tab_id] = page
                session.setdefault("tab_records", {})[tab_id] = session["tabs"]
            elif operation == "list":
                pass
            elif operation == "switch":
                candidates = list(pages)
                ordinal = {"first":1,"second":2,"third":3,"fourth":4,"fifth":5}.get((reference or "").casefold())
                target = candidates[ordinal-1] if ordinal is not None and ordinal <= len(candidates) else (reference if reference in candidates else None)
                if target is None:
                    return _session_failure("missing_tab", "Managed tab was not found.")
                tab_id = target
            elif operation == "refresh":
                pages[tab_id].reload(timeout=int(self.timeout_seconds*1000))
            elif operation == "forward":
                pages[tab_id].go_forward(timeout=int(self.timeout_seconds*1000))
            elif operation == "back":
                pages[tab_id].go_back(timeout=int(self.timeout_seconds*1000))
            elif operation == "close":
                if len(pages) <= 1:
                    return _session_failure("last_tab", "The last managed tab cannot be closed.")
                pages[tab_id].close()
                pages.pop(tab_id)
                session.setdefault("tab_records", {}).pop(tab_id, None)
                tab_id = next(iter(pages))
            else:
                return _session_failure("unsupported_tab_operation", "Managed tab operation is unsupported.")
        except Exception as exc:
            if "timeout" in str(exc).casefold():
                return _session_failure("tab_operation_timeout", "Managed tab operation timed out.")
            return _session_failure("tab_operation_failed", "Managed tab operation failed.")
        if tab_id in pages:
            page = pages[tab_id]
            selected_tab = session.setdefault("tab_records", {}).setdefault(
                tab_id,
                {"tab_id": tab_id, "requested_url": "", "observed_url": "", "title": ""},
            )
            selected_tab["tab_id"] = tab_id
            selected_tab["observed_url"] = page.url
            try:
                selected_tab["title"] = page.title()
            except Exception:
                pass
            session["tabs"] = selected_tab
        tabs = []
        for current_id, page in pages.items():
            tab_record = session.setdefault("tab_records", {}).setdefault(
                current_id,
                {"tab_id": current_id, "requested_url": "", "observed_url": "", "title": ""},
            )
            tab_record["observed_url"] = page.url
            try:
                tab_record["title"] = page.title()
            except Exception:
                pass
            tabs.append(dict(tab_record))
        return ComputerControlResult(True, "manage_managed_browser_tabs", data={"session_id": session_id, "tabs": tabs, "selected_tab_id": tab_id, "operation": operation, "simulated": False})

    def close(self, session_id: str) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _session_failure("task_executor_required", "Managed browser cleanup requires TaskExecutor.")
        session = self._sessions.pop(session_id, None)
        if session is None:
            return _session_failure("session_not_found", "Managed browser session was not found.")
        tab = session["tabs"]
        self._invalidate_form_drafts(
            session_id,
            tab.get("tab_id"),
            tab.get("observed_url"),
        )
        try:
            session["browser_context"].close()
        except Exception:
            pass
        if not self._sessions and self._browser is not None:
            try:
                self._browser.close()
            except Exception:
                pass
            self._browser = None
            if self._playwright is not None:
                try:
                    self._playwright.stop()
                except Exception:
                    pass
                self._playwright = None
        return ComputerControlResult(True, "close_managed_browser_session", data={"session_id": session_id, "closed": True})


class MockManagedBrowserSessionProvider(ManagedBrowserSessionProvider):
    name = "mock"
    simulated = True

    def __init__(self, *, settings: Optional[Settings] = None) -> None:
        self.sessions: dict[str, ManagedBrowserSession] = {}
        self.histories: dict[str, Any] = {}
        self.selected_tab_ids: dict[str, str] = {}
        self.available = True
        self.settings = settings or get_settings()

    def create(self, url: Optional[str]) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _session_failure("task_executor_required", "Managed browser sessions require TaskExecutor.")
        if not self.available:
            return _session_failure("provider_unavailable", "Mock managed-browser provider is unavailable.")
        if url is not None:
            try:
                validate_browser_url(url)
            except ValueError as exc:
                return _session_failure("invalid_url", str(exc))
        session_id = f"jarvis-session-{len(self.sessions) + 1}"
        tab = ManagedBrowserTab(
            tab_id=f"{session_id}-tab-1",
            requested_url=url or "",
            observed_url=url or "",
            title="JARVIS isolated session" if url else "",
            loading_status="loaded" if url else "idle",
        )
        session = ManagedBrowserSession(session_id, (tab,), True, self.name, True)
        self.sessions[session_id] = session
        self.selected_tab_ids[session_id] = tab.tab_id
        from .browser_tabs import MockManagedTabHistory
        history = MockManagedTabHistory()
        if url:
            history.navigate(url)
        self.histories[tab.tab_id] = history
        return ComputerControlResult(True, "create_managed_browser_session", data={
            "session_id": session_id,
            "tabs": [asdict(tab)],
            "active": True,
            "provider": self.name,
            "simulated": True,
        })

    def inspect(self) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _session_failure("task_executor_required", "Managed browser inspection requires TaskExecutor.")
        sessions = [session for session in self.sessions.values() if session.active]
        return ComputerControlResult(True, "inspect_managed_browser_sessions", data={
            "sessions": [
                {
                    "session_id": session.session_id,
                    "tabs": [asdict(tab) for tab in session.tabs],
                    "active": session.active,
                    "provider": session.provider,
                    "simulated": session.simulated,
                }
                for session in sessions
            ],
            "provider_available": self.available,
        })

    def inspect_page(self, session_id: str, tab_id: Optional[str] = None) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _session_failure("task_executor_required", "Managed webpage inspection requires TaskExecutor.")
        session = self.sessions.get(session_id)
        if session is None:
            return _session_failure("session_not_found", "Managed browser session was not found.")
        requested_tab_id = tab_id or self.selected_tab_ids.get(session_id)
        tab = next(
            (item for item in session.tabs if item.tab_id == requested_tab_id),
            None,
        ) if requested_tab_id else (session.tabs[0] if session.tabs else None)
        if tab is None:
            return _session_failure("tab_not_found", "The managed browser tab was not found.")
        settings = self.settings
        inspection = {
            "session_id": session_id,
            "tab_id": tab.tab_id,
            "title": tab.title,
            "url": tab.observed_url,
            "text": "This is mock isolated webpage content."[:settings.computer_browser_inspection_max_text_length],
            "headings": ["Mock heading"][:settings.computer_browser_inspection_max_headings],
            "links": [{"label": "Example", "url": "https://example.com"}][:settings.computer_browser_inspection_max_links],
            "truncated": False,
            "content_available": True,
        }
        return ComputerControlResult(True, "inspect_managed_browser_page", data=inspection)

    def close(self, session_id: str) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _session_failure("task_executor_required", "Managed browser cleanup requires TaskExecutor.")
        session = self.sessions.pop(session_id, None)
        if session is None:
            return _session_failure("session_not_found", "Managed browser session was not found.")
        for tab in session.tabs:
            self._invalidate_form_drafts(session_id, tab.tab_id, tab.observed_url)
        for tab in session.tabs:
            self.histories.pop(tab.tab_id, None)
        self.selected_tab_ids.pop(session_id, None)
        return ComputerControlResult(True, "close_managed_browser_session", data={"session_id": session_id, "closed": True})

    def navigate(self, session_id: str, url: str) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _session_failure("task_executor_required", "Managed browser navigation requires TaskExecutor.")
        session = self.sessions.get(session_id)
        if session is None:
            return _session_failure("session_not_found", "Managed browser session was not found.")
        try:
            validate_browser_url(url)
        except ValueError as exc:
            return _session_failure("invalid_url", str(exc))
        tab_id = self.selected_tab_ids.get(session_id, session.tabs[0].tab_id)
        tab = next((item for item in session.tabs if item.tab_id == tab_id), session.tabs[0])
        self._invalidate_form_drafts(session_id, tab.tab_id, tab.observed_url)
        updated = ManagedBrowserTab(tab.tab_id, url, url, tab.title, "loaded")
        tabs = tuple(updated if item.tab_id == tab.tab_id else item for item in session.tabs)
        self.sessions[session_id] = ManagedBrowserSession(
            session.session_id,
            tabs,
            session.active,
            session.provider,
            session.simulated,
        )
        self._invalidate_form_drafts(session_id, tab.tab_id, tab.observed_url)
        history = self.histories.get(tab.tab_id)
        if history is not None:
            history.navigate(url)
        return ComputerControlResult(True, "navigate_managed_browser", data={
            "session_id": session_id,
            "tab": asdict(updated),
            "simulated": True,
            "navigation_submitted": True,
            "page_loaded": True,
        })

    def navigate_tab(
        self,
        session_id: str,
        tab_id: str,
        url: str,
    ) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _session_failure("task_executor_required", "Managed tab navigation requires TaskExecutor.")
        if not self.available:
            return _session_failure("provider_unavailable", "Mock managed-browser provider is unavailable.")
        session = self.sessions.get(session_id)
        if session is None or not session.active:
            return _session_failure("session_not_found", "Managed browser session was not found.")
        try:
            validate_browser_url(url)
        except ValueError as exc:
            return _session_failure("invalid_url", str(exc))
        tab = next((item for item in session.tabs if item.tab_id == tab_id), None)
        if tab is None:
            return _session_failure("tab_not_found", "The managed browser tab was not found.")
        self._invalidate_form_drafts(session_id, tab.tab_id, tab.observed_url)
        updated = ManagedBrowserTab(tab.tab_id, url, url, self._mock_page_title(url), "loaded")
        updated_tabs = tuple(updated if item.tab_id == tab.tab_id else item for item in session.tabs)
        self.sessions[session_id] = ManagedBrowserSession(
            session.session_id,
            updated_tabs,
            session.active,
            session.provider,
            session.simulated,
        )
        self.selected_tab_ids[session_id] = tab_id
        history = self.histories.get(tab_id)
        if history is not None:
            history.navigate(url)
        return ComputerControlResult(
            True,
            "navigate_managed_browser_tab",
            data={"session_id": session_id, "tab": asdict(updated), "simulated": True},
        )

    @staticmethod
    def _mock_page_title(url: str) -> str:
        from urllib.parse import urlsplit

        hostname = urlsplit(url).hostname or "Managed page"
        return hostname.removeprefix("www.").split(".")[0].title()

    def back(self, session_id: str) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _session_failure("task_executor_required", "Managed browser back navigation requires TaskExecutor.")
        if session_id not in self.sessions:
            return _session_failure("session_not_found", "Managed browser session was not found.")
        session = self.sessions[session_id]
        tab_id = self.selected_tab_ids.get(session_id, session.tabs[0].tab_id)
        tab = next((item for item in session.tabs if item.tab_id == tab_id), session.tabs[0])
        history = self.histories.get(tab.tab_id)
        previous = history.back() if history is not None else None
        updated = ManagedBrowserTab(tab.tab_id, tab.requested_url, previous or tab.observed_url, tab.title, "loaded")
        if previous:
            tabs = tuple(updated if item.tab_id == tab.tab_id else item for item in session.tabs)
            self.sessions[session_id] = ManagedBrowserSession(
                session_id, tabs, True, self.name, True
            )
        return ComputerControlResult(True, "back_managed_browser", data={
            "session_id": session_id,
            "tab": asdict(updated),
            "simulated": True,
            "navigation_submitted": True,
            "page_loaded": True,
        })

    def manage_tabs(self, session_id: str, operation: str, reference: Optional[str] = None) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _session_failure("task_executor_required", "Managed tab operations require TaskExecutor.")
        session = self.sessions.get(session_id)
        if session is None:
            return _session_failure("session_not_found", "Managed browser session was not found.")
        tabs = list(session.tabs)
        if operation != "list":
            for tab in tabs:
                self._invalidate_form_drafts(session_id, tab.tab_id, tab.observed_url)
        selected = 0
        if operation == "create":
            tab_id = f"{session_id}-tab-{len(tabs) + 1}"
            tabs.append(ManagedBrowserTab(tab_id, "", "", "New managed tab", "idle"))
            selected = len(tabs) - 1
            from .browser_tabs import MockManagedTabHistory
            self.histories[tab_id] = MockManagedTabHistory()
            self.selected_tab_ids[session_id] = tab_id
        elif operation == "list":
            pass
        elif operation in {"switch", "switch_previous", "refresh", "forward", "back", "close"}:
            if operation == "switch_previous":
                selected = max(0, selected - 1)
            elif operation == "switch":
                ref = (reference or "").casefold()
                ordinals = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4}
                if ref in ordinals:
                    index = ordinals[ref]
                elif ref.isdigit():
                    index = int(ref) - 1
                else:
                    matches = [
                        i for i, tab in enumerate(tabs)
                        if ref and (ref in tab.title.casefold() or ref in tab.observed_url.casefold())
                    ]
                    if len(matches) != 1:
                        return _session_failure("ambiguous_tab", "Managed tab reference is ambiguous or unavailable.")
                    index = matches[0]
                if index < 0 or index >= len(tabs):
                    return _session_failure("missing_tab", "Managed tab was not found.")
                selected = index
            elif operation == "close":
                if len(tabs) == 1:
                    return _session_failure("last_tab", "The last managed tab cannot be closed.")
                ref = (reference or "").casefold()
                if ref not in {"", "current"}:
                    ordinals = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4}
                    index = ordinals.get(ref, int(ref)-1 if ref.isdigit() else -1)
                    if index < 0 or index >= len(tabs):
                        return _session_failure("missing_tab", "Managed tab was not found.")
                    tabs.pop(index)
                else:
                    tabs.pop(selected)
                if tabs and operation == "close" and selected < len(tabs):
                    removed_tab_id = session.tabs[selected].tab_id if selected < len(session.tabs) else None
                    if removed_tab_id:
                        self.histories.pop(removed_tab_id, None)
                        if self.selected_tab_ids.get(session_id) == removed_tab_id:
                            self.selected_tab_ids[session_id] = tabs[0].tab_id if tabs else ""
        else:
            return _session_failure("unsupported_tab_operation", "Managed tab operation is unsupported.")
        if operation in {"back", "forward"}:
            history = self.histories.get(tabs[min(selected, len(tabs)-1)].tab_id)
            target = history.back() if operation == "back" and history else None
            if operation == "forward" and history:
                target = history.forward()
            if target:
                index = min(selected, len(tabs)-1)
                tab = tabs[index]
                tabs[index] = ManagedBrowserTab(tab.tab_id, target, target, tab.title, "loaded")
        if operation == "switch" or operation == "create":
            self.selected_tab_ids[session_id] = tabs[min(selected, len(tabs)-1)].tab_id
        self.sessions[session_id] = ManagedBrowserSession(session_id, tuple(tabs), session.active, session.provider, session.simulated)
        return ComputerControlResult(True, "manage_managed_browser_tabs", data={
            "session_id": session_id,
            "tabs": [asdict(tab) for tab in tabs],
            "selected_tab_id": tabs[min(selected, len(tabs)-1)].tab_id,
            "operation": operation,
            "simulated": True,
        })

    def inspect_form(self, session_id: str) -> ComputerControlResult:
        if session_id not in self.sessions:
            return _session_failure("session_not_found", "Managed browser session was not found.")
        session = self.sessions[session_id]
        tab = session.tabs[0]
        page_identity = tab.observed_url
        form_identity = f"{page_identity}#form-1"
        return ComputerControlResult(True, "inspect_managed_browser_form", data={
            "session_id": session_id,
            "tab_id": tab.tab_id,
            "page_identity": page_identity,
            "form_identity": form_identity,
            "fields": [
                {
                    "field_id": "input-0",
                    "kind": "input",
                    "input_type": "search",
                    "label": "Name",
                    "association_uncertain": False,
                    "required": True,
                    "disabled": False,
                    "readonly": False,
                    "constraints": [],
                    "options": [],
                    "group": None,
                },
                {
                    "field_id": "checkbox-0",
                    "kind": "input",
                    "input_type": "checkbox",
                    "label": "Subscribe",
                    "association_uncertain": False,
                    "required": False,
                    "disabled": False,
                    "readonly": False,
                    "constraints": [],
                    "options": ["on"],
                    "group": "preferences",
                },
                {
                    "field_id": "select-0",
                    "kind": "select",
                    "input_type": "select",
                    "label": "Category",
                    "association_uncertain": False,
                    "required": True,
                    "disabled": False,
                    "readonly": False,
                    "constraints": [],
                    "options": ["general", "support"],
                    "group": None,
                },
            ],
            "content_available": True,
        })


class UnavailableManagedBrowserSessionProvider(ManagedBrowserSessionProvider):
    name = "unavailable"
    available = False

    def __init__(self, reason: str = "provider_unavailable") -> None:
        self.reason = reason

    def create(self, url: Optional[str]) -> ComputerControlResult:
        return _session_failure(self.reason, "Managed browser-session provider is unavailable.")

    def inspect(self) -> ComputerControlResult:
        return _session_failure(self.reason, "Managed browser-session provider is unavailable.")

    def close(self, session_id: str) -> ComputerControlResult:
        return _session_failure(self.reason, "Managed browser-session provider is unavailable.")


class ManagedBrowserSessionRegistry:
    def __init__(self, max_sessions: int = 5) -> None:
        if isinstance(max_sessions, bool) or not isinstance(max_sessions, int) or not 1 <= max_sessions <= 20:
            raise ValueError("Managed-browser session limit is invalid.")
        self.max_sessions = max_sessions
        self._lock = threading.Lock()
        self._sessions: dict[str, ManagedBrowserSession] = {}
        self._order: list[str] = []

    def record(self, session: ManagedBrowserSession) -> None:
        with self._lock:
            if session.session_id in self._sessions:
                raise ValueError("Managed-browser session ID is already registered.")
            self._sessions[session.session_id] = session
            self._order.append(session.session_id)
            while len(self._order) > self.max_sessions:
                expired = self._order.pop(0)
                self._sessions.pop(expired, None)

    def list(self) -> tuple[ManagedBrowserSession, ...]:
        with self._lock:
            return tuple(
                self._sessions[session_id]
                for session_id in self._order
                if session_id in self._sessions
            )

    def close(self, session_id: str) -> bool:
        with self._lock:
            if session_id not in self._sessions:
                return False
            del self._sessions[session_id]
            if session_id in self._order:
                self._order.remove(session_id)
            return True


class ManagedBrowserSessionInspectionTool(BaseTool):
    surface_task_result_data = True

    def __init__(self, provider: ManagedBrowserSessionProvider, *, settings: Optional[Settings] = None) -> None:
        super().__init__("computer_managed_browser_inspection", "Inspect JARVIS-managed browser sessions.")
        self.provider = provider
        self.settings = settings or get_settings()
        self.permission_level = PermissionLevel.READ_ONLY

    def execute(self, **kwargs: Any) -> ToolResult:
        if not is_task_executor_invocation():
            return ToolResult(False, "Managed browser inspection must use TaskExecutor.", error="TASK_EXECUTOR_REQUIRED")
        if kwargs:
            return ToolResult(False, "Managed browser inspection arguments are invalid.", error="INVALID_REQUEST")
        if not self.settings.computer_managed_browser_sessions_enabled:
            return ToolResult(False, "Managed browser sessions are disabled.", error="MANAGED_BROWSER_DISABLED")
        result = self.provider.inspect()
        if not isinstance(result, ComputerControlResult) or not result.success:
            error = result.error if isinstance(result, ComputerControlResult) else None
            return ToolResult(False, error.message if error else "Managed browser inspection failed.", error=(error.code if error else "INSPECTION_FAILED").upper())
        return ToolResult(True, "Managed browser-session status inspected.", data={"browser_session_inspection": result.data})


class ManagedBrowserPageInspectionTool(BaseTool):
    surface_task_result_data = True
    surface_task_result_message = True

    def __init__(
        self,
        provider: ManagedBrowserSessionProvider,
        *,
        settings: Optional[Settings] = None,
        link_registry: Any = None,
    ) -> None:
        super().__init__("computer_managed_browser_page_inspection", "Inspect visible content in JARVIS-managed browser sessions.")
        self.provider = provider
        self.settings = settings or get_settings()
        self.link_registry = link_registry
        self.parameters = {
            "session_id": "string",
            "tab_id": "string (optional)",
        }
        self.permission_level = PermissionLevel.READ_ONLY

    def execute(self, **kwargs: Any) -> ToolResult:
        if not is_task_executor_invocation():
            return ToolResult(False, "Managed webpage inspection must use TaskExecutor.", error="TASK_EXECUTOR_REQUIRED")
        if (
            set(kwargs) - {"session_id", "tab_id"}
            or not isinstance(kwargs.get("session_id"), str)
            or (
                "tab_id" in kwargs
                and (
                    not isinstance(kwargs.get("tab_id"), str)
                    or not kwargs["tab_id"]
                )
            )
        ):
            return ToolResult(False, "Managed webpage inspection arguments are invalid.", error="INVALID_REQUEST")
        if not self.settings.computer_managed_browser_sessions_enabled:
            return ToolResult(False, "Managed browser sessions are disabled.", error="MANAGED_BROWSER_DISABLED")
        if kwargs.get("tab_id") is None:
            result = self.provider.inspect_page(kwargs["session_id"])
        else:
            result = self.provider.inspect_page(kwargs["session_id"], kwargs["tab_id"])
        if not isinstance(result, ComputerControlResult) or not result.success:
            error = result.error if isinstance(result, ComputerControlResult) else None
            return ToolResult(False, error.message if error else "Managed webpage inspection failed.", error=(error.code if error else "INSPECTION_FAILED").upper())
        data = result.data if isinstance(result.data, dict) else {}
        if self.link_registry is not None:
            sessions = getattr(self.provider, "sessions", None) or getattr(self.provider, "_sessions", None)
            tab_id = data.get("tab_id") or kwargs.get("tab_id") or ""
            if isinstance(sessions, dict):
                session = sessions.get(kwargs["session_id"])
                if isinstance(session, ManagedBrowserSession):
                    if not tab_id:
                        tab_id = session.tabs[0].tab_id if session.tabs else ""
                elif isinstance(session, dict):
                    if not tab_id:
                        tab = session.get("tabs")
                        tab_id = tab.get("tab_id", "") if isinstance(tab, dict) else ""
            self.link_registry.register_page_links(
                session_id=kwargs["session_id"],
                tab_id=tab_id or f"{kwargs['session_id']}:tab-1",
                page_identity=str(data.get("url", "")),
                links=data.get("links", []) if isinstance(data.get("links"), list) else [],
            )
        headings = data.get("headings")
        links = data.get("links")
        message = (
            f"Extracted page {data.get('title') or data.get('url') or 'content'}; "
            f"{len(headings) if isinstance(headings, list) else 0} headings and "
            f"{len(links) if isinstance(links, list) else 0} validated links. "
            "This is extracted webpage content, not verified factual information."
        )
        if data.get("truncated"):
            message += " Content was truncated."
        return ToolResult(True, message, data={"browser_page_inspection": data})


class ManagedBrowserSessionCreateTool(BaseTool):
    surface_task_result_data = True
    _base_arguments = frozenset()
    _url_arguments = frozenset({"url"})
    _bound_arguments = frozenset({"url", "_session_config", "_provider_identity"})

    def __init__(self, provider: ManagedBrowserSessionProvider, *, settings: Optional[Settings] = None) -> None:
        super().__init__("computer_managed_browser_create", "Create an isolated JARVIS-managed browser session.")
        self.provider = provider
        self.settings = settings or get_settings()
        self.parameters = {"url": "string"}
        self.permission_level = PermissionLevel.HIGH_RISK if provider.name != "mock" else PermissionLevel.LOW_RISK

    def bind_confirmation_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if frozenset(arguments) not in {self._base_arguments, self._url_arguments, self._bound_arguments}:
            raise ValueError("Managed browser-session arguments are invalid.")
        url = arguments.get("url")
        if url is not None:
            try:
                url = validate_browser_url(url)
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
        if not self.settings.computer_managed_browser_sessions_enabled:
            raise ValueError("Managed browser sessions are disabled.")
        config = (
            self.settings.computer_managed_browser_sessions_enabled,
            self.settings.computer_managed_browser_sessions_provider,
            self.settings.computer_managed_browser_session_max_sessions,
            self.settings.computer_managed_browser_session_timeout_seconds,
            url,
        )
        bound = {
            "url": url,
            "_session_config": config,
            "_provider_identity": f"{self.provider.name}:{id(self.provider)}",
        }
        if any(arguments.get(key) != value for key, value in bound.items() if key in arguments):
            raise ValueError("Managed browser-session authorization changed.")
        return bound

    def confirmation_preview(self, arguments: dict[str, Any]) -> str:
        bound = self.bind_confirmation_arguments(arguments)
        destination = bound["url"] or "an empty managed browser session"
        return (
            f"JARVIS will create an isolated managed browser session and open "
            f"{destination}. No existing browser profile or authenticated session "
            "will be used. Downloads and unnecessary permissions are disabled. "
            "Do you approve?"
        )

    def execute(self, **kwargs: Any) -> ToolResult:
        if not is_task_executor_invocation():
            return ToolResult(False, "Managed browser-session creation must use TaskExecutor.", error="TASK_EXECUTOR_REQUIRED")
        if frozenset(kwargs) not in (self._base_arguments, self._url_arguments, self._bound_arguments):
            return ToolResult(False, "Managed browser-session arguments are invalid.", error="INVALID_REQUEST")
        if frozenset(kwargs) in (self._base_arguments, self._url_arguments):
            try:
                bound = self.bind_confirmation_arguments(dict(kwargs))
            except (TypeError, ValueError) as exc:
                return ToolResult(False, str(exc), error="INVALID_REQUEST")
        else:
            bound = kwargs
            try:
                rebound = self.bind_confirmation_arguments(dict(kwargs))
            except (TypeError, ValueError) as exc:
                return ToolResult(False, str(exc), error="INVALID_REQUEST")
            if rebound != bound:
                return ToolResult(False, "Managed browser-session authorization changed.", error="SESSION_CHANGED")
        url = bound.get("url")
        if not self.settings.computer_managed_browser_sessions_enabled:
            return ToolResult(False, "Managed browser sessions are disabled.", error="MANAGED_BROWSER_DISABLED")
        if url:
            try:
                url = validate_browser_url(url)
            except ValueError as exc:
                return ToolResult(False, str(exc), error="INVALID_URL")
        result = self.provider.create(url)
        if not isinstance(result, ComputerControlResult) or not result.success:
            error = result.error if isinstance(result, ComputerControlResult) else None
            return ToolResult(False, error.message if error else "Managed browser-session creation failed.", error=(error.code if error else "CREATE_FAILED").upper())
        return ToolResult(True, "JARVIS managed browser session created.", data={"browser_session_created": result.data})


class ManagedBrowserSessionCloseTool(BaseTool):
    surface_task_result_data = True

    def __init__(self, provider: ManagedBrowserSessionProvider, *, settings: Optional[Settings] = None) -> None:
        super().__init__("computer_managed_browser_close", "Close a JARVIS-managed browser session.")
        self.provider = provider
        self.settings = settings or get_settings()
        self.permission_level = PermissionLevel.HIGH_RISK if provider.name != "mock" else PermissionLevel.LOW_RISK

    def execute(self, **kwargs: Any) -> ToolResult:
        if not is_task_executor_invocation():
            return ToolResult(False, "Managed browser-session cleanup must use TaskExecutor.", error="TASK_EXECUTOR_REQUIRED")
        if kwargs:
            return ToolResult(False, "Managed browser-session close arguments are invalid.", error="INVALID_REQUEST")
        if not self.settings.computer_managed_browser_sessions_enabled:
            return ToolResult(False, "Managed browser sessions are disabled.", error="MANAGED_BROWSER_DISABLED")
        if not hasattr(self.provider, "_sessions"):
            return ToolResult(False, "Managed browser-session close is unavailable.", error="SESSION_CLOSE_UNAVAILABLE")
        sessions = getattr(self.provider, "_sessions")
        if not sessions:
            return ToolResult(False, "There is no managed browser session to close.", error="SESSION_NOT_FOUND")
        session_id = next(reversed(list(sessions)))
        result = self.provider.close(session_id)
        if not isinstance(result, ComputerControlResult) or not result.success:
            error = result.error if isinstance(result, ComputerControlResult) else None
            return ToolResult(False, error.message if error else "Managed browser-session close failed.", error=(error.code if error else "CLOSE_FAILED").upper())
        return ToolResult(True, "JARVIS managed browser session closed.", data={"browser_session_closed": result.data})


def create_managed_browser_session_provider(settings: Settings) -> ManagedBrowserSessionProvider:
    if not settings.computer_managed_browser_sessions_enabled:
        return UnavailableManagedBrowserSessionProvider("managed_browser_sessions_disabled")
    if settings.computer_managed_browser_sessions_provider == "mock":
        return MockManagedBrowserSessionProvider(settings=settings)
    if settings.computer_managed_browser_sessions_provider == "real":
        return RealManagedBrowserSessionProvider(
            timeout_seconds=settings.computer_managed_browser_session_timeout_seconds,
            max_sessions=settings.computer_managed_browser_session_max_sessions,
            settings=settings,
        )
    return UnavailableManagedBrowserSessionProvider("unsupported_provider")


def _session_failure(code: str, message: str) -> ComputerControlResult:
    return ComputerControlResult(
        success=False,
        operation="managed_browser_session",
        error=ComputerControlError(code, message),
    )
