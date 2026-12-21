from __future__ import annotations

import hashlib
import ipaddress
import json
import ntpath
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

from app.config.settings import Settings, get_settings
from app.core.permissions import PermissionLevel
from app.core.tooling import BaseTool, ToolResult
from app.research.page_models import parse_page_url
from app.research.source_registry import ResearchSourceRegistry
from app.tool_execution_context import is_task_executor_invocation

from .application_launch import (
    ApplicationRegistry,
    AuthorizedApplication,
    _validate_local_executable_path,
)
from .models import ComputerControlError, ComputerControlResult


_NAVIGATION_REQUEST = re.compile(
    r"^(?:please\s+)?(?:open|navigate\s+to|go\s+to|visit|browse)\s+(?P<body>.+?)[.!?]*$",
    re.IGNORECASE,
)
_BROWSER_SUFFIX = re.compile(
    r"^(?P<destination>.+?)\s+in\s+(?P<browser>my\s+browser|the\s+browser|browser|.+?)$",
    re.IGNORECASE,
)
_RESULT_REFERENCE = re.compile(
    r"^(?:the\s+)?(?:(?P<ordinal>first|second|third|1st|2nd|3rd|\d+)(?:st|nd|rd|th)?"
    r"\s+(?:search\s+)?result|(?:search\s+)?result\s+"
    r"(?P<number>\d+))$",
    re.IGNORECASE,
)
_HOST_LABEL = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\Z")
_ENCODED_CONTROL = re.compile(r"%(?:0[0-9a-f]|1[0-9a-f]|7f)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class BrowserNavigationRequest:
    recognized: bool
    application: Optional[AuthorizedApplication] = None
    url: Optional[str] = None
    source_kind: str = "user"
    error: Optional[str] = None


def validate_browser_url(value: str) -> str:
    if not isinstance(value, str) or _ENCODED_CONTROL.search(value):
        raise ValueError("Website URL contains unsupported control characters.")
    parsed = parse_page_url(value, allow_http=False)
    hostname = parsed.hostname
    if hostname is None:
        raise ValueError("Website URL is invalid.")
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        address = None
    if address is not None and not address.is_global:
        raise ValueError("Local and non-public IP destinations are blocked.")
    return value


def _normalize_destination(value: str) -> tuple[str, str]:
    destination = value.strip().rstrip(".,!?;:")
    if not destination:
        raise ValueError("Which website should I open?")
    if any(character.isspace() or ord(character) < 32 or ord(character) == 127 for character in destination):
        raise ValueError("Website URL is invalid.")
    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", destination):
        candidate = destination
    elif "://" in destination:
        candidate = destination
    elif "." in destination or "/" in destination:
        candidate = f"https://{destination}"
    elif _HOST_LABEL.fullmatch(destination) and destination.casefold() != "localhost":
        candidate = f"https://{destination}.com"
    else:
        raise ValueError("Website URL is invalid.")
    return validate_browser_url(candidate), "user"


def _resolve_destination(
    value: str,
    source_registry: Optional[ResearchSourceRegistry],
) -> tuple[Optional[str], str, Optional[str]]:
    target = value.strip().casefold()
    if target in {"this website", "this site", "that website", "that site"}:
        url = (
            source_registry.get_latest_page_url()
            if source_registry is not None
            else None
        )
        if url is None:
            return None, "research", "source_unavailable"
        try:
            return validate_browser_url(url), "research", None
        except ValueError:
            return None, "research", "invalid_url"

    match = _RESULT_REFERENCE.fullmatch(target)
    if match is not None:
        ordinal = match.group("ordinal")
        number = match.group("number")
        positions = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3}
        try:
            position = positions[ordinal] if ordinal is not None else int(number)
        except (KeyError, TypeError, ValueError):
            position = 0
        url = (
            source_registry.get_search_result_url(position)
            if source_registry is not None and position > 0
            else None
        )
        if url is None:
            return None, "research", "source_unavailable"
        try:
            return validate_browser_url(url), "research", None
        except ValueError:
            return None, "research", "invalid_url"

    try:
        url, source_kind = _normalize_destination(value)
    except ValueError:
        return None, "user", "invalid_url"
    return url, source_kind, None


def parse_browser_navigation_request(
    text: str,
    application_registry: ApplicationRegistry,
    source_registry: Optional[ResearchSourceRegistry],
    settings: Settings,
) -> BrowserNavigationRequest:
    if not isinstance(text, str):
        return BrowserNavigationRequest(False)
    normalized = " ".join(text.strip().split())
    match = _NAVIGATION_REQUEST.fullmatch(normalized)
    if match is None:
        return BrowserNavigationRequest(False)
    body = match.group("body").strip().rstrip(".!?")
    suffix = _BROWSER_SUFFIX.fullmatch(body)
    explicit_browser = suffix is not None
    destination = suffix.group("destination").strip() if suffix else body
    browser_reference = suffix.group("browser").strip() if suffix else None

    if not explicit_browser:
        if _RESULT_REFERENCE.fullmatch(destination.casefold()) is None and destination.casefold() not in {
            "this website",
            "this site",
            "that website",
            "that site",
        }:
            if "." not in destination and "://" not in destination and "/" not in destination:
                configured_application, status = application_registry.resolve(destination)
                if configured_application is not None and status in {"resolved", "disabled"}:
                    return BrowserNavigationRequest(False)
                return BrowserNavigationRequest(False)
    if not destination:
        return BrowserNavigationRequest(True, error="missing_destination")

    url, source_kind, destination_error = _resolve_destination(
        destination,
        source_registry,
    )
    if destination_error is not None:
        return BrowserNavigationRequest(
            True,
            source_kind=source_kind,
            error=destination_error,
        )
    if url is None:
        return BrowserNavigationRequest(True, error="invalid_url")

    browser_ids = tuple(settings.computer_browser_application_ids)
    if browser_reference is None or browser_reference.casefold() in {
        "browser",
        "my browser",
        "the browser",
    }:
        candidates = [
            application_registry.get(application_id)
            for application_id in browser_ids
        ]
        enabled = [
            application
            for application in candidates
            if application is not None and application.enabled
        ]
        if not enabled:
            return BrowserNavigationRequest(
                True,
                url=url,
                source_kind=source_kind,
                error="unauthorized_browser",
            )
        if len(enabled) > 1:
            return BrowserNavigationRequest(
                True,
                url=url,
                source_kind=source_kind,
                error="ambiguous_browser",
            )
        application = enabled[0]
    else:
        application, status = application_registry.resolve(browser_reference)
        if status == "unknown" or application is None:
            return BrowserNavigationRequest(
                True,
                url=url,
                source_kind=source_kind,
                error="unknown_browser",
            )
        if status == "disabled":
            return BrowserNavigationRequest(
                True,
                url=url,
                source_kind=source_kind,
                error="browser_disabled",
            )
        if application.application_id.casefold() not in {
            application_id.casefold() for application_id in browser_ids
        }:
            return BrowserNavigationRequest(
                True,
                url=url,
                source_kind=source_kind,
                error="unauthorized_browser",
            )
    if not settings.computer_browser_navigation_enabled:
        return BrowserNavigationRequest(
            True,
            application=application,
            url=url,
            source_kind=source_kind,
            error="navigation_disabled",
        )
    return BrowserNavigationRequest(
        True,
        application=application,
        url=url,
        source_kind=source_kind,
    )


class BrowserNavigationProvider:
    name = "browser_provider"
    available = True
    simulated = False

    def navigate(
        self,
        application: AuthorizedApplication,
        url: str,
    ) -> ComputerControlResult:
        raise NotImplementedError


class MockBrowserNavigationProvider(BrowserNavigationProvider):
    name = "mock"
    simulated = True

    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self.navigations: list[tuple[str, str]] = []

    def navigate(
        self,
        application: AuthorizedApplication,
        url: str,
    ) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _navigation_failure(
                "task_executor_required",
                "Browser navigation must run through TaskExecutor.",
            )
        if not self.available:
            return _navigation_failure(
                "provider_unavailable",
                "Mock browser navigation is unavailable.",
            )
        try:
            validated_url = validate_browser_url(url)
        except ValueError:
            return _navigation_failure("invalid_url", "Website URL is invalid or unsupported.")
        self.navigations.append((application.application_id, validated_url))
        return ComputerControlResult(
            success=True,
            operation="navigate_browser",
            data={
                "application_id": application.application_id,
                "display_name": application.display_name,
                "url": validated_url,
                "simulated": True,
                "navigation_submitted": False,
                "page_loaded": False,
            },
        )


class WindowsBrowserNavigationProvider(BrowserNavigationProvider):
    name = "windows"

    def __init__(
        self,
        *,
        platform_name: Optional[str] = None,
        popen: Optional[Callable[..., Any]] = None,
        is_file: Optional[Callable[[str], bool]] = None,
        resolve_path: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.platform_name = platform_name or os.name
        self._popen = popen or subprocess.Popen
        self._is_file = is_file or os.path.isfile
        self._resolve_path = resolve_path or (
            lambda value: str(Path(value).resolve(strict=True))
        )
        self.available = self.platform_name == "nt"

    def navigate(
        self,
        application: AuthorizedApplication,
        url: str,
    ) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _navigation_failure(
                "task_executor_required",
                "Browser navigation must run through TaskExecutor.",
            )
        if not self.available:
            return _navigation_failure(
                "provider_unavailable",
                "Windows browser navigation is unavailable on this platform.",
            )
        try:
            validated_url = validate_browser_url(url)
            configured_path = _validate_local_executable_path(
                application.executable_path
            )
            resolved_path = _validate_local_executable_path(
                self._resolve_path(configured_path)
            )
            if (
                not self._is_file(resolved_path)
                or ntpath.normcase(ntpath.normpath(resolved_path))
                != ntpath.normcase(ntpath.normpath(configured_path))
            ):
                return _navigation_failure(
                    "browser_unavailable",
                    "The configured browser executable is unavailable.",
                )
            self._popen(
                [resolved_path, validated_url],
                shell=False,
                cwd=str(PureWindowsPath(resolved_path).parent),
                close_fds=True,
            )
        except FileNotFoundError:
            return _navigation_failure(
                "browser_unavailable",
                "The configured browser executable is unavailable.",
            )
        except (OSError, subprocess.SubprocessError):
            return _navigation_failure(
                "navigation_failed",
                "Windows could not submit the navigation request.",
            )
        except (TypeError, ValueError):
            return _navigation_failure(
                "invalid_browser_configuration",
                "The configured browser executable is invalid.",
            )
        return ComputerControlResult(
            success=True,
            operation="navigate_browser",
            data={
                "application_id": application.application_id,
                "display_name": application.display_name,
                "url": validated_url,
                "simulated": False,
                "navigation_submitted": True,
                "page_loaded": False,
            },
        )


class UnavailableBrowserNavigationProvider(BrowserNavigationProvider):
    name = "unavailable"
    available = False

    def __init__(self, reason: str = "provider_unavailable") -> None:
        self.reason = reason

    def navigate(
        self,
        _application: AuthorizedApplication,
        _url: str,
    ) -> ComputerControlResult:
        return _navigation_failure(
            self.reason,
            "The configured browser-navigation provider is unavailable.",
        )


def create_browser_navigation_provider(
    settings: Settings,
    *,
    platform_name: Optional[str] = None,
    popen: Optional[Callable[..., Any]] = None,
) -> BrowserNavigationProvider:
    if not settings.computer_browser_navigation_enabled:
        return UnavailableBrowserNavigationProvider("browser_navigation_disabled")
    if settings.computer_browser_navigation_provider == "mock":
        return MockBrowserNavigationProvider()
    if settings.computer_browser_navigation_provider == "windows":
        provider = WindowsBrowserNavigationProvider(
            platform_name=platform_name,
            popen=popen,
        )
        if provider.available:
            return provider
        return UnavailableBrowserNavigationProvider("provider_unavailable")
    return UnavailableBrowserNavigationProvider("unsupported_provider")


def _navigation_failure(code: str, message: str) -> ComputerControlResult:
    return ComputerControlResult(
        success=False,
        operation="navigate_browser",
        error=ComputerControlError(code, message),
    )


class BrowserNavigationTool(BaseTool):
    surface_task_result_message = True
    surface_task_result_data = True
    _base_arguments = {"application_id", "url", "source_kind"}
    _bound_arguments = {
        "application_id",
        "url",
        "source_kind",
        "_executable_path",
        "_browser_config",
        "_provider_identity",
    }

    def __init__(
        self,
        applications: ApplicationRegistry,
        source_registry: ResearchSourceRegistry,
        provider: BrowserNavigationProvider,
        *,
        settings: Optional[Settings] = None,
    ) -> None:
        super().__init__(
            "computer_browser_navigation",
            "Open a validated HTTPS destination in an explicitly authorized browser.",
        )
        if not isinstance(applications, ApplicationRegistry):
            raise TypeError("An application authorization registry is required.")
        if not isinstance(source_registry, ResearchSourceRegistry):
            raise TypeError("A validated research source registry is required.")
        if not isinstance(provider, BrowserNavigationProvider):
            raise TypeError("A browser-navigation provider is required.")
        self.applications = applications
        self.source_registry = source_registry
        self.provider = provider
        self.settings = settings or get_settings()
        self.parameters = {
            "application_id": "string",
            "url": "string",
            "source_kind": "string",
        }
        self.permission_level = (
            PermissionLevel.HIGH_RISK
            if provider.name == "windows"
            else PermissionLevel.LOW_RISK
        )

    def bind_confirmation_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if frozenset(arguments) not in {
            frozenset(self._base_arguments),
            frozenset(self._bound_arguments),
        }:
            raise ValueError("Browser navigation arguments are invalid.")
        application = self.applications.get(arguments.get("application_id"))
        url = arguments.get("url")
        source_kind = arguments.get("source_kind")
        try:
            validate_browser_url(url)
        except ValueError as exc:
            raise ValueError("Website URL is invalid or unsupported.") from exc
        if source_kind not in {"user", "research"}:
            raise ValueError("Browser navigation source is invalid.")
        if source_kind == "research" and not self.source_registry.contains(url):
            raise ValueError("The selected research result is no longer available.")
        configured = (
            ApplicationRegistry.from_settings(self.settings).get(
                application.application_id
            )
            if application is not None
            else None
        )
        browser_ids = {
            application_id.casefold()
            for application_id in self.settings.computer_browser_application_ids
        }
        if (
            not self.settings.computer_browser_navigation_enabled
            or application is None
            or not application.enabled
            or configured != application
            or application.application_id.casefold() not in browser_ids
        ):
            raise ValueError("The selected browser is no longer authorized.")
        if (
            self.provider.name != "unavailable"
            and self.provider.name
            != self.settings.computer_browser_navigation_provider
        ):
            raise ValueError("The configured browser-navigation provider changed.")
        configuration = (
            self.settings.computer_browser_navigation_enabled,
            self.settings.computer_browser_navigation_provider,
            tuple(sorted(browser_ids)),
            hashlib.sha256(
                json.dumps(
                    self.settings.computer_applications,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest(),
            application.application_id,
            application.display_name,
            application.aliases,
            application.executable_path,
            source_kind,
            url,
        )
        bound = {
            "application_id": application.application_id,
            "url": url,
            "source_kind": source_kind,
            "_executable_path": application.executable_path,
            "_browser_config": configuration,
            "_provider_identity": f"{self.provider.name}:{id(self.provider)}",
        }
        if any(
            arguments.get(key) != value
            for key, value in bound.items()
            if key.startswith("_") and key in arguments
        ):
            raise ValueError("The approved browser-navigation operation changed.")
        return bound

    def confirmation_preview(self, arguments: dict[str, Any]) -> str:
        bound = self.bind_confirmation_arguments(arguments)
        application = self.applications.get(bound["application_id"])
        if application is None:
            raise ValueError("The selected browser is no longer authorized.")
        return (
            f"JARVIS will submit {bound['url']} to "
            f"{application.display_name} using its configured executable. "
            "This does not verify that the webpage loads. Do you approve?"
        )

    def execute(self, **kwargs: Any) -> ToolResult:
        if not is_task_executor_invocation():
            return ToolResult(
                success=False,
                message="Browser navigation must use the authorized TaskExecutor path.",
                error="TASK_EXECUTOR_REQUIRED",
            )
        if set(kwargs) != self._bound_arguments:
            return self._failure(
                "invalid_request",
                "Browser navigation request is invalid.",
            )
        try:
            bound = self.bind_confirmation_arguments(kwargs)
        except (TypeError, ValueError):
            return self._failure(
                "navigation_authorization_changed",
                "The approved browser or destination is no longer authorized.",
            )
        if bound != kwargs:
            return self._failure(
                "navigation_authorization_changed",
                "The approved browser-navigation operation changed.",
            )
        application = self.applications.get(bound["application_id"])
        if application is None:
            return self._failure(
                "browser_not_authorized",
                "The selected browser is no longer authorized.",
            )
        result = self.provider.navigate(application, bound["url"])
        if not isinstance(result, ComputerControlResult):
            return self._failure(
                "invalid_provider_response",
                "Browser-navigation provider returned an invalid response.",
            )
        data = result.to_dict()
        if not result.success:
            return self._failure(
                result.error.code if result.error else "navigation_failed",
                result.error.message if result.error else "Browser navigation failed.",
                data={"browser_navigation_result": data},
            )
        result_data = result.data if isinstance(result.data, dict) else {}
        message = _navigation_message(result_data)
        return ToolResult(
            success=True,
            message=message,
            data={"browser_navigation_result": result_data},
        )

    @staticmethod
    def _failure(
        code: str,
        message: str,
        *,
        data: Optional[dict[str, Any]] = None,
    ) -> ToolResult:
        return ToolResult(success=False, message=message, data=data or {}, error=code.upper())


def _navigation_message(data: dict[str, Any]) -> str:
    display_name = data.get("display_name", "the authorized browser")
    url = data.get("url", "the selected website")
    if data.get("simulated") is True:
        return (
            f"Simulated navigation to {url} in {display_name}; "
            "no browser was opened."
        )
    return (
        f"Submitted a navigation request to {display_name} for {url}. "
        "JARVIS has not verified that the webpage loaded."
    )


def present_browser_navigation_response(
    response: dict[str, Any],
    *,
    voice: bool = False,
) -> Optional[str]:
    if not isinstance(response, dict):
        return None
    data = response
    if not isinstance(data, dict):
        return None
    url = data.get("url")
    display_name = data.get("display_name")
    if not isinstance(url, str) or not isinstance(display_name, str):
        return None
    if data.get("simulated") is True:
        return (
            f"Simulated navigation to {url} in {display_name}; no browser was opened."
        )
    if data.get("navigation_submitted") is True:
        if voice:
            return (
                f"I submitted {url} to {display_name}. I can't verify that the page loaded."
            )
        return _navigation_message(data)
    return None
