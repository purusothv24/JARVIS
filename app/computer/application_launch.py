from __future__ import annotations

import os
import re
import subprocess
import hashlib
import json
import ntpath
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Optional, Sequence

from app.config.settings import Settings, get_settings
from app.core.permissions import PermissionLevel
from app.core.tooling import BaseTool, ToolResult
from app.tool_execution_context import is_task_executor_invocation

from .models import ComputerControlError, ComputerControlResult


_APPLICATION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}\Z")
_ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._+-]{0,79}\Z")
_LAUNCH_REQUEST = re.compile(
    r"^(?:please\s+)?(?:open|launch|start)\s+(?:the\s+)?(?P<name>.+?)\s*[.!?]*$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class AuthorizedApplication:
    application_id: str
    display_name: str
    aliases: tuple[str, ...]
    executable_path: str
    enabled: bool = True
    process_executable_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            not isinstance(self.application_id, str)
            or not _APPLICATION_ID.fullmatch(self.application_id)
        ):
            raise ValueError("Application ID is invalid.")
        if (
            not isinstance(self.display_name, str)
            or not self.display_name.strip()
            or len(self.display_name) > 100
        ):
            raise ValueError("Application display name is invalid.")
        if not isinstance(self.aliases, tuple) or len(self.aliases) > 20:
            raise ValueError("Application aliases are invalid.")
        alias_keys: set[str] = set()
        for alias in (self.display_name, *self.aliases):
            if (
                not isinstance(alias, str)
                or not _ALIAS.fullmatch(alias.strip())
                or len(alias.strip()) > 80
            ):
                raise ValueError("Application alias is invalid.")
            key = " ".join(alias.casefold().split())
            if key in alias_keys:
                raise ValueError("Application aliases must be unique.")
            alias_keys.add(key)
        _validate_local_executable_path(self.executable_path)
        if not isinstance(self.enabled, bool):
            raise ValueError("Application enabled status must be a boolean.")
        if (
            not isinstance(self.process_executable_paths, tuple)
            or len(self.process_executable_paths) > 10
        ):
            raise ValueError("Application process executable paths are invalid.")
        paths = {self.executable_path.casefold()}
        for path in self.process_executable_paths:
            validated = _validate_local_executable_path(path)
            key = validated.casefold()
            if key in paths:
                raise ValueError("Application process executable paths must be unique.")
            paths.add(key)

    @property
    def authorized_process_paths(self) -> tuple[str, ...]:
        return (self.executable_path, *self.process_executable_paths)


def _validate_local_executable_path(value: Any) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("Application executable path is invalid.")
    if any(character in value for character in ('\x00', '"', "'", "*", "?")):
        raise ValueError("Application executable path contains invalid characters.")
    path = PureWindowsPath(value)
    if (
        not path.is_absolute()
        or not path.drive
        or value.startswith("\\\\")
        or path.suffix.casefold() != ".exe"
        or any(part == ".." for part in path.parts)
    ):
        raise ValueError("Application executable must be an absolute local .exe path.")
    return str(path)


class ApplicationRegistry:
    def __init__(self, applications: Sequence[AuthorizedApplication] = ()) -> None:
        if isinstance(applications, (str, bytes)) or not isinstance(applications, Sequence):
            raise ValueError("Applications must be a sequence of validated entries.")
        self._by_id: dict[str, AuthorizedApplication] = {}
        self._by_alias: dict[str, AuthorizedApplication] = {}
        for application in applications:
            if not isinstance(application, AuthorizedApplication):
                raise TypeError("Applications must use AuthorizedApplication records.")
            application_id = application.application_id.casefold()
            if application_id in self._by_id:
                raise ValueError(f"Duplicate application ID {application.application_id!r}.")
            aliases = (application.display_name, *application.aliases)
            keys = tuple(" ".join(alias.casefold().split()) for alias in aliases)
            if any(key in self._by_alias for key in keys):
                raise ValueError("Application names and aliases must not conflict.")
            self._by_id[application_id] = application
            for key in keys:
                self._by_alias[key] = application

    @classmethod
    def from_settings(cls, settings: Settings) -> "ApplicationRegistry":
        raw_entries = settings.computer_applications
        entries: list[AuthorizedApplication] = []
        for raw in raw_entries:
            required = {
                "application_id",
                "display_name",
                "aliases",
                "executable_path",
                "enabled",
            }
            if (
                not isinstance(raw, dict)
                or frozenset(raw)
                not in {
                    frozenset(required),
                    frozenset(required | {"process_executable_paths"}),
                }
            ):
                raise ValueError("Configured application entry has invalid fields.")
            aliases = raw["aliases"]
            if not isinstance(aliases, list):
                raise ValueError("Configured application aliases must be a list.")
            process_paths = raw.get("process_executable_paths", [])
            if not isinstance(process_paths, list):
                raise ValueError("Configured application process paths must be a list.")
            entries.append(
                AuthorizedApplication(
                    application_id=raw["application_id"],
                    display_name=raw["display_name"],
                    aliases=tuple(aliases),
                    executable_path=raw["executable_path"],
                    enabled=raw["enabled"],
                    process_executable_paths=tuple(process_paths),
                )
            )
        return cls(entries)

    def get(self, application_id: str) -> Optional[AuthorizedApplication]:
        if not isinstance(application_id, str):
            return None
        return self._by_id.get(application_id.casefold())

    def resolve(self, name: str) -> tuple[Optional[AuthorizedApplication], str]:
        if not isinstance(name, str) or not name.strip():
            return None, "unknown"
        key = " ".join(name.casefold().split())
        application = self._by_alias.get(key)
        if application is None:
            return None, "unknown"
        if not application.enabled:
            return application, "disabled"
        return application, "resolved"

    def entries(self) -> tuple[AuthorizedApplication, ...]:
        return tuple(self._by_id.values())


@dataclass(frozen=True, slots=True)
class ApplicationLaunchRequest:
    recognized: bool
    application: Optional[AuthorizedApplication] = None
    error: Optional[str] = None


def parse_application_launch_request(
    text: str,
    registry: ApplicationRegistry,
) -> ApplicationLaunchRequest:
    if not isinstance(text, str):
        return ApplicationLaunchRequest(False)
    match = _LAUNCH_REQUEST.fullmatch(" ".join(text.strip().split()))
    if match is None:
        return ApplicationLaunchRequest(False)
    name = match.group("name").strip().rstrip(".!?")
    if not name or any(character in name for character in ("\\", "/", ":")):
        return ApplicationLaunchRequest(True, error="unknown_application")
    if name.casefold() in {"that", "it", "this", "the app", "the application"}:
        return ApplicationLaunchRequest(True, error="ambiguous_application")
    application, status = registry.resolve(name)
    if status != "resolved":
        return ApplicationLaunchRequest(
            True,
            application=application,
            error="application_disabled" if status == "disabled" else "unknown_application",
        )
    return ApplicationLaunchRequest(True, application=application)


class ApplicationLaunchProvider:
    name = "application_provider"
    available = True
    simulated = False

    def launch(self, application: AuthorizedApplication) -> ComputerControlResult:
        raise NotImplementedError


class MockApplicationLaunchProvider(ApplicationLaunchProvider):
    name = "mock"
    simulated = True

    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self.launches: list[str] = []

    def launch(self, application: AuthorizedApplication) -> ComputerControlResult:
        if not self.available:
            return _launch_failure("provider_unavailable", "Mock application provider is unavailable.")
        self.launches.append(application.application_id)
        return ComputerControlResult(
            success=True,
            operation="launch_application",
            data={
                "application_id": application.application_id,
                "display_name": application.display_name,
                "simulated": True,
                "process_started": False,
                "readiness": "not_checked",
            },
        )


class WindowsApplicationLaunchProvider(ApplicationLaunchProvider):
    name = "windows"

    def __init__(
        self,
        *,
        platform_name: Optional[str] = None,
        popen: Optional[Callable[..., Any]] = None,
        is_file: Optional[Callable[[str], bool]] = None,
        resolve_path: Optional[Callable[[str], str]] = None,
        process_identity_resolver: Optional[Callable[[int], Optional[str]]] = None,
        application_resolver: Optional[Any] = None,
        startup_timeout_seconds: float = 10.0,
        startup_poll_interval_seconds: float = 0.1,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.platform_name = platform_name or os.name
        self._popen = popen or subprocess.Popen
        self._is_file = is_file or os.path.isfile
        self._resolve_path = resolve_path or (
            lambda value: str(Path(value).resolve(strict=True))
        )
        self._process_identity_resolver = process_identity_resolver
        self._application_resolver = application_resolver
        if (
            isinstance(startup_timeout_seconds, bool)
            or not isinstance(startup_timeout_seconds, (int, float))
            or not 0 < startup_timeout_seconds <= 10
            or isinstance(startup_poll_interval_seconds, bool)
            or not isinstance(startup_poll_interval_seconds, (int, float))
            or not 0 < startup_poll_interval_seconds <= 1
        ):
            raise ValueError("Application startup polling settings are invalid.")
        self.startup_timeout_seconds = float(startup_timeout_seconds)
        self.startup_poll_interval_seconds = float(startup_poll_interval_seconds)
        self._monotonic = monotonic
        self._sleep = sleep
        self.available = self.platform_name == "nt"

    def launch(self, application: AuthorizedApplication) -> ComputerControlResult:
        if not self.available:
            return _launch_failure("provider_unavailable", "Windows application launching is unavailable.")
        try:
            configured_path = _validate_local_executable_path(application.executable_path)
            resolved_path = self._resolve_path(configured_path)
            resolved = _validate_local_executable_path(resolved_path)
            if not self._is_file(resolved) or resolved.casefold() != configured_path.casefold():
                return _launch_failure("application_unavailable", "The configured executable is unavailable.")
            preexisting = self._application_process_snapshot(application)
            # Never treat a failed baseline as an empty desktop.
            if preexisting is None and callable(getattr(
                self._application_resolver, "inspect_authorized_application_processes", None
            )):
                self._sleep(min(0.05, self.startup_poll_interval_seconds))
                preexisting = self._application_process_snapshot(application)
            launch_started_at = datetime.now(timezone.utc)
            process = self._popen(
                [resolved],
                shell=False,
                cwd=str(PureWindowsPath(resolved).parent),
                close_fds=True,
            )
            process_id = getattr(process, "pid", None)
            if (
                isinstance(process_id, bool)
                or not isinstance(process_id, int)
                or process_id <= 0
            ):
                process_id = None
            resolution = self._resolve_started_application(
                application,
                launch_started_at,
                process_id,
                preexisting,
                resolved,
                launcher=process,
            )
            process_id = resolution["process_id"]
            process_identity = resolution["process_identity"]
            actual_path = resolution["executable_path"]
        except FileNotFoundError:
            return _launch_failure("application_unavailable", "The configured executable is unavailable.")
        except (OSError, subprocess.SubprocessError):
            return _launch_failure("launch_failed", "Windows could not initiate the configured application.")
        except (TypeError, ValueError):
            return _launch_failure("invalid_executable_path", "The configured executable path is invalid.")
        return ComputerControlResult(
            success=True,
            operation="launch_application",
            data={
                "application_id": application.application_id,
                "display_name": application.display_name,
                "simulated": False,
                "process_started": True,
                "readiness": (
                    "verified"
                    if resolution["status"] in {"direct", "delegated_correlated"}
                    and bool(resolution["window_ids"])
                    else "not_verified"
                ),
                "process_id": process_id,
                "process_identity": process_identity,
                "process_executable_path": actual_path,
                "window_ids": resolution["window_ids"],
                "launcher_process_id": getattr(process, "pid", None),
                "launcher_process_identity": (
                    self._resolve_process_identity(getattr(process, "pid"), resolved)
                    if isinstance(getattr(process, "pid", None), int)
                    else None
                ),
                "launch_started_at": launch_started_at.isoformat(),
                "process_resolution": resolution["status"],
                "process_created_during_launch": resolution[
                    "process_created_during_launch"
                ],
            },
        )

    def _application_process_snapshot(
        self,
        application: AuthorizedApplication,
    ) -> Optional[dict[tuple[int, str], frozenset[str]]]:
        resolver = self._application_resolver
        if resolver is None:
            return None
        inspect = getattr(resolver, "inspect_authorized_application_processes", None)
        if not callable(inspect):
            return None
        try:
            result = inspect(
                application.application_id,
                application.authorized_process_paths,
            )
        except (OSError, RuntimeError, TypeError, ValueError, AttributeError):
            return None
        if not isinstance(result, ComputerControlResult) or not result.success:
            return None
        entries = result.data
        if not isinstance(entries, list):
            return None
        snapshot: dict[tuple[int, str], frozenset[str]] = {}
        for entry in entries:
            if (
                isinstance(entry, dict)
                and isinstance(entry.get("process_id"), int)
                and not isinstance(entry.get("process_id"), bool)
                and isinstance(entry.get("process_identity"), str)
            ):
                windows = entry.get("window_ids")
                if not isinstance(windows, list) or any(
                    not isinstance(window_id, str) or not window_id.isdigit()
                    for window_id in windows
                ):
                    return None
                snapshot[(entry["process_id"], entry["process_identity"])] = frozenset(
                    windows
                )
        return snapshot

    def _resolve_started_application(
        self,
        application: AuthorizedApplication,
        launch_started_at: datetime,
        launcher_process_id: Optional[int],
        preexisting: Optional[dict[tuple[int, str], frozenset[str]]],
        launcher_path: str,
        *,
        launcher: Any = None,
    ) -> dict[str, Any]:
        resolver = self._application_resolver
        inspect = (
            getattr(resolver, "inspect_authorized_application_processes", None)
            if resolver is not None
            else None
        )
        if not callable(inspect):
            identity = (
                self._resolve_process_identity(launcher_process_id, launcher_path)
                if launcher_process_id is not None
                else None
            )
            return {
                "status": "direct" if identity else "unresolved",
                "process_id": launcher_process_id if identity else None,
                "process_identity": identity,
                "executable_path": launcher_path if identity else None,
                "window_ids": [],
                "process_created_during_launch": False,
            }

        deadline = self._monotonic() + self.startup_timeout_seconds
        while True:
            # A launcher may hand off to an existing app and exit. Do not
            # force inspection of a dead PID alongside the live candidates.
            poll = getattr(launcher, "poll", None)
            try:
                exited = callable(poll) and poll() is not None
            except (OSError, ValueError):
                exited = False
            process_ids = () if exited or launcher_process_id is None else (launcher_process_id,)
            try:
                result = inspect(
                    application.application_id,
                    application.authorized_process_paths,
                    additional_process_ids=process_ids,
                )
            except (OSError, RuntimeError, TypeError, ValueError, AttributeError):
                result = None
            entries = (
                result.data
                if isinstance(result, ComputerControlResult)
                and result.success
                and isinstance(result.data, list)
                else []
            )
            # Inspection can fail while calc.exe exits and CalculatorApp.exe
            # starts. Let the bounded poll retry. Never promote the launcher
            # to a tracked app just because its PID was briefly readable.
            direct = []
            delegated = []
            for entry in entries:
                if (
                    not isinstance(entry, dict)
                    or not isinstance(entry.get("process_id"), int)
                    or not isinstance(entry.get("process_identity"), str)
                    or not entry["process_identity"]
                    or not isinstance(entry.get("process_creation_time"), str)
                    or not isinstance(entry.get("executable_path"), str)
                ):
                    continue
                try:
                    created_at = datetime.fromisoformat(entry["process_creation_time"])
                except ValueError:
                    continue
                if created_at.tzinfo is None:
                    created_at = created_at.replace(tzinfo=timezone.utc)
                identity_key = (entry["process_id"], entry["process_identity"])
                current_window_ids = entry.get("window_ids")
                if not isinstance(current_window_ids, list) or any(
                    not isinstance(window_id, str) or not window_id.isdigit()
                    for window_id in current_window_ids
                ):
                    continue
                previous_windows = (
                    preexisting.get(identity_key)
                    if preexisting is not None
                    else None
                )
                new_window_ids = [
                    window_id
                    for window_id in current_window_ids
                    if previous_windows is None or window_id not in previous_windows
                ]
                if entry["process_id"] == launcher_process_id:
                    # Windows can redirect a launch to a registered package image.
                    actual = ntpath.normcase(ntpath.normpath(entry["executable_path"]))
                    direct_paths = {ntpath.normcase(ntpath.normpath(launcher_path))}
                    if preexisting is not None:
                        direct_paths.update(ntpath.normcase(ntpath.normpath(p))
                                            for p in application.authorized_process_paths)
                    # A live launcher handle identifies the same process even
                    # when Windows rounded the creation timestamp down slightly.
                    pinned = False
                    if (preexisting is not None and previous_windows is None
                            and 0 < (launch_started_at - created_at).total_seconds() < 0.1
                            and getattr(launcher, "pid", None) == launcher_process_id
                            and callable(poll)):
                        try:
                            pinned = poll() is None
                        except (OSError, ValueError):
                            pass
                    if (not exited and actual in direct_paths and new_window_ids
                            and (created_at >= launch_started_at or pinned)):
                        direct.append(
                            {
                                **entry,
                                "new_window_ids": new_window_ids,
                                "created_at": created_at,
                            }
                        )
                elif (
                    preexisting is not None
                    and new_window_ids
                    and (
                        identity_key in preexisting
                        or created_at >= launch_started_at
                    )
                ):
                    delegated.append(
                        {
                            **entry,
                            "new_window_ids": new_window_ids,
                            "created_at": created_at,
                        }
                    )
            candidates = direct + delegated
            if len(candidates) == 1:
                candidate = candidates[0]
                return {
                    "status": "direct" if direct else "delegated_correlated",
                    "process_id": candidate["process_id"],
                    "process_identity": candidate["process_identity"],
                    "executable_path": candidate["executable_path"],
                    "window_ids": candidate["new_window_ids"],
                    "process_created_during_launch": (
                        candidate["created_at"] >= launch_started_at
                    ),
                }
            if len(candidates) > 1:
                return {
                    "status": "ambiguous",
                    "process_id": None,
                    "process_identity": None,
                    "executable_path": None,
                    "window_ids": None,
                    "process_created_during_launch": False,
                }
            if self._monotonic() >= deadline:
                return {
                    "status": "unresolved",
                    "process_id": None,
                    "process_identity": None,
                    "executable_path": None,
                    "window_ids": None,
                    "process_created_during_launch": False,
                }
            self._sleep(min(self.startup_poll_interval_seconds, max(0.0, deadline - self._monotonic())))

    def _resolve_process_identity(
        self,
        process_id: int,
        executable_path: str,
    ) -> Optional[str]:
        try:
            if self._process_identity_resolver is not None:
                identity = self._process_identity_resolver(process_id)
                return identity if isinstance(identity, str) and identity else None
            if sys.platform != "win32" or self.platform_name != "nt":
                return None
            from .windows import _WindowsDesktopApi

            metadata = _WindowsDesktopApi().get_process_metadata(
                process_id,
                include_path=True,
            )
            actual_path = metadata.get("executable_path")
            identity = metadata.get("process_identity")
            if (
                metadata.get("status") == "available"
                and isinstance(actual_path, str)
                and ntpath.normcase(ntpath.normpath(actual_path))
                == ntpath.normcase(ntpath.normpath(executable_path))
                and isinstance(identity, str)
                and identity
            ):
                return identity
        except (OSError, ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            return None
        return None


class UnavailableApplicationLaunchProvider(ApplicationLaunchProvider):
    name = "unavailable"
    available = False

    def __init__(self, reason: str = "provider_unavailable") -> None:
        self.reason = reason

    def launch(self, application: AuthorizedApplication) -> ComputerControlResult:
        return _launch_failure(
            self.reason,
            "The configured application-launch provider is unavailable.",
        )


def create_application_launch_provider(
    settings: Settings,
    *,
    platform_name: Optional[str] = None,
    popen: Optional[Callable[..., Any]] = None,
    application_resolver: Optional[Any] = None,
) -> ApplicationLaunchProvider:
    if settings.computer_application_launch_provider == "mock":
        return MockApplicationLaunchProvider()
    if settings.computer_application_launch_provider == "windows":
        if not settings.computer_application_launch_enabled:
            return UnavailableApplicationLaunchProvider("application_launch_disabled")
        return WindowsApplicationLaunchProvider(
            platform_name=platform_name,
            popen=popen,
            application_resolver=application_resolver,
            startup_timeout_seconds=settings.computer_application_launch_timeout_seconds,
        )
    return UnavailableApplicationLaunchProvider("unsupported_provider")


def _launch_failure(code: str, message: str) -> ComputerControlResult:
    return ComputerControlResult(
        success=False,
        operation="launch_application",
        error=ComputerControlError(code, message),
    )


class ApplicationLaunchTool(BaseTool):
    surface_task_result_message = True
    surface_task_result_data = True
    permission_level = PermissionLevel.CONFIRM_REQUIRED
    _allowed_arguments = {"application_id"}
    _bound_arguments = {
        "application_id",
        "_executable_path",
        "_application_identity",
        "_launch_config",
    }

    def __init__(
        self,
        registry: ApplicationRegistry,
        provider: ApplicationLaunchProvider,
        *,
        settings: Optional[Settings] = None,
        lifecycle: Optional[Any] = None,
    ) -> None:
        super().__init__("computer_application_launch", "Launch an explicitly authorized local application.")
        if not isinstance(registry, ApplicationRegistry):
            raise TypeError("An application authorization registry is required.")
        if not isinstance(provider, ApplicationLaunchProvider):
            raise TypeError("An application-launch provider is required.")
        self.registry = registry
        self.provider = provider
        self.settings = settings or get_settings()
        self.default_execution_timeout_seconds = (
            self.settings.computer_application_launch_timeout_seconds + 2.0
        )
        if lifecycle is None:
            from .application_lifecycle import ApplicationLifecycleRegistry

            lifecycle = ApplicationLifecycleRegistry()
        self.lifecycle = lifecycle
        self.parameters = {"application_id": "string"}
        self.permission_level = (
            PermissionLevel.HIGH_RISK
            if provider.name == "windows"
            else PermissionLevel.LOW_RISK
        )

    def bind_confirmation_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if frozenset(arguments) not in {
            frozenset(self._allowed_arguments),
            frozenset(self._bound_arguments),
        }:
            raise ValueError("Application launch arguments are invalid.")
        application_id = arguments.get("application_id")
        application = self.registry.get(application_id)
        if application is None or not application.enabled:
            raise ValueError("Application is not authorized or enabled.")
        configured_application = ApplicationRegistry.from_settings(
            self.settings
        ).get(application.application_id)
        if configured_application != application:
            raise ValueError("Application authorization changed.")
        if (
            self.provider.name in {"mock", "windows"}
            and self.settings.computer_application_launch_provider != self.provider.name
        ):
            raise ValueError("The configured application-launch provider changed.")
        config = (
            self.settings.computer_application_launch_enabled,
            self.settings.computer_application_launch_provider,
            self.settings.computer_application_launch_timeout_seconds,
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
            application.process_executable_paths,
            application.enabled,
        )
        identity = f"{self.provider.name}:{id(self.provider)}"
        bound = {
            "application_id": application.application_id,
            "_executable_path": application.executable_path,
            "_application_identity": identity,
            "_launch_config": config,
        }
        if any(arguments.get(key) != value for key, value in bound.items() if key in arguments):
            raise ValueError("Application authorization changed.")
        return bound

    def confirmation_preview(self, arguments: dict[str, Any]) -> str:
        bound = self.bind_confirmation_arguments(arguments)
        application = self.registry.get(bound["application_id"])
        if application is None:
            raise ValueError("Application is no longer authorized.")
        return (
            f"JARVIS will ask Windows to initiate {application.display_name} using "
            f"the configured local executable for application ID "
            f"{application.application_id} and wait up to "
            f"{self.settings.computer_application_launch_timeout_seconds:g} seconds "
            "for process and window verification. "
            "Do you approve?"
        )

    def execute(self, **kwargs: Any) -> ToolResult:
        if not is_task_executor_invocation():
            return ToolResult(
                success=False,
                message="Application launching must use the authorized TaskExecutor path.",
                error="TASK_EXECUTOR_REQUIRED",
            )
        if set(kwargs) != self._bound_arguments:
            return self._failure("invalid_request", "Application launch request is invalid.")
        try:
            bound = self.bind_confirmation_arguments(kwargs)
        except (TypeError, ValueError):
            return self._failure("application_not_authorized", "Application authorization is no longer valid.")
        if bound != kwargs:
            return self._failure("application_not_authorized", "Application authorization is no longer valid.")
        application = self.registry.get(bound["application_id"])
        if application is None or application.executable_path != bound["_executable_path"]:
            return self._failure("application_not_authorized", "Application authorization is no longer valid.")
        if (
            self.provider.name == "windows"
            and not self.settings.computer_application_launch_enabled
        ):
            return self._failure("application_launch_disabled", "Real application launching is disabled.")
        result = self.provider.launch(application)
        if not isinstance(result, ComputerControlResult):
            return self._failure("invalid_provider_response", "The application-launch provider returned an invalid result.")
        data = {"application_launch_result": result.to_dict()}
        if not result.success:
            code = result.error.code if result.error is not None else "launch_failed"
            return ToolResult(
                success=False,
                message=_safe_launch_message(code),
                data=data,
                error=code.upper(),
            )
        simulated = bool(result.data.get("simulated")) if isinstance(result.data, dict) else False
        if self.provider.name == "windows" and (
            not isinstance(result.data, dict)
            or result.data.get("process_started") is not True
        ):
            return self._failure(
                "invalid_provider_response",
                "The Windows provider did not confirm process initiation.",
            )
        if isinstance(result.data, dict):
            self.lifecycle.record_launch(
                application,
                provider=self.provider.name,
                simulated=simulated,
                process_id=result.data.get("process_id"),
                process_identity=result.data.get("process_identity"),
                process_executable_path=result.data.get("process_executable_path"),
                launcher_process_id=result.data.get("launcher_process_id"),
                launcher_process_identity=result.data.get("launcher_process_identity"),
                process_resolution=result.data.get("process_resolution", "unresolved"),
                process_created_during_launch=result.data.get(
                    "process_created_during_launch",
                    False,
                ),
                window_ids=result.data.get("window_ids"),
                launched_at=result.data.get("launch_started_at"),
            )
        message = (
            f"Simulated launch of {application.display_name}; the application was not opened."
            if simulated
            else f"Windows opened a tracked window for {application.display_name}."
            if isinstance(result.data, dict) and result.data.get("readiness") == "verified"
            else f"{application.display_name} launch requested. No unique new window verified. Existing windows and tabs will stay open."
            if isinstance(result.data, dict) and result.data.get("process_resolution") in {"unresolved", "ambiguous"}
            else f"Launch of {application.display_name} was initiated; application readiness was not verified."
        )
        return ToolResult(success=True, message=message, data=data)

    @staticmethod
    def _failure(code: str, message: str) -> ToolResult:
        return ToolResult(
            success=False,
            message=message,
            data={
                "application_launch_result": {
                    "success": False,
                    "operation": "launch_application",
                    "data": None,
                    "error": {"code": code, "message": message},
                }
            },
            error=code.upper(),
        )


def _safe_launch_message(code: str) -> str:
    return {
        "application_launch_disabled": "Real application launching is disabled.",
        "application_unavailable": "The configured application executable is unavailable.",
        "invalid_executable_path": "The configured application executable path is invalid.",
        "launch_failed": "Windows could not initiate the configured application.",
        "provider_unavailable": "The application-launch provider is unavailable.",
        "unsupported_provider": "The configured application-launch provider is unsupported.",
    }.get(code, "The application could not be launched safely.")
