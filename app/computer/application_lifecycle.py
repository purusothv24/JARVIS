from __future__ import annotations

import queue
import re
import threading
import hashlib
import json
import ntpath
from collections import OrderedDict
from contextvars import copy_context
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Optional, Sequence
from uuid import uuid4

from app.config.settings import Settings, get_settings
from app.core.permissions import PermissionLevel
from app.core.tooling import BaseTool, ToolResult
from app.tool_execution_context import is_task_executor_invocation

from .application_launch import ApplicationRegistry, AuthorizedApplication
from .models import ComputerControlResult
from .windows import WindowsComputerControlProvider


MAX_TRACKED_APPLICATION_LAUNCHES = 50
MAX_INSPECTED_APPLICATION_INSTANCES = 10
DEFAULT_APPLICATION_INSPECTION_TIMEOUT_SECONDS = 2.0
MAX_APPLICATION_CLOSE_INSPECTION_TIMEOUT_SECONDS = 2.0


@dataclass(frozen=True, slots=True)
class ApplicationLaunchRecord:
    launch_id: str
    application_id: str
    display_name: str
    process_id: Optional[int]
    launched_at: str
    process_identity: Optional[str]
    last_observed_status: str
    provider: str
    simulated: bool
    process_executable_path: Optional[str] = None
    launcher_process_id: Optional[int] = None
    launcher_process_identity: Optional[str] = None
    process_resolution: str = "unresolved"
    window_ids: Optional[tuple[str, ...]] = None
    process_created_during_launch: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "launch_id": self.launch_id,
            "application_id": self.application_id,
            "display_name": self.display_name,
            "process_id": self.process_id,
            "launched_at": self.launched_at,
            "process_identity": self.process_identity,
            "last_observed_status": self.last_observed_status,
            "provider": self.provider,
            "simulated": self.simulated,
            "process_executable_path": self.process_executable_path,
            "launcher_process_id": self.launcher_process_id,
            "launcher_process_identity": self.launcher_process_identity,
            "process_resolution": self.process_resolution,
            "window_ids": list(self.window_ids) if self.window_ids is not None else None,
            "process_created_during_launch": self.process_created_during_launch,
        }


class ApplicationLifecycleRegistry:
    """Bounded process-local history for launches initiated by this JARVIS process."""

    def __init__(self, max_entries: int = MAX_TRACKED_APPLICATION_LAUNCHES) -> None:
        if (
            isinstance(max_entries, bool)
            or not isinstance(max_entries, int)
            or not 1 <= max_entries <= 500
        ):
            raise ValueError("Lifecycle history limit must be between 1 and 500.")
        self.max_entries = max_entries
        self._records: OrderedDict[str, ApplicationLaunchRecord] = OrderedDict()
        self._lock = threading.RLock()

    def record_launch(
        self,
        application: AuthorizedApplication,
        *,
        provider: str,
        simulated: bool,
        process_id: Any = None,
        process_identity: Any = None,
        process_executable_path: Any = None,
        launcher_process_id: Any = None,
        launcher_process_identity: Any = None,
        process_resolution: Any = "unresolved",
        window_ids: Any = None,
        process_created_during_launch: Any = False,
        launched_at: Any = None,
    ) -> ApplicationLaunchRecord:
        if not isinstance(application, AuthorizedApplication):
            raise TypeError("Lifecycle records require an authorized application.")
        if not isinstance(provider, str) or not provider:
            raise ValueError("Launch provider identity is required.")
        if not isinstance(simulated, bool):
            raise ValueError("Simulation status must be a boolean.")
        if isinstance(process_id, bool) or not isinstance(process_id, int) or process_id <= 0:
            process_id = None
        if not isinstance(process_identity, str) or not process_identity:
            process_identity = None
        if (
            isinstance(launcher_process_id, bool)
            or not isinstance(launcher_process_id, int)
            or launcher_process_id <= 0
        ):
            launcher_process_id = None
        if not isinstance(launcher_process_identity, str) or not launcher_process_identity:
            launcher_process_identity = None
        if (
            not isinstance(process_executable_path, str)
            or not process_executable_path
            or ntpath.normcase(ntpath.normpath(process_executable_path))
            not in {
                ntpath.normcase(ntpath.normpath(path))
                for path in application.authorized_process_paths
            }
        ):
            process_executable_path = None
        if process_resolution not in {
            "direct",
            "delegated_correlated",
            "ambiguous",
            "unresolved",
            "simulated",
        }:
            process_resolution = "unresolved"
        if not isinstance(process_created_during_launch, bool):
            process_created_during_launch = False
        if (
            not isinstance(window_ids, Sequence)
            or isinstance(window_ids, (str, bytes))
            or len(window_ids) > 10
            or any(not isinstance(window_id, str) or not window_id.isdigit() for window_id in window_ids)
        ):
            window_ids = None
        else:
            window_ids = tuple(window_ids)
        if not isinstance(launched_at, str) or not launched_at:
            launched_at = datetime.now(timezone.utc).isoformat()
        record = ApplicationLaunchRecord(
            launch_id=uuid4().hex,
            application_id=application.application_id,
            display_name=application.display_name,
            process_id=process_id,
            launched_at=launched_at,
            process_identity=process_identity,
            last_observed_status="simulated_launch" if simulated else "launch_initiated",
            provider=provider,
            simulated=simulated,
            process_executable_path=process_executable_path,
            launcher_process_id=launcher_process_id,
            launcher_process_identity=launcher_process_identity,
            process_resolution=process_resolution,
            window_ids=window_ids,
            process_created_during_launch=process_created_during_launch,
        )
        with self._lock:
            self._records[record.launch_id] = record
            while len(self._records) > self.max_entries:
                self._records.popitem(last=False)
        return record

    def records(self) -> tuple[ApplicationLaunchRecord, ...]:
        with self._lock:
            return tuple(reversed(tuple(self._records.values())))

    def records_for(self, application_id: str) -> tuple[ApplicationLaunchRecord, ...]:
        if not isinstance(application_id, str):
            return ()
        with self._lock:
            return tuple(
                record
                for record in reversed(tuple(self._records.values()))
                if record.application_id.casefold() == application_id.casefold()
            )

    def get(self, launch_id: str) -> Optional[ApplicationLaunchRecord]:
        if not isinstance(launch_id, str):
            return None
        with self._lock:
            return self._records.get(launch_id)

    def update_status(self, launch_id: str, status: str) -> None:
        if not isinstance(status, str) or not status:
            raise ValueError("Observed lifecycle status is required.")
        with self._lock:
            record = self._records.get(launch_id)
            if record is not None:
                self._records[launch_id] = replace(
                    record,
                    last_observed_status=status,
                )


@dataclass(frozen=True, slots=True)
class ApplicationStatusRequest:
    recognized: bool
    query: Optional[str] = None
    application: Optional[AuthorizedApplication] = None
    error: Optional[str] = None


def parse_application_status_request(
    text: str,
    registry: ApplicationRegistry,
) -> ApplicationStatusRequest:
    import re

    value = " ".join((text or "").strip().split())
    if not value:
        return ApplicationStatusRequest(False)
    if re.fullmatch(
        r"(?:please\s+)?(?:(?:show|list)(?:\s+me)?(?:\s+the)?\s+applications?"
        r"(?:\s+that)?\s+(?:you\s+)?launched|what\s+applications?\s+did\s+you\s+launch)"
        r"[.!?]*",
        value,
        re.IGNORECASE,
    ):
        return ApplicationStatusRequest(True, query="list")
    if re.fullmatch(
        r"(?:please\s+)?(?:(?:show|list)(?:\s+me)?(?:\s+the)?\s+running\s+applications?"
        r"|which\s+(?:of\s+the\s+)?applications?\s+(?:are\s+)?running)"
        r"[.!?]*",
        value,
        re.IGNORECASE,
    ):
        return ApplicationStatusRequest(True, query="running_list")

    patterns = (
        (r"(?:is|are)\s+(.+?)\s+(?:currently\s+)?(?:running|open)", "running"),
        (r"(?:did|has)\s+(.+?)\s+(?:successfully\s+)?(?:open|opened|start|started)", "running"),
        (r"is\s+(.+?)\s+(?:the\s+)?(?:active|foreground)\s+application", "foreground"),
    )
    name = None
    query = None
    for pattern, requested_query in patterns:
        match = re.fullmatch(pattern + r"[?!.]*", value, re.IGNORECASE)
        if match is not None:
            name = match.group(1).strip()
            query = requested_query
            break
    if name is None or query is None:
        return ApplicationStatusRequest(False)
    if name.casefold() in {"that", "it", "this", "the app", "the application"}:
        return ApplicationStatusRequest(True, query=query, error="ambiguous_application")
    application, status = registry.resolve(name)
    if status != "resolved":
        return ApplicationStatusRequest(
            True,
            query=query,
            application=application,
            error="application_disabled" if status == "disabled" else "unknown_application",
        )
    return ApplicationStatusRequest(True, query=query, application=application)


@dataclass(frozen=True, slots=True)
class ApplicationCloseRequest:
    recognized: bool
    application: Optional[AuthorizedApplication] = None
    launch_id: Optional[str] = None
    window_index: Optional[int] = None
    most_recent: bool = False
    error: Optional[str] = None


def parse_application_close_request(
    text: str,
    registry: ApplicationRegistry,
    lifecycle: Optional[ApplicationLifecycleRegistry] = None,
) -> ApplicationCloseRequest:
    value = " ".join((text or "").strip().split())
    match = re.fullmatch(
        r"(?:please\s+)?(?:close|quit|exit)\s+(?:the\s+)?(?P<target>.+?)[.!?]*",
        value,
        re.IGNORECASE,
    )
    if match is None:
        return ApplicationCloseRequest(False)
    target = match.group("target").strip()
    window_index = None
    window_match = re.search(r"\s+window\s+([1-9]\d?)$", target, re.IGNORECASE)
    if window_match is not None:
        window_index = int(window_match.group(1))
        target = target[: window_match.start()].strip()
        if window_index > 10:
            return ApplicationCloseRequest(True, error="invalid_window_index")
    if target.casefold() in {
        "that",
        "it",
        "this",
        "the app",
        "the application",
        "app",
        "application",
    }:
        return ApplicationCloseRequest(True, error="ambiguous_application")
    most_recent = target.casefold() in {
        "application you just opened",
        "app you just opened",
        "application i just opened",
        "app i just opened",
        "one you just opened",
    }
    if most_recent:
        if lifecycle is None or not lifecycle.records():
            return ApplicationCloseRequest(
                True,
                window_index=window_index,
                most_recent=True,
                error="no_tracked_launch",
            )
        record = lifecycle.records()[0]
        application = registry.get(record.application_id)
        if application is None or not application.enabled:
            return ApplicationCloseRequest(
                True,
                window_index=window_index,
                most_recent=True,
                error="application_not_authorized",
            )
        return ApplicationCloseRequest(
            True,
            application=application,
            launch_id=record.launch_id,
            window_index=window_index,
            most_recent=True,
        )
    application, status = registry.resolve(target)
    if status == "disabled":
        return ApplicationCloseRequest(
            True,
            application=application,
            window_index=window_index,
            error="application_disabled",
        )
    if status != "resolved" or application is None:
        return ApplicationCloseRequest(
            True,
            window_index=window_index,
            error="unknown_application",
        )
    if lifecycle is None:
        return ApplicationCloseRequest(
            True,
            application=application,
            window_index=window_index,
        )
    records = lifecycle.records_for(application.application_id)
    if not records:
        return ApplicationCloseRequest(
            True,
            application=application,
            window_index=window_index,
            error="no_tracked_launch",
        )
    return ApplicationCloseRequest(
        True,
        application=application,
        launch_id=records[0].launch_id,
        window_index=window_index,
    )


class MockApplicationStatusProvider:
    name = "mock"
    simulated = True

    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self._transitions: dict[str, tuple[dict[str, Any], ...]] = {}
        self._indices: dict[str, int] = {}

    def set_transitions(
        self,
        application_id: str,
        transitions: Sequence[dict[str, Any]],
    ) -> None:
        allowed = {
            "process_status",
            "window_status",
            "foreground_status",
            "lifecycle_status",
        }
        if (
            not isinstance(application_id, str)
            or not application_id
            or not isinstance(transitions, Sequence)
            or isinstance(transitions, (str, bytes))
            or not transitions
        ):
            raise ValueError("Mock lifecycle transitions are invalid.")
        validated = []
        for transition in transitions:
            if (
                not isinstance(transition, dict)
                or set(transition) != allowed
                or any(not isinstance(value, str) for value in transition.values())
            ):
                raise ValueError("Mock lifecycle transition fields are invalid.")
            validated.append(dict(transition))
        key = application_id.casefold()
        self._transitions[key] = tuple(validated)
        self._indices[key] = 0

    def inspect(
        self,
        application: AuthorizedApplication,
        records: Sequence[ApplicationLaunchRecord],
    ) -> dict[str, Any]:
        if not self.available:
            return {"success": False, "error": "provider_unavailable", "observations": []}
        observations = []
        key = application.application_id.casefold()
        transitions = self._transitions.get(key)
        for record in records:
            if record.simulated:
                if transitions:
                    index = min(self._indices.get(key, 0), len(transitions) - 1)
                    observation = dict(transitions[index])
                    self._indices[key] = min(index + 1, len(transitions) - 1)
                else:
                    prior_status = record.last_observed_status
                    if prior_status == "simulated_closure":
                        observation = {
                            "process_status": "simulated",
                            "window_status": "simulated",
                            "foreground_status": "simulated",
                            "lifecycle_status": "simulated_closure",
                        }
                    else:
                        observation = {
                            "process_status": "simulated",
                            "window_status": "simulated",
                            "foreground_status": "simulated",
                            "lifecycle_status": "simulated_launch",
                        }
            else:
                observation = {
                    "process_status": "unknown",
                    "window_status": "unknown",
                    "foreground_status": "unknown",
                    "lifecycle_status": "unknown",
                }
            observations.append(
                {
                    "launch_id": record.launch_id,
                    **observation,
                    "simulated": True,
                    "readiness": "not_verified",
                }
            )
        return {"success": True, "observations": observations}


class WindowsApplicationStatusProvider:
    name = "windows"
    simulated = False

    def __init__(self, provider: WindowsComputerControlProvider) -> None:
        if not isinstance(provider, WindowsComputerControlProvider):
            raise TypeError("A Windows computer-inspection provider is required.")
        self.provider = provider

    def inspect(
        self,
        application: AuthorizedApplication,
        records: Sequence[ApplicationLaunchRecord],
    ) -> dict[str, Any]:
        observations = []
        for record in records:
            if record.simulated:
                observations.append(
                    {
                        "launch_id": record.launch_id,
                        "process_status": "simulated",
                        "window_status": "simulated",
                        "foreground_status": "simulated",
                        "lifecycle_status": "simulated_launch",
                        "simulated": True,
                        "readiness": "not_verified",
                    }
                )
                continue
            if record.process_id is None or record.process_identity is None:
                observations.append(
                    _unknown_observation(
                        record,
                        error="process_identity_unavailable",
                        message="The tracked process identity is unavailable.",
                    )
                )
                continue
            result = self.provider.inspect_authorized_process(
                record.process_id,
                expected_executable_path=(
                    record.process_executable_path or application.executable_path
                ),
                expected_process_identity=record.process_identity,
                application_id=application.application_id,
            )
            if not isinstance(result, ComputerControlResult):
                observations.append(
                    _unknown_observation(
                        record,
                        error="invalid_provider_response",
                        message="Windows returned an invalid status response.",
                    )
                )
            elif not result.success:
                observations.append(
                    _unknown_observation(
                        record,
                        error=result.error.code if result.error else "inspection_unavailable",
                        message=result.error.message if result.error else "Windows inspection is unavailable.",
                    )
                )
            elif not isinstance(result.data, dict):
                observations.append(
                    _unknown_observation(
                        record,
                        error="invalid_provider_response",
                        message="Windows returned an invalid status response.",
                    )
                )
            else:
                observations.append(
                    {
                        "launch_id": record.launch_id,
                        **result.data,
                        "simulated": False,
                        "readiness": "not_verified",
                        "error": None,
                    }
                )
        return {"success": True, "observations": observations}

    def inspect_running_applications(
        self,
        applications: Sequence[AuthorizedApplication],
    ) -> dict[str, Any]:
        result = self.provider.inspect_authorized_visible_applications(
            [
                {
                   "application_id": application.application_id,
                   "executable_paths": list(application.authorized_process_paths),
                }
                for application in applications
            ]
        )
        if not isinstance(result, ComputerControlResult):
            return {
                "success": False,
                "error": "invalid_provider_response",
                "message": "Windows returned an invalid application-list response.",
            }
        if not result.success or not isinstance(result.data, list):
            return {
                "success": False,
                "error": result.error.code if result.error else "inspection_unavailable",
                "message": result.error.message if result.error else "Application inspection is unavailable.",
            }
        configured = {application.application_id: application for application in applications}
        entries = []
        for item in result.data:
            if (
                not isinstance(item, dict)
                or set(item) != {
                   "application_id",
                   "process_status",
                   "visible_window_count",
                   "process_count",
                   "foreground",
                }
                or not isinstance(item.get("application_id"), str)
                or item["application_id"] not in configured
                or item.get("process_status") != "running"
                or isinstance(item.get("visible_window_count"), bool)
                or not isinstance(item.get("visible_window_count"), int)
                or item["visible_window_count"] < 0
                or isinstance(item.get("process_count"), bool)
                or not isinstance(item.get("process_count"), int)
                or item["process_count"] < 1
                or not isinstance(item.get("foreground"), bool)
            ):
                return {
                   "success": False,
                   "error": "invalid_provider_response",
                   "message": "Windows returned invalid application status data.",
                }
            application = configured[item["application_id"]]
            entries.append(
                {
                   "application_id": application.application_id,
                   "display_name": application.display_name,
                   "process_status": "running",
                   "visible_window_count": item["visible_window_count"],
                   "process_count": item["process_count"],
                   "foreground": item["foreground"],
                }
            )
        return {"success": True, "applications": entries}


class UnavailableApplicationStatusProvider:
    name = "unavailable"
    simulated = False

    def inspect(
        self,
        _application: AuthorizedApplication,
        _records: Sequence[ApplicationLaunchRecord],
    ) -> dict[str, Any]:
        return {
            "success": False,
            "error": "provider_unavailable",
            "message": "Application status inspection provider is unavailable.",
            "observations": [],
        }


class MockApplicationCloseProvider:
    name = "mock"
    simulated = True

    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self.close_requests: list[str] = []

    def prepare(
        self,
        _application: AuthorizedApplication,
        record: ApplicationLaunchRecord,
    ) -> ComputerControlResult:
        if not self.available:
            return _application_close_failure(
                "provider_unavailable",
                "Mock application closing is unavailable.",
            )
        if not record.simulated or record.provider != self.name:
            return _application_close_failure(
                "tracked_process_unavailable",
                "This launch was not a simulated application launch.",
            )
        return ComputerControlResult(
            success=True,
            operation="prepare_application_close",
            data={"window_ids": ["simulated"], "simulated": True},
        )

    def close(
        self,
        _application: AuthorizedApplication,
        record: ApplicationLaunchRecord,
        _window_id: str,
    ) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return _application_close_failure(
                "task_executor_required",
                "Application closing must run through TaskExecutor.",
            )
        if not self.available:
            return _application_close_failure(
                "provider_unavailable",
                "Mock application closing is unavailable.",
            )
        if not record.simulated or record.provider != self.name:
            return _application_close_failure(
                "tracked_process_unavailable",
                "This launch was not a simulated application launch.",
            )
        self.close_requests.append(record.launch_id)
        return ComputerControlResult(
            success=True,
            operation="close_application",
            data={
                "simulated": True,
                "close_request_submitted": False,
                "lifecycle_status": "simulated_closure",
                "readiness": "not_applicable",
            },
        )


class WindowsApplicationCloseProvider:
    name = "windows"
    simulated = False

    def __init__(self, provider: WindowsComputerControlProvider) -> None:
        if not isinstance(provider, WindowsComputerControlProvider):
            raise TypeError("A Windows computer-inspection provider is required.")
        self.provider = provider

    def prepare(
        self,
        application: AuthorizedApplication,
        record: ApplicationLaunchRecord,
    ) -> ComputerControlResult:
        if record.simulated or record.provider != self.name:
            return _application_close_failure(
                "tracked_process_unavailable",
                "Only a real Windows process launched by JARVIS can be closed.",
            )
        if record.process_id is None or record.process_identity is None:
            if record.process_resolution in {"ambiguous", "unresolved"}:
                return _application_close_failure(
                    "application_ownership_unverified",
                    "Windows could not tie a unique application process to this launch; "
                    "closing is unavailable to avoid affecting an unrelated or pre-existing instance.",
                )
            return _application_close_failure(
                "process_identity_unavailable",
                "The tracked process identity is unavailable.",
            )
        executable_path = record.process_executable_path or application.executable_path
        if not _is_authorized_process_path(application, executable_path):
            return _application_close_failure(
                "application_not_authorized",
                "The tracked process path is not authorized for this application.",
            )
        return self.provider.prepare_authorized_window_close(
            record.process_id,
            expected_executable_path=executable_path,
            expected_process_identity=record.process_identity,
            application_id=application.application_id,
            expected_window_ids=record.window_ids,
            allow_window_replacement=record.process_created_during_launch,
        )

    def close(
        self,
        application: AuthorizedApplication,
        record: ApplicationLaunchRecord,
        window_id: str,
    ) -> ComputerControlResult:
        if record.process_id is None or record.process_identity is None:
            if record.process_resolution in {"ambiguous", "unresolved"}:
                return _application_close_failure(
                    "application_ownership_unverified",
                    "Windows could not tie a unique application process to this launch; "
                    "closing is unavailable to avoid affecting an unrelated or pre-existing instance.",
                )
            return _application_close_failure(
                "process_identity_unavailable",
                "The tracked process identity is unavailable.",
            )
        executable_path = record.process_executable_path or application.executable_path
        if not _is_authorized_process_path(application, executable_path):
            return _application_close_failure(
                "application_not_authorized",
                "The tracked process path is not authorized for this application.",
            )
        return self.provider.request_authorized_window_close(
            record.process_id,
            expected_executable_path=executable_path,
            expected_process_identity=record.process_identity,
            window_id=window_id,
            application_id=application.application_id,
            expected_window_ids=record.window_ids,
            allow_window_replacement=record.process_created_during_launch,
        )


class UnavailableApplicationCloseProvider:
    name = "unavailable"
    simulated = False

    def prepare(
        self,
        _application: AuthorizedApplication,
        _record: ApplicationLaunchRecord,
    ) -> ComputerControlResult:
        return _application_close_failure(
            "provider_unavailable",
            "Application closing provider is unavailable.",
        )

    def close(
        self,
        _application: AuthorizedApplication,
        _record: ApplicationLaunchRecord,
        _window_id: str,
    ) -> ComputerControlResult:
        return _application_close_failure(
            "provider_unavailable",
            "Application closing provider is unavailable.",
        )


class ApplicationCloseClarification(ValueError):
    def __init__(self, clarification: str) -> None:
        super().__init__(clarification)
        self.clarification = clarification


def _application_close_failure(code: str, message: str) -> ComputerControlResult:
    from .models import ComputerControlError

    return ComputerControlResult(
        success=False,
        operation="close_application",
        error=ComputerControlError(code, message),
    )


def _is_authorized_process_path(
    application: AuthorizedApplication,
    executable_path: str,
) -> bool:
    normalized = ntpath.normcase(ntpath.normpath(executable_path))
    return normalized in {
        ntpath.normcase(ntpath.normpath(path))
        for path in application.authorized_process_paths
    }


class ApplicationCloseTool(BaseTool):
    permission_level = PermissionLevel.HIGH_RISK
    parameters = {
        "application_id": "string",
        "launch_id": "string",
        "window_index": "integer or null",
    }
    surface_task_result_message = True
    surface_task_result_data = True
    _base_arguments = {"application_id", "launch_id", "window_index"}
    _bound_arguments = {
        "application_id",
        "launch_id",
        "window_index",
        "_executable_path",
        "_process_id",
        "_process_identity",
        "_window_id",
        "_close_config",
        "_provider_identity",
    }

    def __init__(
        self,
        applications: ApplicationRegistry,
        lifecycle: ApplicationLifecycleRegistry,
        provider: Any,
        *,
        settings: Optional[Settings] = None,
    ) -> None:
        super().__init__(
            "computer_application_close",
            "Request graceful closure of one authorized application window launched by JARVIS.",
        )
        self.applications = applications
        self.lifecycle = lifecycle
        self.provider = provider
        self.settings = settings or get_settings()
        self._close_preflight_lock = threading.Lock()

    def bind_confirmation_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if frozenset(arguments) not in {
            frozenset(self._base_arguments),
            frozenset(self._bound_arguments),
        }:
            raise ValueError("Application close arguments are invalid.")
        application = self.applications.get(arguments.get("application_id"))
        record = self.lifecycle.get(arguments.get("launch_id"))
        window_index = arguments.get("window_index")
        if window_index is not None and (
            isinstance(window_index, bool)
            or not isinstance(window_index, int)
            or not 1 <= window_index <= 10
        ):
            raise ValueError("The selected application window index is invalid.")
        configured = (
            ApplicationRegistry.from_settings(self.settings).get(application.application_id)
            if application is not None
            else None
        )
        if (
            application is None
            or not application.enabled
            or configured != application
            or record is None
            or record.application_id.casefold() != application.application_id.casefold()
        ):
            raise ValueError("The application launch is no longer authorized or tracked.")
        if self.provider.name != record.provider:
            raise ValueError("The configured close provider does not match the tracked launch.")
        if self.provider.name == "windows":
            if self.settings.computer_application_close_enabled is not True:
                raise ValueError("Real application closing is disabled by configuration.")
            if record.simulated:
                raise ValueError("A simulated launch cannot authorize a real application close.")
            prepared = self._prepare_close_target(application, record)
            if not isinstance(prepared, ComputerControlResult) or not prepared.success:
                message = (
                    prepared.error.message
                    if isinstance(prepared, ComputerControlResult) and prepared.error
                    else "The tracked application window is unavailable."
                )
                code = (
                    prepared.error.code
                    if isinstance(prepared, ComputerControlResult) and prepared.error
                    else "target_unavailable"
                )
                if code == "no_eligible_windows":
                    raise ValueError(message)
                raise ValueError(message)
            if not isinstance(prepared.data, dict):
                raise ValueError("Windows returned invalid target-window information.")
            window_ids = prepared.data.get("window_ids")
            if not isinstance(window_ids, list) or not window_ids or any(
                not isinstance(window_id, str) or not window_id.isdigit()
                for window_id in window_ids
            ):
                raise ValueError("Windows returned invalid target-window information.")
            if window_index is None and len(window_ids) > 1:
                choices = ", ".join(
                    f"window {index}" for index in range(1, len(window_ids) + 1)
                )
                raise ApplicationCloseClarification(
                    f"I found {len(window_ids)} visible windows for "
                    f"{application.display_name}. Which one should I close? "
                    f"Choose {choices}."
                )
            selected_index = window_index or 1
            if selected_index > len(window_ids):
                raise ApplicationCloseClarification(
                    f"That window is no longer available for {application.display_name}. "
                    "Which currently visible window should I close?"
                )
            window_id = window_ids[selected_index - 1]
        elif self.provider.name == "mock":
            if not record.simulated:
                raise ValueError("A real application launch cannot use simulated closing.")
            prepared = self.provider.prepare(application, record)
            if not isinstance(prepared, ComputerControlResult) or not prepared.success:
                raise ValueError(
                    prepared.error.message
                    if isinstance(prepared, ComputerControlResult) and prepared.error
                    else "Simulated application closing is unavailable."
                )
            window_id = "simulated"
            selected_index = window_index or 1
        else:
            raise ValueError("The configured application-close provider is unavailable.")

        config_digest = hashlib.sha256(
            json.dumps(
                self.settings.computer_applications,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        close_config = (
            self.settings.computer_application_close_enabled,
            self.settings.computer_application_launch_provider,
            config_digest,
            application.application_id,
            application.display_name,
            record.process_executable_path or application.executable_path,
            record.launch_id,
            record.process_id,
            record.process_identity,
            record.process_resolution,
            record.provider,
            record.simulated,
        )
        bound = {
            "application_id": application.application_id,
            "launch_id": record.launch_id,
            "window_index": selected_index,
            "_executable_path": record.process_executable_path or application.executable_path,
            "_process_id": record.process_id,
            "_process_identity": record.process_identity,
            "_window_id": window_id,
            "_close_config": close_config,
            "_provider_identity": f"{self.provider.name}:{id(self.provider)}",
        }
        if any(
            arguments.get(key) != value
            for key, value in bound.items()
            if key.startswith("_") and key in arguments
        ) or (
            arguments.get("window_index") is not None
            and arguments.get("window_index") != selected_index
        ):
            raise ValueError("The approved application close target changed.")
        return bound

    def _prepare_close_target(
        self,
        application: AuthorizedApplication,
        record: ApplicationLaunchRecord,
    ) -> ComputerControlResult:
        if not self._close_preflight_lock.acquire(blocking=False):
            raise ValueError("Application window inspection is already in progress.")
        results: queue.Queue[ComputerControlResult] = queue.Queue(maxsize=1)

        def inspect() -> None:
            try:
                result = self.provider.prepare(application, record)
                if isinstance(result, ComputerControlResult):
                    results.put(result)
                else:
                    results.put(
                        _application_close_failure(
                            "invalid_provider_response",
                            "Application-close provider returned invalid target information.",
                        )
                    )
            except (OSError, RuntimeError, TypeError, ValueError, AttributeError):
                results.put(
                    _application_close_failure(
                        "inspection_unavailable",
                        "Windows could not verify the tracked application window.",
                    )
                )
            finally:
                self._close_preflight_lock.release()

        context = copy_context()
        thread = threading.Thread(
            target=lambda: context.run(inspect),
            name="jarvis-app-close-preflight",
            daemon=True,
        )
        thread.start()
        thread.join(MAX_APPLICATION_CLOSE_INSPECTION_TIMEOUT_SECONDS)
        if thread.is_alive():
            raise ValueError(
                "Application window inspection exceeded its 2-second limit."
            )
        try:
            return results.get_nowait()
        except queue.Empty:
            raise ValueError("Application window inspection returned no result.")

    def confirmation_preview(self, arguments: dict[str, Any]) -> str:
        application = self.applications.get(arguments.get("application_id"))
        if (
            application is None
            or set(arguments) != self._bound_arguments
            or not isinstance(arguments.get("_window_id"), str)
        ):
            raise ValueError("The application close target is invalid.")
        simulated = self.provider.name == "mock"
        target = (
            "simulated application window"
            if simulated
            else f"visible window {arguments['window_index']}"
        )
        return (
            f"JARVIS requests permission to close {application.display_name} "
            f"({target}). Closing may cause loss of unsaved work. "
            "Windows will receive a graceful close request only; JARVIS will not "
            "force-terminate the process or dismiss application prompts. "
            "Submitting the request does not verify that the application closed. "
            "Do you approve?"
        )

    def execute(self, **kwargs: Any) -> ToolResult:
        if not is_task_executor_invocation():
            return ToolResult(
                success=False,
                message="Application closing must use the authorized TaskExecutor path.",
                error="TASK_EXECUTOR_REQUIRED",
            )
        if set(kwargs) != self._bound_arguments:
            return self._failure(
                "invalid_request",
                "Application close request is invalid.",
            )
        try:
            bound = self.bind_confirmation_arguments(kwargs)
        except (TypeError, ValueError):
            return self._failure(
                "close_target_changed",
                "The authorized application-close target is no longer valid.",
            )
        if bound != kwargs:
            return self._failure(
                "close_target_changed",
                "The authorized application-close target changed after confirmation.",
            )
        application = self.applications.get(bound["application_id"])
        record = self.lifecycle.get(bound["launch_id"])
        if application is None or record is None:
            return self._failure(
                "close_target_changed",
                "The authorized application-close target is no longer tracked.",
            )
        result = self.provider.close(application, record, bound["_window_id"])
        if not isinstance(result, ComputerControlResult):
            return self._failure(
                "invalid_provider_response",
                "Application-close provider returned an invalid response.",
            )
        if not result.success:
            code = result.error.code if result.error else "close_request_failed"
            if code in {"close_request_rejected", "close_request_failed"}:
                self.lifecycle.update_status(record.launch_id, "close_request_rejected")
            elif code in {"process_exited", "process_not_running"}:
                self.lifecycle.update_status(record.launch_id, "process_exited")
            else:
                self.lifecycle.update_status(record.launch_id, "status_unknown")
            return self._failure(
                code,
                result.error.message if result.error else "Application close request failed.",
                data={"application_close_result": result.to_dict()},
            )
        window_status = (
            result.data.get("window_status")
            if isinstance(result.data, dict)
            else None
        )
        status = (
            "simulated_closure"
            if self.provider.name == "mock"
            else "window_closed"
            if window_status == "closed"
            else "close_request_unverified"
        )
        self.lifecycle.update_status(record.launch_id, status)
        state = {
            "application_id": application.application_id,
            "display_name": application.display_name,
            "launch_id": record.launch_id,
            "window_index": bound["window_index"],
            "simulated": self.provider.name == "mock",
            "close_request_submitted": (
                result.data.get("close_request_submitted") is True
                if isinstance(result.data, dict)
                else False
            ),
            "window_status": window_status or "not_applicable",
            "lifecycle_status": status,
            "process_status": "unknown",
        }
        return ToolResult(
            success=True,
            message=_application_close_message(state),
            data={
                "application_close_result": {
                    "success": True,
                    "operation": "close_application",
                    "data": state,
                    "error": None,
                }
            },
        )

    @staticmethod
    def _failure(
        code: str,
        message: str,
        *,
        data: Optional[dict[str, Any]] = None,
    ) -> ToolResult:
        return ToolResult(
            success=False,
            message=message,
            data=data or {
                "application_close_result": {
                    "success": False,
                    "operation": "close_application",
                    "data": None,
                    "error": {"code": code, "message": message},
                }
            },
            error=code.upper(),
        )


def _unknown_observation(
    record: ApplicationLaunchRecord,
    *,
    error: str,
    message: str,
) -> dict[str, Any]:
    return {
        "launch_id": record.launch_id,
        "process_status": "unknown",
        "window_status": "unknown",
        "foreground_status": "unknown",
        "lifecycle_status": "unknown",
        "simulated": False,
        "readiness": "not_verified",
        "error": {"code": error, "message": message},
    }


class ApplicationStatusTool(BaseTool):
    permission_level = PermissionLevel.READ_ONLY
    parameters = {"query": "string", "application_id": "string"}
    surface_task_result_message = True
    surface_task_result_data = True

    def __init__(
        self,
        applications: ApplicationRegistry,
        lifecycle: ApplicationLifecycleRegistry,
        provider: Any,
        *,
        settings: Optional[Settings] = None,
        inspection_timeout_seconds: float = DEFAULT_APPLICATION_INSPECTION_TIMEOUT_SECONDS,
    ) -> None:
        super().__init__(
            "computer_application_status",
            "Inspect lifecycle status for explicitly authorized applications launched by JARVIS.",
        )
        if not isinstance(applications, ApplicationRegistry):
            raise TypeError("An application authorization registry is required.")
        if not isinstance(lifecycle, ApplicationLifecycleRegistry):
            raise TypeError("An application lifecycle registry is required.")
        if (
            isinstance(inspection_timeout_seconds, bool)
            or not isinstance(inspection_timeout_seconds, (int, float))
            or not 0 < inspection_timeout_seconds <= 10
        ):
            raise ValueError("Application inspection timeout must be between 0 and 10 seconds.")
        self.applications = applications
        self.lifecycle = lifecycle
        self.provider = provider
        self.settings = settings or get_settings()
        self.inspection_timeout_seconds = float(inspection_timeout_seconds)
        self._inspection_lock = threading.Lock()

    def execute(self, **kwargs: Any) -> ToolResult:
        if not is_task_executor_invocation():
            return ToolResult(
                success=False,
                message="Application inspection must use the authorized TaskExecutor path.",
                error="TASK_EXECUTOR_REQUIRED",
            )
        if kwargs == {"query": "list"}:
            return self._list_launches()
        if kwargs == {"query": "running_list"}:
            return self._list_running_applications()
        if (
            set(kwargs) != {"query", "application_id"}
            or kwargs.get("query") not in {"running", "foreground"}
            or not isinstance(kwargs.get("application_id"), str)
        ):
            return self._failure(
                "invalid_request",
                "Application status request is invalid.",
            )

        application = self.applications.get(kwargs["application_id"])
        configured = ApplicationRegistry.from_settings(self.settings).get(
            kwargs["application_id"]
        )
        if application is None or not application.enabled or configured != application:
            return self._failure(
                "application_not_authorized",
                "Application is not currently authorized and enabled.",
            )
        records = self.lifecycle.records_for(application.application_id)
        # A reused tab gives us no new window to close. Read-only status
        # can still be checked independently without granting ownership.
        untracked_launch = (
            records
            and records[0].provider == "windows" and not records[0].simulated
            and records[0].process_id is None
            and callable(getattr(self.provider, "inspect_running_applications", None))
        )
        if not records or untracked_launch:
            if callable(getattr(self.provider, "inspect_running_applications", None)):
                inspected = self._inspect_running_bounded([application])
                if not inspected.get("success"):
                    return self._failure(
                        str(inspected.get("error", "inspection_unavailable")),
                        str(inspected.get("message", "Application status is unavailable.")),
                    )
                entries = inspected["applications"]
                running = next(
                    (
                        entry
                        for entry in entries
                        if entry.get("application_id") == application.application_id
                    ),
                    None,
                )
                observation = {
                    "process_status": "running" if running else "unknown",
                    "window_status": (
                        "visible"
                        if running and running.get("visible_window_count", 0) > 0
                        else "not_visible"
                        if running
                        else "unknown"
                    ),
                    "process_count": (
                        running.get("process_count", 1) if running else None
                    ),
                    "visible_window_count": (
                        running.get("visible_window_count", 1) if running else 0
                    ),
                    "foreground_status": (
                        "foreground"
                        if running and running.get("foreground") is True
                        else "not_foreground"
                        if running
                        else "unknown"
                    ),
                    "simulated": False,
                    "readiness": "not_verified",
                    "error": None,
                }
                state = {
                    "application_id": application.application_id,
                    "display_name": application.display_name,
                    "tracked": False,
                    "system_inspected": True,
                    "observations": [observation],
                    "readiness": "not_verified",
                }
                return ToolResult(
                    success=True,
                    message=_application_status_message(state),
                    data={"application_status": state},
                )
            return ToolResult(
                success=True,
                message=(
                    f"JARVIS has no tracked launch of {application.display_name} in this "
                    "process session. No other processes were searched."
                ),
                data={
                    "application_status": {
                        "application_id": application.application_id,
                        "display_name": application.display_name,
                        "tracked": False,
                        "observations": [],
                        "readiness": "not_verified",
                    }
                },
            )

        selected_records = records[:MAX_INSPECTED_APPLICATION_INSTANCES]
        inspected = self._inspect_bounded(application, selected_records)
        if not inspected.get("success"):
            return self._failure(
                str(inspected.get("error", "inspection_unavailable")),
                str(inspected.get("message", "Application status is unavailable.")),
                data={
                    "application_status": {
                        "application_id": application.application_id,
                        "display_name": application.display_name,
                        "tracked": True,
                        "observations": [],
                        "readiness": "not_verified",
                    }
                },
            )
        observations = inspected["observations"]
        for observation in observations:
            if isinstance(observation, dict):
                launch_id = observation.get("launch_id")
                lifecycle_status = observation.get("lifecycle_status")
                if isinstance(launch_id, str) and isinstance(lifecycle_status, str):
                    self.lifecycle.update_status(launch_id, lifecycle_status)
        state = {
            "application_id": application.application_id,
            "display_name": application.display_name,
            "tracked": True,
            "observations": observations,
            "omitted_older_instances": len(records) > len(selected_records),
            "readiness": "not_verified",
        }
        return ToolResult(
            success=True,
            message=_application_status_message(state),
            data={"application_status": state},
        )

    def _list_running_applications(self) -> ToolResult:
        applications = [
            application
            for application in self.applications.entries()
            if application.enabled
            and ApplicationRegistry.from_settings(self.settings).get(
                application.application_id
            )
            == application
        ]
        if not applications:
            response = {
                "running_applications": [],
                "inspection_scope": "no configured applications",
            }
            return ToolResult(
                success=True,
                message="No applications are configured in the authorized application registry.",
                data={"application_status": response},
            )
        if not callable(getattr(self.provider, "inspect_running_applications", None)):
            return self._failure(
                "inspection_unavailable",
                "Running application inspection is unavailable for the configured provider.",
            )
        inspected = self._inspect_running_bounded(applications)
        if not inspected.get("success"):
            return self._failure(
                str(inspected.get("error", "inspection_unavailable")),
                str(inspected.get("message", "Running application inspection failed.")),
            )
        entries = inspected["applications"]
        response = {
            "running_applications": entries,
            "inspection_scope": "visible windows matching configured executable paths",
        }
        return ToolResult(
            success=True,
            message=_running_applications_message(entries),
            data={"application_status": response},
        )

    def _inspect_running_bounded(
        self,
        applications: Sequence[AuthorizedApplication],
    ) -> dict[str, Any]:
        if not self._inspection_lock.acquire(blocking=False):
            return {
                "success": False,
                "error": "inspection_busy",
                "message": "A previous application inspection has not completed.",
            }
        result_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)

        def inspect() -> None:
            try:
                result = self.provider.inspect_running_applications(applications)
                if (
                    not isinstance(result, dict)
                    or result.get("success") is not True
                    or not isinstance(result.get("applications"), list)
                ):
                    if not isinstance(result, dict):
                        result = {
                            "success": False,
                            "error": "invalid_provider_response",
                            "message": "Application status provider returned an invalid result.",
                        }
                result_queue.put(result)
            except (OSError, RuntimeError, TypeError, ValueError, AttributeError) as exc:
                result_queue.put(
                    {
                        "success": False,
                        "error": "inspection_failed",
                        "message": f"Application status inspection failed: {exc}",
                    }
                )
            finally:
                self._inspection_lock.release()

        context = copy_context()
        thread = threading.Thread(
            target=lambda: context.run(inspect),
            name="jarvis-app-status-list",
            daemon=True,
        )
        thread.start()
        thread.join(self.inspection_timeout_seconds)
        if thread.is_alive():
            return {
                "success": False,
                "error": "inspection_timeout",
                "message": (
                    "Application status inspection exceeded its "
                    f"{self.inspection_timeout_seconds:g}-second limit."
                ),
            }
        try:
            result = result_queue.get_nowait()
        except queue.Empty:
            return {
                "success": False,
                "error": "inspection_unavailable",
                "message": "Application status inspection returned no result.",
            }
        if result.get("success") is True:
            allowed = {application.application_id for application in applications}
            entries = result.get("applications")
            if not isinstance(entries, list) or any(
                not isinstance(item, dict)
                or item.get("application_id") not in allowed
                or not isinstance(item.get("display_name"), str)
                for item in entries
            ):
                return {
                    "success": False,
                    "error": "invalid_provider_response",
                    "message": "Application status provider returned invalid application data.",
                }
        return result

    def _inspect_bounded(
        self,
        application: AuthorizedApplication,
        records: Sequence[ApplicationLaunchRecord],
    ) -> dict[str, Any]:
        if not self._inspection_lock.acquire(blocking=False):
            return {
                "success": False,
                "error": "inspection_busy",
                "message": "A previous application inspection has not completed.",
            }
        result_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)

        def inspect() -> None:
            try:
                result = self.provider.inspect(application, records)
                if (
                    not isinstance(result, dict)
                    or not isinstance(result.get("success"), bool)
                    or (result.get("success") and not isinstance(result.get("observations"), list))
                ):
                    result = {
                        "success": False,
                        "error": "invalid_provider_response",
                        "message": "Application status provider returned an invalid result.",
                    }
                elif result["success"] and not self._valid_observations(
                    result["observations"],
                    records,
                ):
                    result = {
                        "success": False,
                        "error": "invalid_provider_response",
                        "message": "Application status provider returned invalid observations.",
                    }
                result_queue.put(result)
            except (OSError, RuntimeError, TypeError, ValueError, AttributeError) as exc:
                result_queue.put(
                    {
                        "success": False,
                        "error": "inspection_failed",
                        "message": f"Application status inspection failed: {exc}",
                    }
                )
            finally:
                self._inspection_lock.release()

        context = copy_context()
        thread = threading.Thread(
            target=lambda: context.run(inspect),
            name="jarvis-app-status",
            daemon=True,
        )
        thread.start()
        thread.join(self.inspection_timeout_seconds)
        if thread.is_alive():
            return {
                "success": False,
                "error": "inspection_timeout",
                "message": (
                    "Application status inspection exceeded its "
                    f"{self.inspection_timeout_seconds:g}-second limit."
                ),
            }
        try:
            return result_queue.get_nowait()
        except queue.Empty:
            return {
                "success": False,
                "error": "inspection_unavailable",
                "message": "Application status inspection returned no result.",
            }

    @staticmethod
    def _valid_observations(
        observations: list[Any],
        records: Sequence[ApplicationLaunchRecord],
    ) -> bool:
        expected_ids = {record.launch_id for record in records}
        if len(observations) != len(expected_ids):
            return False
        seen_ids: set[str] = set()
        allowed_fields = {
            "launch_id",
            "process_status",
            "window_status",
            "foreground_status",
            "lifecycle_status",
            "simulated",
            "readiness",
            "error",
        }
        process_states = {"running", "exited", "unknown", "simulated"}
        window_states = {"visible", "not_visible", "unknown", "disabled", "simulated"}
        foreground_states = {
            "foreground",
            "not_foreground",
            "unknown",
            "simulated",
        }
        lifecycle_states = {
            "launch_initiated",
            "process_running",
            "visible_window_detected",
            "foreground_application",
            "process_exited",
            "pid_reused",
            "simulated_launch",
            "simulated_closure",
            "unknown",
        }
        for observation in observations:
            if not isinstance(observation, dict) or set(observation) - allowed_fields:
                return False
            launch_id = observation.get("launch_id")
            if (
                not isinstance(launch_id, str)
                or launch_id not in expected_ids
                or launch_id in seen_ids
                or observation.get("process_status") not in process_states
                or observation.get("window_status") not in window_states
                or observation.get("foreground_status") not in foreground_states
                or observation.get("lifecycle_status") not in lifecycle_states
                or not isinstance(observation.get("simulated"), bool)
                or observation.get("readiness") != "not_verified"
            ):
                return False
            error = observation.get("error")
            if error is not None and (
                not isinstance(error, dict)
                or set(error) != {"code", "message"}
                or not isinstance(error.get("code"), str)
                or len(error["code"]) > 80
                or not isinstance(error.get("message"), str)
                or len(error["message"]) > 500
            ):
                return False
            seen_ids.add(launch_id)
        return seen_ids == expected_ids

    def _list_launches(self) -> ToolResult:
        records = self.lifecycle.records()
        entries = [
            {
                **record.to_dict(),
                "readiness": "not_verified",
            }
            for record in records
        ]
        state = {
            "tracked": bool(entries),
            "applications": entries,
            "history_limit": self.lifecycle.max_entries,
            "simulated": any(record.simulated for record in records),
        }
        return ToolResult(
            success=True,
            message=_application_launch_list_message(entries),
            data={"application_status": state},
        )

    @staticmethod
    def _failure(
        code: str,
        message: str,
        *,
        data: Optional[dict[str, Any]] = None,
    ) -> ToolResult:
        return ToolResult(
            success=False,
            message=message,
            data=data or {"application_status": {"available": False}},
            error=code.upper(),
        )


def _application_status_message(state: dict[str, Any]) -> str:
    observations = state["observations"]
    parts = []
    for observation in observations:
        if not isinstance(observation, dict):
            continue
        process = observation.get("process_status", "unknown")
        window = observation.get("window_status", "unknown")
        foreground = observation.get("foreground_status", "unknown")
        label = "Simulated observation" if observation.get("simulated") else "Observed status"
        if process == "unknown" and window == "not_visible":
            detail = (
                f"{label}: unable to verify whether the process is running because no "
                "matching visible window was found."
            )
        else:
            detail = f"{label}: process {process}, window {window}, foreground {foreground}."
        error = observation.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            detail += f" {error['message']}"
        if isinstance(observation.get("process_count"), int):
            detail += f" Matching processes: {observation['process_count']}."
        parts.append(detail)
    if not parts:
        parts.append("Application status is unknown.")
    if state.get("omitted_older_instances"):
        parts.append("Some older tracked launches were omitted from this inspection.")
    parts.append("These observations do not verify that the application is responsive.")
    return f"{state['display_name']}: " + " ".join(parts)


def _application_launch_list_message(entries: Sequence[dict[str, Any]]) -> str:
    if not entries:
        return "JARVIS has not tracked any application launches in this process session."
    summaries = []
    for entry in entries:
        if entry.get("simulated") is True:
            state = "simulated only; no real process was started"
        else:
            state = str(entry.get("last_observed_status", "launch initiated")).replace("_", " ")
        summaries.append(f"{entry['display_name']} ({state})")
    return "Applications launched by JARVIS in this process session: " + "; ".join(summaries) + "."


def _running_applications_message(entries: Sequence[dict[str, Any]]) -> str:
    if not entries:
        return (
            "No configured application windows were visible. This does not prove that "
            "those applications are not running; background or packaged processes may "
            "not have a verifiable window."
        )
    names = ", ".join(
        f"{entry['display_name']} ({entry.get('process_count', 1)} process"
        f"{'es' if entry.get('process_count', 1) != 1 else ''})"
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("display_name"), str)
    )
    return (
        f"Visible configured applications: {names}. "
        "Only visible windows matching configured executable paths were checked."
    )


def _application_close_message(state: dict[str, Any]) -> str:
    if state["simulated"]:
        return (
            f"Simulated closure of {state['display_name']}; no real application was closed."
        )
    if state.get("window_status") == "closed":
        return (
            f"Closed {state['display_name']} window {state['window_index']}. "
            "Other windows were not affected."
        )
    if state.get("window_status") == "still_open":
        return (
            f"A graceful close request was sent to {state['display_name']} window "
            f"{state['window_index']}, but it remains open. Any unsaved-work prompt "
            "remains under the application's control."
        )
    return (
        f"A graceful close request was submitted to {state['display_name']} window "
        f"{state['window_index']}. The process may still be running; JARVIS has not "
        "been able to verify closure. Any unsaved-work prompt remains under the application's control."
    )


def present_application_close_response(
    response: dict[str, Any],
    *,
    voice: bool = False,
) -> Optional[str]:
    if not isinstance(response, dict):
        return None
    data = response.get("data")
    if not isinstance(data, dict):
        return None
    display_name = data.get("display_name")
    if not isinstance(display_name, str):
        return None
    if data.get("simulated") is True:
        return (
            f"Simulated closure of {display_name}; no real application was closed."
        )
    if data.get("close_request_submitted") is True:
        window_status = data.get("window_status")
        if window_status == "closed":
            if voice:
                return f"I closed the {display_name} window."
            return _application_close_message(data)
        if window_status == "still_open":
            if voice:
                return (
                    f"The {display_name} window is still open. I left any unsaved-work "
                    "prompt untouched."
                )
            return _application_close_message(data)
        if voice:
            return (
                f"I sent a graceful close request to {display_name}. It may still be "
                "running, and I couldn't verify that it closed. Any unsaved-work "
                "prompt remains under the application's control."
            )
        return _application_close_message(data)
    return None


def present_application_status_response(
    response: dict[str, Any],
    *,
    voice: bool = False,
) -> Optional[str]:
    if not isinstance(response, dict):
        return None
    if "applications" in response:
        entries = response.get("applications")
        if not isinstance(entries, list):
            return None
        names = [
            entry
            for entry in entries
            if isinstance(entry, dict) and isinstance(entry.get("display_name"), str)
        ]
        if not names:
            return (
                "JARVIS has not tracked any application launches in this process session."
            )
        if voice:
            summaries = [
                (
                    f"a simulated launch of {entry['display_name']} (no process was started)"
                    if entry.get("simulated") is True
                    else f"a process launch of {entry['display_name']} "
                    f"(last observed: {str(entry.get('last_observed_status', 'unknown')).replace('_', ' ')})"
                )
                for entry in names[:5]
            ]
            return "JARVIS tracked " + "; ".join(summaries) + "."
        return _application_launch_list_message(entries)
    if "running_applications" in response:
        entries = response.get("running_applications")
        if not isinstance(entries, list):
            return None
        if response.get("inspection_scope") == "no configured applications":
            return "No applications are configured in the authorized application registry."
        names = [
            entry["display_name"]
            for entry in entries
            if isinstance(entry, dict) and isinstance(entry.get("display_name"), str)
        ]
        if not names:
            return (
                "No configured applications with visible windows were found. "
                "This check matches only configured executable paths."
            )
        message = "Visible configured applications: " + ", ".join(names) + "."
        scope = response.get("inspection_scope")
        if isinstance(scope, str):
            message += " Checked " + scope + "."
        return message

    display_name = response.get("display_name")
    observations = response.get("observations")
    if not isinstance(display_name, str) or not isinstance(observations, list):
        return None
    if response.get("tracked") is False and response.get("system_inspected") is not True:
        return (
            f"JARVIS has no tracked launch of {display_name} in this process session. "
            "No other processes were searched."
        )
    parts = []
    for observation in observations:
        if not isinstance(observation, dict):
            continue
        process = observation.get("process_status", "unknown")
        window = observation.get("window_status", "unknown")
        foreground = observation.get("foreground_status", "unknown")
        if observation.get("simulated") is True:
            parts.append(
                f"Simulated observation only: process is {process}; visible window is "
                f"{window}; foreground status is {foreground}. No real OS state was inspected."
            )
        elif voice:
            parts.append(
                f"The process is {process}; a visible window is {window}; foreground "
                f"status is {foreground}."
            )
        else:
            parts.append(
                f"Process: {process}. Visible window: {window}. Foreground: {foreground}."
            )
        error = observation.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            parts.append(error["message"])
    if response.get("omitted_older_instances") is True:
        parts.append("Older tracked launches were omitted.")
    if response.get("system_inspected") is True:
        parts.append(
            "The Windows check covers visible windows matching configured executable paths."
        )
    if voice:
        parts.append("This does not establish that the application is responsive.")
    else:
        parts.append("Process and window observations do not establish application responsiveness.")
    return f"{display_name}: " + " ".join(parts)
