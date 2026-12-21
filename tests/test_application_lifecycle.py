from __future__ import annotations

import time
from typing import Any

import pytest

from app.computer.application_launch import ApplicationRegistry, AuthorizedApplication
from app.computer.application_lifecycle import (
    ApplicationLifecycleRegistry,
    ApplicationStatusTool,
    MockApplicationStatusProvider,
    UnavailableApplicationStatusProvider,
    WindowsApplicationStatusProvider,
    parse_application_status_request,
    present_application_status_response,
)
from app.computer.models import ApplicationWindow
from app.computer.windows import WindowsComputerControlProvider
from app.config.settings import Settings
from app.core.jarvis import JarvisCore
from app.core.permissions import PermissionLevel
from app.core.tooling import ToolRegistry
from app.tasks import DeterministicTaskPlanner, ExecutionContext, TaskEngine, TaskExecutor
from app.tool_execution_context import _task_executor_invocation


_APP_CONFIG = {
    "application_id": "vscode",
    "display_name": "Visual Studio Code",
    "aliases": ["VS Code", "Code"],
    "executable_path": r"C:\Program Files\Microsoft VS Code\Code.exe",
    "enabled": True,
}


def _settings(**overrides: Any) -> Settings:
    values = {
        "memory_enabled": False,
        "computer_applications": [dict(_APP_CONFIG)],
    }
    values.update(overrides)
    return Settings(**values)


def _application() -> AuthorizedApplication:
    return ApplicationRegistry.from_settings(_settings()).get("vscode")


def _record(
    lifecycle: ApplicationLifecycleRegistry,
    *,
    process_id: int | None = None,
    process_identity: str | None = None,
    simulated: bool = True,
    provider: str = "mock",
) -> str:
    return lifecycle.record_launch(
        _application(),
        provider=provider,
        simulated=simulated,
        process_id=process_id,
        process_identity=process_identity,
    ).launch_id


def _engine(
    settings: Settings,
    lifecycle: ApplicationLifecycleRegistry,
    provider: Any,
) -> TaskEngine:
    applications = ApplicationRegistry.from_settings(settings)
    tools = ToolRegistry()
    tools.register(
        ApplicationStatusTool(
            applications,
            lifecycle,
            provider,
            settings=settings,
        )
    )
    return TaskEngine(
        planner=DeterministicTaskPlanner(
            settings=settings,
            application_registry=applications,
        ),
        executor=TaskExecutor(tool_registry=tools),
    )


class FakeWindowsInspectionApi:
    def __init__(self) -> None:
        self.metadata: dict[str, Any] = {
            "status": "available",
            "executable_path": _APP_CONFIG["executable_path"],
            "process_identity": "windows-filetime:12345",
            "process_status": "running",
        }
        self.windows = [
            ApplicationWindow(
                "window-1",
                "",
                "process:1234",
                focused=True,
                process_id=1234,
            )
        ]
        self.foreground = self.windows[0]
        self.calls: list[str] = []

    def get_process_metadata(self, process_id: int, *, include_path: bool = False):
        self.calls.append("process")
        return dict(self.metadata)

    def get_windows_for_process(self, process_id: int, *, max_count: int = 10):
        self.calls.append("windows")
        return [window for window in self.windows if window.process_id == process_id][:max_count]

    def get_active_window(self, *, include_title: bool = True):
        self.calls.append("foreground")
        return self.foreground

    def list_windows(self, *, max_count: int | None = None, include_title: bool = True):
        self.calls.append("list")
        return self.windows[:max_count] if max_count is not None else list(self.windows)

    def list_processes(self, *, max_count: int = 4096):
        import ntpath
        name = ntpath.basename(self.metadata["executable_path"])
        return [{"process_id": pid, "executable_name": name}
                for pid in sorted({1234, *(w.process_id for w in self.windows)})][:max_count]


def test_registry_tracks_only_bounded_process_local_launch_history() -> None:
    lifecycle = ApplicationLifecycleRegistry(max_entries=2)
    first = _record(lifecycle)
    second = _record(lifecycle, simulated=False, provider="windows")
    third = _record(lifecycle)

    assert len(lifecycle.records()) == 2
    assert {record.launch_id for record in lifecycle.records()} == {second, third}
    assert first not in {record.launch_id for record in lifecycle.records()}
    assert lifecycle.records_for("VSCODE")[0].launch_id == third


def test_status_request_parser_routes_supported_queries_and_lists() -> None:
    registry = ApplicationRegistry.from_settings(_settings())

    assert parse_application_status_request("Is Code running?", registry).query == "running"
    assert parse_application_status_request(
        "Did Visual Studio Code open?", registry
    ).application.application_id == "vscode"
    assert parse_application_status_request(
        "Has VS Code started?", registry
    ).query == "running"
    assert parse_application_status_request(
        "Is Code the active application?", registry
    ).query == "foreground"
    assert parse_application_status_request(
        "Show me the applications you launched.", registry
    ).query == "list"
    assert parse_application_status_request(
        "Show running applications", registry
    ).query == "running_list"
    assert parse_application_status_request(
        "Which applications are running?", registry
    ).query == "running_list"
    assert parse_application_status_request(
        "Is Code open?", registry
    ).query == "running"
    assert parse_application_status_request(
        "Is that running?", registry
    ).error == "ambiguous_application"
    assert parse_application_status_request(
        "Is Notepad running?", registry
    ).error == "unknown_application"


@pytest.mark.parametrize("answer", ["Yes.", "NO!"])
def test_standalone_confirmation_answers_do_not_route_to_ai(answer: str) -> None:
    core = JarvisCore(settings=_settings())
    ai_requests: list[str] = []
    core.conversation_engine.generate_response = (
        lambda _context, prompt, **_kwargs: ai_requests.append(prompt) or "AI response"
    )

    response = core.receive_input(answer)

    assert response == "There is no pending confirmation, so no action was taken."
    assert ai_requests == []


def test_running_application_list_is_safe_when_allowlist_is_empty() -> None:
    settings = _settings(computer_applications=[])
    result = _engine(
        settings,
        ApplicationLifecycleRegistry(),
        MockApplicationStatusProvider(),
    ).submit("Show running applications", ExecutionContext())

    assert result.success
    assert "no applications are configured" in result.message.casefold()


def test_status_tool_reports_only_visible_processes_matching_allowlisted_paths() -> None:
    settings = _settings(
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    api = FakeWindowsInspectionApi()
    provider = WindowsApplicationStatusProvider(
        WindowsComputerControlProvider(
            settings=settings,
            enabled=True,
            platform_name="win32",
            windows_api=api,
        )
    )
    lifecycle = ApplicationLifecycleRegistry()
    result = _engine(settings, lifecycle, provider).submit(
        "Show running applications",
        ExecutionContext(),
    )

    assert result.success
    state = result.metadata["tool_results"]["application_status"]["running_applications"]
    assert state == [
        {
            "application_id": "vscode",
            "display_name": "Visual Studio Code",
            "process_status": "running",
            "visible_window_count": 1,
            "process_count": 1,
            "foreground": True,
        }
    ]
    assert api.calls.count("list") == 1
    assert "process:1234" not in repr(state)


def test_running_status_counts_multiple_instances_and_packaged_executable_paths() -> None:
    package_path = (
        r"C:\Program Files\WindowsApps\Microsoft.WindowsNotepad_11.0"
        r"_8wekyb3d8bbwe\Notepad\Notepad.exe"
    )
    settings = _settings(
        computer_applications=[
            {
                **_APP_CONFIG,
                "application_id": "notepad",
                "display_name": "Notepad",
                "aliases": ["Text Editor"],
                "executable_path": r"C:\Windows\System32\notepad.exe",
                "process_executable_paths": [package_path],
            }
        ],
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    api = FakeWindowsInspectionApi()
    api.metadata["executable_path"] = package_path
    api.windows.append(
        ApplicationWindow(
            "window-2",
            "",
            "process:5678",
            focused=False,
            process_id=5678,
        )
    )
    provider = WindowsApplicationStatusProvider(
        WindowsComputerControlProvider(
            settings=settings,
            enabled=True,
            platform_name="win32",
            windows_api=api,
        )
    )

    result = _engine(settings, ApplicationLifecycleRegistry(), provider).submit(
        "Is Text Editor open?",
        ExecutionContext(),
    )

    assert result.success
    state = result.metadata["tool_results"]["application_status"]
    assert state["application_id"] == "notepad"
    assert state["observations"][0]["process_status"] == "running"
    assert state["observations"][0]["process_count"] == 2
    assert state["observations"][0]["visible_window_count"] == 2


def test_running_process_without_a_visible_window_is_reported_accurately() -> None:
    settings = _settings(
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    api = FakeWindowsInspectionApi()
    api.windows = []
    provider = WindowsApplicationStatusProvider(
        WindowsComputerControlProvider(
            settings=settings,
            enabled=True,
            platform_name="win32",
            windows_api=api,
        )
    )

    result = _engine(settings, ApplicationLifecycleRegistry(), provider).submit(
        "Is Code running?",
        ExecutionContext(),
    )

    assert result.success
    assert "process running" in result.message.casefold()
    assert "window not_visible" in result.message.casefold()
    assert "not running" not in result.message.casefold()


def test_untracked_application_status_uses_bounded_windows_discovery() -> None:
    settings = _settings(
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    api = FakeWindowsInspectionApi()
    provider = WindowsApplicationStatusProvider(
        WindowsComputerControlProvider(
            settings=settings,
            enabled=True,
            platform_name="win32",
            windows_api=api,
        )
    )
    result = _engine(settings, ApplicationLifecycleRegistry(), provider).submit(
        "Is VS Code running?",
        ExecutionContext(),
    )

    assert result.success
    response = result.metadata["tool_results"]["application_status"]
    assert response["tracked"] is False
    assert response["system_inspected"] is True
    assert response["observations"][0]["process_status"] == "running"


def test_unverified_visible_process_does_not_claim_an_application_is_not_running() -> None:
    settings = _settings(
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    api = FakeWindowsInspectionApi()
    api.metadata["status"] = "unavailable"
    provider = WindowsApplicationStatusProvider(
        WindowsComputerControlProvider(
            settings=settings,
            enabled=True,
            platform_name="win32",
            windows_api=api,
        )
    )

    result = _engine(settings, ApplicationLifecycleRegistry(), provider).submit(
        "Show running applications",
        ExecutionContext(),
    )

    assert result.success is False
    assert "could not verify" in result.message.casefold()
    assert "not running" not in result.message.casefold()


def test_running_process_without_a_window_is_not_reported_as_unknown() -> None:
    settings = _settings(
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    api = FakeWindowsInspectionApi()
    api.windows = []
    provider = WindowsApplicationStatusProvider(
        WindowsComputerControlProvider(
            settings=settings,
            enabled=True,
            platform_name="win32",
            windows_api=api,
        )
    )

    result = _engine(settings, ApplicationLifecycleRegistry(), provider).submit(
        "Is VS Code running?",
        ExecutionContext(),
    )

    assert result.success
    response = result.metadata["tool_results"]["application_status"]
    assert response["observations"][0]["process_status"] == "running"
    assert response["observations"][0]["window_status"] == "not_visible"


def test_core_routes_running_application_queries_without_conversational_ai() -> None:
    settings = _settings(
        computer_application_launch_enabled=True,
        computer_application_launch_provider="windows",
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    core = JarvisCore(settings=settings)
    provider = core._application_status_provider.provider
    provider.platform_name = "win32"
    provider._windows_api = FakeWindowsInspectionApi()
    core.conversation_engine.generate_response = lambda *args, **kwargs: pytest.fail(
        "Application status requests must not be sent to conversational AI."
    )

    response = core.receive_input("Show running applications", source="voice")

    assert "Visual Studio Code" in response
    assert "visible windows matching configured executable paths" in response
    core.shutdown()


def test_mock_status_transitions_and_shared_terminal_voice_presentation() -> None:
    settings = _settings()
    core = JarvisCore(settings=settings)
    lifecycle = core._application_lifecycle_registry
    status_provider = core._application_status_provider
    assert isinstance(status_provider, MockApplicationStatusProvider)
    status_provider.set_transitions(
        "vscode",
        [
            {
                "process_status": "running",
                "window_status": "visible",
                "foreground_status": "not_foreground",
                "lifecycle_status": "visible_window_detected",
            },
            {
                "process_status": "running",
                "window_status": "visible",
                "foreground_status": "foreground",
                "lifecycle_status": "foreground_application",
            },
        ],
    )

    launch_response = core.receive_input("Open Code")
    terminal_response = core.receive_input("Is Code running?")
    voice_response = core.receive_input(
        "Is Code the active application?",
        source="voice",
    )
    voice_list = core.receive_input(
        "Show me the applications you launched",
        source="voice",
    )

    assert "Simulated launch" in launch_response
    assert "simulated" in terminal_response.casefold()
    assert "no real os state" in terminal_response.casefold()
    assert "foreground status is foreground" in voice_response.casefold()
    assert "responsive" in voice_response.casefold()
    assert "simulated launch" in voice_list.casefold()
    assert "no process was started" in voice_list.casefold()
    assert len(lifecycle.records()) == 1
    assert lifecycle.records()[0].last_observed_status == "foreground_application"
    core.shutdown()


def test_status_list_and_untracked_application_never_search_other_processes() -> None:
    settings = _settings()
    core = JarvisCore(settings=settings)
    untracked = core.receive_input("Is Code running?")
    listed = core.receive_input("Show me the applications you launched")

    assert "no tracked launch" in untracked.casefold()
    assert "no other processes were searched" in untracked.casefold()
    assert "has not tracked any" in listed.casefold()
    assert core._application_status_provider is not None
    unauthorized = core.receive_input("Is Notepad running?")
    assert "not in JARVIS's authorized application registry" in unauthorized
    core.shutdown()


def test_real_status_request_uses_tracked_pid_through_core_and_task_engine() -> None:
    settings = _settings(
        computer_application_launch_enabled=True,
        computer_application_launch_provider="windows",
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    core = JarvisCore(settings=settings)
    provider = core._application_status_provider
    assert isinstance(provider, WindowsApplicationStatusProvider)
    api = FakeWindowsInspectionApi()
    provider.provider.platform_name = "win32"
    provider.provider._windows_api = api
    core._application_lifecycle_registry.record_launch(
        _application(),
        provider="windows",
        simulated=False,
        process_id=1234,
        process_identity="windows-filetime:12345",
    )

    response = core.receive_input("Is Code running?")

    assert "Process: running." in response
    assert "Visible window: visible." in response
    assert "Foreground: foreground." in response
    assert "responsiveness" in response
    assert api.calls == ["process", "windows", "foreground"]
    core.shutdown()


def test_text_and_voice_status_requests_bypass_conversational_ai() -> None:
    settings = _settings(
        computer_applications=[
            {
                "application_id": "notepad",
                "display_name": "Notepad",
                "aliases": ["Text Editor"],
                "executable_path": r"C:\Windows\System32\notepad.exe",
                "enabled": True,
            }
        ],
        computer_application_launch_enabled=True,
        computer_application_launch_provider="windows",
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    core = JarvisCore(settings=settings)
    provider = core._application_status_provider
    assert isinstance(provider, WindowsApplicationStatusProvider)
    provider.provider.platform_name = "win32"
    api = FakeWindowsInspectionApi()
    api.metadata["executable_path"] = r"C:\Windows\System32\notepad.exe"
    provider.provider._windows_api = api
    core.conversation_engine.generate_response = lambda *args, **kwargs: pytest.fail(
        "Application status requests must not be sent to conversational AI."
    )

    text_response = core.receive_input("Is Notepad running?")
    voice_response = core.receive_input(
        "Which applications are running?",
        source="voice",
    )

    assert "Notepad" in text_response
    assert "running" in text_response.casefold()
    assert "Notepad" in voice_response
    assert "visible windows matching configured executable paths" in voice_response
    core.shutdown()


def test_opt_in_application_diagnostics_are_sanitized_and_include_status_resolution() -> None:
    settings = _settings(
        computer_application_diagnostics_enabled=True,
        computer_application_launch_enabled=True,
        computer_application_launch_provider="windows",
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    core = JarvisCore(settings=settings)
    provider = core._application_status_provider
    assert isinstance(provider, WindowsApplicationStatusProvider)
    provider.provider.platform_name = "win32"
    provider.provider._windows_api = FakeWindowsInspectionApi()

    core.receive_input("Is Code running?", source="voice")
    diagnostics = core.get_request_diagnostics()

    assert diagnostics["sanitized_transcript"] == "running Visual Studio Code"
    assert diagnostics["alias_resolution"] == "resolved"
    assert diagnostics["status_lookup_result"] == "running"
    assert diagnostics["window_matching_result"] == "not_available"
    assert "1234" not in repr(diagnostics)
    assert "window-1" not in repr(diagnostics)
    core.shutdown()


def test_windows_status_checks_tracked_identity_windows_and_foreground_only() -> None:
    api = FakeWindowsInspectionApi()
    windows_provider = WindowsComputerControlProvider(
        settings=Settings(
            computer_control_enabled=True,
            computer_windows_inspection_enabled=True,
            computer_windows_visible_windows_enabled=True,
        ),
        platform_name="win32",
        windows_api=api,
    )

    with _task_executor_invocation():
        result = windows_provider.inspect_authorized_process(
            1234,
            expected_executable_path=_APP_CONFIG["executable_path"],
            expected_process_identity="windows-filetime:12345",
        )

    assert result.success
    assert result.data == {
        "process_status": "running",
        "window_status": "visible",
        "foreground_status": "foreground",
        "lifecycle_status": "foreground_application",
        "error": None,
    }
    assert api.calls == ["process", "windows", "foreground"]


@pytest.mark.parametrize(
    ("metadata", "expected_status", "expected_calls"),
    [
        (
            {"status": "unavailable", "error_code": "process_exited"},
            "process_exited",
            ["process"],
        ),
        (
            {
                "status": "available",
                "executable_path": _APP_CONFIG["executable_path"],
                "process_identity": "windows-filetime:pid-reused",
                "process_status": "running",
            },
            "pid_reused",
            ["process"],
        ),
    ],
)
def test_windows_status_handles_exited_processes_and_pid_reuse(
    metadata: dict[str, Any],
    expected_status: str,
    expected_calls: list[str],
) -> None:
    api = FakeWindowsInspectionApi()
    api.metadata = metadata
    provider = WindowsComputerControlProvider(
        settings=Settings(
            computer_control_enabled=True,
            computer_windows_inspection_enabled=True,
        ),
        platform_name="win32",
        windows_api=api,
    )

    with _task_executor_invocation():
        result = provider.inspect_authorized_process(
            1234,
            expected_executable_path=_APP_CONFIG["executable_path"],
            expected_process_identity="windows-filetime:12345",
        )

    assert result.success
    assert result.data["lifecycle_status"] == expected_status
    assert api.calls == expected_calls


def test_windows_status_is_disabled_without_opt_in_and_direct_calls_are_rejected() -> None:
    api = FakeWindowsInspectionApi()
    provider = WindowsComputerControlProvider(
        settings=Settings(computer_control_enabled=True),
        platform_name="win32",
        windows_api=api,
    )
    direct = provider.inspect_authorized_process(
        1234,
        expected_executable_path=_APP_CONFIG["executable_path"],
        expected_process_identity="windows-filetime:12345",
    )

    assert direct.success is False
    assert direct.error.code == "task_executor_required"
    with _task_executor_invocation():
        disabled = provider.inspect_authorized_process(
            1234,
            expected_executable_path=_APP_CONFIG["executable_path"],
            expected_process_identity="windows-filetime:12345",
        )
    assert disabled.error.code == "inspection_disabled"
    assert api.calls == []


def test_windows_visible_window_inspection_obeys_existing_opt_in() -> None:
    api = FakeWindowsInspectionApi()
    provider = WindowsComputerControlProvider(
        settings=Settings(
            computer_control_enabled=True,
            computer_windows_inspection_enabled=True,
            computer_windows_visible_windows_enabled=False,
        ),
        platform_name="win32",
        windows_api=api,
    )

    with _task_executor_invocation():
        result = provider.inspect_authorized_process(
            1234,
            expected_executable_path=_APP_CONFIG["executable_path"],
            expected_process_identity="windows-filetime:12345",
        )

    assert result.success
    assert result.data["window_status"] == "disabled"
    assert result.data["foreground_status"] == "foreground"
    assert api.calls == ["process", "foreground"]


def test_status_tool_uses_read_only_task_path_and_rejects_direct_execution() -> None:
    settings = _settings()
    applications = ApplicationRegistry.from_settings(settings)
    lifecycle = ApplicationLifecycleRegistry()
    _record(lifecycle)
    provider = MockApplicationStatusProvider()
    tool = ApplicationStatusTool(applications, lifecycle, provider, settings=settings)
    tools = ToolRegistry()
    tools.register(tool)
    assert tools.validate_permission(
        "computer_application_status",
        PermissionLevel.READ_ONLY,
    )
    assert tool.execute(query="running", application_id="vscode").error == (
        "TASK_EXECUTOR_REQUIRED"
    )

    engine = _engine(settings, lifecycle, provider)
    result = engine.submit("Is Code running?", ExecutionContext())

    assert result.success
    assert "application_status" in result.metadata["tool_results"]


def test_dry_run_does_not_inspect_application_status() -> None:
    class CountingProvider(MockApplicationStatusProvider):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def inspect(self, application, records):
            self.calls += 1
            return super().inspect(application, records)

    settings = _settings()
    lifecycle = ApplicationLifecycleRegistry()
    _record(lifecycle)
    provider = CountingProvider()
    engine = _engine(settings, lifecycle, provider)

    result = engine.submit(
        "Is Code running?",
        ExecutionContext(dry_run=True, timeout_seconds=3),
    )

    assert result.success
    assert result.metadata["dry_run"] is True
    assert provider.calls == 0


def test_unavailable_status_provider_returns_structured_failure() -> None:
    settings = _settings()
    applications = ApplicationRegistry.from_settings(settings)
    lifecycle = ApplicationLifecycleRegistry()
    _record(lifecycle, simulated=False, provider="windows")
    engine = _engine(settings, lifecycle, UnavailableApplicationStatusProvider())

    result = engine.submit("Is Code running?", ExecutionContext(timeout_seconds=3))

    assert result.success is False
    assert result.error == "PROVIDER_UNAVAILABLE"
    assert "provider is unavailable" in result.message.casefold()


def test_application_status_inspection_timeout_is_structured_and_bounded() -> None:
    class SlowProvider:
        calls = 0

        def inspect(self, application, records):
            self.calls += 1
            time.sleep(0.15)
            return {"success": True, "observations": []}

    settings = _settings()
    applications = ApplicationRegistry.from_settings(settings)
    lifecycle = ApplicationLifecycleRegistry()
    _record(lifecycle)
    tool = ApplicationStatusTool(
        applications,
        lifecycle,
        SlowProvider(),
        settings=settings,
        inspection_timeout_seconds=0.01,
    )
    tools = ToolRegistry()
    tools.register(tool)
    engine = TaskEngine(
        planner=DeterministicTaskPlanner(
            settings=settings,
            application_registry=applications,
        ),
        executor=TaskExecutor(tool_registry=tools),
    )
    started = time.monotonic()

    result = engine.submit("Is Code running?", ExecutionContext(timeout_seconds=3))

    assert result.success is False
    assert "exceeded" in result.message.casefold()
    assert time.monotonic() - started < 0.1
