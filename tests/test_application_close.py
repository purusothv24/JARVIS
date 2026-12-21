from __future__ import annotations

from typing import Any

import pytest

from app.computer.application_launch import ApplicationRegistry
from app.computer.application_lifecycle import (
    ApplicationCloseTool,
    ApplicationLifecycleRegistry,
    MockApplicationCloseProvider,
    UnavailableApplicationCloseProvider,
    WindowsApplicationCloseProvider,
)
from app.computer.models import ApplicationWindow, ComputerControlError, ComputerControlResult
from app.computer.windows import WindowsComputerControlProvider, _WindowsDesktopApi
from app.config.settings import Settings
from app.core.jarvis import JarvisCore
from app.core.permissions import PermissionLevel
from app.core.tooling import ToolRegistry
from app.tasks import (
    DeterministicTaskPlanner,
    ExecutionContext,
    TaskEngine,
    TaskExecutor,
    TaskStatus,
)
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


def _app():
    return ApplicationRegistry.from_settings(_settings()).get("vscode")


def _record(
    lifecycle: ApplicationLifecycleRegistry,
    *,
    provider: str = "mock",
    simulated: bool = True,
    process_id: int | None = None,
    process_identity: str | None = None,
):
    return lifecycle.record_launch(
        _app(),
        provider=provider,
        simulated=simulated,
        process_id=process_id,
        process_identity=process_identity,
    )


class FakeCloseWindowsApi:
    def __init__(
        self,
        *,
        window_ids: list[str] | None = None,
        owner_process_id: int = 1234,
        process_identity: str = "windows-filetime:100",
    ) -> None:
        self.window_ids = window_ids or ["501"]
        self.owner_process_id = owner_process_id
        self.process_identity = process_identity
        self.process_path = _APP_CONFIG["executable_path"]
        self.process_status = "running"
        self.close_calls: list[tuple[str, int]] = []
        self.calls: list[str] = []
        self.accept_close = True
        self.close_removes_window = False

    def get_process_metadata(self, process_id: int, *, include_path: bool = False):
        self.calls.append("process")
        return {
            "status": "available",
            "executable_path": self.process_path if include_path else None,
            "process_identity": self.process_identity,
            "process_status": self.process_status,
        }

    def get_windows_for_process(self, process_id: int, *, max_count: int = 10):
        self.calls.append("windows")
        return [
            ApplicationWindow(
                window_id,
                "",
                f"process:{self.owner_process_id}",
                focused=False,
                process_id=self.owner_process_id,
            )
            for window_id in self.window_ids[:max_count]
        ]

    def request_graceful_window_close(
        self,
        window_id: str,
        *,
        expected_process_id: int,
        expected_executable_path: str,
        expected_process_identity: str,
    ) -> bool:
        self.calls.append("close")
        self.close_calls.append((window_id, expected_process_id))
        accepted = (
            self.accept_close
            and self.owner_process_id == expected_process_id
            and self.process_path == expected_executable_path
            and self.process_identity == expected_process_identity
        )
        if accepted and self.close_removes_window:
            self.window_ids = [
                candidate for candidate in self.window_ids if candidate != window_id
            ]
        return accepted


def _windows_provider(settings: Settings, api: FakeCloseWindowsApi):
    inspection = WindowsComputerControlProvider(
        settings=settings,
        platform_name="win32",
        windows_api=api,
    )
    return WindowsApplicationCloseProvider(inspection)


def _engine(
    settings: Settings,
    lifecycle: ApplicationLifecycleRegistry,
    close_provider: Any,
) -> TaskEngine:
    applications = ApplicationRegistry.from_settings(settings)
    tools = ToolRegistry()
    tools.register(
        ApplicationCloseTool(
            applications,
            lifecycle,
            close_provider,
            settings=settings,
        )
    )
    return TaskEngine(
        planner=DeterministicTaskPlanner(
            settings=settings,
            application_registry=applications,
            application_lifecycle_registry=lifecycle,
        ),
        executor=TaskExecutor(tool_registry=tools),
    )


def _approve(engine: TaskEngine, result):
    assert result.status == TaskStatus.CONFIRMATION_REQUIRED
    token = result.metadata["confirmation_token"]
    assert engine.approve_confirmation(token)
    return engine.resume_confirmation(token, ExecutionContext(timeout_seconds=5))


def test_simulated_close_requires_confirmation_and_updates_lifecycle() -> None:
    settings = _settings()
    lifecycle = ApplicationLifecycleRegistry()
    record = _record(lifecycle)
    provider = MockApplicationCloseProvider()
    engine = _engine(settings, lifecycle, provider)

    pending = engine.submit("Close Code", ExecutionContext(timeout_seconds=5))

    assert pending.status == TaskStatus.CONFIRMATION_REQUIRED
    assert "unsaved work" in pending.message.casefold()
    assert "will not force-terminate" in pending.message.casefold()
    assert provider.close_requests == []
    completed = _approve(engine, pending)

    assert completed.success
    assert "simulated closure" in completed.message.casefold()
    assert "no real application was closed" in completed.message.casefold()
    assert provider.close_requests == [record.launch_id]
    assert lifecycle.get(record.launch_id).last_observed_status == "simulated_closure"


def test_close_the_application_just_opened_resolves_latest_tracked_launch() -> None:
    settings = _settings()
    lifecycle = ApplicationLifecycleRegistry()
    record = _record(lifecycle)
    plan = DeterministicTaskPlanner(
        settings=settings,
        application_registry=ApplicationRegistry.from_settings(settings),
        application_lifecycle_registry=lifecycle,
    ).plan("Close the application you just opened")

    assert plan.steps[0].parameters["application_id"] == "vscode"
    assert plan.steps[0].parameters["launch_id"] == record.launch_id


def test_close_rejects_untracked_and_unauthorized_targets() -> None:
    settings = _settings()
    lifecycle = ApplicationLifecycleRegistry()
    engine = _engine(settings, lifecycle, MockApplicationCloseProvider())

    untracked = engine.submit("Close Code")
    unauthorized = engine.submit("Close Notepad")

    assert untracked.success is False
    assert "no tracked launch" in untracked.message.casefold()
    assert unauthorized.success is False
    assert "authorized application registry" in unauthorized.message.casefold()


def test_windows_graceful_close_is_confirmation_bound_and_never_claims_exit() -> None:
    settings = _settings(
        computer_application_launch_provider="windows",
        computer_application_close_enabled=True,
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    lifecycle = ApplicationLifecycleRegistry()
    record = _record(
        lifecycle,
        provider="windows",
        simulated=False,
        process_id=1234,
        process_identity="windows-filetime:100",
    )
    api = FakeCloseWindowsApi()
    provider = _windows_provider(settings, api)
    engine = _engine(settings, lifecycle, provider)

    pending = engine.submit("Close Visual Studio Code", ExecutionContext(timeout_seconds=5))

    assert pending.status == TaskStatus.CONFIRMATION_REQUIRED
    assert "window 1" in pending.message
    assert "unsaved work" in pending.message.casefold()
    assert api.close_calls == []
    result = _approve(engine, pending)

    assert result.success
    assert "remains open" in result.message.casefold()
    assert (
        result.metadata["tool_results"]["application_close_result"]["data"][
            "window_status"
        ]
        == "still_open"
    )
    assert "unsaved-work prompt" in result.message.casefold()
    assert api.close_calls == [("501", 1234)]
    assert lifecycle.get(record.launch_id).last_observed_status == "close_request_unverified"


def test_close_verifies_the_confirmed_window_closed() -> None:
    settings = _settings(
        computer_application_launch_provider="windows",
        computer_application_close_enabled=True,
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    lifecycle = ApplicationLifecycleRegistry()
    record = _record(
        lifecycle,
        provider="windows",
        simulated=False,
        process_id=1234,
        process_identity="windows-filetime:100",
    )
    api = FakeCloseWindowsApi()
    api.close_removes_window = True
    engine = _engine(settings, lifecycle, _windows_provider(settings, api))
    pending = engine.submit("Close Code", ExecutionContext(timeout_seconds=5))
    result = _approve(engine, pending)

    assert result.success
    assert "closed visual studio code window 1" in result.message.casefold()
    assert result.metadata["tool_results"]["application_close_result"]["data"][
        "window_status"
    ] == "closed"
    assert lifecycle.get(record.launch_id).last_observed_status == "window_closed"


def test_delegated_application_close_targets_only_the_new_window() -> None:
    settings = _settings(
        computer_application_launch_provider="windows",
        computer_application_close_enabled=True,
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    lifecycle = ApplicationLifecycleRegistry()
    lifecycle.record_launch(
        _app(),
        provider="windows",
        simulated=False,
        process_id=1234,
        process_identity="windows-filetime:100",
        process_resolution="delegated_correlated",
        window_ids=["502"],
    )
    api = FakeCloseWindowsApi(window_ids=["501", "502"])
    engine = _engine(settings, lifecycle, _windows_provider(settings, api))

    pending = engine.submit("Close Code", ExecutionContext(timeout_seconds=5))

    assert pending.status == TaskStatus.CONFIRMATION_REQUIRED
    assert "window 1" in pending.message
    assert "window 2" not in pending.message
    result = _approve(engine, pending)

    assert result.success
    assert api.close_calls == [("502", 1234)]


def test_single_replacement_window_can_be_confirmed_and_closed() -> None:
    settings = _settings(
        computer_application_launch_provider="windows",
        computer_application_close_enabled=True,
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    lifecycle = ApplicationLifecycleRegistry()
    lifecycle.record_launch(
        _app(),
        provider="windows",
        simulated=False,
        process_id=1234,
        process_identity="windows-filetime:100",
        process_resolution="direct",
        process_created_during_launch=True,
        window_ids=["501"],
    )
    api = FakeCloseWindowsApi(window_ids=["777"])
    engine = _engine(settings, lifecycle, _windows_provider(settings, api))

    pending = engine.submit("Close Code", ExecutionContext(timeout_seconds=5))

    assert pending.status == TaskStatus.CONFIRMATION_REQUIRED
    result = _approve(engine, pending)
    assert result.success
    assert api.close_calls == [("777", 1234)]


def test_multiple_replacement_windows_are_not_selected_implicitly() -> None:
    settings = _settings(
        computer_application_launch_provider="windows",
        computer_application_close_enabled=True,
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    lifecycle = ApplicationLifecycleRegistry()
    lifecycle.record_launch(
        _app(),
        provider="windows",
        simulated=False,
        process_id=1234,
        process_identity="windows-filetime:100",
        window_ids=["501"],
    )
    api = FakeCloseWindowsApi(window_ids=["777", "778"])
    engine = _engine(settings, lifecycle, _windows_provider(settings, api))

    result = engine.submit("Close Code", ExecutionContext(timeout_seconds=5))

    assert result.status == TaskStatus.FAILED
    assert "multiple current windows" in result.message.casefold()
    assert api.close_calls == []


def test_ambiguous_launch_ownership_fails_closed_before_close_preflight() -> None:
    settings = _settings(
        computer_application_launch_provider="windows",
        computer_application_close_enabled=True,
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    lifecycle = ApplicationLifecycleRegistry()
    record = lifecycle.record_launch(
        _app(),
        provider="windows",
        simulated=False,
        process_resolution="ambiguous",
    )
    api = FakeCloseWindowsApi()
    provider = _windows_provider(settings, api)

    with _task_executor_invocation():
        result = provider.prepare(_app(), record)

    assert result.success is False
    assert result.error.code == "application_ownership_unverified"
    assert "unrelated or pre-existing" in result.error.message
    assert api.close_calls == []


def test_ambiguous_close_reports_ownership_limitation_to_user() -> None:
    settings = _settings(
        computer_application_launch_provider="windows",
        computer_application_close_enabled=True,
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    core = JarvisCore(settings=settings)
    api = FakeCloseWindowsApi()
    core._application_close_provider.provider.platform_name = "win32"
    core._application_close_provider.provider._windows_api = api
    core._application_lifecycle_registry.record_launch(
        _app(),
        provider="windows",
        simulated=False,
        process_resolution="ambiguous",
    )

    response = core.receive_input("Close Code")

    assert "could not tie a unique application process" in response.casefold()
    assert api.close_calls == []
    core.shutdown()


def test_real_close_disabled_by_default_and_direct_tool_execution_is_rejected() -> None:
    settings = _settings(
        computer_application_launch_provider="windows",
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    lifecycle = ApplicationLifecycleRegistry()
    _record(
        lifecycle,
        provider="windows",
        simulated=False,
        process_id=1234,
        process_identity="windows-filetime:100",
    )
    api = FakeCloseWindowsApi()
    provider = _windows_provider(settings, api)
    applications = ApplicationRegistry.from_settings(settings)
    tool = ApplicationCloseTool(applications, lifecycle, provider, settings=settings)
    assert tool.permission_level == PermissionLevel.HIGH_RISK
    direct = tool.execute(application_id="vscode")
    assert direct.error == "TASK_EXECUTOR_REQUIRED"
    engine = _engine(settings, lifecycle, provider)

    result = engine.submit("Close Code", ExecutionContext(timeout_seconds=5))

    assert result.success is False
    assert "disabled by configuration" in result.message.casefold()
    assert api.close_calls == []


def test_ambiguous_windows_request_clarification_before_confirmation() -> None:
    settings = _settings(
        computer_application_launch_provider="windows",
        computer_application_close_enabled=True,
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    lifecycle = ApplicationLifecycleRegistry()
    _record(
        lifecycle,
        provider="windows",
        simulated=False,
        process_id=1234,
        process_identity="windows-filetime:100",
    )
    api = FakeCloseWindowsApi(window_ids=["501", "502"])
    provider = _windows_provider(settings, api)
    engine = _engine(settings, lifecycle, provider)

    result = engine.submit("Close Code", ExecutionContext(timeout_seconds=5))

    assert result.error == "CLARIFICATION_REQUIRED"
    assert "which one should i close" in result.message.casefold()
    assert "window 1" in result.message.casefold()
    assert api.close_calls == []


def test_changed_window_identity_after_approval_invalidates_confirmation() -> None:
    settings = _settings(
        computer_application_launch_provider="windows",
        computer_application_close_enabled=True,
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    lifecycle = ApplicationLifecycleRegistry()
    _record(
        lifecycle,
        provider="windows",
        simulated=False,
        process_id=1234,
        process_identity="windows-filetime:100",
    )
    api = FakeCloseWindowsApi(window_ids=["501"])
    engine = _engine(settings, lifecycle, _windows_provider(settings, api))
    pending = engine.submit("Close Code", ExecutionContext(timeout_seconds=5))
    token = pending.metadata["confirmation_token"]
    assert engine.approve_confirmation(token)
    api.window_ids = ["777"]

    result = engine.resume_confirmation(token, ExecutionContext(timeout_seconds=5))

    assert result.success is False
    assert result.error == "CONFIRMATION_OPERATION_CHANGED"
    assert api.close_calls == []


@pytest.mark.parametrize(
    ("owner", "identity", "expected_error"),
    [
        (9999, "windows-filetime:100", "Windows returned invalid target-window information."),
        (1234, "windows-filetime:reused", "The tracked process identity or executable changed."),
    ],
)
def test_changed_process_or_window_ownership_is_rejected(
    owner: int,
    identity: str,
    expected_error: str,
) -> None:
    settings = _settings(
        computer_application_launch_provider="windows",
        computer_application_close_enabled=True,
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    api = FakeCloseWindowsApi(owner_process_id=owner, process_identity=identity)
    provider = _windows_provider(settings, api)
    with _task_executor_invocation():
        result = provider.prepare(
            _app(),
            _record(
                ApplicationLifecycleRegistry(),
                provider="windows",
                simulated=False,
                process_id=1234,
                process_identity="windows-filetime:100",
            ),
        )

    assert result.success is False
    assert result.error.message == expected_error
    assert api.close_calls == []


def test_close_request_rejected_updates_lifecycle_without_claiming_exit() -> None:
    settings = _settings(
        computer_application_launch_provider="windows",
        computer_application_close_enabled=True,
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    lifecycle = ApplicationLifecycleRegistry()
    record = _record(
        lifecycle,
        provider="windows",
        simulated=False,
        process_id=1234,
        process_identity="windows-filetime:100",
    )
    api = FakeCloseWindowsApi()
    api.accept_close = False
    engine = _engine(settings, lifecycle, _windows_provider(settings, api))
    pending = engine.submit("Close Code", ExecutionContext(timeout_seconds=5))
    result = _approve(engine, pending)

    assert result.success is False
    assert result.error == "CLOSE_REQUEST_REJECTED"
    assert lifecycle.get(record.launch_id).last_observed_status == "close_request_rejected"


def test_dry_run_does_not_inspect_or_close_windows() -> None:
    settings = _settings(
        computer_application_launch_provider="windows",
        computer_application_close_enabled=True,
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    lifecycle = ApplicationLifecycleRegistry()
    _record(
        lifecycle,
        provider="windows",
        simulated=False,
        process_id=1234,
        process_identity="windows-filetime:100",
    )
    api = FakeCloseWindowsApi()
    engine = _engine(settings, lifecycle, _windows_provider(settings, api))

    result = engine.submit(
        "Close Code",
        ExecutionContext(dry_run=True, timeout_seconds=5),
    )

    assert result.success
    assert api.calls == []
    assert api.close_calls == []


def test_close_dialogue_clarifies_window_then_requires_confirmation() -> None:
    settings = _settings(
        computer_application_launch_provider="windows",
        computer_application_close_enabled=True,
        computer_control_enabled=True,
        computer_windows_inspection_enabled=True,
        computer_windows_visible_windows_enabled=True,
    )
    core = JarvisCore(settings=settings)
    api = FakeCloseWindowsApi(window_ids=["501", "502"])
    core._application_close_provider.provider.platform_name = "win32"
    core._application_close_provider.provider._windows_api = api
    core._application_lifecycle_registry.record_launch(
        _app(),
        provider="windows",
        simulated=False,
        process_id=1234,
        process_identity="windows-filetime:100",
    )

    clarification = core.receive_input("Close Code")
    confirmation = core.receive_input("window 2")

    assert "which one should i close" in clarification.casefold()
    assert "do you approve" in confirmation.casefold()
    assert "window 2" in confirmation.casefold()
    assert api.close_calls == []
    approved = core.receive_input("Yes")

    assert "remains open" in approved.casefold()
    assert api.close_calls == [("502", 1234)]
    core.shutdown()


def test_windows_api_posts_only_wm_close_to_owned_window() -> None:
    import ctypes
    from ctypes import wintypes

    class FakeFunction:
        def __init__(self, callback):
            self.callback = callback
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self.callback(*args)

    class User32:
        def __init__(self):
            self.messages = []
            self.IsWindow = FakeFunction(lambda handle: True)
            self.IsWindowVisible = FakeFunction(lambda handle: True)
            self.GetWindowThreadProcessId = FakeFunction(self.get_owner)
            self.PostMessageW = FakeFunction(self.post)

        @staticmethod
        def get_owner(handle, output):
            import ctypes
            from ctypes import wintypes

            ctypes.cast(output, ctypes.POINTER(wintypes.DWORD)).contents.value = 1234
            return 1

        def post(self, handle, message, _wparam, _lparam):
            self.messages.append((int(handle.value), message))
            return True

    class Kernel32:
        def __init__(self):
            self.closed = []
            self.OpenProcess = FakeFunction(lambda _access, _inherit, _pid: 77)
            self.QueryFullProcessImageNameW = FakeFunction(self.query_path)
            self.GetProcessTimes = FakeFunction(self.process_times)
            self.GetExitCodeProcess = FakeFunction(self.exit_code)
            self.CloseHandle = FakeFunction(self.close_handle)

        @staticmethod
        def query_path(_handle, _flags, buffer, length):
            buffer.value = _APP_CONFIG["executable_path"]
            ctypes.cast(length, ctypes.POINTER(wintypes.DWORD)).contents.value = len(
                buffer.value
            )
            return True

        @staticmethod
        def process_times(_handle, creation, _exit, _kernel, _user):
            file_time = ctypes.cast(
                creation,
                ctypes.POINTER(wintypes.FILETIME),
            ).contents
            file_time.dwHighDateTime = 0
            file_time.dwLowDateTime = 100
            return True

        @staticmethod
        def exit_code(_handle, code):
            ctypes.cast(code, ctypes.POINTER(wintypes.DWORD)).contents.value = 259
            return True

        def close_handle(self, handle):
            self.closed.append(handle)
            return True

    api = _WindowsDesktopApi.__new__(_WindowsDesktopApi)
    api._user32 = User32()
    api._kernel32 = Kernel32()

    with _task_executor_invocation():
        accepted = api.request_graceful_window_close(
            "501",
            expected_process_id=1234,
            expected_executable_path=_APP_CONFIG["executable_path"],
            expected_process_identity="windows-filetime:100",
        )

    assert accepted
    assert api._user32.messages == [(501, 0x0010)]
    assert api._kernel32.closed == [77]

