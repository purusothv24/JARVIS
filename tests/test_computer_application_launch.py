from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from app.computer.application_launch import (
    ApplicationLaunchTool,
    ApplicationRegistry,
    AuthorizedApplication,
    MockApplicationLaunchProvider,
    WindowsApplicationLaunchProvider,
    create_application_launch_provider,
    parse_application_launch_request,
)
from app.computer.models import ComputerControlResult
from app.config.settings import Settings
from app.core.jarvis import JarvisCore
from app.core.tooling import ToolRegistry
from app.tasks import DeterministicTaskPlanner, ExecutionContext, TaskEngine, TaskExecutor, TaskStatus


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


def _task_engine(
    settings: Settings,
    provider: Any,
) -> tuple[TaskEngine, ApplicationRegistry]:
    applications = ApplicationRegistry.from_settings(settings)
    tools = ToolRegistry()
    tools.register(
        ApplicationLaunchTool(
            applications,
            provider,
            settings=settings,
        )
    )
    return (
        TaskEngine(
            planner=DeterministicTaskPlanner(
                settings=settings,
                application_registry=applications,
            ),
            executor=TaskExecutor(tool_registry=tools),
        ),
        applications,
    )


def test_application_registry_validates_ids_aliases_and_local_executable_paths() -> None:
    registry = ApplicationRegistry.from_settings(_settings())
    assert registry.resolve("VS Code") == (registry.get("vscode"), "resolved")
    assert registry.resolve("visual studio code")[0].application_id == "vscode"
    assert registry.resolve("unknown")[1] == "unknown"

    with pytest.raises(ValueError, match="Duplicate application ID"):
        ApplicationRegistry(
            [
                AuthorizedApplication("vscode", "Code", (), _APP_CONFIG["executable_path"]),
                AuthorizedApplication("VSCODE", "Another App", (), r"C:\Apps\Other.exe"),
            ]
        )
    with pytest.raises(ValueError, match="must not conflict"):
        ApplicationRegistry(
            [
                AuthorizedApplication("one", "Code", (), r"C:\Apps\One.exe"),
                AuthorizedApplication("two", "Other", ("Code",), r"C:\Apps\Two.exe"),
            ]
        )
    for path in (
        r"\\server\share\Code.exe",
        r"C:\Apps\..\Code.exe",
        r"C:\Apps\Code.exe --flag",
        "Code.exe",
    ):
        with pytest.raises(ValueError):
            AuthorizedApplication("invalid", "Invalid", (), path)


def test_settings_reject_duplicate_aliases_and_invalid_application_paths() -> None:
    second = {
        **_APP_CONFIG,
        "application_id": "other",
        "display_name": "Other",
        "aliases": ["code"],
        "executable_path": r"C:\Apps\Other.exe",
    }
    with pytest.raises(ValueError, match="conflicting aliases"):
        Settings(computer_applications=[dict(_APP_CONFIG), second])
    with pytest.raises(ValueError, match="local .exe"):
        Settings(
            computer_applications=[
                {**_APP_CONFIG, "executable_path": r"\\server\share\Code.exe"}
            ]
        )


def test_launch_request_resolves_only_exact_configured_aliases() -> None:
    apps = [
        _APP_CONFIG,
        {
            "application_id": "chrome",
            "display_name": "Google Chrome",
            "aliases": ["Chrome"],
            "executable_path": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "enabled": True,
        },
        {
            "application_id": "notepad",
            "display_name": "Notepad",
            "aliases": [],
            "executable_path": r"C:\Windows\System32\notepad.exe",
            "enabled": True,
        },
        {
            "application_id": "calculator",
            "display_name": "Calculator",
            "aliases": ["Calc"],
            "executable_path": r"C:\Windows\System32\calc.exe",
            "enabled": True,
        },
    ]
    registry = ApplicationRegistry.from_settings(
        _settings(computer_applications=apps)
    )

    request = parse_application_launch_request("Launch Visual Studio Code.", registry)
    chrome = parse_application_launch_request("Open Chrome.", registry)
    notepad = parse_application_launch_request("Start Notepad.", registry)
    calculator = parse_application_launch_request("Launch Calculator.", registry)
    unknown = parse_application_launch_request("Open C:\\Apps\\Code.exe", registry)
    ambiguous = parse_application_launch_request("Open Code and Notepad", registry)

    assert request.recognized and request.application is not None
    assert request.application.application_id == "vscode"
    assert chrome.application is not None and chrome.application.application_id == "chrome"
    assert notepad.application is not None and notepad.application.application_id == "notepad"
    assert calculator.application is not None and calculator.application.application_id == "calculator"
    assert unknown.recognized and unknown.error == "unknown_application"
    assert ambiguous.recognized and ambiguous.error == "unknown_application"


def test_mock_launch_uses_task_engine_and_never_claims_real_application_started() -> None:
    settings = _settings()
    provider = MockApplicationLaunchProvider()
    engine, _ = _task_engine(settings, provider)

    plan = engine.planner.plan("Open VS Code")
    assert plan.steps[0].tool_name == "computer_application_launch"
    assert plan.specification.retry_policy.max_attempts == 1
    result = engine.submit_plan(plan)

    assert result.success
    assert "Simulated launch" in result.message
    assert "was not opened" in result.message
    assert provider.launches == ["vscode"]
    assert result.metadata["tool_results"]["application_launch_result"]["data"] == {
        "application_id": "vscode",
        "display_name": "Visual Studio Code",
        "simulated": True,
        "process_started": False,
        "readiness": "not_checked",
    }


def test_direct_tool_execution_is_rejected() -> None:
    settings = _settings()
    tool = ApplicationLaunchTool(
        ApplicationRegistry.from_settings(settings),
        MockApplicationLaunchProvider(),
        settings=settings,
    )
    bound = tool.bind_confirmation_arguments({"application_id": "vscode"})

    result = tool.execute(**bound)

    assert result.success is False
    assert result.error == "TASK_EXECUTOR_REQUIRED"


def test_windows_provider_uses_fixed_path_no_shell_or_arguments() -> None:
    calls: list[tuple[Any, ...]] = []

    def fake_popen(*args: Any, **kwargs: Any) -> SimpleNamespace:
        calls.append((args, kwargs))
        return SimpleNamespace(pid=1234)

    application = AuthorizedApplication(
        "vscode",
        "Visual Studio Code",
        ("Code",),
        _APP_CONFIG["executable_path"],
    )
    provider = WindowsApplicationLaunchProvider(
        platform_name="nt",
        popen=fake_popen,
        is_file=lambda path: True,
        resolve_path=lambda path: path,
        process_identity_resolver=lambda process_id: f"test-process:{process_id}",
    )

    result = provider.launch(application)

    assert result.success
    assert calls == [
        (
            ([_APP_CONFIG["executable_path"]],),
            {
                "shell": False,
                "cwd": r"C:\Program Files\Microsoft VS Code",
                "close_fds": True,
            },
        )
    ]
    assert result.data["process_started"] is True
    assert result.data["readiness"] == "not_verified"
    assert result.data["process_id"] == 1234
    assert result.data["process_identity"] == "test-process:1234"


class FakeApplicationProcessResolver:
    def __init__(self, before: list[dict[str, Any]], after: list[dict[str, Any]]) -> None:
        self.before = before
        self.after = after

    def inspect_authorized_application_processes(
        self,
        _application_id: str,
        _executable_paths,
        *,
        additional_process_ids=(),
    ) -> ComputerControlResult:
        return ComputerControlResult(
            success=True,
            operation="inspect_authorized_application_processes",
            data=list(self.after if additional_process_ids else self.before),
        )


def _process(
    process_id: int,
    identity: str,
    path: str,
    window_ids: list[str],
    created_at: datetime,
) -> dict[str, Any]:
    return {
        "process_id": process_id,
        "process_identity": identity,
        "process_creation_time": created_at.isoformat(),
        "executable_path": path,
        "window_ids": window_ids,
    }


def test_windows_launch_resolves_delegated_packaged_process_and_only_new_window() -> None:
    launcher_path = r"C:\Windows\System32\calc.exe"
    package_path = (
        r"C:\Program Files\WindowsApps\Microsoft.WindowsCalculator_11.0"
        r"_8wekyb3d8bbwe\CalculatorApp.exe"
    )
    application = AuthorizedApplication(
        "calculator",
        "Calculator",
        ("Calc",),
        launcher_path,
        process_executable_paths=(package_path,),
    )
    existing = _process(
        200,
        "windows-filetime:200",
        package_path,
        ["501"],
        datetime.now(timezone.utc) - timedelta(hours=1),
    )
    delegated = {
        **existing,
        "window_ids": ["501", "502"],
    }
    resolver = FakeApplicationProcessResolver([existing], [delegated])
    provider = WindowsApplicationLaunchProvider(
        platform_name="nt",
        popen=lambda *_args, **_kwargs: SimpleNamespace(pid=100),
        is_file=lambda _path: True,
        resolve_path=lambda path: path,
        application_resolver=resolver,
    )

    result = provider.launch(application)

    assert result.success
    assert result.data["launcher_process_id"] == 100
    assert result.data["process_id"] == 200
    assert result.data["process_identity"] == "windows-filetime:200"
    assert result.data["process_executable_path"] == package_path
    assert result.data["process_resolution"] == "delegated_correlated"
    assert result.data["process_created_during_launch"] is False
    assert result.data["window_ids"] == ["502"]


def test_windows_launch_waits_for_a_delayed_packaged_calculator_window() -> None:
    launcher_path = r"C:\Windows\System32\calc.exe"
    package_path = (
        r"C:\Program Files\WindowsApps\Microsoft.WindowsCalculator_11.0"
        r"_8wekyb3d8bbwe\CalculatorApp.exe"
    )
    application = AuthorizedApplication(
        "calculator",
        "Calculator",
        ("Calc",),
        launcher_path,
        process_executable_paths=(package_path,),
    )
    candidate = _process(
        200,
        "windows-filetime:200",
        package_path,
        ["502"],
        datetime.now(timezone.utc) + timedelta(seconds=1),
    )

    class DelayedResolver:
        calls = 0

        def inspect_authorized_application_processes(
            self, _application_id, _paths, *, additional_process_ids=()
        ):
            self.calls += 1
            entries = [candidate] if self.calls >= 4 else []
            return ComputerControlResult(
                success=True,
                operation="inspect_authorized_application_processes",
                data=entries,
            )

    clock = [0.0]
    resolver = DelayedResolver()
    provider = WindowsApplicationLaunchProvider(
        platform_name="nt",
        popen=lambda *_args, **_kwargs: SimpleNamespace(pid=100),
        is_file=lambda _path: True,
        resolve_path=lambda path: path,
        application_resolver=resolver,
        startup_timeout_seconds=1.0,
        startup_poll_interval_seconds=0.1,
        monotonic=lambda: clock[0],
        sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )

    result = provider.launch(application)

    assert result.success
    assert resolver.calls == 4
    assert result.data["readiness"] == "verified"
    assert result.data["process_resolution"] == "delegated_correlated"
    assert result.data["process_created_during_launch"] is True
    assert result.data["process_id"] == 200
    assert result.data["window_ids"] == ["502"]


def test_application_launch_plan_propagates_verification_timeout_to_executor() -> None:
    settings = _settings(
        computer_application_launch_timeout_seconds=10.0,
    )

    class SlowMockProvider(MockApplicationLaunchProvider):
        def launch(self, application):
            time.sleep(0.15)
            return super().launch(application)

    engine, _ = _task_engine(settings, SlowMockProvider())
    plan = engine.planner.plan("Open VS Code")

    assert plan.steps[0].parameters["timeout_seconds"] == 12.0
    result = engine.submit_plan(plan)

    assert result.status == TaskStatus.COMPLETED
    assert result.success is True


def test_windows_application_launch_timeout_is_configurable() -> None:
    settings = _settings(
        computer_application_launch_enabled=True,
        computer_application_launch_provider="windows",
        computer_application_launch_timeout_seconds=7.0,
    )

    provider = create_application_launch_provider(
        settings,
        platform_name="nt",
        application_resolver=object(),
    )

    assert isinstance(provider, WindowsApplicationLaunchProvider)
    assert provider.startup_timeout_seconds == 7.0


def test_application_launch_timeout_loads_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("COMPUTER_APPLICATION_LAUNCH_TIMEOUT_SECONDS", "8")

    settings = Settings.from_env()

    assert settings.computer_application_launch_timeout_seconds == 8.0


def test_windows_launch_never_adopts_an_existing_unchanged_application_window() -> None:
    path = r"C:\Windows\System32\notepad.exe"
    application = AuthorizedApplication("notepad", "Notepad", (), path)
    existing = _process(
        200,
        "windows-filetime:200",
        path,
        ["501"],
        datetime.now(timezone.utc) - timedelta(hours=1),
    )
    clock = [0.0]
    provider = WindowsApplicationLaunchProvider(
        platform_name="nt",
        popen=lambda *_args, **_kwargs: SimpleNamespace(pid=100),
        is_file=lambda _path: True,
        resolve_path=lambda value: value,
        application_resolver=FakeApplicationProcessResolver([existing], [existing]),
        startup_timeout_seconds=0.2,
        startup_poll_interval_seconds=0.1,
        monotonic=lambda: clock[0],
        sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )

    result = provider.launch(application)

    assert result.success
    assert result.data["process_resolution"] == "unresolved"
    assert result.data["process_id"] is None
    assert result.data["window_ids"] is None


def test_windows_launch_reports_ambiguous_delegated_processes_without_tracking_them() -> None:
    path = r"C:\Windows\System32\notepad.exe"
    application = AuthorizedApplication("notepad", "Notepad", (), path)
    created_at = datetime.now(timezone.utc) + timedelta(seconds=1)
    candidates = [
        _process(200, "windows-filetime:200", path, ["501"], created_at),
        _process(201, "windows-filetime:201", path, ["502"], created_at),
    ]
    provider = WindowsApplicationLaunchProvider(
        platform_name="nt",
        popen=lambda *_args, **_kwargs: SimpleNamespace(pid=100),
        is_file=lambda _path: True,
        resolve_path=lambda value: value,
        application_resolver=FakeApplicationProcessResolver([], candidates),
    )

    result = provider.launch(application)

    assert result.success
    assert result.data["process_resolution"] == "ambiguous"
    assert result.data["process_id"] is None
    assert result.data["process_identity"] is None


@pytest.mark.parametrize(
    ("application_path", "is_file", "expected_error"),
    [
        (_APP_CONFIG["executable_path"], lambda path: False, "application_unavailable"),
        (r"\\server\share\Code.exe", lambda path: True, "invalid_executable_path"),
    ],
)
def test_windows_provider_rejects_unavailable_or_invalid_executable(
    application_path: str,
    is_file,
    expected_error: str,
) -> None:
    calls: list[str] = []
    application = AuthorizedApplication(
        "vscode",
        "Visual Studio Code",
        (),
        application_path,
    ) if not application_path.startswith("\\\\") else None
    if application is None:
        # Invalid UNC paths are rejected when constructing authorization records.
        with pytest.raises(ValueError):
            AuthorizedApplication("vscode", "Visual Studio Code", (), application_path)
        return
    provider = WindowsApplicationLaunchProvider(
        platform_name="nt",
        popen=lambda *args, **kwargs: calls.append("started"),
        is_file=is_file,
        resolve_path=lambda path: path,
    )

    result = provider.launch(application)

    assert result.success is False
    assert result.error is not None and result.error.code == expected_error
    assert calls == []


def test_windows_provider_is_structurally_unavailable_off_windows() -> None:
    application = AuthorizedApplication(
        "vscode",
        "Visual Studio Code",
        (),
        _APP_CONFIG["executable_path"],
    )
    provider = WindowsApplicationLaunchProvider(
        platform_name="posix",
        popen=lambda *args, **kwargs: pytest.fail("unavailable provider must not launch"),
    )

    result = provider.launch(application)

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "provider_unavailable"


def test_real_launch_requires_confirmation_and_settings_change_invalidates_it() -> None:
    settings = _settings(
        computer_application_launch_enabled=True,
        computer_application_launch_provider="windows",
    )
    core = JarvisCore(settings=settings)
    calls: list[Any] = []
    core._application_launch_provider._popen = lambda *args, **kwargs: calls.append(  # type: ignore[attr-defined]
        (args, kwargs)
    ) or SimpleNamespace(pid=2345)
    core._application_launch_provider._is_file = lambda path: True  # type: ignore[attr-defined]
    core._application_launch_provider._resolve_path = lambda path: path  # type: ignore[attr-defined]

    preview = core.receive_input("Open Code")

    assert "Do you approve?" in preview
    assert "wait up to 10 seconds for process and window verification" in preview
    assert calls == []
    settings.computer_application_launch_enabled = False
    response = core.receive_input("Yes")

    assert "failed" in response.casefold() or "invalid" in response.casefold()
    diagnostics = core.get_request_diagnostics()
    assert diagnostics["intent"] == "application_launch"
    assert diagnostics["recognized_application"] == "Visual Studio Code"
    assert diagnostics["execution_result"] in {"failed", "blocked"}
    assert diagnostics["failure_reason"] is not None
    assert calls == []
    core.shutdown()


def test_real_launch_failure_is_attempted_once_and_unknown_apps_are_rejected() -> None:
    settings = _settings(
        computer_application_launch_enabled=True,
        computer_application_launch_provider="windows",
    )
    core = JarvisCore(settings=settings)
    attempts: list[str] = []

    def failed_start(*args: Any, **kwargs: Any) -> None:
        attempts.append("attempt")
        raise OSError("process start failed")

    core._application_launch_provider.platform_name = "nt"
    core._application_launch_provider.available = True
    core._application_launch_provider._popen = failed_start  # type: ignore[attr-defined]
    core._application_launch_provider._is_file = lambda path: True  # type: ignore[attr-defined]
    core._application_launch_provider._resolve_path = lambda path: path  # type: ignore[attr-defined]
    unknown = core.receive_input("Open Notepad")
    assert "authorized application registry" in unknown

    plan = core.task_engine.planner.plan("Start Code")
    plan.specification.retry_policy.max_attempts = 3
    pending = core.task_engine.submit_plan(plan, ExecutionContext())

    assert pending.status == TaskStatus.CONFIRMATION_REQUIRED
    token = pending.metadata["confirmation_token"]
    assert core.task_engine.approve_confirmation(token)
    failed = core.task_engine.resume_confirmation(token, ExecutionContext())

    assert failed.success is False
    assert "could not initiate" in failed.message
    assert len(attempts) == 1
    core.shutdown()


def test_disabled_application_and_disabled_real_launch_do_not_invoke_provider() -> None:
    disabled_settings = _settings(
        computer_applications=[{**_APP_CONFIG, "enabled": False}],
    )
    disabled_core = JarvisCore(settings=disabled_settings)
    response = disabled_core.receive_input("Open Code")
    assert "disabled" in response.casefold()
    assert disabled_core._application_launch_provider.launches == []
    disabled_core.shutdown()

    real_disabled = _settings(computer_application_launch_provider="windows")
    real_core = JarvisCore(settings=real_disabled)
    response = real_core.receive_input("Open Code")
    assert "disabled by configuration" in response.casefold()
    real_core.shutdown()


@pytest.mark.parametrize("source", ["terminal", "voice"])
def test_core_routes_configured_application_commands_deterministically_and_reports_diagnostics(
    source: str,
) -> None:
    notepad = {
        "application_id": "notepad",
        "display_name": "Notepad",
        "aliases": ["Notepad.exe"],
        "executable_path": r"C:\Windows\System32\notepad.exe",
        "enabled": True,
    }
    core = JarvisCore(
        settings=_settings(
            computer_applications=[notepad],
            computer_application_launch_enabled=True,
        )
    )
    core.conversation_engine.generate_response = lambda *args, **kwargs: pytest.fail(
        "Application commands must not be sent to conversational AI."
    )

    response = core.receive_input("Open Notepad", source=source)
    diagnostics = core.get_request_diagnostics()

    assert "Simulated launch" in response
    assert core._application_launch_provider.launches == ["notepad"]
    assert diagnostics["intent"] == "application_launch"
    assert diagnostics["resolved_intent"] == "launch"
    assert diagnostics["recognized_application"] == "Notepad"
    assert diagnostics["authorization_result"] == "authorized"
    assert diagnostics["execution_result"] == "completed"
    assert diagnostics["failure_reason"] is None
    core.shutdown()


def test_dry_run_does_not_launch_or_request_confirmation() -> None:
    settings = _settings()
    provider = MockApplicationLaunchProvider()
    engine, _ = _task_engine(settings, provider)

    result = engine.submit(
        "Start Code",
        ExecutionContext(dry_run=True),
    )

    assert result.success
    assert result.metadata["dry_run"] is True
    assert provider.launches == []
