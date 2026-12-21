from __future__ import annotations

import ctypes
from ctypes import wintypes
from typing import Any

import pytest

from app.computer import (
    ApplicationWindow,
    ComputerControlProvider,
    ComputerControlProviderRegistry,
    ScreenDimensions,
    Screenshot,
    WindowsComputerControlProvider,
    create_computer_control_provider,
    create_computer_control_provider_registry,
)
from app.tool_execution_context import _task_executor_invocation
from app.config.settings import Settings
from app.core.jarvis import JarvisCore
from app.core.permissions import PermissionLevel
from app.computer.windows import _PROCESS_QUERY_LIMITED_INFORMATION, _WindowsDesktopApi

class FakeWindowsApi:
    def __init__(self) -> None:
        self.dimensions = ScreenDimensions(1600, 900)
        self.active_window = ApplicationWindow(
            "100",
            "Editor",
            "process:1000",
            focused=True,
            process_id=1000,
        )
        self.windows = [
            self.active_window,
            ApplicationWindow("200", "Browser", "process:2000", process_id=2000),
        ]
        self.calls: list[str] = []
        self.title_reads: list[bool] = []
        self.list_limits: list[int | None] = []
        self.process_metadata_calls: list[tuple[int, bool]] = []
        self.process_metadata_result: dict[str, Any] = {
            "status": "available",
            "executable_filename": "Code.exe",
            "application_display_name": "Visual Studio Code",
            "executable_path": None,
            "process_identity": "windows-filetime:4294967298",
            "process_status": "running",
            "error_code": None,
        }

    def get_screen_dimensions(self) -> ScreenDimensions:
        self.calls.append("get_screen_dimensions")
        return self.dimensions

    def get_active_window(self, *, include_title: bool = True) -> ApplicationWindow:
        self.calls.append("get_active_window")
        self.title_reads.append(include_title)
        if include_title:
            return self.active_window
        return ApplicationWindow(
            self.active_window.window_id,
            "",
            self.active_window.application,
            focused=self.active_window.focused,
            process_id=self.active_window.process_id,
        )

    def get_process_metadata(
        self,
        process_id: int,
        *,
        include_path: bool = False,
    ) -> dict[str, Any]:
        self.calls.append("get_process_metadata")
        self.process_metadata_calls.append((process_id, include_path))
        result = dict(self.process_metadata_result)
        if include_path and result.get("status") == "available":
            result["executable_path"] = (
                r"C:\Program Files\Microsoft VS Code\Code.exe"
            )
        return result

    def list_windows(
        self,
        *,
        max_count: int | None = None,
        include_title: bool = True,
    ) -> list[ApplicationWindow]:
        self.calls.append("list_windows")
        self.list_limits.append(max_count)
        self.title_reads.append(include_title)
        windows = self.windows if max_count is None else self.windows[:max_count]
        if include_title:
            return windows
        return [
            ApplicationWindow(
                window.window_id,
                "",
                window.application,
                focused=window.focused,
                process_id=window.process_id,
            )
            for window in windows
        ]

    def get_windows_for_process(
        self,
        process_id: int,
        *,
        max_count: int = 10,
    ) -> list[ApplicationWindow]:
        self.calls.append("get_windows_for_process")
        return [
            window
            for window in self.windows
            if window.process_id == process_id
        ][:max_count]


class FakeWin32Function:
    def __init__(self, callback: Any) -> None:
        self.callback = callback
        self.argtypes: Any = None
        self.restype: Any = None

    def __call__(self, *args: Any) -> Any:
        return self.callback(*args)


class FakeKernel32:
    def __init__(
        self,
        *,
        open_success: bool = True,
        query_success: bool = True,
    ) -> None:
        self.closed_handles: list[Any] = []
        self.open_calls: list[tuple[int, bool, int]] = []
        self.image_path = r"C:\Program Files\Microsoft VS Code\Code.exe"
        self.open_success = open_success
        self.query_success = query_success
        self.OpenProcess = FakeWin32Function(self.open_process)
        self.QueryFullProcessImageNameW = FakeWin32Function(self.query_image_path)
        self.GetProcessTimes = FakeWin32Function(self.get_process_times)
        self.GetExitCodeProcess = FakeWin32Function(self.get_exit_code)
        self.CloseHandle = FakeWin32Function(self.close_handle)

    def open_process(self, access: int, inherit: bool, process_id: int) -> int:
        self.open_calls.append((access, inherit, process_id))
        return 1234 if self.open_success else 0

    def query_image_path(
        self,
        _handle: Any,
        _flags: int,
        path_buffer: Any,
        path_length: Any,
    ) -> bool:
        if not self.query_success:
            return False
        path_buffer.value = self.image_path
        ctypes.cast(path_length, ctypes.POINTER(wintypes.DWORD)).contents.value = len(
            self.image_path
        )
        return True

    def close_handle(self, handle: Any) -> bool:
        self.closed_handles.append(handle)
        return True

    @staticmethod
    def get_process_times(
        _handle: Any,
        creation: Any,
        _exit: Any,
        _kernel: Any,
        _user: Any,
    ) -> bool:
        creation_time = ctypes.cast(
            creation,
            ctypes.POINTER(wintypes.FILETIME),
        ).contents
        creation_time.dwHighDateTime = 1
        creation_time.dwLowDateTime = 2
        return True

    @staticmethod
    def get_exit_code(_handle: Any, exit_code: Any) -> bool:
        ctypes.cast(exit_code, ctypes.POINTER(wintypes.DWORD)).contents.value = 259
        return True


def make_windows_api_adapter(kernel32: FakeKernel32) -> _WindowsDesktopApi:
    adapter = _WindowsDesktopApi.__new__(_WindowsDesktopApi)
    adapter._kernel32 = kernel32
    return adapter


def make_provider(
    api: FakeWindowsApi | None = None,
    *,
    enabled: bool = True,
    screenshot_enabled: bool = False,
    inspection_enabled: bool = False,
    titles_enabled: bool = False,
    visible_windows_enabled: bool = False,
    max_visible_windows: int = 10,
    identity_resolution_enabled: bool = True,
    executable_path_enabled: bool = False,
    screenshot_capture: Any = None,
    platform_name: str = "win32",
) -> tuple[WindowsComputerControlProvider, FakeWindowsApi]:
    windows_api = api or FakeWindowsApi()
    provider = WindowsComputerControlProvider(
        settings=Settings(
            computer_control_enabled=enabled,
            computer_control_screenshot_enabled=screenshot_enabled,
            computer_windows_inspection_enabled=inspection_enabled,
            computer_windows_window_titles_enabled=titles_enabled,
            computer_windows_visible_windows_enabled=visible_windows_enabled,
            computer_windows_max_visible_windows=max_visible_windows,
            computer_windows_application_identity_enabled=identity_resolution_enabled,
            computer_windows_executable_path_enabled=executable_path_enabled,
        ),
        platform_name=platform_name,
        windows_api=windows_api,
        screenshot_capture=screenshot_capture,
    )
    return provider, windows_api


@pytest.mark.parametrize(
    ("image_path", "display_name"),
    [
        (r"C:\Program Files\Microsoft VS Code\Code.exe", "Visual Studio Code"),
        (r"C:\Program Files\Google\Chrome\Application\chrome.exe", "Google Chrome"),
        (r"C:\Windows\System32\notepad.exe", "Notepad"),
    ],
)
def test_windows_api_resolves_only_foreground_executable_metadata(
    image_path: str,
    display_name: str,
) -> None:
    kernel32 = FakeKernel32()
    kernel32.image_path = image_path
    api = make_windows_api_adapter(kernel32)

    metadata = api.get_process_metadata(1000)

    assert kernel32.open_calls == [
        (_PROCESS_QUERY_LIMITED_INFORMATION, False, 1000)
    ]
    assert metadata == {
        "status": "available",
        "executable_filename": image_path.rsplit("\\", 1)[-1],
        "application_display_name": display_name,
        "executable_path": None,
        "process_identity": "windows-filetime:4294967298",
        "process_creation_time": "1601-01-01T00:07:09.496729+00:00",
        "process_status": "running",
        "error_code": None,
    }
    assert kernel32.closed_handles == [1234]


def test_windows_api_discloses_process_path_only_when_requested() -> None:
    kernel32 = FakeKernel32()
    api = make_windows_api_adapter(kernel32)

    metadata = api.get_process_metadata(1000, include_path=True)

    assert metadata["executable_path"] == kernel32.image_path
    assert kernel32.closed_handles == [1234]


def test_windows_api_closes_process_handle_when_metadata_query_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kernel32 = FakeKernel32(query_success=False)
    api = make_windows_api_adapter(kernel32)
    monkeypatch.setattr("app.computer.windows.ctypes.get_last_error", lambda: 5, raising=False)

    metadata = api.get_process_metadata(1000)

    assert metadata == {"status": "unavailable", "error_code": "access_denied"}
    assert kernel32.closed_handles == [1234]


def test_windows_api_closes_process_handle_when_query_raises() -> None:
    kernel32 = FakeKernel32()

    def raise_query_error(*_args: Any) -> None:
        raise OSError("query failed")

    kernel32.QueryFullProcessImageNameW = FakeWin32Function(raise_query_error)
    api = make_windows_api_adapter(kernel32)

    with pytest.raises(OSError, match="query failed"):
        api.get_process_metadata(1000)

    assert kernel32.closed_handles == [1234]


def test_windows_api_reports_access_denied_without_leaking_or_closing_a_missing_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kernel32 = FakeKernel32(open_success=False)
    api = make_windows_api_adapter(kernel32)
    monkeypatch.setattr("app.computer.windows.ctypes.get_last_error", lambda: 5, raising=False)

    metadata = api.get_process_metadata(1000)

    assert metadata == {"status": "unavailable", "error_code": "access_denied"}
    assert kernel32.open_calls == [
        (_PROCESS_QUERY_LIMITED_INFORMATION, False, 1000)
    ]
    assert kernel32.closed_handles == []


def test_windows_api_does_not_open_invalid_process_ids() -> None:
    kernel32 = FakeKernel32()
    api = make_windows_api_adapter(kernel32)

    metadata = api.get_process_metadata(0)

    assert metadata == {"status": "unavailable", "error_code": "invalid_process_id"}
    assert kernel32.open_calls == []
    assert kernel32.closed_handles == []


def test_windows_provider_implements_interface_and_reads_screen_dimensions() -> None:
    provider, api = make_provider(inspection_enabled=True)

    result = provider.get_screen_dimensions()

    assert isinstance(provider, ComputerControlProvider)
    assert result.success is True
    assert result.data == ScreenDimensions(1600, 900)
    assert api.calls == ["get_screen_dimensions"]


def test_windows_provider_reads_active_window() -> None:
    provider, api = make_provider(inspection_enabled=True, titles_enabled=True)

    result = provider.get_active_window()

    assert result.success is True
    assert result.data == api.active_window
    assert result.data.focused is True
    assert api.calls == ["get_active_window"]


def test_windows_provider_hides_titles_and_blocks_disabled_window_enumeration() -> None:
    provider, api = make_provider(inspection_enabled=True)

    active = provider.get_active_window()
    windows = provider.list_windows()

    assert active.success is True
    assert active.data.title == ""
    assert api.title_reads == [False]
    assert windows.success is False
    assert windows.error is not None
    assert windows.error.code == "window_enumeration_disabled"
    assert api.calls == ["get_active_window"]


def test_windows_provider_enumerates_visible_windows() -> None:
    provider, api = make_provider(
        inspection_enabled=True,
        titles_enabled=True,
        visible_windows_enabled=True,
    )

    result = provider.list_windows()

    assert result.success is True
    assert result.data == api.windows
    assert len(result.data) == 2
    assert api.calls == ["list_windows"]


def test_screenshot_is_rejected_without_capture_when_disabled() -> None:
    captured: list[bool] = []
    provider, api = make_provider(
        screenshot_capture=lambda: captured.append(True) or b"png-data",
        screenshot_enabled=False,
        inspection_enabled=True,
    )

    with _task_executor_invocation():
        result = provider.capture_screenshot()

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "screenshot_disabled"
    assert captured == []
    assert api.calls == []


def test_screenshot_requires_general_computer_control_opt_in() -> None:
    captured: list[bool] = []
    provider, api = make_provider(
        enabled=False,
        screenshot_enabled=True,
        inspection_enabled=True,
        screenshot_capture=lambda: captured.append(True) or b"png-data",
    )

    with _task_executor_invocation():
        result = provider.capture_screenshot()

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "provider_disabled"
    assert captured == []
    assert api.calls == []


def test_screenshot_enabled_returns_in_memory_image_bytes() -> None:
    provider, api = make_provider(
        screenshot_enabled=True,
        inspection_enabled=True,
        screenshot_capture=lambda: b"mock-png-bytes",
    )

    with _task_executor_invocation():
        result = provider.capture_screenshot()

    assert result.success is True
    assert isinstance(result.data, Screenshot)
    assert result.data.image_data == b"mock-png-bytes"
    assert result.data.is_mock is False
    assert (result.data.width, result.data.height) == (1600, 900)
    assert api.calls == ["get_screen_dimensions"]


def test_missing_windows_api_returns_structured_dependency_error(monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _ = make_provider(inspection_enabled=True)

    def missing_api():
        raise ImportError("user32 unavailable")

    monkeypatch.setattr("app.computer.windows._WindowsDesktopApi", missing_api)
    provider._windows_api = None

    result = provider.get_screen_dimensions()

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "dependency_unavailable"
    assert "user32 unavailable" in result.error.message


def test_missing_pillow_returns_structured_screenshot_dependency_error() -> None:
    provider, _ = make_provider(screenshot_enabled=True, inspection_enabled=True)

    def missing_capture() -> bytes:
        raise ImportError("Pillow unavailable")

    provider._screenshot_capture = missing_capture
    with _task_executor_invocation():
        result = provider.capture_screenshot()

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "dependency_unavailable"


def test_screenshot_capture_requires_task_executor_invocation() -> None:
    captured: list[bool] = []
    provider, api = make_provider(
        screenshot_enabled=True,
        inspection_enabled=True,
        screenshot_capture=lambda: captured.append(True) or b"png-data",
    )

    result = provider.capture_screenshot()

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "task_executor_required"
    assert captured == []
    assert api.calls == []


def test_non_windows_provider_reports_unavailable_without_api_calls() -> None:
    provider, api = make_provider(platform_name="linux", inspection_enabled=True)

    status = provider.get_status()
    result = provider.get_screen_dimensions()

    assert status["available"] is False
    assert status["configuration_valid"] is False
    assert result.success is False
    assert result.error is not None
    assert result.error.code == "platform_unsupported"
    assert api.calls == []


def test_provider_is_disabled_by_default_and_mock_remains_cross_platform() -> None:
    settings = Settings()
    registry = create_computer_control_provider_registry(settings, platform_name="linux")

    selected = create_computer_control_provider(settings, registry=registry)
    windows = registry.get("windows")
    mock = registry.get("mock")

    assert selected is mock
    assert windows.get_status()["available"] is False
    assert mock.get_status()["available"] is True
    assert mock.get_screen_dimensions().success is True


@pytest.mark.parametrize(
    ("method_name", "args"),
    [
        ("move_mouse", (0, 0)),
        ("click", (0, 0)),
        ("double_click", (0, 0)),
        ("right_click", (0, 0)),
        ("scroll", (1,)),
        ("type_text", ("text",)),
        ("press_key", ("enter",)),
        ("press_shortcut", (["ctrl", "c"],)),
        ("read_clipboard_text", ()),
        ("write_clipboard_text", ("text",)),
        ("focus_window", ("100",)),
        ("minimize_window", ("100",)),
        ("maximize_window", ("100",)),
        ("restore_window", ("100",)),
        ("close_window", ("100",)),
    ],
)
def test_windows_provider_rejects_unsupported_operations(method_name: str, args: tuple[Any, ...]) -> None:
    provider, api = make_provider()

    result = getattr(provider, method_name)(*args)

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "unsupported_operation"
    assert api.calls == []


def test_windows_provider_still_rejects_input_with_application_identifier() -> None:
    provider, api = make_provider()

    results = [
        provider.move_mouse(1, 2, application_id="editor"),
        provider.click(1, 2, application_id="editor"),
        provider.type_text("text", application_id="editor"),
        provider.press_key("enter", application_id="editor"),
    ]

    assert all(result.success is False for result in results)
    assert all(result.error is not None and result.error.code == "unsupported_operation" for result in results)
    assert api.calls == []


def test_windows_state_inspection_reports_foreground_process_and_resolution() -> None:
    provider, api = make_provider(inspection_enabled=True)

    result = provider.inspect_state()

    assert result.success is True
    assert result.data["source"] == "windows"
    assert result.data["simulated"] is False
    assert result.data["available"] is True
    assert result.data["foreground_application_identity"] == "process:1000"
    assert result.data["foreground_process_id"] == 1000
    assert result.data["foreground_application_display_name"] == "Visual Studio Code"
    assert result.data["foreground_executable_filename"] == "Code.exe"
    assert result.data["foreground_executable_path"] is None
    assert result.data["foreground_metadata_status"] == "available"
    assert result.data["foreground_window_title"] is None
    assert result.data["screen_dimensions"] == {"width": 1600, "height": 900}
    assert result.data["screenshot_capture_supported"] is True
    assert result.data["screenshot_capture_enabled"] is False
    assert "capture_screenshot" not in api.calls
    assert api.title_reads == [False]
    assert api.process_metadata_calls == [(1000, False)]
    assert "list_windows" not in api.calls


def test_windows_state_inspection_discloses_executable_path_only_when_enabled() -> None:
    provider, api = make_provider(
        inspection_enabled=True,
        executable_path_enabled=True,
    )

    result = provider.inspect_state()

    assert result.data["foreground_executable_path"] == (
        r"C:\Program Files\Microsoft VS Code\Code.exe"
    )
    assert api.process_metadata_calls == [(1000, True)]


def test_windows_state_inspection_preserves_pid_identity_when_resolution_disabled() -> None:
    provider, api = make_provider(
        inspection_enabled=True,
        identity_resolution_enabled=False,
        executable_path_enabled=True,
    )

    result = provider.inspect_state()

    assert result.data["foreground_application_identity"] == "process:1000"
    assert result.data["foreground_process_id"] == 1000
    assert result.data["foreground_application_display_name"] is None
    assert result.data["foreground_executable_filename"] is None
    assert result.data["foreground_executable_path"] is None
    assert result.data["foreground_metadata_status"] == "disabled"
    assert api.process_metadata_calls == []


@pytest.mark.parametrize(
    ("error_code", "expected_error"),
    [
        ("access_denied", "access_denied"),
        ("process_exited", "process_exited"),
    ],
)
def test_windows_state_inspection_reports_process_metadata_errors(
    error_code: str,
    expected_error: str,
) -> None:
    provider, api = make_provider(inspection_enabled=True)
    api.process_metadata_result = {
        "status": "unavailable",
        "error_code": error_code,
    }

    result = provider.inspect_state()

    assert result.data["foreground_application_identity"] == "process:1000"
    assert result.data["foreground_metadata_status"] == "unavailable"
    assert result.data["foreground_metadata_error"] == expected_error


def test_windows_state_inspection_skips_metadata_when_process_id_is_invalid() -> None:
    api = FakeWindowsApi()
    api.active_window.process_id = None
    api.active_window.application = "unknown"
    provider, api = make_provider(api, inspection_enabled=True)

    result = provider.inspect_state()

    assert result.data["foreground_application_identity"] == "unknown"
    assert result.data["foreground_process_id"] is None
    assert result.data["foreground_metadata_status"] == "unavailable"
    assert result.data["foreground_metadata_error"] == "process_id_unavailable"
    assert api.process_metadata_calls == []


def test_windows_state_inspection_discloses_titles_only_when_enabled() -> None:
    provider, api = make_provider(inspection_enabled=True, titles_enabled=True)

    result = provider.inspect_state()

    assert result.success is True
    assert result.data["foreground_window_title"] == "Editor"
    assert api.title_reads == [True]


def test_windows_state_inspection_enumerates_only_when_enabled_and_applies_limit() -> None:
    provider, api = make_provider(
        inspection_enabled=True,
        titles_enabled=True,
        visible_windows_enabled=True,
        max_visible_windows=1,
    )

    result = provider.inspect_state()

    assert result.success is True
    assert result.data["visible_windows_status"] == "available"
    assert len(result.data["visible_windows"]) == 1
    assert result.data["visible_windows"][0] == {
        "application_identity": "process:1000",
        "process_id": 1000,
        "foreground": True,
        "title": "Editor",
    }
    assert api.list_limits == [1]
    assert api.calls.count("list_windows") == 1


def test_windows_state_inspection_is_disabled_by_default_without_api_calls() -> None:
    provider, api = make_provider()

    result = provider.inspect_state()

    assert result.success is True
    assert result.data["source"] == "windows"
    assert result.data["available"] is False
    assert result.data["disabled_reason"] == "inspection_disabled"
    assert result.data["foreground_process_id"] is None
    assert result.data["screen_dimensions"] is None
    assert api.calls == []


def test_windows_state_inspection_reports_unsupported_platform_without_api_calls() -> None:
    provider, api = make_provider(
        platform_name="linux",
        enabled=True,
        inspection_enabled=True,
    )

    result = provider.inspect_state()

    assert result.success is True
    assert result.data["available"] is False
    assert result.data["provider_available"] is False
    assert result.data["disabled_reason"] == "platform_unsupported"
    assert result.data["foreground_status"] == "unknown"
    assert api.calls == []


def test_windows_state_inspection_requires_general_provider_enablement() -> None:
    provider, api = make_provider(
        enabled=False,
        inspection_enabled=True,
    )

    result = provider.inspect_state()

    assert result.success is True
    assert result.data["available"] is False
    assert result.data["disabled_reason"] == "provider_disabled"
    assert result.data["computer_control_enabled"] is False
    assert api.calls == []


def test_windows_state_inspection_reports_unknown_values_on_query_failure() -> None:
    class FailingWindowsApi(FakeWindowsApi):
        def get_active_window(self, *, include_title: bool = True) -> ApplicationWindow:
            raise OSError("foreground query failed")

        def get_screen_dimensions(self) -> ScreenDimensions:
            raise OSError("screen query failed")

    provider, _ = make_provider(FailingWindowsApi(), inspection_enabled=True)

    result = provider.inspect_state()

    assert result.success is True
    assert result.data["available"] is True
    assert result.data["foreground_application_identity"] is None
    assert result.data["foreground_process_id"] is None
    assert result.data["screen_dimensions"] is None
    assert {error["field"] for error in result.data["inspection_errors"]} == {
        "foreground",
        "screen_dimensions",
    }


def test_windows_state_inspection_reports_missing_win32_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = WindowsComputerControlProvider(
        settings=Settings(
            computer_control_enabled=True,
            computer_windows_inspection_enabled=True,
        ),
        platform_name="win32",
    )

    def missing_api():
        raise OSError("user32 unavailable")

    monkeypatch.setattr("app.computer.windows._WindowsDesktopApi", missing_api)

    result = provider.inspect_state()

    assert result.success is True
    assert result.data["available"] is False
    assert result.data["provider_available"] is False
    assert result.data["disabled_reason"] == "dependency_unavailable"
    assert result.data["foreground_application_identity"] is None
    assert result.data["screen_dimensions"] is None


def test_windows_provider_rejects_unbounded_visible_window_configuration() -> None:
    with pytest.raises(ValueError, match="between 1 and 50"):
        WindowsComputerControlProvider(
            settings=Settings(computer_windows_max_visible_windows=51),
            platform_name="win32",
            windows_api=FakeWindowsApi(),
        )


def test_jarvis_routes_windows_state_questions_through_read_only_task_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        memory_enabled=False,
        computer_control_enabled=True,
        computer_control_provider="windows",
        computer_windows_inspection_enabled=True,
        computer_windows_window_titles_enabled=True,
    )
    api = FakeWindowsApi()
    windows_provider = WindowsComputerControlProvider(
        settings=settings,
        platform_name="win32",
        windows_api=api,
    )
    monkeypatch.setattr(
        "app.computer.factory.create_computer_control_provider",
        lambda settings, registry=None: windows_provider,
    )
    core = JarvisCore(settings=settings)

    active_response = core.receive_input("Which application is currently active?")
    resolution_response = core.receive_input(
        "What is my screen resolution?",
        source="voice",
    )

    assert "Real Windows desktop inspection is available." in active_response
    assert "Foreground application: Visual Studio Code." in active_response
    assert "Executable: Code.exe." in active_response
    assert "Process ID: 1000." in active_response
    assert "Foreground window title: Editor." in active_response
    assert "Executable path: hidden by configuration." in active_response
    assert "Screen resolution: 1600 x 900." in resolution_response
    assert core.tools.get("computer_state_inspection").permission_level == PermissionLevel.READ_ONLY
    assert core.task_engine.executor.tool_registry is core.tools
    assert core.get_conversation_status()["pending_confirmation"] is False
    assert core._computer_control_provider.actions == []
    assert api.calls.count("get_active_window") == 2
    assert api.calls.count("get_process_metadata") == 2
    assert api.calls.count("get_screen_dimensions") == 2
    assert "capture_screenshot" not in api.calls
    core.shutdown()


def test_jarvis_does_not_expose_windows_state_without_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        memory_enabled=False,
        computer_control_enabled=True,
        computer_control_provider="windows",
        computer_windows_inspection_enabled=False,
        computer_windows_window_titles_enabled=True,
    )
    api = FakeWindowsApi()
    windows_provider = WindowsComputerControlProvider(
        settings=settings,
        platform_name="win32",
        windows_api=api,
    )
    monkeypatch.setattr(
        "app.computer.factory.create_computer_control_provider",
        lambda settings, registry=None: windows_provider,
    )
    core = JarvisCore(settings=settings)

    response = core.receive_input("Which application is currently active?")

    assert "inspection is disabled by configuration" in response.casefold()
    assert "Editor" not in response
    assert api.calls == []
    assert core._computer_control_provider.actions == []
    core.shutdown()


def test_status_reports_settings_and_provider_registry_selects_windows() -> None:
    settings = Settings(
        computer_control_enabled=True,
        computer_control_provider="windows",
        computer_control_screenshot_enabled=True,
        computer_windows_inspection_enabled=True,
    )
    registry = ComputerControlProviderRegistry()
    provider = WindowsComputerControlProvider(
        settings=settings,
        platform_name="win32",
        enabled=True,
        windows_api=FakeWindowsApi(),
    )
    registry.register(provider)

    selected = create_computer_control_provider(settings, registry=registry)

    assert selected is provider
    assert selected.get_status()["available"] is True
    assert selected.get_status()["details"]["screenshot_enabled"] is True


def test_windows_api_is_not_loaded_at_provider_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    loads: list[bool] = []

    def api_factory():
        loads.append(True)
        return FakeWindowsApi()

    monkeypatch.setattr("app.computer.windows._WindowsDesktopApi", api_factory)
    provider = WindowsComputerControlProvider(
        settings=Settings(
            computer_control_enabled=True,
            computer_windows_inspection_enabled=True,
        ),
        platform_name="win32",
    )

    assert loads == []
    assert provider.get_screen_dimensions().success is True
    assert loads == [True]
