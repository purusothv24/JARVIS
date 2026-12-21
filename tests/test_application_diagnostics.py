from __future__ import annotations

import json
import sys
from typing import Any

import pytest

import main as main_module
from app.computer.application_launch import ApplicationRegistry
from app.computer.diagnostics import run_application_check
from app.computer.models import ApplicationWindow
from app.computer.windows import WindowsComputerControlProvider
from app.config.settings import Settings
from app.tool_execution_context import _task_executor_invocation


_APP_CONFIG = {
    "application_id": "calculator",
    "display_name": "Calculator",
    "aliases": ["Calc"],
    "executable_path": r"C:\Program Files\WindowsApps\CalculatorApp.exe",
    "enabled": True,
}
_HOST_PATH = r"C:\Windows\System32\ApplicationFrameHost.exe"
_APP_PATH = _APP_CONFIG["executable_path"]


def _settings(**overrides: Any) -> Settings:
    values = {
        "computer_control_enabled": True,
        "computer_windows_inspection_enabled": True,
        "computer_windows_visible_windows_enabled": True,
        "computer_application_close_enabled": True,
        "computer_applications": [dict(_APP_CONFIG)],
    }
    values.update(overrides)
    return Settings(**values)


class HostedCalculatorApi:
    def __init__(
        self,
        *,
        focused: bool = False,
        minimized: bool = False,
        window_ids: list[str] | None = None,
    ) -> None:
        self.window_ids = ["900"] if window_ids is None else window_ids
        self.focused = focused
        self.minimized = minimized
        self.close_calls: list[tuple[str, int]] = []
        self.windows_by_id = {
            window_id: ApplicationWindow(
                window_id,
                "private document title",
                "process:900",
                focused=focused,
                minimized=minimized,
                process_id=900,
                window_class="ApplicationFrameWindow",
                visible=True,
            )
            for window_id in self.window_ids
        }

    def list_windows(
        self,
        *,
        max_count: int | None = None,
        include_title: bool = True,
        include_invisible: bool = False,
    ) -> list[ApplicationWindow]:
        windows = list(self.windows_by_id.values())
        return windows[:max_count] if max_count is not None else windows

    def get_child_windows(
        self,
        window_id: str,
        *,
        max_count: int = 50,
    ) -> list[ApplicationWindow]:
        if window_id not in self.windows_by_id:
            return []
        return [
            ApplicationWindow(
                f"{window_id}01",
                "",
                "process:1234",
                process_id=1234,
                window_class="Windows.UI.Core.CoreWindow",
                visible=True,
            )
        ][:max_count]

    def get_windows_for_process(
        self,
        process_id: int,
        *,
        max_count: int = 10,
    ) -> list[ApplicationWindow]:
        return [
            window
            for window in self.windows_by_id.values()
            if window.process_id == process_id
        ][:max_count]

    def get_process_metadata(
        self,
        process_id: int,
        *,
        include_path: bool = False,
    ) -> dict[str, Any]:
        path = _APP_PATH if process_id == 1234 else _HOST_PATH
        return {
            "status": "available",
            "executable_path": path if include_path else None,
            "process_identity": (
                "windows-filetime:1234" if process_id == 1234 else "windows-filetime:900"
            ),
            "process_status": "running",
            "package_family_name": (
                "Microsoft.WindowsCalculator_8wekyb3d8bbwe"
                if process_id == 1234
                else None
            ),
            "application_user_model_id": (
                "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App"
                if process_id == 1234
                else None
            ),
        }

    def list_processes(self, *, max_count: int = 4096) -> list[dict[str, Any]]:
        return [
            {"process_id": 1234, "executable_name": "CalculatorApp.exe"},
            {"process_id": 900, "executable_name": "ApplicationFrameHost.exe"},
        ][:max_count]

    def get_active_window(self, *, include_title: bool = True) -> ApplicationWindow:
        if self.focused:
            return next(iter(self.windows_by_id.values()))
        return ApplicationWindow(
            "1",
            "",
            "process:1",
            process_id=1,
        )

    def request_graceful_window_close(
        self,
        window_id: str,
        *,
        expected_process_id: int,
        expected_executable_path: str,
        expected_process_identity: str,
    ) -> bool:
        self.close_calls.append((window_id, expected_process_id))
        return (
            window_id in self.windows_by_id
            and expected_process_id == 1234
            and expected_executable_path == _APP_PATH
            and expected_process_identity == "windows-filetime:1234"
            and any(
                child.process_id == expected_process_id
                for child in self.get_child_windows(window_id)
            )
        )


def _provider(api: HostedCalculatorApi) -> WindowsComputerControlProvider:
    return WindowsComputerControlProvider(
        settings=_settings(),
        platform_name="win32",
        windows_api=api,
    )


@pytest.mark.parametrize(
    ("focused", "minimized", "expected_foreground"),
    [(True, False, "foreground"), (False, False, "not_foreground"), (False, True, "not_foreground")],
)
def test_packaged_window_is_correlated_to_verified_application_child(
    focused: bool,
    minimized: bool,
    expected_foreground: str,
) -> None:
    api = HostedCalculatorApi(focused=focused, minimized=minimized)
    provider = _provider(api)
    with _task_executor_invocation():
        result = provider.inspect_authorized_application_processes(
            "calculator",
            (_APP_PATH,),
        )

    assert result.success
    process = next(item for item in result.data if item["process_id"] == 1234)
    assert process["window_ids"] == ["900"]
    assert process["foreground"] is focused
    assert process["windows"][0]["application_process_id"] == 1234
    assert process["windows"][0]["owner_process_id"] == 900
    assert process["application_user_model_id"].endswith("!App")
    with _task_executor_invocation():
        status = provider.inspect_authorized_process(
            1234,
            expected_executable_path=_APP_PATH,
            expected_process_identity="windows-filetime:1234",
            application_id="calculator",
        )
    assert status.data["foreground_status"] == expected_foreground
    assert status.data["window_status"] == "visible"


def test_tracked_process_finds_single_replacement_hosted_window() -> None:
    api = HostedCalculatorApi(window_ids=["901"])
    provider = _provider(api)
    with _task_executor_invocation():
        prepared = provider.prepare_authorized_window_close(
            1234,
            expected_executable_path=_APP_PATH,
            expected_process_identity="windows-filetime:1234",
            application_id="calculator",
            expected_window_ids=["900"],
            allow_window_replacement=True,
        )

    assert prepared.success
    assert prepared.data["window_ids"] == ["901"]


def test_preexisting_delegated_process_replacement_fails_closed() -> None:
    api = HostedCalculatorApi(window_ids=["901"])
    provider = _provider(api)
    with _task_executor_invocation():
        prepared = provider.prepare_authorized_window_close(
            1234,
            expected_executable_path=_APP_PATH,
            expected_process_identity="windows-filetime:1234",
            application_id="calculator",
            expected_window_ids=["900"],
            allow_window_replacement=False,
        )

    assert prepared.success is False
    assert prepared.error.code == "window_replacement_unverified"


def test_packaged_window_close_revalidates_host_child_and_process_identity() -> None:
    api = HostedCalculatorApi(minimized=True)
    provider = _provider(api)
    with _task_executor_invocation():
        result = provider.request_authorized_window_close(
            1234,
            expected_executable_path=_APP_PATH,
            expected_process_identity="windows-filetime:1234",
            application_id="calculator",
            window_id="900",
        )

    assert result.success
    assert result.data["close_request_submitted"] is True
    assert api.close_calls == [("900", 1234)]


def test_native_close_adapter_accepts_only_window_hosting_verified_app_pid(monkeypatch) -> None:
    import ctypes
    if not hasattr(ctypes, "WINFUNCTYPE"):
        monkeypatch.setattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE, raising=False)
    from ctypes import wintypes

    from app.computer.windows import _WindowsDesktopApi

    class FakeFunction:
        def __init__(self, callback):
            self.callback = callback
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self.callback(*args)

    class User32:
        def __init__(self, child_process_id: int) -> None:
            self.child_process_id = child_process_id
            self.messages: list[tuple[int, int]] = []
            self.IsWindow = FakeFunction(lambda _handle: True)
            self.IsWindowVisible = FakeFunction(lambda _handle: True)
            self.IsIconic = FakeFunction(lambda _handle: False)
            self.GetClassNameW = FakeFunction(self.get_class_name)
            self.GetWindowThreadProcessId = FakeFunction(self.get_owner)
            self.EnumChildWindows = FakeFunction(self.enum_children)
            self.PostMessageW = FakeFunction(self.post)

        @staticmethod
        def get_class_name(_handle, buffer, _capacity):
            buffer.value = "Windows.UI.Core.CoreWindow"
            return len(buffer.value)

        def get_owner(self, handle, output):
            pid = 900 if int(getattr(handle, "value", handle)) == 900 else self.child_process_id
            ctypes.cast(output, ctypes.POINTER(wintypes.DWORD)).contents.value = pid
            return 1

        @staticmethod
        def enum_children(_parent, callback, _parameter):
            callback(901, 0)
            return True

        def post(self, handle, message, _wparam, _lparam):
            self.messages.append((int(getattr(handle, "value", handle)), message))
            return True

    class Kernel32:
        def __init__(self) -> None:
            self.OpenProcess = FakeFunction(lambda _access, _inherit, _pid: 77)
            self.QueryFullProcessImageNameW = FakeFunction(self.query_path)
            self.GetProcessTimes = FakeFunction(self.process_times)
            self.GetExitCodeProcess = FakeFunction(self.exit_code)
            self.CloseHandle = FakeFunction(lambda _handle: True)

        @staticmethod
        def query_path(_handle, _flags, buffer, length):
            buffer.value = _APP_PATH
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
            file_time.dwLowDateTime = 1234
            return True

        @staticmethod
        def exit_code(_handle, code):
            ctypes.cast(code, ctypes.POINTER(wintypes.DWORD)).contents.value = 259
            return True

    api = _WindowsDesktopApi.__new__(_WindowsDesktopApi)
    api._user32 = User32(child_process_id=1234)
    api._kernel32 = Kernel32()

    with _task_executor_invocation():
        accepted = api.request_graceful_window_close(
            "900",
            expected_process_id=1234,
            expected_executable_path=_APP_PATH,
            expected_process_identity="windows-filetime:1234",
        )

    assert accepted
    assert api._user32.messages == [(900, 0x0010)]

    api._user32 = User32(child_process_id=4321)
    with _task_executor_invocation():
        rejected = api.request_graceful_window_close(
            "900",
            expected_process_id=1234,
            expected_executable_path=_APP_PATH,
            expected_process_identity="windows-filetime:1234",
        )
    assert rejected is False
    assert api._user32.messages == []


def test_generic_host_does_not_authorize_an_unlisted_child_executable() -> None:
    api = HostedCalculatorApi()
    original_metadata = api.get_process_metadata

    def unlisted_child_metadata(process_id: int, *, include_path: bool = False):
        metadata = original_metadata(process_id, include_path=include_path)
        if process_id == 1234 and include_path:
            metadata["executable_path"] = r"C:\Windows\System32\notepad.exe"
        return metadata

    api.get_process_metadata = unlisted_child_metadata
    provider = _provider(api)

    with _task_executor_invocation():
        result = provider.inspect_authorized_application_processes(
            "calculator",
            (_APP_PATH,),
        )

    assert result.success
    assert result.data == []


def test_application_check_reports_packaged_identity_without_window_titles(
    capsys: pytest.CaptureFixture[str],
) -> None:
    api = HostedCalculatorApi()
    provider = _provider(api)
    result = provider.diagnose_authorized_application("calculator")

    rendered = json.dumps(result)
    assert result["success"]
    assert "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App" in rendered
    assert "ApplicationFrameHost.exe" in rendered
    assert "private document title" not in rendered
    assert _APP_PATH not in rendered
    assert result["windows"][0]["identity_eligible_for_graceful_close"] is True
    assert result["windows"][0]["graceful_close_eligible"] is False
    assert capsys.readouterr().out == ""


def test_application_check_cli_uses_read_only_diagnostic_without_core(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, Any]] = []
    monkeypatch.setattr(sys, "argv", ["main.py", "--application-check", "Calc"])
    monkeypatch.setattr(
        main_module.Settings,
        "from_env",
        staticmethod(lambda **kwargs: calls.append(("settings", kwargs)) or _settings()),
    )
    monkeypatch.setattr(
        main_module,
        "JarvisCore",
        lambda **_kwargs: pytest.fail("The diagnostic must not initialize JARVIS Core."),
    )
    monkeypatch.setattr(
        "app.computer.diagnostics.run_application_check",
        lambda settings, name: calls.append(("diagnostic", name)) or 0,
    )

    with pytest.raises(SystemExit) as exit_info:
        main_module.main()

    assert exit_info.value.code == 0
    assert calls == [
        ("settings", {"voice_diagnostics": True}),
        ("diagnostic", "Calc"),
    ]


def test_unknown_application_check_is_denied_without_inspection(
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = run_application_check(_settings(), "unconfigured")

    assert result == 2
    diagnostic = json.loads(capsys.readouterr().out)
    assert diagnostic["authorization_result"] == "denied"
    assert diagnostic["error"] == "unknown_application"
