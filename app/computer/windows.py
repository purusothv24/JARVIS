from __future__ import annotations

import ctypes
import ntpath
import sys
from ctypes import wintypes
from datetime import datetime, timedelta, timezone
from importlib import import_module
from importlib.util import find_spec
from io import BytesIO
from typing import Any, Callable, Dict, List, Optional, Sequence

from app.config.settings import Settings, get_settings
from app.tool_execution_context import is_task_executor_invocation

from .models import (
    ApplicationWindow,
    ComputerControlResult,
    ScreenDimensions,
    Screenshot,
)
from .providers import ComputerControlProvider


_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_PROCESS_IMAGE_PATH_CAPACITY = 32768
_TH32CS_SNAPPROCESS = 0x00000002
_WM_CLOSE = 0x0010
_APPLICATION_DISPLAY_NAMES = {
    "code.exe": "Visual Studio Code",
    "chrome.exe": "Google Chrome",
    "msedge.exe": "Microsoft Edge",
    "firefox.exe": "Mozilla Firefox",
    "notepad.exe": "Notepad",
    "explorer.exe": "File Explorer",
    "powershell.exe": "PowerShell",
    "windowsterminal.exe": "Windows Terminal",
    "devenv.exe": "Visual Studio",
}


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


class _WindowsDesktopApi:
    """Thin, lazily constructed adapter over read-only Win32 user32 calls."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise OSError("The Win32 desktop API is only available on Windows.")
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        self._user32.GetSystemMetrics.restype = ctypes.c_int
        self._user32.GetForegroundWindow.argtypes = []
        self._user32.GetForegroundWindow.restype = wintypes.HWND
        self._user32.IsWindowVisible.argtypes = [wintypes.HWND]
        self._user32.IsWindowVisible.restype = wintypes.BOOL
        self._user32.IsWindow.argtypes = [wintypes.HWND]
        self._user32.IsWindow.restype = wintypes.BOOL
        self._user32.IsIconic.argtypes = [wintypes.HWND]
        self._user32.IsIconic.restype = wintypes.BOOL
        self._user32.GetClassNameW.argtypes = [
            wintypes.HWND,
            wintypes.LPWSTR,
            ctypes.c_int,
        ]
        self._user32.GetClassNameW.restype = ctypes.c_int
        self._user32.PostMessageW.argtypes = [
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        ]
        self._user32.PostMessageW.restype = wintypes.BOOL
        self._user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        self._user32.GetWindowTextLengthW.restype = ctypes.c_int
        self._user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        self._user32.GetWindowTextW.restype = ctypes.c_int
        self._user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self._user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self._kernel32.OpenProcess.restype = wintypes.HANDLE
        self._kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        self._kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
        self._kernel32.GetProcessTimes.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
        ]
        self._kernel32.GetProcessTimes.restype = wintypes.BOOL
        self._kernel32.GetExitCodeProcess.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
        ]
        self._kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        self._kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._kernel32.CloseHandle.restype = wintypes.BOOL
        self._kernel32.CreateToolhelp32Snapshot.argtypes = [
            wintypes.DWORD,
            wintypes.DWORD,
        ]
        self._kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        self._kernel32.Process32FirstW.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESSENTRY32W),
        ]
        self._kernel32.Process32FirstW.restype = wintypes.BOOL
        self._kernel32.Process32NextW.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESSENTRY32W),
        ]
        self._kernel32.Process32NextW.restype = wintypes.BOOL

    @staticmethod
    def _process_error_code(error_code: int) -> str:
        if error_code == 5:
            return "access_denied"
        if error_code in {6, 87, 1168}:
            return "process_exited"
        return "process_metadata_unavailable"

    def get_process_metadata(
        self,
        process_id: int,
        *,
        include_path: bool = False,
    ) -> Dict[str, Any]:
        if isinstance(process_id, bool) or not isinstance(process_id, int) or process_id <= 0:
            return {"status": "unavailable", "error_code": "invalid_process_id"}

        handle = self._kernel32.OpenProcess(
            _PROCESS_QUERY_LIMITED_INFORMATION,
            False,
            process_id,
        )
        if not handle:
            return {
                "status": "unavailable",
                "error_code": self._process_error_code(ctypes.get_last_error()),
            }

        metadata: Dict[str, Any]
        try:
            image_path = ctypes.create_unicode_buffer(_PROCESS_IMAGE_PATH_CAPACITY)
            path_length = wintypes.DWORD(len(image_path))
            if not self._kernel32.QueryFullProcessImageNameW(
                handle,
                0,
                image_path,
                ctypes.byref(path_length),
            ):
                metadata = {
                    "status": "unavailable",
                    "error_code": self._process_error_code(ctypes.get_last_error()),
                }
            else:
                executable_filename = ntpath.basename(image_path.value)
                if not executable_filename:
                    metadata = {
                        "status": "unavailable",
                        "error_code": "executable_filename_unavailable",
                    }
                else:
                    process_identity = None
                    process_creation_time = None
                    get_process_times = getattr(self._kernel32, "GetProcessTimes", None)
                    if callable(get_process_times):
                        creation_time = wintypes.FILETIME()
                        exit_time = wintypes.FILETIME()
                        kernel_time = wintypes.FILETIME()
                        user_time = wintypes.FILETIME()
                        if get_process_times(
                            handle,
                            ctypes.byref(creation_time),
                            ctypes.byref(exit_time),
                            ctypes.byref(kernel_time),
                            ctypes.byref(user_time),
                        ):
                            creation_ticks = (
                                creation_time.dwHighDateTime << 32
                            ) | creation_time.dwLowDateTime
                            process_identity = f"windows-filetime:{creation_ticks}"
                            try:
                                process_creation_time = (
                                    datetime(1601, 1, 1, tzinfo=timezone.utc)
                                    + timedelta(microseconds=creation_ticks // 10)
                                ).isoformat()
                            except (OverflowError, ValueError):
                                process_creation_time = None
                    process_status = "unknown"
                    get_exit_code = getattr(self._kernel32, "GetExitCodeProcess", None)
                    if callable(get_exit_code):
                        exit_code = wintypes.DWORD()
                        if get_exit_code(handle, ctypes.byref(exit_code)):
                            process_status = (
                                "running" if exit_code.value == 259 else "exited"
                            )
                    metadata = {
                        "status": "available",
                        "executable_filename": executable_filename,
                        "application_display_name": _APPLICATION_DISPLAY_NAMES.get(
                            executable_filename.casefold(),
                            executable_filename,
                        ),
                        "executable_path": image_path.value if include_path else None,
                        "process_identity": process_identity,
                        "process_creation_time": process_creation_time,
                        "process_status": process_status,
                        "error_code": None,
                    }
                    for api_name, field_name in (
                        ("GetPackageFamilyName", "package_family_name"),
                        ("GetApplicationUserModelId", "application_user_model_id"),
                    ):
                        identity = self._get_process_string_identity(
                            api_name,
                            handle,
                        )
                        if identity is not None:
                            metadata[field_name] = identity
        finally:
            closed = self._kernel32.CloseHandle(handle)

        if not closed:
            return {"status": "unavailable", "error_code": "process_handle_close_failed"}
        return metadata

    def _get_process_string_identity(
        self,
        api_name: str,
        process_handle: Any,
    ) -> Optional[str]:
        api = getattr(self._kernel32, api_name, None)
        if not callable(api):
            return None
        api.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
            wintypes.LPWSTR,
        ]
        api.restype = wintypes.LONG
        length = wintypes.DWORD(0)
        result = api(process_handle, ctypes.byref(length), None)
        if result != 122 or not 1 <= length.value <= 512:
            return None
        value = ctypes.create_unicode_buffer(length.value)
        result = api(process_handle, ctypes.byref(length), value)
        if result != 0:
            return None
        return value.value or None

    def list_processes(self, *, max_count: int = 4096) -> list[dict[str, Any]]:
        if isinstance(max_count, bool) or not isinstance(max_count, int) or not 1 <= max_count <= 16384:
            raise ValueError("Process enumeration limit is invalid.")
        snapshot = self._kernel32.CreateToolhelp32Snapshot(
            _TH32CS_SNAPPROCESS,
            0,
        )
        invalid_handle = ctypes.c_void_p(-1).value
        if not snapshot or snapshot == invalid_handle:
            raise OSError("Windows could not enumerate running processes.")
        processes: list[dict[str, Any]] = []
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        try:
            if not self._kernel32.Process32FirstW(snapshot, ctypes.byref(entry)):
                raise OSError("Windows could not read the process snapshot.")
            while True:
                processes.append(
                    {
                        "process_id": int(entry.th32ProcessID),
                        "executable_name": entry.szExeFile,
                    }
                )
                if len(processes) > max_count:
                    raise OSError("Process enumeration exceeded its safety limit.")
                entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
                if not self._kernel32.Process32NextW(
                    snapshot,
                    ctypes.byref(entry),
                ):
                    if ctypes.get_last_error() not in {0, 18}:
                        raise OSError("Windows process enumeration failed.")
                    break
        finally:
            if not self._kernel32.CloseHandle(snapshot):
                raise OSError("Windows could not close the process snapshot.")
        return processes

    def get_windows_for_process(
        self,
        process_id: int,
        *,
        max_count: int = 10,
    ) -> List[ApplicationWindow]:
        if isinstance(process_id, bool) or not isinstance(process_id, int) or process_id <= 0:
            raise ValueError("Process ID must be a positive integer.")
        if isinstance(max_count, bool) or not isinstance(max_count, int) or not 1 <= max_count <= 50:
            raise ValueError("Visible window limit must be between 1 and 50.")

        windows: List[ApplicationWindow] = []
        active = self._user32.GetForegroundWindow()
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        limit_reached = False

        def append_target_window(handle: Any, _parameter: Any) -> bool:
            nonlocal limit_reached
            process = wintypes.DWORD()
            self._user32.GetWindowThreadProcessId(handle, ctypes.byref(process))
            if process.value == process_id and self._user32.IsWindowVisible(handle):
                windows.append(
                    self._window_info(
                        handle,
                        focused=handle == active,
                        include_title=False,
                    )
                )
                if len(windows) >= max_count:
                    limit_reached = True
                    return False
            return True

        callback = callback_type(append_target_window)
        self._user32.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
        self._user32.EnumWindows.restype = wintypes.BOOL
        if not self._user32.EnumWindows(callback, 0) and not limit_reached:
            raise OSError("Windows failed to inspect application windows.")
        return windows

    def get_child_windows(
        self,
        window_id: str,
        *,
        max_count: int = 50,
    ) -> List[ApplicationWindow]:
        try:
            parent_handle = int(window_id)
        except (TypeError, ValueError):
            raise ValueError("Window ID must be numeric.")
        if parent_handle <= 0 or not 1 <= max_count <= 50:
            raise ValueError("Window reference or child-window limit is invalid.")
        if not self._user32.IsWindow(wintypes.HWND(parent_handle)):
            return []
        children: List[ApplicationWindow] = []
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def append_child(handle: Any, _parameter: Any) -> bool:
            children.append(self._window_info(handle, include_title=False))
            return len(children) < max_count

        callback = callback_type(append_child)
        self._user32.EnumChildWindows.argtypes = [
            wintypes.HWND,
            callback_type,
            wintypes.LPARAM,
        ]
        # Win32 documents no usable return value for EnumChildWindows.
        # Only actual callback results can establish a child relationship.
        self._user32.EnumChildWindows.restype = wintypes.BOOL
        self._user32.EnumChildWindows(wintypes.HWND(parent_handle), callback, 0)
        return children

    def request_graceful_window_close(
        self,
        window_id: str,
        *,
        expected_process_id: int,
        expected_executable_path: str,
        expected_process_identity: str,
    ) -> bool:
        if not is_task_executor_invocation():
            return False
        try:
            handle_value = int(window_id)
        except (TypeError, ValueError):
            return False
        if (
            handle_value <= 0
            or isinstance(expected_process_id, bool)
            or not isinstance(expected_process_id, int)
            or expected_process_id <= 0
            or not isinstance(expected_executable_path, str)
            or not expected_executable_path
            or not isinstance(expected_process_identity, str)
            or not expected_process_identity
        ):
            return False
        process_handle = self._kernel32.OpenProcess(
            _PROCESS_QUERY_LIMITED_INFORMATION,
            False,
            expected_process_id,
        )
        if not process_handle:
            return False
        accepted = False
        try:
            image_path = ctypes.create_unicode_buffer(_PROCESS_IMAGE_PATH_CAPACITY)
            path_length = wintypes.DWORD(len(image_path))
            if not self._kernel32.QueryFullProcessImageNameW(
                process_handle,
                0,
                image_path,
                ctypes.byref(path_length),
            ):
                return False
            creation_time = wintypes.FILETIME()
            exit_time = wintypes.FILETIME()
            kernel_time = wintypes.FILETIME()
            user_time = wintypes.FILETIME()
            if not self._kernel32.GetProcessTimes(
                process_handle,
                ctypes.byref(creation_time),
                ctypes.byref(exit_time),
                ctypes.byref(kernel_time),
                ctypes.byref(user_time),
            ):
                return False
            creation_ticks = (
                creation_time.dwHighDateTime << 32
            ) | creation_time.dwLowDateTime
            actual_identity = f"windows-filetime:{creation_ticks}"
            if (
                ntpath.normcase(ntpath.normpath(image_path.value))
                != ntpath.normcase(ntpath.normpath(expected_executable_path))
                or actual_identity != expected_process_identity
            ):
                return False
            exit_code = wintypes.DWORD()
            if not self._kernel32.GetExitCodeProcess(
                process_handle,
                ctypes.byref(exit_code),
            ) or exit_code.value != 259:
                return False
            window_handle = wintypes.HWND(handle_value)
            if not self._user32.IsWindow(window_handle):
                return False
            if not self._user32.IsWindowVisible(window_handle):
                return False
            owner_process = wintypes.DWORD()
            self._user32.GetWindowThreadProcessId(
                window_handle,
                ctypes.byref(owner_process),
            )
            is_application_window = owner_process.value == expected_process_id
            if not is_application_window:
                try:
                    is_application_window = any(
                        child.process_id == expected_process_id
                        for child in self.get_child_windows(window_id)
                    )
                except (OSError, ValueError):
                    return False
            if not is_application_window:
                return False
            accepted = bool(
                self._user32.PostMessageW(window_handle, _WM_CLOSE, 0, 0)
            )
        finally:
            closed = self._kernel32.CloseHandle(process_handle)
        return accepted and bool(closed)

    def get_screen_dimensions(self) -> ScreenDimensions:
        width = self._user32.GetSystemMetrics(0)
        height = self._user32.GetSystemMetrics(1)
        if width <= 0 or height <= 0:
            raise OSError("Windows returned invalid screen dimensions.")
        return ScreenDimensions(width, height)

    def _window_info(
        self,
        handle: Any,
        *,
        focused: bool = False,
        include_title: bool = True,
    ) -> ApplicationWindow:
        numeric_handle = int(handle)
        title = ""
        if include_title:
            title_length = min(max(self._user32.GetWindowTextLengthW(handle), 0), 4096)
            title_buffer = ctypes.create_unicode_buffer(title_length + 1)
            self._user32.GetWindowTextW(handle, title_buffer, len(title_buffer))
            title = title_buffer.value
        process_id = wintypes.DWORD()
        self._user32.GetWindowThreadProcessId(handle, ctypes.byref(process_id))
        return ApplicationWindow(
            window_id=str(numeric_handle),
            title=title,
            application=f"process:{process_id.value}" if process_id.value else "unknown",
            focused=focused,
            minimized=bool(self._user32.IsIconic(handle)),
            process_id=process_id.value or None,
            window_class=self._window_class(handle),
            visible=bool(self._user32.IsWindowVisible(handle)),
            window_owner_process_id=process_id.value or None,
            is_window_valid=bool(self._user32.IsWindow(handle)),
        )

    def _window_class(self, handle: Any) -> str:
        class_name = ctypes.create_unicode_buffer(256)
        if self._user32.GetClassNameW(handle, class_name, len(class_name)) <= 0:
            return ""
        return class_name.value

    def get_active_window(self, *, include_title: bool = True) -> Optional[ApplicationWindow]:
        handle = self._user32.GetForegroundWindow()
        if not handle:
            return None
        return self._window_info(handle, focused=True, include_title=include_title)

    def list_windows(
        self,
        *,
        max_count: Optional[int] = None,
        include_title: bool = True,
        include_invisible: bool = False,
    ) -> List[ApplicationWindow]:
        if not isinstance(include_invisible, bool):
            raise ValueError("The invisible-window option must be a boolean.")
        if max_count is not None and (
            isinstance(max_count, bool) or not isinstance(max_count, int) or max_count < 1
        ):
            raise ValueError("Visible window limit must be a positive integer.")
        windows: List[ApplicationWindow] = []
        active = self._user32.GetForegroundWindow()
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        limit_reached = False

        def append_visible(handle: Any, _parameter: Any) -> bool:
            nonlocal limit_reached
            if max_count is not None and len(windows) >= max_count:
                limit_reached = True
                return False
            if include_invisible or self._user32.IsWindowVisible(handle):
                windows.append(
                    self._window_info(
                        handle,
                        focused=handle == active,
                        include_title=include_title,
                    )
                )
                if max_count is not None and len(windows) >= max_count:
                    limit_reached = True
                    return False
            return True

        callback = callback_type(append_visible)
        self._user32.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
        self._user32.EnumWindows.restype = wintypes.BOOL
        if not self._user32.EnumWindows(callback, 0) and not limit_reached:
            raise OSError("Windows failed to enumerate desktop windows.")
        return windows


class WindowsComputerControlProvider(ComputerControlProvider):
    """Opt-in, read-only Windows provider using native Win32 inspection APIs."""

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        enabled: Optional[bool] = None,
        screenshot_enabled: Optional[bool] = None,
        platform_name: Optional[str] = None,
        windows_api: Optional[Any] = None,
        screenshot_capture: Optional[Callable[[], bytes]] = None,
    ) -> None:
        self.settings = settings or get_settings()
        super().__init__("windows", max_text_length=self.settings.computer_text_max_length)
        self.enabled = self.settings.computer_control_enabled if enabled is None else enabled
        self.screenshot_enabled = (
            self.settings.computer_control_screenshot_enabled
            if screenshot_enabled is None
            else screenshot_enabled
        )
        self.max_visible_windows = self.settings.computer_windows_max_visible_windows
        self.identity_resolution_enabled = (
            self.settings.computer_windows_application_identity_enabled is True
        )
        self.executable_path_enabled = (
            self.settings.computer_windows_executable_path_enabled is True
        )
        if (
            isinstance(self.max_visible_windows, bool)
            or not isinstance(self.max_visible_windows, int)
            or not 1 <= self.max_visible_windows <= 50
        ):
            raise ValueError("Maximum visible Windows count must be between 1 and 50.")
        self.platform_name = platform_name or sys.platform
        self._windows_api = windows_api
        self._screenshot_capture = screenshot_capture

    @property
    def _is_windows(self) -> bool:
        return self.platform_name == "win32"

    def _availability_error(self, operation: str) -> Optional[ComputerControlResult]:
        if not self._is_windows:
            return self._result(
                operation,
                error_code="platform_unsupported",
                error_message="Windows computer control is unavailable on this platform.",
            )
        if self.settings.computer_windows_inspection_enabled is not True:
            return self._result(
                operation,
                error_code="inspection_disabled",
                error_message="Real Windows desktop inspection is disabled by configuration.",
            )
        if not self.enabled:
            return self._result(
                operation,
                error_code="provider_disabled",
                error_message="Computer control is disabled by configuration.",
            )
        return None

    def _get_windows_api(self, operation: str) -> tuple[Optional[Any], Optional[ComputerControlResult]]:
        error = self._availability_error(operation)
        if error is not None:
            return None, error
        if self._windows_api is not None:
            return self._windows_api, None
        try:
            self._windows_api = _WindowsDesktopApi()
        except (ImportError, OSError, AttributeError) as exc:
            return None, self._result(
                operation,
                error_code="dependency_unavailable",
                error_message=f"Windows desktop APIs are unavailable: {exc}",
            )
        return self._windows_api, None

    def _read_operation(
        self,
        operation: str,
        method_name: str,
        **method_kwargs: Any,
    ) -> ComputerControlResult:
        api, error = self._get_windows_api(operation)
        if error is not None:
            return error
        try:
            value = getattr(api, method_name)(**method_kwargs)
        except (ImportError, OSError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            return self._result(
                operation,
                error_code="provider_error",
                error_message=f"Windows desktop query failed: {exc}",
            )
        return self._result(operation, data=value)

    def _application_windows_by_process(
        self,
        api: Any,
        *,
        max_count: int,
        top_level_windows: Optional[Sequence[ApplicationWindow]] = None,
    ) -> dict[int, list[ApplicationWindow]]:
        if top_level_windows is None:
            list_windows = getattr(api, "list_windows", None)
            if not callable(list_windows):
                return {}
            top_level = list_windows(max_count=max_count, include_title=False)
        else:
            top_level = list(top_level_windows)
        if (
            not isinstance(top_level, list)
            or len(top_level) > max_count
            or any(not isinstance(window, ApplicationWindow) for window in top_level)
        ):
            raise ValueError("Windows returned invalid top-level window data.")
        windows_by_process: dict[int, dict[str, ApplicationWindow]] = {}
        get_children = getattr(api, "get_child_windows", None)
        for window in top_level:
            owner_process_id = window.process_id
            if isinstance(owner_process_id, int) and not isinstance(owner_process_id, bool):
                windows_by_process.setdefault(owner_process_id, {})[
                    window.window_id
                ] = window
            if not callable(get_children):
                continue
            children = get_children(window.window_id)
            if (
                not isinstance(children, list)
                or len(children) > 50
                or any(not isinstance(child, ApplicationWindow) for child in children)
            ):
                raise ValueError("Windows returned invalid child-window data.")
            for child in children:
                child_process_id = child.process_id
                if (
                    isinstance(child_process_id, int)
                    and not isinstance(child_process_id, bool)
                    and child_process_id > 0
                ):
                    windows_by_process.setdefault(child_process_id, {})[
                        window.window_id
                    ] = ApplicationWindow(
                        window_id=window.window_id,
                        title="",
                        application=window.application,
                        focused=window.focused,
                        minimized=window.minimized,
                        maximized=window.maximized,
                        process_id=window.process_id,
                        window_class=window.window_class,
                        visible=window.visible,
                        window_owner_process_id=window.window_owner_process_id,
                        application_process_id=child_process_id,
                        is_window_valid=window.is_window_valid,
                    )
        return {
            process_id: list(windows.values())
            for process_id, windows in windows_by_process.items()
        }

    def _windows_for_application_process(
        self,
        api: Any,
        process_id: int,
        *,
        max_count: int = 10,
    ) -> list[ApplicationWindow]:
        get_children = getattr(api, "get_child_windows", None)
        if not callable(get_children):
            get_windows = getattr(api, "get_windows_for_process", None)
            if callable(get_windows):
                windows = get_windows(process_id, max_count=max_count)
                if (
                    not isinstance(windows, list)
                    or len(windows) > max_count
                    or any(
                        not isinstance(window, ApplicationWindow)
                        for window in windows
                    )
                ):
                    raise ValueError("Windows returned invalid application-window data.")
                return windows
        windows_by_process = self._application_windows_by_process(
            api,
            max_count=self.max_visible_windows,
        )
        if windows_by_process.get(process_id):
            return windows_by_process[process_id][:max_count]
        get_windows = getattr(api, "get_windows_for_process", None)
        if callable(get_windows):
            windows = get_windows(process_id, max_count=max_count)
            if (
                not isinstance(windows, list)
                or len(windows) > max_count
                or any(not isinstance(window, ApplicationWindow) for window in windows)
            ):
                raise ValueError("Windows returned invalid application-window data.")
            return windows
        return []

    @staticmethod
    def _application_process_candidate_ids(
        api: Any,
        executable_paths: Sequence[str],
    ) -> list[int]:
        list_processes = getattr(api, "list_processes", None)
        if not callable(list_processes):
            return []
        processes = list_processes(max_count=4096)
        if (
            not isinstance(processes, list)
            or len(processes) > 4096
            or any(
                not isinstance(process, dict)
                or isinstance(process.get("process_id"), bool)
                or not isinstance(process.get("process_id"), int)
                or process["process_id"] < 0
                or not isinstance(process.get("executable_name"), str)
                for process in processes
            )
        ):
            raise ValueError("Windows returned invalid process enumeration data.")
        expected_names = {
            ntpath.basename(path).casefold() for path in executable_paths
        }
        return [
            process["process_id"]
            for process in processes
            # PID zero (System Idle Process) is valid in a snapshot only.
            if process["process_id"] > 0
            and ntpath.basename(process["executable_name"]).casefold()
            in expected_names
        ]

    def get_screen_dimensions(self) -> ComputerControlResult:
        result = self._read_operation("get_screen_dimensions", "get_screen_dimensions")
        if result.success and not isinstance(result.data, ScreenDimensions):
            return self._result(
                "get_screen_dimensions",
                error_code="invalid_provider_response",
                error_message="Windows API returned invalid screen dimensions.",
            )
        return result

    def get_active_window(self) -> ComputerControlResult:
        result = self._read_operation(
            "get_active_window",
            "get_active_window",
            include_title=self.settings.computer_windows_window_titles_enabled is True,
        )
        if result.success and result.data is not None and not isinstance(result.data, ApplicationWindow):
            return self._result(
                "get_active_window",
                error_code="invalid_provider_response",
                error_message="Windows API returned invalid active-window information.",
            )
        return result

    def list_windows(self) -> ComputerControlResult:
        if self.settings.computer_windows_visible_windows_enabled is not True:
            return self._result(
                "list_windows",
                error_code="window_enumeration_disabled",
                error_message="Visible-window enumeration is disabled by configuration.",
            )
        result = self._read_operation(
            "list_windows",
            "list_windows",
            max_count=self.max_visible_windows,
            include_title=self.settings.computer_windows_window_titles_enabled is True,
        )
        if result.success and (
            not isinstance(result.data, list)
            or any(not isinstance(window, ApplicationWindow) for window in result.data)
            or len(result.data) > self.max_visible_windows
        ):
            return self._result(
                "list_windows",
                error_code="invalid_provider_response",
                error_message="Windows API returned invalid window information.",
            )
        return result

    def inspect_authorized_visible_applications(
        self,
        applications: Sequence[dict[str, Any]],
    ) -> ComputerControlResult:
        operation = "inspect_authorized_applications"
        if (
            not isinstance(applications, Sequence)
            or isinstance(applications, (str, bytes))
            or not applications
        ):
            return self._result(
                operation,
                error_code="invalid_application_allowlist",
                error_message="The authorized application list is invalid.",
            )
        matches: dict[str, dict[str, Any]] = {}
        for item in applications:
            if not isinstance(item, dict):
                return self._result(
                    operation,
                    error_code="invalid_application_allowlist",
                    error_message="The authorized application list is invalid.",
                )
            application_id = item.get("application_id")
            executable_paths = item.get(
                "executable_paths",
                [item.get("executable_path")],
            )
            result = self.inspect_authorized_application_processes(
                application_id,
                executable_paths,
            )
            if not result.success or not isinstance(result.data, list):
                return self._result(
                    operation,
                    error_code=result.error.code if result.error else "inspection_unavailable",
                    error_message=result.error.message if result.error else "Application inspection is unavailable.",
                )
            for process in result.data:
                if not isinstance(process, dict):
                    return self._result(
                        operation,
                        error_code="invalid_provider_response",
                        error_message="Windows returned invalid application process data.",
                    )
                state = matches.setdefault(
                    application_id,
                    {
                        "application_id": application_id,
                        "process_status": "running",
                        "visible_window_count": 0,
                        "process_count": 0,
                        "foreground": False,
                    },
                )
                state["process_count"] += 1
                state["visible_window_count"] += len(process["window_ids"])
                state["foreground"] = state["foreground"] or process["foreground"]
        return self._result(operation, data=list(matches.values()))

    def inspect_authorized_application_processes(
        self,
        application_id: Any,
        executable_paths: Any,
        *,
        additional_process_ids: Sequence[int] = (),
    ) -> ComputerControlResult:
        operation = "inspect_authorized_application_processes"
        if not is_task_executor_invocation():
            return self._result(
                operation,
                error_code="task_executor_required",
                error_message="Application inspection must run through TaskExecutor.",
            )
        if (
            not isinstance(application_id, str)
            or not application_id
            or not isinstance(executable_paths, Sequence)
            or isinstance(executable_paths, (str, bytes))
            or not executable_paths
            or any(not isinstance(path, str) or not path for path in executable_paths)
            or not isinstance(additional_process_ids, Sequence)
            or isinstance(additional_process_ids, (str, bytes))
            or any(
                isinstance(process_id, bool)
                or not isinstance(process_id, int)
                or process_id <= 0
                for process_id in additional_process_ids
            )
        ):
            return self._result(
                operation,
                error_code="invalid_application_allowlist",
                error_message="The authorized application process request is invalid.",
            )
        try:
            from app.computer.application_launch import ApplicationRegistry

            configured_applications = ApplicationRegistry.from_settings(self.settings)
        except (TypeError, ValueError):
            return self._result(
                operation,
                error_code="invalid_application_allowlist",
                error_message="The configured application allowlist is invalid.",
            )
        configured = configured_applications.get(application_id)
        allowed_paths = (
            {
                ntpath.normcase(ntpath.normpath(path))
                for path in configured.authorized_process_paths
            }
            if configured is not None
            else set()
        )
        requested_paths = {
            ntpath.normcase(ntpath.normpath(path))
            for path in executable_paths
        }
        if (
            configured is None
            or not configured.enabled
            or requested_paths != allowed_paths
        ):
            return self._result(
                operation,
                error_code="application_not_authorized",
                error_message="The requested process paths are not in the enabled allowlist.",
            )
        if self.identity_resolution_enabled is not True:
            return self._result(
                operation,
                error_code="application_identity_disabled",
                error_message="Authorized application identity inspection is disabled.",
            )
        if self.settings.computer_windows_visible_windows_enabled is not True:
            return self._result(
                operation,
                error_code="window_enumeration_disabled",
                error_message="Visible-window enumeration is disabled by configuration.",
            )
        listed = self._read_operation(
            operation,
            "list_windows",
            max_count=self.max_visible_windows,
            include_title=False,
        )
        if not listed.success or not isinstance(listed.data, list):
            return self._result(
                operation,
                error_code=listed.error.code if listed.error else "inspection_unavailable",
                error_message=listed.error.message if listed.error else "Visible windows are unavailable.",
            )
        if (
            len(listed.data) > self.max_visible_windows
            or any(not isinstance(window, ApplicationWindow) for window in listed.data)
        ):
            return self._result(
                operation,
                error_code="invalid_provider_response",
                error_message="Windows returned invalid visible-window data.",
            )
        api, unavailable = self._get_windows_api(operation)
        if unavailable is not None:
            return unavailable

        try:
            windows_by_process = self._application_windows_by_process(
                api,
                max_count=self.max_visible_windows,
                top_level_windows=listed.data,
            )
        except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
            return self._result(
                operation,
                error_code="window_identity_unavailable",
                error_message="Windows could not correlate application processes with desktop windows.",
            )
        try:
            process_candidates = self._application_process_candidate_ids(
                api,
                configured.authorized_process_paths,
            )
        except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
            return self._result(
                operation,
                error_code="process_enumeration_unavailable",
                error_message="Windows could not verify running application processes.",
            )
        # Avoid querying protected, unrelated desktop processes. A candidate
        # name only narrows the search. Full path and identity checks still apply.
        if callable(getattr(api, "list_processes", None)):
            candidate_ids = set(process_candidates).union(additional_process_ids)
            windows_by_process = {
                pid: windows for pid, windows in windows_by_process.items()
                if pid in candidate_ids
            }
        for process_id in process_candidates:
            windows_by_process.setdefault(process_id, [])
        for process_id in additional_process_ids:
            windows_by_process.setdefault(process_id, [])

        matches = []
        for process_id, windows in windows_by_process.items():
            try:
                metadata = api.get_process_metadata(process_id, include_path=True)
            except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
                if process_id in additional_process_ids:
                    return self._result(
                        operation,
                        error_code="process_metadata_unavailable",
                        error_message="Windows could not verify the launched application process.",
                    )
                return self._result(
                    operation,
                    error_code="process_metadata_unavailable",
                    error_message="Windows could not verify a visible application's executable path.",
                )
            if not isinstance(metadata, dict):
                return self._result(
                    operation,
                    error_code="invalid_provider_response",
                    error_message="Windows returned invalid application process data.",
                )
            if metadata.get("status") == "unavailable":
                if metadata.get("error_code") == "process_exited":
                    continue
                return self._result(
                    operation,
                    error_code="process_metadata_unavailable",
                    error_message="Windows could not verify an application's executable path.",
                )
            if metadata.get("status") != "available":
                return self._result(
                    operation,
                    error_code="invalid_provider_response",
                    error_message="Windows returned invalid application process data.",
                )
            path = metadata.get("executable_path")
            if (
                not isinstance(path, str)
                or ntpath.normcase(ntpath.normpath(path)) not in allowed_paths
            ):
                continue
            process_status = metadata.get("process_status")
            if process_status != "running":
                continue
            identity = metadata.get("process_identity")
            creation_time = metadata.get("process_creation_time")
            # The global snapshot can be full of unrelated windows. Use the
            # same PID-specific enumeration before and after an application launch.
            get_direct = getattr(api, "get_windows_for_process", None)
            if callable(get_direct):
                try:
                    direct = get_direct(process_id, max_count=10)
                    if (not isinstance(direct, list) or len(direct) >= 10
                            or any(not isinstance(w, ApplicationWindow)
                                   or w.process_id != process_id or not w.visible
                                   or not w.is_window_valid for w in direct)):
                        raise ValueError("Incomplete application window enumeration.")
                    merged = {w.window_id: w for w in windows}
                    merged.update({w.window_id: w for w in direct})
                    windows = list(merged.values())
                except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
                    return self._result(operation, error_code="window_identity_unavailable",
                                        error_message="Cannot verify application windows.")
            matches.append(
                {
                    "application_id": application_id,
                    "process_id": process_id,
                    "process_identity": identity if isinstance(identity, str) else None,
                    "process_creation_time": (
                        creation_time if isinstance(creation_time, str) else None
                    ),
                    "executable_path": path,
                    "process_status": "running",
                    "window_ids": [window.window_id for window in windows],
                    "foreground": any(window.focused for window in windows),
                    "windows": [
                        {
                            "window_id": window.window_id,
                            "window_class": window.window_class,
                            "owner_process_id": window.process_id,
                            "application_process_id": (
                                window.application_process_id or process_id
                            ),
                            "visible": window.visible,
                            "minimized": window.minimized,
                            "is_window_valid": window.is_window_valid,
                            "foreground": window.focused,
                        }
                        for window in windows
                    ],
                    "package_family_name": metadata.get("package_family_name"),
                    "application_user_model_id": metadata.get(
                        "application_user_model_id"
                    ),
                }
            )
        return self._result(operation, data=matches)

    def inspect_state(self) -> ComputerControlResult:
        inspection_enabled = self.settings.computer_windows_inspection_enabled is True
        provider_available = self._is_windows and self.enabled
        titles_enabled = self.settings.computer_windows_window_titles_enabled is True
        visible_windows_enabled = self.settings.computer_windows_visible_windows_enabled is True
        available = inspection_enabled and provider_available
        disabled_reason = None
        if not inspection_enabled:
            disabled_reason = "inspection_disabled"
        elif not self._is_windows:
            disabled_reason = "platform_unsupported"
        elif not self.enabled:
            disabled_reason = "provider_disabled"

        data: Dict[str, Any] = {
            "source": "windows",
            "provider": self.name,
            "simulated": False,
            "available": available,
            "provider_available": provider_available,
            "computer_control_enabled": self.enabled,
            "inspection_enabled": inspection_enabled,
            "disabled_reason": disabled_reason,
            "foreground_application_identity": None,
            "foreground_process_id": None,
            "foreground_application_display_name": None,
            "foreground_executable_filename": None,
            "foreground_executable_path": None,
            "foreground_metadata_status": (
                "unknown" if self.identity_resolution_enabled else "disabled"
            ),
            "foreground_metadata_error": None,
            "application_identity_resolution_enabled": self.identity_resolution_enabled,
            "executable_path_disclosure_enabled": self.executable_path_enabled,
            "foreground_window_title": None,
            "window_title_disclosure_enabled": titles_enabled,
            "foreground_status": "unknown",
            "screen_dimensions": None,
            "screen_dimensions_status": "unknown",
            "visible_windows_enabled": visible_windows_enabled,
            "max_visible_windows": self.max_visible_windows,
            "visible_windows": None,
            "visible_windows_status": "disabled" if not visible_windows_enabled else "unknown",
            "screenshot_capture_supported": self._is_windows,
            "screenshot_capture_enabled": self.screenshot_enabled,
            "inspection_errors": [],
        }
        if not available:
            return self._result("inspect_state", data=data)

        foreground = self._read_operation(
            "get_active_window",
            "get_active_window",
            include_title=titles_enabled,
        )
        if foreground.success and foreground.data is None:
            data["foreground_status"] = "no_foreground_window"
            if self.identity_resolution_enabled:
                data["foreground_metadata_status"] = "no_foreground_window"
        elif foreground.success and isinstance(foreground.data, ApplicationWindow):
            window = foreground.data
            data["foreground_status"] = "available"
            if (
                isinstance(window.process_id, int)
                and not isinstance(window.process_id, bool)
                and window.process_id > 0
            ):
                data["foreground_process_id"] = window.process_id
            if isinstance(window.application, str) and window.application:
                data["foreground_application_identity"] = window.application
            if titles_enabled and isinstance(window.title, str):
                data["foreground_window_title"] = window.title
            if self.identity_resolution_enabled:
                if data["foreground_process_id"] is None:
                    data["foreground_metadata_status"] = "unavailable"
                    data["foreground_metadata_error"] = "process_id_unavailable"
                else:
                    metadata_result = self._read_operation(
                        "get_process_metadata",
                        "get_process_metadata",
                        process_id=data["foreground_process_id"],
                        include_path=self.executable_path_enabled,
                    )
                    metadata = metadata_result.data
                    if (
                        metadata_result.success
                        and isinstance(metadata, dict)
                        and metadata.get("status") == "available"
                        and isinstance(metadata.get("executable_filename"), str)
                        and metadata["executable_filename"]
                        and isinstance(metadata.get("application_display_name"), str)
                        and metadata["application_display_name"]
                    ):
                        data["foreground_metadata_status"] = "available"
                        data["foreground_executable_filename"] = metadata[
                            "executable_filename"
                        ]
                        data["foreground_application_display_name"] = metadata[
                            "application_display_name"
                        ]
                        if (
                            self.executable_path_enabled
                            and isinstance(metadata.get("executable_path"), str)
                            and metadata["executable_path"]
                        ):
                            data["foreground_executable_path"] = metadata[
                                "executable_path"
                            ]
                    elif (
                        metadata_result.success
                        and isinstance(metadata, dict)
                        and metadata.get("status") == "unavailable"
                    ):
                        data["foreground_metadata_status"] = "unavailable"
                        error_code = metadata.get("error_code")
                        data["foreground_metadata_error"] = (
                            error_code if isinstance(error_code, str) else "unknown"
                        )
                    else:
                        data["foreground_metadata_status"] = "unavailable"
                        data["foreground_metadata_error"] = (
                            metadata_result.error.code
                            if metadata_result.error
                            else "invalid_provider_response"
                        )
        else:
            data["inspection_errors"].append(
                {
                    "field": "foreground",
                    "code": foreground.error.code if foreground.error else "invalid_provider_response",
                }
            )

        dimensions = self.get_screen_dimensions()
        if dimensions.success and isinstance(dimensions.data, ScreenDimensions):
            data["screen_dimensions"] = {
                "width": dimensions.data.width,
                "height": dimensions.data.height,
            }
            data["screen_dimensions_status"] = "available"
        else:
            data["inspection_errors"].append(
                {
                    "field": "screen_dimensions",
                    "code": dimensions.error.code if dimensions.error else "invalid_provider_response",
                }
            )

        if visible_windows_enabled:
            visible = self._read_operation(
                "list_windows",
                "list_windows",
                max_count=self.max_visible_windows,
                include_title=titles_enabled,
            )
            if visible.success and isinstance(visible.data, list) and all(
                isinstance(window, ApplicationWindow) for window in visible.data
            ):
                summaries = []
                for window in visible.data[: self.max_visible_windows]:
                    summary = {
                        "application_identity": (
                            window.application
                            if isinstance(window.application, str) and window.application
                            else None
                        ),
                        "process_id": (
                            window.process_id
                            if isinstance(window.process_id, int)
                            and not isinstance(window.process_id, bool)
                            and window.process_id > 0
                            else None
                        ),
                        "foreground": window.focused is True,
                    }
                    if titles_enabled:
                        summary["title"] = window.title if isinstance(window.title, str) else None
                    summaries.append(summary)
                data["visible_windows"] = summaries
                data["visible_windows_status"] = "available"
            else:
                data["inspection_errors"].append(
                    {
                        "field": "visible_windows",
                        "code": visible.error.code if visible.error else "invalid_provider_response",
                    }
                )

        if any(
            error["code"] == "dependency_unavailable"
            for error in data["inspection_errors"]
        ):
            data["provider_available"] = False
            data["available"] = False
            data["disabled_reason"] = "dependency_unavailable"

        return self._result("inspect_state", data=data)

    def inspect_authorized_process(
        self,
        process_id: int,
        *,
        expected_executable_path: str,
        expected_process_identity: str,
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        operation = "inspect_authorized_application"
        if not is_task_executor_invocation():
            return self._result(
                operation,
                error_code="task_executor_required",
                error_message="Application inspection must run through TaskExecutor.",
            )
        if (
            isinstance(process_id, bool)
            or not isinstance(process_id, int)
            or process_id <= 0
            or not isinstance(expected_executable_path, str)
            or not expected_executable_path
            or not isinstance(expected_process_identity, str)
            or not expected_process_identity
        ):
            return self._result(
                operation,
                error_code="invalid_process_reference",
                error_message="The tracked application process reference is invalid.",
            )
        if not self._is_authorized_application_path(
            expected_executable_path,
            application_id=application_id,
        ):
            return self._result(
                operation,
                error_code="application_not_authorized",
                error_message="The tracked process path is not in the enabled application allowlist.",
            )

        api, unavailable = self._get_windows_api(operation)
        if unavailable is not None:
            return unavailable
        if self.identity_resolution_enabled is not True:
            return self._result(
                operation,
                error_code="application_identity_disabled",
                error_message="Application identity inspection is disabled by configuration.",
            )
        try:
            metadata = api.get_process_metadata(process_id, include_path=True)
        except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
            return self._result(
                operation,
                error_code="inspection_unavailable",
                error_message="Windows process metadata is unavailable.",
            )
        if not isinstance(metadata, dict):
            return self._result(
                operation,
                error_code="invalid_provider_response",
                error_message="Windows returned invalid process metadata.",
            )
        if metadata.get("status") == "unavailable":
            if metadata.get("error_code") == "process_exited":
                return self._result(
                    operation,
                    data={
                        "process_status": "exited",
                        "window_status": "unknown",
                        "foreground_status": "unknown",
                        "lifecycle_status": "process_exited",
                    },
                )

            return self._result(
                operation,
                error_code=(
                    metadata.get("error_code")
                    if isinstance(metadata.get("error_code"), str)
                    else "inspection_unavailable"
                ),
                error_message="Windows could not verify the tracked application process.",
            )
        verification = self._validate_tracked_process(
            metadata,
            expected_executable_path,
            expected_process_identity,
        )
        if verification is not None:
            if verification[0] == "process_identity_changed":
                return self._result(
                    operation,
                    data={
                        "process_status": "unknown",
                        "window_status": "unknown",
                        "foreground_status": "unknown",
                        "lifecycle_status": "pid_reused",
                    },
                )
            if verification[0] == "process_not_running":
                return self._result(
                    operation,
                    data={
                        "process_status": "exited",
                        "window_status": "unknown",
                        "foreground_status": "unknown",
                        "lifecycle_status": "process_exited",
                    },
                )
            return self._result(
                operation,
                error_code=verification[0],
                error_message=verification[1],
            )

        windows = None
        inspection_errors: list[str] = []
        if self.settings.computer_windows_visible_windows_enabled is True:
            try:
                windows = self._windows_for_application_process(api, process_id)
            except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
                inspection_errors.append("visible_window_status_unavailable")
        if windows is not None and (
            not isinstance(windows, list)
            or len(windows) > 10
            or any(not isinstance(window, ApplicationWindow) for window in windows)
        ):
            return self._result(
                operation,
                error_code="invalid_provider_response",
                error_message="Windows returned invalid application-window information.",
            )
        window_status = (
            "disabled" if windows is None else "visible" if windows else "not_visible"
        )
        foreground_status = "unknown"
        try:
            foreground = api.get_active_window(include_title=False)
        except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
            inspection_errors.append("foreground_status_unavailable")
        else:
            if foreground is None:
                foreground_status = "not_foreground"
            elif isinstance(foreground, ApplicationWindow):
                foreground_status = (
                    "foreground"
                    if foreground.process_id == process_id
                    or (
                        windows is not None
                        and any(
                            window.window_id == foreground.window_id
                            for window in windows
                        )
                    )
                    else "not_foreground"
                )
            else:
                inspection_errors.append("invalid_foreground_window_response")
        lifecycle_status = (
            "foreground_application"
            if foreground_status == "foreground"
            else "visible_window_detected"
            if window_status == "visible"
            else "process_running"
        )
        return self._result(
            operation,
            data={
                "process_status": "running",
                "window_status": window_status,
                "foreground_status": foreground_status,
                "lifecycle_status": lifecycle_status,
                "error": (
                    {
                        "code": "window_status_unavailable",
                        "message": (
                            "Some window or foreground observations were unavailable: "
                            + ", ".join(inspection_errors)
                            + "."
                        ),
                    }
                    if inspection_errors
                    else None
                ),
            },
        )

    def diagnose_authorized_application(
        self,
        application_id: str,
    ) -> dict[str, Any]:
        from app.computer.application_launch import ApplicationRegistry

        try:
            application = ApplicationRegistry.from_settings(self.settings).get(
                application_id
            )
        except (TypeError, ValueError):
            application = None
        if application is None or not application.enabled:
            return {
                "success": False,
                "error": "application_not_authorized",
                "configured_application_id": application_id,
                "processes": [],
                "windows": [],
            }
        allowed_paths = {
            ntpath.normcase(ntpath.normpath(path))
            for path in application.authorized_process_paths
        }
        api, unavailable = self._get_windows_api("application_diagnostic")
        if unavailable is not None:
            return {
                "success": False,
                "error": unavailable.error.code if unavailable.error else "inspection_unavailable",
                "configured_application_id": application.application_id,
                "configured_display_name": application.display_name,
                "configured_executable": ntpath.basename(application.executable_path),
                "processes": [],
                "windows": [],
            }
        try:
            top_level = api.list_windows(
                max_count=self.max_visible_windows,
                include_title=False,
                include_invisible=True,
            )
            if (
                not isinstance(top_level, list)
                or len(top_level) > self.max_visible_windows
                or any(not isinstance(window, ApplicationWindow) for window in top_level)
            ):
                raise ValueError("invalid_top_level_window_data")
        except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
            return {
                "success": False,
                "error": "window_inspection_unavailable",
                "configured_application_id": application.application_id,
                "configured_display_name": application.display_name,
                "configured_executable": ntpath.basename(application.executable_path),
                "processes": [],
                "windows": [],
            }

        process_details: dict[int, dict[str, Any]] = {}
        window_details: list[dict[str, Any]] = []
        get_children = getattr(api, "get_child_windows", None)
        for window in top_level:
            children: list[ApplicationWindow] = []
            child_enumeration_error = False
            if callable(get_children):
                try:
                    result = get_children(window.window_id)
                    if (
                        isinstance(result, list)
                        and len(result) <= 50
                        and all(isinstance(child, ApplicationWindow) for child in result)
                    ):
                        children = result
                    else:
                        child_enumeration_error = True
                except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
                    child_enumeration_error = True
            candidates = {
                process_id
                for process_id in (
                    window.process_id,
                    *(child.process_id for child in children),
                )
                if isinstance(process_id, int)
                and not isinstance(process_id, bool)
                and process_id > 0
            }
            verified_pids: set[int] = set()
            for process_id in candidates:
                try:
                    metadata = api.get_process_metadata(
                        process_id,
                        include_path=True,
                    )
                except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
                    metadata = {"status": "unavailable"}
                path = (
                    metadata.get("executable_path")
                    if isinstance(metadata, dict)
                    else None
                )
                path_authorized = (
                    metadata.get("status") == "available"
                    and isinstance(path, str)
                    and ntpath.normcase(ntpath.normpath(path)) in allowed_paths
                )
                identity = (
                    metadata.get("process_identity")
                    if isinstance(metadata, dict)
                    else None
                )
                running = (
                    metadata.get("process_status") == "running"
                    if isinstance(metadata, dict)
                    else False
                )
                identity_verified = (
                    path_authorized and running and isinstance(identity, str) and bool(identity)
                )
                if identity_verified:
                    verified_pids.add(process_id)
                process_details[process_id] = {
                    "process_id": process_id,
                    "creation_identity": identity if isinstance(identity, str) else None,
                    "executable_identity": (
                        ntpath.basename(path) if isinstance(path, str) else None
                    ),
                    "process_status": (
                        metadata.get("process_status")
                        if isinstance(metadata, dict)
                        else "unknown"
                    ),
                    "authorized": path_authorized,
                    "identity_verified": identity_verified,
                    "package_family_name": (
                        metadata.get("package_family_name")
                        if identity_verified and isinstance(metadata, dict)
                        else None
                    ),
                    "application_user_model_id": (
                        metadata.get("application_user_model_id")
                        if identity_verified and isinstance(metadata, dict)
                        else None
                    ),
                    "rejection_reason": (
                        None
                        if identity_verified
                        else "executable_identity_or_running_state_not_verified"
                    ),
                }
            correlated_pids = verified_pids
            identity_eligible = bool(
                correlated_pids and window.visible and window.is_window_valid
            )
            window_details.append(
                {
                    "window_id": window.window_id,
                    "window_class": window.window_class,
                    "owner_process_id": window.process_id,
                    "owner_process_authorized": window.process_id in verified_pids,
                    "child_windows": [
                        {
                            "window_id": child.window_id,
                            "window_class": child.window_class,
                            "owner_process_id": child.process_id,
                            "visible": child.visible,
                            "minimized": child.minimized,
                            "authorized_application_process": (
                                child.process_id in verified_pids
                            ),
                        }
                        for child in children
                    ],
                    "visible": window.visible,
                    "minimized": window.minimized,
                    "is_window_valid": window.is_window_valid,
                    "foreground": window.focused,
                    "correlated_application_process_ids": sorted(correlated_pids),
                    "rejection_reason": (
                        "child_window_enumeration_unavailable"
                        if child_enumeration_error
                        else None
                        if identity_eligible
                        else "window_not_visible_or_invalid"
                        if correlated_pids
                        else "no_exact_allowlisted_process_owns_window_or_child"
                    ),
                    "identity_eligible_for_graceful_close": identity_eligible,
                    "graceful_close_eligible": False,
                    "close_rejection_reason": (
                        "active_jarvis_launch_record_and_user_confirmation_required"
                        if identity_eligible
                        else "window_not_visible_or_invalid"
                        if correlated_pids
                        else "application_window_identity_not_verified"
                    ),
                }
            )
        process_error = self._diagnostic_add_unwindowed_processes(
            api,
            application,
            allowed_paths,
            process_details,
        )
        if process_error is not None:
            return {
                "success": False,
                "error": process_error,
                "configured_application_id": application.application_id,
                "configured_display_name": application.display_name,
                "configured_executable": ntpath.basename(application.executable_path),
                "processes": list(process_details.values()),
                "windows": window_details,
            }
        return {
            "success": True,
            "configured_application_id": application.application_id,
            "configured_display_name": application.display_name,
            "configured_executable": ntpath.basename(application.executable_path),
            "authorized_executables": [
                ntpath.basename(path) for path in application.authorized_process_paths
            ],
            "processes": list(process_details.values()),
            "windows": window_details,
            "graceful_close_note": (
                "This standalone diagnostic has no active JARVIS launch record. "
                "Closing still requires a tracked launch and explicit confirmation."
            ),
        }

    def _diagnostic_add_unwindowed_processes(
        self,
        api: Any,
        application: Any,
        allowed_paths: set[str],
        process_details: dict[int, dict[str, Any]],
    ) -> Optional[str]:
        try:
            process_candidates = self._application_process_candidate_ids(
                api,
                application.authorized_process_paths,
            )
        except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
            return "process_enumeration_unavailable"
        for process_id in process_candidates:
            if process_id in process_details:
                continue
            try:
                metadata = api.get_process_metadata(
                    process_id,
                    include_path=True,
                )
            except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
                metadata = {"status": "unavailable"}
            path = (
                metadata.get("executable_path")
                if isinstance(metadata, dict)
                else None
            )
            path_authorized = (
                metadata.get("status") == "available"
                and isinstance(path, str)
                and ntpath.normcase(ntpath.normpath(path)) in allowed_paths
            )
            identity = (
                metadata.get("process_identity")
                if isinstance(metadata, dict)
                else None
            )
            running = (
                metadata.get("process_status") == "running"
                if isinstance(metadata, dict)
                else False
            )
            identity_verified = (
                path_authorized and running and isinstance(identity, str) and bool(identity)
            )
            process_details[process_id] = {
                "process_id": process_id,
                "creation_identity": identity if isinstance(identity, str) else None,
                "executable_identity": (
                    ntpath.basename(path) if isinstance(path, str) else None
                ),
                "process_status": (
                    metadata.get("process_status")
                    if isinstance(metadata, dict)
                    else "unknown"
                ),
                "authorized": path_authorized,
                "identity_verified": identity_verified,
                "package_family_name": (
                    metadata.get("package_family_name")
                    if identity_verified and isinstance(metadata, dict)
                    else None
                ),
                "application_user_model_id": (
                    metadata.get("application_user_model_id")
                    if identity_verified and isinstance(metadata, dict)
                    else None
                ),
                "rejection_reason": (
                    None
                    if identity_verified
                    else "executable_identity_or_running_state_not_verified"
                ),
                "window_correlation": "no_visible_correlated_window",
            }
        return None

    def prepare_authorized_window_close(
        self,
        process_id: int,
        *,
        expected_executable_path: str,
        expected_process_identity: str,
        application_id: Optional[str] = None,
        expected_window_ids: Optional[Sequence[str]] = None,
        allow_window_replacement: bool = False,
    ) -> ComputerControlResult:
        operation = "prepare_authorized_window_close"
        if not is_task_executor_invocation():
            return self._result(
                operation,
                error_code="task_executor_required",
                error_message="Application close preparation must run through TaskExecutor.",
            )
        if (
            isinstance(process_id, bool)
            or not isinstance(process_id, int)
            or process_id <= 0
            or not isinstance(expected_executable_path, str)
            or not expected_executable_path
            or not isinstance(expected_process_identity, str)
            or not expected_process_identity
            or not isinstance(allow_window_replacement, bool)
            or (
                expected_window_ids is not None
                and (
                    not isinstance(expected_window_ids, Sequence)
                    or isinstance(expected_window_ids, (str, bytes))
                    or len(expected_window_ids) > 10
                    or any(
                        not isinstance(window_id, str)
                        or not window_id.isdigit()
                        for window_id in expected_window_ids
                    )
                )
            )
        ):
            return self._result(
                operation,
                error_code="invalid_process_reference",
                error_message="The tracked application process reference is invalid.",
            )
        if not self._is_authorized_application_path(
            expected_executable_path,
            application_id=application_id,
        ):
            return self._result(
                operation,
                error_code="application_not_authorized",
                error_message="The tracked process path is not in the enabled application allowlist.",
            )
        api, unavailable = self._get_windows_api(operation)
        if unavailable is not None:
            return unavailable
        if self.settings.computer_application_close_enabled is not True:
            return self._result(
                operation,
                error_code="application_closing_disabled",
                error_message="Real application closing is disabled by configuration.",
            )
        if self.identity_resolution_enabled is not True:
            return self._result(
                operation,
                error_code="application_identity_disabled",
                error_message="Application identity inspection is disabled by configuration.",
            )
        if self.settings.computer_windows_visible_windows_enabled is not True:
            return self._result(
                operation,
                error_code="window_enumeration_disabled",
                error_message="Visible-window enumeration is disabled by configuration.",
            )
        try:
            metadata = api.get_process_metadata(process_id, include_path=True)
        except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
            return self._result(
                operation,
                error_code="inspection_unavailable",
                error_message="Windows could not verify the tracked application window.",
            )
        verification = self._validate_tracked_process(
            metadata,
            expected_executable_path,
            expected_process_identity,
        )
        if verification is not None:
            return self._result(
                operation,
                error_code=verification[0],
                error_message=verification[1],
            )
        try:
            windows = self._windows_for_application_process(api, process_id)
        except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
            return self._result(
                operation,
                error_code="inspection_unavailable",
                error_message="Windows could not verify the tracked application window.",
            )
        if not isinstance(windows, list) or len(windows) > 10 or any(
            not isinstance(window, ApplicationWindow)
            or (
                window.process_id != process_id
                and window.application_process_id != process_id
            )
            or not isinstance(window.window_id, str)
            or not window.window_id.isdigit()
            for window in windows
        ):
            return self._result(
                operation,
                error_code="invalid_provider_response",
                error_message="Windows returned invalid target-window information.",
            )
        if expected_window_ids is not None:
            expected_ids = set(expected_window_ids)
            correlated = [
                window for window in windows if window.window_id in expected_ids
            ]
            if correlated:
                windows = correlated
            elif len(windows) == 1 and allow_window_replacement:
                pass
            elif windows:
                return self._result(
                    operation,
                    error_code=(
                        "ambiguous_window_replacement"
                        if len(windows) > 1
                        else "window_replacement_unverified"
                    ),
                    error_message=(
                        "The original window changed and the replacement cannot be "
                        "safely tied to this JARVIS launch."
                        if len(windows) == 1
                        else "The original window changed and Windows found multiple "
                        "current windows for this process; ownership is ambiguous."
                    ),
                )
        if not windows:
            return self._result(
                operation,
                error_code="no_eligible_windows",
                error_message="No visible application window is eligible for a close request.",
            )
        return self._result(
            operation,
            data={
                "process_id": process_id,
                "process_identity": expected_process_identity,
                "executable_path": expected_executable_path,
                "window_ids": [window.window_id for window in windows],
            },
        )

    def request_authorized_window_close(
        self,
        process_id: int,
        *,
        expected_executable_path: str,
        expected_process_identity: str,
        window_id: str,
        application_id: Optional[str] = None,
        expected_window_ids: Optional[Sequence[str]] = None,
        allow_window_replacement: bool = False,
    ) -> ComputerControlResult:
        operation = "request_authorized_window_close"
        prepared = self.prepare_authorized_window_close(
            process_id,
            expected_executable_path=expected_executable_path,
            expected_process_identity=expected_process_identity,
            application_id=application_id,
            expected_window_ids=expected_window_ids,
            allow_window_replacement=allow_window_replacement,
        )
        if not prepared.success or not isinstance(prepared.data, dict):
            return self._result(
                operation,
                error_code=prepared.error.code if prepared.error else "target_unavailable",
                error_message=prepared.error.message if prepared.error else "Close target is unavailable.",
            )
        window_ids = prepared.data.get("window_ids")
        if not isinstance(window_ids, list) or window_id not in window_ids:
            return self._result(
                operation,
                error_code="close_target_changed",
                error_message="The confirmed application window changed or is no longer eligible.",
            )
        api, unavailable = self._get_windows_api(operation)
        if unavailable is not None:
            return unavailable
        try:
            metadata = api.get_process_metadata(process_id, include_path=True)
        except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
            return self._result(
                operation,
                error_code="inspection_unavailable",
                error_message="Windows could not revalidate the tracked application process.",
            )
        verification = self._validate_tracked_process(
            metadata,
            expected_executable_path,
            expected_process_identity,
        )
        if verification is not None:
            return self._result(
                operation,
                error_code=verification[0],
                error_message=verification[1],
            )
        try:
            accepted = api.request_graceful_window_close(
                window_id,
                expected_process_id=process_id,
                expected_executable_path=expected_executable_path,
                expected_process_identity=expected_process_identity,
            )
        except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
            return self._result(
                operation,
                error_code="close_request_failed",
                error_message="Windows could not submit the graceful window-close request.",
            )
        if not accepted:
            return self._result(
                operation,
                error_code="close_request_rejected",
                error_message="Windows rejected the graceful window-close request.",
            )
        window_status = "unable_to_verify"
        try:
            remaining_windows = self._windows_for_application_process(
                api,
                process_id,
            )
            if isinstance(remaining_windows, list) and all(
                isinstance(window, ApplicationWindow)
                for window in remaining_windows
            ):
                window_status = (
                    "closed"
                    if window_id not in {
                        window.window_id for window in remaining_windows
                    }
                    else "still_open"
                )
        except (OSError, AttributeError, RuntimeError, TypeError, ValueError):
            pass
        return self._result(
            operation,
            data={
                "close_request_submitted": True,
                "process_id": process_id,
                "window_id": window_id,
                "process_status": "unknown",
                "window_status": window_status,
                "lifecycle_status": (
                    "window_closed"
                    if window_status == "closed"
                    else "close_request_unverified"
                ),
            },
        )

    def _is_authorized_application_path(
        self,
        executable_path: str,
        *,
        application_id: Optional[str] = None,
    ) -> bool:
        if application_id is None:
            return True
        try:
            from app.computer.application_launch import ApplicationRegistry

            registry = ApplicationRegistry.from_settings(self.settings)
        except (TypeError, ValueError):
            return False
        applications = (registry.get(application_id),)
        normalized_path = ntpath.normcase(ntpath.normpath(executable_path))
        return any(
            application is not None
            and application.enabled
            and normalized_path
            in {
                ntpath.normcase(ntpath.normpath(path))
                for path in application.authorized_process_paths
            }
            for application in applications
        )

    @staticmethod
    def _validate_tracked_process(
        metadata: Any,
        expected_executable_path: str,
        expected_process_identity: str,
    ) -> Optional[tuple[str, str]]:
        if not isinstance(metadata, dict):
            return "invalid_provider_response", "Windows returned invalid process metadata."
        if metadata.get("status") == "unavailable":
            error = metadata.get("error_code")
            return (
                "process_exited" if error == "process_exited" else "process_unavailable",
                "The tracked application process is no longer available.",
            )
        if metadata.get("status") != "available":
            return "invalid_provider_response", "Windows returned invalid process metadata."
        if (
            metadata.get("process_identity") != expected_process_identity
            or not isinstance(metadata.get("executable_path"), str)
            or ntpath.normcase(ntpath.normpath(metadata["executable_path"]))
            != ntpath.normcase(ntpath.normpath(expected_executable_path))
        ):
            return "process_identity_changed", "The tracked process identity or executable changed."
        if metadata.get("process_status") != "running":
            return "process_not_running", "The tracked application process is not running."
        return None

    def capture_screenshot(self) -> ComputerControlResult:
        if not is_task_executor_invocation():
            return self._result(
                "capture_screenshot",
                error_code="task_executor_required",
                error_message="Screenshot capture must run through TaskExecutor.",
            )
        validated = self.validate_screenshot_capture()
        if not validated.success:
            return self._result(
                "capture_screenshot",
                error_code=validated.error.code if validated.error else "capture_unavailable",
                error_message=validated.error.message if validated.error else "Screenshot capture is unavailable.",
            )
        api = self._windows_api
        try:
            if api is None:
                return self._result(
                    "capture_screenshot",
                    error_code="capture_unavailable",
                    error_message="Windows screenshot APIs are unavailable.",
                )
            dimensions = api.get_screen_dimensions()
            capture = self._screenshot_capture or self._capture_with_pillow
            image_data = capture()
        except ImportError as exc:
            return self._result(
                "capture_screenshot",
                error_code="dependency_unavailable",
                error_message=f"Screenshot dependency is unavailable: {exc}",
            )
        except (OSError, AttributeError, RuntimeError, ValueError) as exc:
            return self._result(
                "capture_screenshot",
                error_code="screenshot_failed",
                error_message=f"Screenshot capture failed: {exc}",
            )
        if not isinstance(image_data, bytes) or not image_data:
            return self._result(
                "capture_screenshot",
                error_code="screenshot_failed",
                error_message="Screenshot provider returned no image data.",
            )
        return self._result(
            "capture_screenshot",
            data=Screenshot(
                width=dimensions.width,
                height=dimensions.height,
                captured_at=datetime.now(timezone.utc),
                image_data=image_data,
                is_mock=False,
            ),
        )

    def validate_screenshot_capture(self) -> ComputerControlResult:
        unavailable = self._availability_error("validate_screenshot_capture")
        if unavailable is not None:
            return unavailable
        if not self.screenshot_enabled:
            return self._result(
                "validate_screenshot_capture",
                error_code="screenshot_disabled",
                error_message="Screenshot capture is disabled by configuration.",
            )
        _, error = self._get_windows_api("validate_screenshot_capture")
        if error is not None:
            return error
        if self._screenshot_capture is None:
            try:
                pillow_available = find_spec("PIL.ImageGrab") is not None
            except (ImportError, ModuleNotFoundError, ValueError):
                pillow_available = False
            if not pillow_available:
                return self._result(
                    "validate_screenshot_capture",
                    error_code="dependency_unavailable",
                    error_message="Pillow screenshot support is unavailable.",
                )
        return self._result(
            "validate_screenshot_capture",
            data={"available": True},
        )

    @staticmethod
    def _capture_with_pillow() -> bytes:
        image_grab = import_module("PIL.ImageGrab")
        image = image_grab.grab()
        buffer = BytesIO()
        try:
            image.save(buffer, format="PNG")
            return buffer.getvalue()
        finally:
            image.close()
            buffer.close()

    def _unsupported(self, operation: str) -> ComputerControlResult:
        return self._result(
            operation,
            error_code="unsupported_operation",
            error_message=f"{operation} is not supported by the read-only Windows provider.",
        )

    def move_mouse(
        self,
        x: int,
        y: int,
        *,
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        return self._unsupported("move_mouse")

    def click(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        *,
        button: str = "left",
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        return self._unsupported("click")

    def double_click(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        *,
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        return self._unsupported("double_click")

    def right_click(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        *,
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        return self._unsupported("right_click")

    def scroll(
        self,
        amount: int,
        *,
        x: Optional[int] = None,
        y: Optional[int] = None,
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        return self._unsupported("scroll")

    def type_text(self, text: str, *, application_id: Optional[str] = None) -> ComputerControlResult:
        return self._unsupported("type_text")

    def press_key(self, key: str, *, application_id: Optional[str] = None) -> ComputerControlResult:
        return self._unsupported("press_key")

    def press_shortcut(
        self,
        keys: Sequence[str],
        *,
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        return self._unsupported("press_shortcut")

    def read_clipboard_text(self) -> ComputerControlResult:
        return self._unsupported("read_clipboard_text")

    def write_clipboard_text(self, text: str) -> ComputerControlResult:
        return self._unsupported("write_clipboard_text")

    def focus_window(self, window_id: str) -> ComputerControlResult:
        return self._unsupported("focus_window")

    def minimize_window(self, window_id: str) -> ComputerControlResult:
        return self._unsupported("minimize_window")

    def maximize_window(self, window_id: str) -> ComputerControlResult:
        return self._unsupported("maximize_window")

    def restore_window(self, window_id: str) -> ComputerControlResult:
        return self._unsupported("restore_window")

    def close_window(self, window_id: str) -> ComputerControlResult:
        return self._unsupported("close_window")

    def get_status(self) -> Dict[str, Any]:
        on_windows = self._is_windows
        inspection_enabled = self.settings.computer_windows_inspection_enabled is True
        return {
            "provider": self.name,
            "installed": on_windows,
            "available": on_windows and self.enabled and inspection_enabled,
            "configuration_valid": on_windows,
            "details": {
                "platform": self.platform_name,
                "enabled": self.enabled,
                "inspection_enabled": inspection_enabled,
                "application_identity_enabled": self.identity_resolution_enabled,
                "executable_path_enabled": self.executable_path_enabled,
                "window_titles_enabled": self.settings.computer_windows_window_titles_enabled is True,
                "visible_windows_enabled": self.settings.computer_windows_visible_windows_enabled is True,
                "max_visible_windows": self.max_visible_windows,
                "screenshot_enabled": self.screenshot_enabled,
                "screenshot_dependency": "Pillow (loaded only when capture is requested)",
                "read_only": True,
            },
        }
