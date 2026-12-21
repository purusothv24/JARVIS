from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
import re
from threading import RLock
from typing import Any, Callable, Dict, List, Optional, Sequence

from app.config.settings import Settings, get_settings
from app.tool_execution_context import is_task_executor_invocation

from .input_validation import normalize_key, normalize_shortcut
from .models import (
    ApplicationWindow,
    ComputerControlError,
    ComputerControlResult,
    ScreenDimensions,
    Screenshot,
)

_APPLICATION_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")


class MockApplicationAuthorization:
    """Authorizes only explicitly configured mock application identifiers."""

    def __init__(self, approved_applications: Sequence[str]) -> None:
        self._lock = RLock()
        self._applications: Dict[str, Dict[str, Any]] = {}
        if not isinstance(approved_applications, Sequence) or isinstance(approved_applications, (str, bytes)):
            raise ValueError("Approved applications must be a sequence of identifiers.")
        for application_id in approved_applications:
            if not self._valid_application_id(application_id):
                raise ValueError(f"Invalid approved application identifier: {application_id!r}.")
            normalized = application_id.strip().casefold()
            if normalized in self._applications:
                raise ValueError(f"Duplicate approved application identifier: {application_id!r}.")
            self._applications[normalized] = {
                "application_id": application_id.strip(),
                "enabled": True,
            }

    @staticmethod
    def _valid_application_id(application_id: Any) -> bool:
        return (
            isinstance(application_id, str)
            and _APPLICATION_ID_PATTERN.fullmatch(application_id.strip()) is not None
        )

    def authorize(self, application_id: Optional[str]) -> ComputerControlResult:
        if application_id is None or (isinstance(application_id, str) and not application_id.strip()):
            return ComputerControlResult(
                False,
                "authorize_application",
                error=ComputerControlError("application_required", "An application identifier is required."),
            )
        if not self._valid_application_id(application_id):
            return ComputerControlResult(
                False,
                "authorize_application",
                error=ComputerControlError("invalid_application_id", "Application identifier is invalid."),
            )

        normalized = application_id.strip().casefold()
        with self._lock:
            application = self._applications.get(normalized)
            if application is None:
                return ComputerControlResult(
                    False,
                    "authorize_application",
                    error=ComputerControlError(
                        "unknown_application",
                        "Application is not in the configured allowlist.",
                    ),
                )
            if not application["enabled"]:
                return ComputerControlResult(
                    False,
                    "authorize_application",
                    error=ComputerControlError("application_disabled", "Application is disabled."),
                )
            return ComputerControlResult(
                True,
                "authorize_application",
                data={"application_id": application["application_id"], "authorized": True},
            )

    def set_enabled(self, application_id: str, enabled: bool) -> ComputerControlResult:
        if not isinstance(enabled, bool):
            return ComputerControlResult(
                False,
                "set_application_enabled",
                error=ComputerControlError("invalid_enabled_state", "Enabled state must be a boolean."),
            )
        if not self._valid_application_id(application_id):
            return ComputerControlResult(
                False,
                "set_application_enabled",
                error=ComputerControlError("invalid_application_id", "Application identifier is invalid."),
            )
        normalized = application_id.strip().casefold()
        with self._lock:
            application = self._applications.get(normalized)
            if application is None:
                return ComputerControlResult(
                    False,
                    "set_application_enabled",
                    error=ComputerControlError(
                        "unknown_application",
                        "Only configured applications can be enabled or disabled.",
                    ),
                )
            application["enabled"] = enabled
            return ComputerControlResult(
                True,
                "set_application_enabled",
                data={"application_id": application["application_id"], "enabled": enabled},
            )

    def get_status(self) -> Dict[str, bool]:
        with self._lock:
            return {
                application["application_id"]: application["enabled"]
                for application in self._applications.values()
            }


class ComputerControlProvider(ABC):
    """Provider contract for computer I/O; implementations must report outcomes explicitly."""

    def __init__(self, name: str, *, max_text_length: int) -> None:
        if not name or not name.strip():
            raise ValueError("Provider name cannot be empty.")
        if isinstance(max_text_length, bool) or not isinstance(max_text_length, int) or max_text_length < 1:
            raise ValueError("Maximum text length must be a positive integer.")
        self.name = name
        self.max_text_length = max_text_length

    @abstractmethod
    def get_screen_dimensions(self) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def get_active_window(self) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def list_windows(self) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def move_mouse(
        self,
        x: int,
        y: int,
        *,
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def click(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        *,
        button: str = "left",
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def double_click(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        *,
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def right_click(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        *,
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def scroll(
        self,
        amount: int,
        *,
        x: Optional[int] = None,
        y: Optional[int] = None,
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def type_text(self, text: str, *, application_id: Optional[str] = None) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def press_key(self, key: str, *, application_id: Optional[str] = None) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def press_shortcut(
        self,
        keys: Sequence[str],
        *,
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def read_clipboard_text(self) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def write_clipboard_text(self, text: str) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def capture_screenshot(self) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def focus_window(self, window_id: str) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def minimize_window(self, window_id: str) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def maximize_window(self, window_id: str) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def restore_window(self, window_id: str) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def close_window(self, window_id: str) -> ComputerControlResult:
        raise NotImplementedError

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        raise NotImplementedError

    def inspect_state(self) -> ComputerControlResult:
        return self._result(
            "inspect_state",
            error_code="unsupported_operation",
            error_message=f"State inspection is not supported by provider {self.name!r}.",
        )

    def validate_screenshot_capture(self) -> ComputerControlResult:
        return self._result(
            "validate_screenshot_capture",
            error_code="unsupported_operation",
            error_message=f"Screenshot capture is not supported by provider {self.name!r}.",
        )

    def _result(
        self,
        operation: str,
        *,
        data: Any = None,
        error_code: Optional[str] = None,
        error_message: str = "",
    ) -> ComputerControlResult:
        error = ComputerControlError(error_code, error_message) if error_code else None
        return ComputerControlResult(
            success=error is None,
            operation=operation,
            data=data,
            error=error,
        )


class MockComputerControlProvider(ComputerControlProvider):
    """In-memory provider for deterministic tests; never accesses operating-system devices."""

    _INPUT_OPERATIONS = {
        "move_mouse",
        "click",
        "double_click",
        "right_click",
        "scroll",
        "type_text",
        "press_key",
        "press_shortcut",
    }
    _STATE_CAPABILITIES = [
        "simulated_mouse_movement",
        "simulated_mouse_clicks",
        "simulated_vertical_scrolling",
        "simulated_text_typing",
        "approved_key_presses",
        "allowlisted_shortcuts",
        "read_only_mock_state_inspection",
    ]
    _MODIFIERS = {"alt", "ctrl", "shift", "win"}
    _VALID_KEYS = {
        "alt", "backspace", "ctrl", "delete", "down", "end", "enter", "esc",
        "home", "insert", "left", "pagedown", "pageup", "right", "shift",
        "space", "tab", "up", "win",
    }
    _ALLOWED_SHORTCUTS = {
        frozenset(("ctrl", "a")),
        frozenset(("ctrl", "c")),
        frozenset(("ctrl", "f")),
        frozenset(("ctrl", "s")),
        frozenset(("ctrl", "v")),
        frozenset(("ctrl", "x")),
        frozenset(("ctrl", "y")),
        frozenset(("ctrl", "z")),
        frozenset(("ctrl", "shift", "s")),
    }

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        max_text_length: Optional[int] = None,
        screen_width: int = 1920,
        screen_height: int = 1080,
        name: str = "mock",
        available: bool = True,
        require_task_executor: bool = False,
    ) -> None:
        settings = settings or get_settings()
        text_limit = max_text_length if max_text_length is not None else settings.computer_text_max_length
        super().__init__(name, max_text_length=text_limit)
        if (
            isinstance(settings.computer_control_max_scroll_amount, bool)
            or not isinstance(settings.computer_control_max_scroll_amount, int)
            or settings.computer_control_max_scroll_amount < 1
        ):
            raise ValueError("Maximum scroll amount must be a positive integer.")
        self.settings = settings
        if not isinstance(require_task_executor, bool):
            raise ValueError("TaskExecutor invocation requirement must be a boolean.")
        self.require_task_executor = require_task_executor
        self.mouse_enabled = settings.computer_control_mouse_enabled is True
        self.typing_enabled = settings.computer_control_typing_enabled is True
        self.max_scroll_amount = settings.computer_control_max_scroll_amount
        self.application_authorization = MockApplicationAuthorization(
            settings.computer_control_allowed_applications
        )
        if (
            isinstance(screen_width, bool)
            or isinstance(screen_height, bool)
            or not isinstance(screen_width, int)
            or not isinstance(screen_height, int)
            or screen_width < 1
            or screen_height < 1
        ):
            raise ValueError("Screen dimensions must be positive integers.")
        self._dimensions = ScreenDimensions(screen_width, screen_height)
        self.available = available
        self._windows: Dict[str, ApplicationWindow] = {
            "window-1": ApplicationWindow("window-1", "JARVIS Test Window", "mock-app", focused=True),
            "window-2": ApplicationWindow("window-2", "Secondary Test Window", "mock-app-2"),
        }
        self._active_window_id: Optional[str] = "window-1"
        self._mouse_position = (0, 0)
        self._clipboard_text = ""
        self.actions: List[Dict[str, Any]] = []
        self._input_lock = RLock()
        self._emergency_stop_active = False

    def _outcome(self, operation: str, data: Any = None) -> ComputerControlResult:
        if not self.available:
            return self._result(
                operation,
                error_code="provider_unavailable",
                error_message=f"Computer-control provider {self.name!r} is unavailable.",
            )
        self.actions.append({"operation": operation, "data": data})
        return self._result(operation, data=data)

    def _validate_coordinates(self, x: int, y: int, operation: str) -> Optional[ComputerControlResult]:
        if (
            isinstance(x, bool)
            or isinstance(y, bool)
            or not isinstance(x, int)
            or not isinstance(y, int)
        ):
            return self._result(operation, error_code="invalid_coordinates", error_message="Coordinates must be integers.")
        if not (0 <= x < self._dimensions.width and 0 <= y < self._dimensions.height):
            return self._result(
                operation,
                error_code="invalid_coordinates",
                error_message="Coordinates must fall within the screen dimensions.",
            )
        return None

    def _validate_text(self, text: str, operation: str) -> Optional[ComputerControlResult]:
        if not isinstance(text, str):
            return self._result(operation, error_code="invalid_text", error_message="Text must be a string.")
        if len(text) > self.max_text_length:
            return self._result(
                operation,
                error_code="text_too_long",
                error_message=f"Text exceeds the configured limit of {self.max_text_length} characters.",
            )
        return None

    @classmethod
    def _valid_key(cls, key: Any) -> bool:
        return normalize_key(key) is not None

    def _emergency_stop_error(self, operation: str) -> Optional[ComputerControlResult]:
        with self._input_lock:
            if self._emergency_stop_active:
                return self._result(
                    operation,
                    error_code="emergency_stop_active",
                    error_message="Mock input operations are stopped until explicitly reset.",
                )
        return None

    def simulated_mouse_position(self) -> tuple[int, int]:
        with self._input_lock:
            return self._mouse_position

    def inspect_state(self, *, recent_action_limit: int = 5) -> ComputerControlResult:
        if (
            isinstance(recent_action_limit, bool)
            or not isinstance(recent_action_limit, int)
            or recent_action_limit < 0
        ):
            return self._result(
                "inspect_state",
                error_code="invalid_action_limit",
                error_message="Recent action limit must be a non-negative integer.",
            )

        with self._input_lock:
            data: Dict[str, Any] = {
                "source": "mock",
                "available": self.available,
                "provider": self.name,
                "simulated": True,
                "computer_control_enabled": self.settings.computer_control_enabled is True,
                "mouse_control_enabled": self.mouse_enabled,
                "typing_enabled": self.typing_enabled,
                "emergency_stop_active": self._emergency_stop_active,
                "supported_mock_capabilities": list(self._STATE_CAPABILITIES),
                "pointer_coordinates": list(self._mouse_position) if self.available else None,
                "active_mock_application": None,
                "active_mock_window_id": None,
                "last_authorized_application_id": None,
                "last_authorized_application_enabled": None,
                "recent_actions": None,
            }

            if self.available:
                active_window = self._windows.get(self._active_window_id or "")
                if active_window is not None:
                    data["active_mock_application"] = active_window.application
                    data["active_mock_window_id"] = active_window.window_id

                for action in reversed(self.actions):
                    if not isinstance(action, dict):
                        continue
                    operation = action.get("operation")
                    action_data = action.get("data")
                    if (
                        not isinstance(operation, str)
                        or operation not in self._INPUT_OPERATIONS
                        or not isinstance(action_data, dict)
                    ):
                        continue
                    application_id = action_data.get("application_id")
                    if isinstance(application_id, str):
                        data["last_authorized_application_id"] = application_id
                        authorization = self.application_authorization.authorize(application_id)
                        data["last_authorized_application_enabled"] = authorization.success
                    break

                summaries = []
                safe_fields = {
                    "move_mouse": ("x", "y"),
                    "click": ("button", "x", "y"),
                    "double_click": ("x", "y"),
                    "right_click": ("x", "y"),
                    "scroll": ("amount", "x", "y"),
                }
                for action in self.actions:
                    if not isinstance(action, dict):
                        continue
                    operation = action.get("operation")
                    if not isinstance(operation, str) or operation not in self._INPUT_OPERATIONS:
                        continue
                    summary: Dict[str, Any] = {
                        "operation": operation,
                        "simulated": True,
                    }
                    action_data = action.get("data")
                    if isinstance(action_data, dict):
                        for field_name in safe_fields.get(operation, ()):
                            value = action_data.get(field_name)
                            if isinstance(value, (str, int)) and not isinstance(value, bool):
                                summary[field_name] = value
                    summaries.append(summary)
                data["recent_actions"] = summaries[-recent_action_limit:] if recent_action_limit else []

            return self._result("inspect_state", data=data)

    def validate_simulated_input(
        self,
        operation: str,
        application_id: Optional[str],
        *,
        feature: str,
        arguments: Dict[str, Any],
    ) -> ComputerControlResult:
        """Validate a proposed mock action without recording or performing it."""
        with self._input_lock:
            if self._emergency_stop_active:
                return self._result(
                    operation,
                    error_code="emergency_stop_active",
                    error_message="Mock input operations are stopped until explicitly reset.",
                )
            if not self.available:
                return self._result(
                    operation,
                    error_code="provider_unavailable",
                    error_message=f"Computer-control provider {self.name!r} is unavailable.",
                )
            if self.settings.computer_control_enabled is not True:
                return self._result(
                    operation,
                    error_code="computer_control_disabled",
                    error_message="Computer control is disabled by configuration.",
                )
            if feature == "mouse" and not self.mouse_enabled:
                return self._result(
                    operation,
                    error_code="mouse_control_disabled",
                    error_message="Mock mouse control is disabled by configuration.",
                )
            if feature == "typing" and not self.typing_enabled:
                return self._result(
                    operation,
                    error_code="typing_disabled",
                    error_message="Mock keyboard control is disabled by configuration.",
                )

            if operation in {"move_mouse", "click", "double_click", "right_click"}:
                if operation == "move_mouse" or "x" in arguments or "y" in arguments:
                    error = self._validate_coordinates(arguments.get("x"), arguments.get("y"), operation)
                    if error:
                        return error
            elif operation == "scroll":
                amount = arguments.get("amount")
                if isinstance(amount, bool) or not isinstance(amount, int) or amount == 0:
                    return self._result(
                        operation,
                        error_code="invalid_scroll",
                        error_message="Scroll amount must be a non-zero integer.",
                    )
                if abs(amount) > self.max_scroll_amount:
                    return self._result(
                        operation,
                        error_code="invalid_scroll",
                        error_message=f"Scroll amount exceeds the configured limit of {self.max_scroll_amount}.",
                    )
            elif operation == "type_text":
                error = self._validate_text(arguments.get("text"), operation)
                if error:
                    return error
                if not arguments["text"]:
                    return self._result(
                        operation,
                        error_code="invalid_text",
                        error_message="Text cannot be empty.",
                    )
            elif operation == "press_key":
                key = arguments.get("key")
                if not self._valid_key(key) or key.strip().casefold() in self._MODIFIERS:
                    return self._result(
                        operation,
                        error_code="invalid_key",
                        error_message="Key is empty or invalid.",
                    )
            elif operation == "press_shortcut":
                keys = arguments.get("keys")
                normalized = normalize_shortcut(keys)
                if normalized is None:
                    return self._result(
                        operation,
                        error_code="invalid_key_combination",
                        error_message="Key combination is invalid.",
                    )
                if frozenset(normalized) not in self._ALLOWED_SHORTCUTS:
                    return self._result(
                        operation,
                        error_code="shortcut_not_allowed",
                        error_message="Shortcut is not in the mock provider allowlist.",
                    )

            authorization = self.application_authorization.authorize(application_id)
            if not authorization.success:
                error = authorization.error
                return self._result(
                    operation,
                    error_code=error.code if error else "authorization_failed",
                    error_message=error.message if error else "Application authorization failed.",
                )
            return self._result(
                operation,
                data={
                    "simulated": True,
                    "application_id": authorization.data["application_id"],
                },
            )

    def _simulate_input(
        self,
        operation: str,
        application_id: Optional[str],
        *,
        feature: str,
        details: Optional[Dict[str, Any]] = None,
        on_success: Optional[Callable[[], None]] = None,
    ) -> ComputerControlResult:
        with self._input_lock:
            if self._emergency_stop_active:
                return self._result(
                    operation,
                    error_code="emergency_stop_active",
                    error_message="Mock input operations are stopped until explicitly reset.",
                )
            if self.require_task_executor and not is_task_executor_invocation():
                return self._result(
                    operation,
                    error_code="task_executor_required",
                    error_message="This provider accepts input only from TaskExecutor tools.",
                )
            if not self.available:
                return self._outcome(operation)
            if self.settings.computer_control_enabled is not True:
                return self._result(
                    operation,
                    error_code="computer_control_disabled",
                    error_message="Computer control is disabled by configuration.",
                )
            if feature == "mouse" and not self.mouse_enabled:
                return self._result(
                    operation,
                    error_code="mouse_control_disabled",
                    error_message="Mock mouse control is disabled by configuration.",
                )
            if feature == "typing" and not self.typing_enabled:
                return self._result(
                    operation,
                    error_code="typing_disabled",
                    error_message="Mock keyboard control is disabled by configuration.",
                )
            authorization = self.application_authorization.authorize(application_id)
            if not authorization.success:
                error = authorization.error
                return self._result(
                    operation,
                    error_code=error.code if error else "authorization_failed",
                    error_message=error.message if error else "Application authorization failed.",
                )
            data: Dict[str, Any] = {
                "simulated": True,
                "application_id": authorization.data["application_id"],
            }
            if details:
                action_details = dict(details)
                if action_details.pop("use_current_position", False):
                    action_details.update({"x": self._mouse_position[0], "y": self._mouse_position[1]})
                data.update(action_details)
            result = self._outcome(operation, data)
            if result.success and on_success is not None:
                on_success()
            return result

    def activate_emergency_stop(self) -> ComputerControlResult:
        with self._input_lock:
            self._emergency_stop_active = True
            return self._result("activate_emergency_stop", data={"active": True})

    def reset_emergency_stop(self) -> ComputerControlResult:
        with self._input_lock:
            self._emergency_stop_active = False
            return self._result("reset_emergency_stop", data={"active": False})

    @property
    def emergency_stop_active(self) -> bool:
        with self._input_lock:
            return self._emergency_stop_active

    def authorize_application(self, application_id: Optional[str]) -> ComputerControlResult:
        return self.application_authorization.authorize(application_id)

    def set_application_enabled(self, application_id: str, enabled: bool) -> ComputerControlResult:
        return self.application_authorization.set_enabled(application_id, enabled)

    def _get_window(self, window_id: str, operation: str) -> tuple[Optional[ApplicationWindow], Optional[ComputerControlResult]]:
        if not isinstance(window_id, str) or not window_id.strip() or window_id not in self._windows:
            return None, self._result(
                operation,
                error_code="invalid_window_id",
                error_message="Window identifier is invalid or unavailable.",
            )
        return self._windows[window_id], None

    def _manage_window(self, window_id: str, operation: str) -> ComputerControlResult:
        window, error = self._get_window(window_id, operation)
        if error is not None:
            return error
        if not self.available:
            return self._outcome(operation)
        if operation == "focus_window":
            for item in self._windows.values():
                item.focused = item.window_id == window_id
                if item.focused:
                    item.minimized = False
            self._active_window_id = window_id
        elif operation == "minimize_window":
            window.minimized = True
            window.focused = False
            if self._active_window_id == window_id:
                self._active_window_id = None
        elif operation == "maximize_window":
            window.minimized = False
            window.maximized = True
        elif operation == "restore_window":
            window.minimized = False
            window.maximized = False
        elif operation == "close_window":
            del self._windows[window_id]
            if self._active_window_id == window_id:
                self._active_window_id = None
        return self._outcome(operation, {"window_id": window_id})

    def get_screen_dimensions(self) -> ComputerControlResult:
        if not self.available:
            return self._outcome("get_screen_dimensions")
        return self._outcome("get_screen_dimensions", self._dimensions)

    def get_active_window(self) -> ComputerControlResult:
        if not self.available:
            return self._outcome("get_active_window")
        window = self._windows.get(self._active_window_id or "")
        return self._outcome("get_active_window", window)

    def list_windows(self) -> ComputerControlResult:
        if not self.available:
            return self._outcome("list_windows")
        return self._outcome("list_windows", list(self._windows.values()))

    def move_mouse(
        self,
        x: int,
        y: int,
        *,
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        stopped = self._emergency_stop_error("move_mouse")
        if stopped:
            return stopped
        error = self._validate_coordinates(x, y, "move_mouse")
        if error:
            return error
        result = self._simulate_input(
            "move_mouse",
            application_id,
            feature="mouse",
            details={"x": x, "y": y},
            on_success=lambda: setattr(self, "_mouse_position", (x, y)),
        )
        return result

    def _validate_optional_coordinates(
        self,
        x: Optional[int],
        y: Optional[int],
        operation: str,
    ) -> Optional[ComputerControlResult]:
        if x is None and y is None:
            return None
        if x is None or y is None:
            return self._result(
                operation,
                error_code="invalid_coordinates",
                error_message="Both coordinates must be supplied together, or omitted together.",
            )
        return self._validate_coordinates(x, y, operation)

    def click(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        *,
        button: str = "left",
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        stopped = self._emergency_stop_error("click")
        if stopped:
            return stopped
        error = self._validate_optional_coordinates(x, y, "click")
        if error:
            return error
        if not isinstance(button, str) or button != "left":
            return self._result("click", error_code="invalid_button", error_message="Mouse button is invalid.")
        details: Dict[str, Any] = {"button": button}
        if x is None and y is None:
            details["use_current_position"] = True
        else:
            details.update({"x": x, "y": y})
        return self._simulate_input(
            "click",
            application_id,
            feature="mouse",
            details=details,
        )

    def double_click(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        *,
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        stopped = self._emergency_stop_error("double_click")
        if stopped:
            return stopped
        error = self._validate_optional_coordinates(x, y, "double_click")
        if error:
            return error
        details: Dict[str, Any] = {"use_current_position": True}
        if x is not None and y is not None:
            details = {"x": x, "y": y}
        return self._simulate_input(
            "double_click",
            application_id,
            feature="mouse",
            details=details,
        )

    def right_click(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        *,
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        stopped = self._emergency_stop_error("right_click")
        if stopped:
            return stopped
        error = self._validate_optional_coordinates(x, y, "right_click")
        if error:
            return error
        details: Dict[str, Any] = {"use_current_position": True}
        if x is not None and y is not None:
            details = {"x": x, "y": y}
        return self._simulate_input(
            "right_click",
            application_id,
            feature="mouse",
            details=details,
        )

    def scroll(
        self,
        amount: int,
        *,
        x: Optional[int] = None,
        y: Optional[int] = None,
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        stopped = self._emergency_stop_error("scroll")
        if stopped:
            return stopped
        if isinstance(amount, bool) or not isinstance(amount, int) or amount == 0:
            return self._result("scroll", error_code="invalid_scroll", error_message="Scroll amount must be a non-zero integer.")
        if abs(amount) > self.max_scroll_amount:
            return self._result(
                "scroll",
                error_code="invalid_scroll",
                error_message=f"Scroll amount exceeds the configured limit of {self.max_scroll_amount}.",
            )
        if (x is None) != (y is None):
            return self._result("scroll", error_code="invalid_coordinates", error_message="Both coordinates must be supplied together.")
        if x is not None and y is not None:
            error = self._validate_coordinates(x, y, "scroll")
            if error:
                return error
        return self._simulate_input(
            "scroll",
            application_id,
            feature="mouse",
            details={"amount": amount, "x": x, "y": y},
        )

    def type_text(self, text: str, *, application_id: Optional[str] = None) -> ComputerControlResult:
        stopped = self._emergency_stop_error("type_text")
        if stopped:
            return stopped
        error = self._validate_text(text, "type_text")
        if error:
            return error
        if not text:
            return self._result("type_text", error_code="invalid_text", error_message="Text cannot be empty.")
        return self._simulate_input(
            "type_text",
            application_id,
            feature="typing",
            details={"text_length": len(text)},
        )

    def press_key(self, key: str, *, application_id: Optional[str] = None) -> ComputerControlResult:
        stopped = self._emergency_stop_error("press_key")
        if stopped:
            return stopped
        if not self._valid_key(key) or key.strip().casefold() in self._MODIFIERS:
            return self._result("press_key", error_code="invalid_key", error_message="Key is empty or invalid.")
        return self._simulate_input("press_key", application_id, feature="typing")

    def press_shortcut(
        self,
        keys: Sequence[str],
        *,
        application_id: Optional[str] = None,
    ) -> ComputerControlResult:
        stopped = self._emergency_stop_error("press_shortcut")
        if stopped:
            return stopped
        if isinstance(keys, (str, bytes)) or not isinstance(keys, Sequence) or not keys:
            return self._result("press_shortcut", error_code="invalid_key_combination", error_message="A non-empty key sequence is required.")
        if any(not self._valid_key(key) for key in keys):
            return self._result("press_shortcut", error_code="invalid_key_combination", error_message="Key combination contains an empty or invalid key.")
        normalized = normalize_shortcut(keys)
        if normalized is None:
            return self._result("press_shortcut", error_code="invalid_key_combination", error_message="Key combination cannot contain duplicate keys.")
        if frozenset(normalized) not in self._ALLOWED_SHORTCUTS:
            return self._result(
                "press_shortcut",
                error_code="shortcut_not_allowed",
                error_message="Shortcut is not in the mock provider allowlist.",
            )
        return self._simulate_input("press_shortcut", application_id, feature="typing")

    def read_clipboard_text(self) -> ComputerControlResult:
        return self._outcome("read_clipboard_text", self._clipboard_text)

    def write_clipboard_text(self, text: str) -> ComputerControlResult:
        error = self._validate_text(text, "write_clipboard_text")
        if error:
            return error
        if not self.available:
            return self._outcome("write_clipboard_text")
        self._clipboard_text = text
        return self._outcome("write_clipboard_text", {"length": len(text)})

    def capture_screenshot(self) -> ComputerControlResult:
        if not self.available:
            return self._outcome("capture_screenshot")
        screenshot = Screenshot(
            width=self._dimensions.width,
            height=self._dimensions.height,
            captured_at=datetime.now(timezone.utc),
            image_data=None,
            is_mock=True,
        )
        return self._outcome("capture_screenshot", screenshot)

    def focus_window(self, window_id: str) -> ComputerControlResult:
        return self._manage_window(window_id, "focus_window")

    def minimize_window(self, window_id: str) -> ComputerControlResult:
        return self._manage_window(window_id, "minimize_window")

    def maximize_window(self, window_id: str) -> ComputerControlResult:
        return self._manage_window(window_id, "maximize_window")

    def restore_window(self, window_id: str) -> ComputerControlResult:
        return self._manage_window(window_id, "restore_window")

    def close_window(self, window_id: str) -> ComputerControlResult:
        return self._manage_window(window_id, "close_window")

    def get_status(self) -> Dict[str, Any]:
        with self._input_lock:
            emergency_stop_active = self._emergency_stop_active
        return {
            "provider": self.name,
            "installed": True,
            "available": self.available,
            "configuration_valid": True,
            "details": {
                "mock": True,
                "operating_system_access": False,
                "text_max_length": self.max_text_length,
                "computer_control_enabled": self.settings.computer_control_enabled is True,
                "mouse_enabled": self.mouse_enabled,
                "typing_enabled": self.typing_enabled,
                "max_scroll_amount": self.max_scroll_amount,
                "approved_applications": self.application_authorization.get_status(),
                "emergency_stop_active": emergency_stop_active,
                "task_executor_required": self.require_task_executor,
            },
        }


class UnavailableComputerControlProvider(MockComputerControlProvider):
    def __init__(self, name: str, reason: str, *, max_text_length: Optional[int] = None) -> None:
        super().__init__(name=name, max_text_length=max_text_length, available=False)
        self.reason = reason

    def get_status(self) -> Dict[str, Any]:
        status = super().get_status()
        status.update(
            {
                "installed": False,
                "configuration_valid": False,
                "details": {**status["details"], "reason": self.reason},
            }
        )
        return status

    def inspect_state(self) -> ComputerControlResult:
        return self._result(
            "inspect_state",
            data={
                "source": "unavailable",
                "provider": self.name,
                "available": False,
                "reason": self.reason,
                "simulated": None,
                "pointer_coordinates": None,
                "active_mock_application": None,
                "last_authorized_application_id": None,
                "computer_control_enabled": None,
                "mouse_control_enabled": None,
                "typing_enabled": None,
                "emergency_stop_active": None,
                "supported_mock_capabilities": None,
                "recent_actions": None,
            },
        )


class ComputerControlProviderRegistry:
    def __init__(self, providers: Optional[Sequence[ComputerControlProvider]] = None) -> None:
        self._providers: Dict[str, ComputerControlProvider] = {}
        for provider in providers or ():
            self.register(provider)

    def register(self, provider: ComputerControlProvider) -> ComputerControlProvider:
        existing = self._providers.get(provider.name)
        if existing is not None and existing is not provider:
            raise ValueError(f"Computer-control provider {provider.name!r} is already registered.")
        self._providers[provider.name] = provider
        return provider

    def get(self, name: str) -> ComputerControlProvider:
        provider = self._providers.get(name)
        if provider is not None:
            return provider
        return UnavailableComputerControlProvider(
            name or "unknown",
            f"Computer-control provider {name!r} is not registered.",
        )

    def list_providers(self) -> List[str]:
        return sorted(self._providers)

    def get_status(self) -> Dict[str, Dict[str, Any]]:
        return {name: provider.get_status() for name, provider in self._providers.items()}
