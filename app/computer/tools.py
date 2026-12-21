from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

from app.core.permissions import PermissionLevel
from app.core.tooling import (
    BaseTool,
    ToolRegistry,
    ToolResult,
)
from app.tool_execution_context import is_task_executor_invocation

from .models import ComputerControlResult
from .providers import ComputerControlProvider, MockComputerControlProvider


class _MockComputerControlTool(BaseTool):
    permission_level = PermissionLevel.HIGH_RISK

    def __init__(
        self,
        provider: MockComputerControlProvider,
        name: str,
        description: str,
    ) -> None:
        super().__init__(name, description)
        self.provider = provider

    def _invalid_arguments(self) -> ToolResult:
        return ToolResult(
            success=False,
            message=f"Arguments for {self.name!r} are invalid.",
            data={"simulated": True, "tool": self.name},
            error="INVALID_ARGUMENTS",
        )

    def _executor_required(self) -> Optional[ToolResult]:
        if is_task_executor_invocation():
            return None
        return ToolResult(
            success=False,
            message="Computer-control tools must be invoked through TaskExecutor.",
            data={"simulated": True, "tool": self.name},
            error="TASK_EXECUTOR_REQUIRED",
        )

    @staticmethod
    def _has_exact_arguments(arguments: Dict[str, Any], expected: Iterable[str]) -> bool:
        return set(arguments) == set(expected)

    @staticmethod
    def _is_application_id(value: Any) -> bool:
        return isinstance(value, str)

    @staticmethod
    def _result(result: ComputerControlResult) -> ToolResult:
        return ToolResult(
            success=result.success,
            message=(
                f"Simulated {result.operation} completed."
                if result.success
                else result.error.message if result.error else f"Simulated {result.operation} failed."
            ),
            data={"simulated": True, "computer_control_result": result.to_dict()},
            error=result.error.code if result.error else None,
        )

    @staticmethod
    def _application_label(arguments: Dict[str, Any]) -> str:
        return arguments["application_id"]

    @staticmethod
    def _display_key(key: str) -> str:
        names = {
            "alt": "Alt",
            "backspace": "Backspace",
            "ctrl": "Ctrl",
            "delete": "Delete",
            "down": "Down",
            "end": "End",
            "enter": "Enter",
            "esc": "Esc",
            "home": "Home",
            "insert": "Insert",
            "left": "Left",
            "pagedown": "PageDown",
            "pageup": "PageUp",
            "right": "Right",
            "shift": "Shift",
            "space": "Space",
            "tab": "Tab",
            "up": "Up",
            "win": "Win",
        }
        return names.get(key.casefold(), key.upper() if len(key) == 1 else key)

    def _validate_preview(self, operation: str, feature: str, arguments: Dict[str, Any]) -> None:
        result = self.provider.validate_simulated_input(
            operation,
            arguments.get("application_id"),
            feature=feature,
            arguments=arguments,
        )
        if not result.success:
            message = result.error.message if result.error else "Computer action validation failed."
            raise ValueError(message)


class MockMouseMoveTool(_MockComputerControlTool):
    parameters = {"application_id": "string", "x": "integer", "y": "integer"}

    def __init__(self, provider: MockComputerControlProvider) -> None:
        super().__init__(provider, "computer_mouse_move", "Simulate moving the mouse.")

    def validate(self, arguments: Dict[str, Any]) -> bool:
        return (
            self._has_exact_arguments(arguments, self.parameters)
            and self._is_application_id(arguments.get("application_id"))
            and isinstance(arguments.get("x"), int)
            and not isinstance(arguments.get("x"), bool)
            and isinstance(arguments.get("y"), int)
            and not isinstance(arguments.get("y"), bool)
        )

    def confirmation_preview(self, arguments: Dict[str, Any]) -> str:
        if not self.validate(arguments):
            raise ValueError("Cannot preview invalid mouse movement arguments.")
        self._validate_preview("move_mouse", "mouse", arguments)
        return (
            "JARVIS is requesting permission to move the mouse to coordinates "
            f"({arguments['x']}, {arguments['y']}) in application "
            f"{self._application_label(arguments)}. Do you approve?"
        )

    def execute(self, **kwargs: Any) -> ToolResult:
        executor_error = self._executor_required()
        if executor_error is not None:
            return executor_error
        if not self.validate(kwargs):
            return self._invalid_arguments()
        return self._result(
            self.provider.move_mouse(
                kwargs["x"],
                kwargs["y"],
                application_id=kwargs["application_id"],
            )
        )


class MockMouseClickTool(_MockComputerControlTool):
    parameters = {
        "application_id": "string",
        "click_type": "left|double|right",
        "x": "integer (optional with y)",
        "y": "integer (optional with x)",
    }

    def __init__(self, provider: MockComputerControlProvider) -> None:
        super().__init__(provider, "computer_mouse_click", "Simulate a mouse click.")

    def validate(self, arguments: Dict[str, Any]) -> bool:
        click_type = arguments.get("click_type")
        expected = {"application_id", "click_type"}
        has_x, has_y = "x" in arguments, "y" in arguments
        if has_x != has_y:
            return False
        if has_x:
            expected.update({"x", "y"})
        return (
            self._has_exact_arguments(arguments, expected)
            and self._is_application_id(arguments.get("application_id"))
            and isinstance(click_type, str)
            and click_type in {"left", "double", "right"}
            and (
                not has_x
                or (
                    isinstance(arguments.get("x"), int)
                    and not isinstance(arguments.get("x"), bool)
                    and isinstance(arguments.get("y"), int)
                    and not isinstance(arguments.get("y"), bool)
                )
            )
        )

    def bind_confirmation_arguments(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if "x" in arguments:
            return dict(arguments)
        x, y = self.provider.simulated_mouse_position()
        return {**arguments, "x": x, "y": y}

    def confirmation_preview(self, arguments: Dict[str, Any]) -> str:
        if not self.validate(arguments):
            raise ValueError("Cannot preview invalid mouse click arguments.")
        click_type = arguments["click_type"]
        operation = {"left": "click", "right": "right_click", "double": "double_click"}[click_type]
        self._validate_preview(operation, "mouse", arguments)
        action = {
            "left": "left-click",
            "right": "right-click",
            "double": "double-click",
        }[click_type]
        if "x" in arguments:
            target = f"coordinates ({arguments['x']}, {arguments['y']})"
        else:
            x, y = self.provider.simulated_mouse_position()
            target = f"the current simulated pointer coordinates ({x}, {y})"
        return (
            f"JARVIS is requesting permission to {action} at {target} in application "
            f"{self._application_label(arguments)}. Do you approve?"
        )

    def execute(self, **kwargs: Any) -> ToolResult:
        executor_error = self._executor_required()
        if executor_error is not None:
            return executor_error
        if not self.validate(kwargs):
            return self._invalid_arguments()
        click_type = kwargs["click_type"]
        coordinates = (kwargs["x"], kwargs["y"]) if "x" in kwargs else (None, None)
        if click_type == "left":
            result = self.provider.click(
                *coordinates,
                application_id=kwargs["application_id"],
            )
        elif click_type == "double":
            result = self.provider.double_click(
                *coordinates,
                application_id=kwargs["application_id"],
            )
        else:
            result = self.provider.right_click(
                *coordinates,
                application_id=kwargs["application_id"],
            )
        return self._result(result)


class MockVerticalScrollTool(_MockComputerControlTool):
    parameters = {"application_id": "string", "amount": "integer"}

    def __init__(self, provider: MockComputerControlProvider) -> None:
        super().__init__(provider, "computer_vertical_scroll", "Simulate vertical scrolling.")

    def validate(self, arguments: Dict[str, Any]) -> bool:
        amount = arguments.get("amount")
        return (
            self._has_exact_arguments(arguments, self.parameters)
            and self._is_application_id(arguments.get("application_id"))
            and isinstance(amount, int)
            and not isinstance(amount, bool)
        )

    def confirmation_preview(self, arguments: Dict[str, Any]) -> str:
        if not self.validate(arguments):
            raise ValueError("Cannot preview invalid scroll arguments.")
        self._validate_preview("scroll", "mouse", arguments)
        amount = arguments["amount"]
        direction = "up" if amount > 0 else "down"
        return (
            f"JARVIS is requesting permission to scroll {direction} by "
            f"{abs(amount)} step(s) in application {self._application_label(arguments)}. "
            "Do you approve?"
        )

    def execute(self, **kwargs: Any) -> ToolResult:
        executor_error = self._executor_required()
        if executor_error is not None:
            return executor_error
        if not self.validate(kwargs):
            return self._invalid_arguments()
        return self._result(
            self.provider.scroll(
                kwargs["amount"],
                application_id=kwargs["application_id"],
            )
        )


class MockTypeTextTool(_MockComputerControlTool):
    parameters = {"application_id": "string", "text": "string"}

    def __init__(self, provider: MockComputerControlProvider) -> None:
        super().__init__(provider, "computer_type_text", "Simulate typing ordinary text.")

    def validate(self, arguments: Dict[str, Any]) -> bool:
        return (
            self._has_exact_arguments(arguments, self.parameters)
            and self._is_application_id(arguments.get("application_id"))
            and isinstance(arguments.get("text"), str)
        )

    def confirmation_preview(self, arguments: Dict[str, Any]) -> str:
        if not self.validate(arguments):
            raise ValueError("Cannot preview invalid typing arguments.")
        self._validate_preview("type_text", "typing", arguments)
        text = arguments["text"]
        return (
            f"JARVIS is requesting permission to type {text!r} in application "
            f"{self._application_label(arguments)}. Do you approve?"
        )

    def execute(self, **kwargs: Any) -> ToolResult:
        executor_error = self._executor_required()
        if executor_error is not None:
            return executor_error
        if not self.validate(kwargs):
            return self._invalid_arguments()
        return self._result(
            self.provider.type_text(
                kwargs["text"],
                application_id=kwargs["application_id"],
            )
        )


class MockKeyInputTool(_MockComputerControlTool):
    parameters = {
        "application_id": "string",
        "key": "string (individual key, or keys for an allowlisted shortcut)",
    }

    def __init__(self, provider: MockComputerControlProvider) -> None:
        super().__init__(provider, "computer_key_input", "Simulate an approved key press or shortcut.")

    def validate(self, arguments: Dict[str, Any]) -> bool:
        if not self._is_application_id(arguments.get("application_id")):
            return False
        if set(arguments) == {"application_id", "key"}:
            return isinstance(arguments["key"], str)
        if set(arguments) == {"application_id", "keys"}:
            keys = arguments["keys"]
            return isinstance(keys, list) and all(isinstance(key, str) for key in keys)
        return False

    def confirmation_preview(self, arguments: Dict[str, Any]) -> str:
        if not self.validate(arguments):
            raise ValueError("Cannot preview invalid keyboard arguments.")
        if "key" in arguments:
            self._validate_preview("press_key", "typing", arguments)
            action = f"press {self._display_key(arguments['key'])}"
        else:
            self._validate_preview("press_shortcut", "typing", arguments)
            shortcut = "+".join(self._display_key(key) for key in arguments["keys"])
            action = f"press {shortcut}"
        return (
            f"JARVIS is requesting permission to {action} in application "
            f"{self._application_label(arguments)}. Do you approve?"
        )

    def execute(self, **kwargs: Any) -> ToolResult:
        executor_error = self._executor_required()
        if executor_error is not None:
            return executor_error
        if not self.validate(kwargs):
            return self._invalid_arguments()
        if "key" in kwargs:
            result = self.provider.press_key(
                kwargs["key"],
                application_id=kwargs["application_id"],
            )
        else:
            result = self.provider.press_shortcut(
                kwargs["keys"],
                application_id=kwargs["application_id"],
            )
        return self._result(result)


class MockComputerStateInspectionTool(BaseTool):
    permission_level = PermissionLevel.READ_ONLY
    parameters: Dict[str, str] = {}
    surface_task_result_message = True

    def __init__(self, provider: ComputerControlProvider) -> None:
        super().__init__(
            "computer_state_inspection",
            "Inspect read-only simulated computer-control state.",
        )
        self.provider = provider

    def execute(self, **kwargs: Any) -> ToolResult:
        if kwargs:
            return ToolResult(
                success=False,
                message="Computer state inspection does not accept arguments.",
                error="INVALID_ARGUMENTS",
            )
        if not is_task_executor_invocation():
            return ToolResult(
                success=False,
                message="Computer state inspection must run through TaskExecutor.",
                error="TASK_EXECUTOR_REQUIRED",
            )

        result = self.provider.inspect_state()
        if not result.success:
            return ToolResult(
                success=False,
                message=result.error.message if result.error else "Computer state is unavailable.",
                data={
                    "computer_state": result.to_dict(),
                    "simulated": getattr(self.provider, "name", None) == "mock",
                },
                error=result.error.code if result.error else "STATE_INSPECTION_FAILED",
            )
        state = result.data
        message = self._format_state(state)
        return ToolResult(
            success=True,
            message=message,
            data={"computer_state": state, "simulated": state.get("simulated")},
        )

    @staticmethod
    def _format_state(state: Dict[str, Any]) -> str:
        if state.get("source") == "windows":
            return MockComputerStateInspectionTool._format_windows_state(state)
        if state.get("source") == "unavailable":
            provider = state.get("provider")
            return (
                f"Computer-state provider {provider!r} is unavailable. "
                "Desktop and simulated runtime state are unknown."
            )
        if state.get("available") is not True:
            availability = "Mock computer-control provider is unavailable."
            pointer = "Simulated pointer position: unknown."
            application = (
                "Active mock application: unknown. "
                "Most recently targeted authorized application: unknown."
            )
            actions = "Recent simulated actions: unavailable."
        else:
            availability = "Mock computer-control provider is available."
            coordinates = state.get("pointer_coordinates")
            pointer = (
                f"Simulated pointer position: ({coordinates[0]}, {coordinates[1]})."
                if isinstance(coordinates, list) and len(coordinates) == 2
                else "Simulated pointer position: unknown."
            )
            active_application = state.get("active_mock_application")
            application = (
                f"Active mock application: {active_application}."
                if isinstance(active_application, str)
                else "Active mock application: unknown."
            )
            last_authorized = state.get("last_authorized_application_id")
            if isinstance(last_authorized, str):
                authorized_now = state.get("last_authorized_application_enabled") is True
                authorization = "currently enabled" if authorized_now else "no longer enabled"
                application += (
                    f" Most recently targeted authorized application: {last_authorized} "
                    f"({authorization})."
                )
            else:
                application += " No authorized application has been targeted yet."

            recent = state.get("recent_actions")
            if isinstance(recent, list) and recent:
                actions = "Recent simulated actions: " + "; ".join(
                    MockComputerStateInspectionTool._format_action(action)
                    for action in recent
                    if isinstance(action, dict)
                ) + "."
            elif isinstance(recent, list):
                actions = "Recent simulated actions: none."
            else:
                actions = "Recent simulated actions: unknown."

        capabilities = state.get("supported_mock_capabilities")
        supported = (
            ", ".join(capabilities)
            if isinstance(capabilities, list) and all(isinstance(item, str) for item in capabilities)
            else "unknown"
        )
        return "\n".join(
            [
                availability,
                pointer,
                application,
                f"Computer control enabled: {state.get('computer_control_enabled')}.",
                f"Mouse control enabled: {state.get('mouse_control_enabled')}.",
                f"Typing enabled: {state.get('typing_enabled')}.",
                f"Emergency stop active: {state.get('emergency_stop_active')}.",
                f"Supported simulated capabilities: {supported}.",
                actions,
            ]
        )

    @staticmethod
    def _format_windows_state(state: Dict[str, Any]) -> str:
        if state.get("inspection_enabled") is not True:
            availability = "Real Windows desktop inspection is disabled by configuration."
        elif state.get("provider_available") is not True:
            reason = state.get("disabled_reason")
            availability = f"Windows desktop provider is unavailable ({reason or 'unknown reason'})."
        else:
            availability = "Real Windows desktop inspection is available."

        application = state.get("foreground_application_identity")
        display_name = state.get("foreground_application_display_name")
        executable_filename = state.get("foreground_executable_filename")
        metadata_status = state.get("foreground_metadata_status")
        process_id = state.get("foreground_process_id")
        if state.get("foreground_status") == "no_foreground_window":
            foreground = "Foreground application: none."
        elif isinstance(display_name, str):
            foreground = f"Foreground application: {display_name}."
            if isinstance(executable_filename, str):
                foreground += f" Executable: {executable_filename}."
            if isinstance(process_id, int) and not isinstance(process_id, bool):
                foreground += f" Process ID: {process_id}."
        elif isinstance(application, str):
            foreground = f"Foreground application: {application}."
            if isinstance(process_id, int) and not isinstance(process_id, bool):
                foreground += f" Process ID: {process_id}."
        else:
            foreground = "Foreground application and process ID: unknown."
        if (
            metadata_status == "unavailable"
            and isinstance(state.get("foreground_metadata_error"), str)
        ):
            foreground += (
                " Application metadata unavailable ("
                f"{state['foreground_metadata_error']})."
            )

        if state.get("window_title_disclosure_enabled") is True:
            title = state.get("foreground_window_title")
            title_line = (
                f"Foreground window title: {title}."
                if isinstance(title, str) and title
                else "Foreground window title: unknown."
            )
        else:
            title_line = "Foreground window title: hidden by configuration."

        dimensions = state.get("screen_dimensions")
        if isinstance(dimensions, dict):
            resolution = (
                f"Screen resolution: {dimensions.get('width')} x {dimensions.get('height')}."
            )
        else:
            resolution = "Screen resolution: unknown."

        visible_status = state.get("visible_windows_status")
        visible = state.get("visible_windows")
        if visible_status == "disabled":
            visible_line = "Visible-window enumeration: disabled by configuration."
        elif isinstance(visible, list):
            titles_enabled = state.get("window_title_disclosure_enabled") is True
            summaries = []
            for window in visible:
                if not isinstance(window, dict):
                    continue
                details = window.get("application_identity") or "unknown application"
                window_process_id = window.get("process_id")
                if isinstance(window_process_id, int) and not isinstance(window_process_id, bool):
                    details += f" (PID {window_process_id})"
                if titles_enabled and isinstance(window.get("title"), str) and window["title"]:
                    details += f" - {window['title']}"
                summaries.append(details)
            visible_line = (
                "Visible windows: " + "; ".join(summaries) + "."
                if summaries
                else "Visible windows: none reported."
            )
        else:
            visible_line = "Visible-window information: unknown."

        executable_path = state.get("foreground_executable_path")
        if isinstance(executable_path, str):
            executable_path_line = f"Executable path: {executable_path}."
        elif state.get("executable_path_disclosure_enabled") is True:
            executable_path_line = "Executable path: unavailable."
        else:
            executable_path_line = "Executable path: hidden by configuration."

        return "\n".join(
            [
                availability,
                f"Computer control enabled: {state.get('computer_control_enabled')}.",
                f"Windows inspection enabled: {state.get('inspection_enabled')}.",
                "Application identity resolution enabled: "
                f"{state.get('application_identity_resolution_enabled')}.",
                foreground,
                executable_path_line,
                title_line,
                resolution,
                visible_line,
                f"Window-title disclosure enabled: {state.get('window_title_disclosure_enabled')}.",
                f"Visible-window enumeration enabled: {state.get('visible_windows_enabled')}.",
                f"Maximum visible windows: {state.get('max_visible_windows')}.",
                f"Screenshot capture supported: {state.get('screenshot_capture_supported')}.",
                f"Screenshot capture enabled: {state.get('screenshot_capture_enabled')}.",
                "No screenshot was captured.",
            ]
        )

    @staticmethod
    def _format_action(action: Dict[str, Any]) -> str:
        operation = action.get("operation")
        if not isinstance(operation, str):
            return "unknown action"
        details = []
        if all(isinstance(action.get(key), int) and not isinstance(action.get(key), bool) for key in ("x", "y")):
            details.append(f"({action['x']}, {action['y']})")
        amount = action.get("amount")
        if isinstance(amount, int) and not isinstance(amount, bool):
            details.append(f"amount {amount}")
        button = action.get("button")
        if isinstance(button, str):
            details.append(f"{button} button")
        return operation + (f" {', '.join(details)}" if details else "")


def register_mock_computer_control_tools(
    registry: ToolRegistry,
    provider: MockComputerControlProvider,
    *,
    state_provider: Optional[ComputerControlProvider] = None,
) -> tuple[BaseTool, ...]:
    tools: tuple[BaseTool, ...] = (
        MockComputerStateInspectionTool(
            state_provider if state_provider is not None else provider
        ),
        MockMouseMoveTool(provider),
        MockMouseClickTool(provider),
        MockVerticalScrollTool(provider),
        MockTypeTextTool(provider),
        MockKeyInputTool(provider),
    )
    for tool in tools:
        registry.register(tool)
    return tools
