from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from app.computer.providers import MockComputerControlProvider
from app.computer.tools import register_mock_computer_control_tools
from app.config.settings import Settings
from app.core.jarvis import JarvisCore
from app.core.permissions import PermissionDecision, PermissionLevel, PermissionValidator
from app.core.tooling import ToolRegistry
from app.tasks import (
    ConfirmationPolicy,
    ExecutionPlan,
    RetryPolicy,
    TaskEngine,
    TaskExecutor,
    TaskSpecification,
    TaskStatus,
    TaskStep,
)


def enabled_settings(**overrides: Any) -> Settings:
    values = {
        "computer_control_enabled": True,
        "computer_control_mouse_enabled": True,
        "computer_control_typing_enabled": True,
        "computer_control_allowed_applications": ["editor"],
        "memory_enabled": False,
    }
    values.update(overrides)
    return Settings(**values)


def computer_plan(tool_name: str, arguments: dict[str, Any]) -> ExecutionPlan:
    step = TaskStep(
        id="step-1",
        description=f"Run the {tool_name} mock operation.",
        tool_name=tool_name,
        parameters=arguments,
    )
    specification = TaskSpecification(
        goal=f"Run {tool_name}.",
        user_request=f"Run {tool_name}.",
        steps=[step],
        confirmation_policy=ConfirmationPolicy(always_required=False),
        retry_policy=RetryPolicy(max_attempts=1),
    )
    return ExecutionPlan(
        task_id=f"task-{tool_name}",
        specification=specification,
        steps=[step],
    )


def make_engine(
    provider: MockComputerControlProvider,
    registry: ToolRegistry | None = None,
) -> tuple[TaskEngine, ToolRegistry]:
    tool_registry = registry or ToolRegistry()
    register_mock_computer_control_tools(tool_registry, provider)
    engine = TaskEngine(executor=TaskExecutor(tool_registry=tool_registry))
    return engine, tool_registry


def approve_and_resume(engine: TaskEngine, pending):
    token = pending.metadata["confirmation_token"]
    assert engine.approve_confirmation(token) is True
    return engine.resume_confirmation(token)


def test_core_registers_computer_tools_in_the_shared_registry_and_executes_a_plan() -> None:
    core = JarvisCore(settings=enabled_settings())
    provider = core._computer_control_provider
    plan = computer_plan(
        "computer_mouse_move",
        {"application_id": "editor", "x": 40, "y": 60},
    )

    assert core.task_engine.executor.tool_registry is core.tools
    assert {
        "computer_mouse_move",
        "computer_mouse_click",
        "computer_vertical_scroll",
        "computer_type_text",
        "computer_key_input",
    }.issubset(set(core.tools.list_tools()))
    assert not hasattr(core.orchestrator, "tools")
    assert not hasattr(core.orchestrator, "tool_registry")

    direct_provider_call = provider.move_mouse(40, 60, application_id="editor")
    assert direct_provider_call.error is not None
    assert direct_provider_call.error.code == "task_executor_required"
    assert provider.actions == []

    pending = core.task_engine.submit_plan(plan)
    assert pending.status == TaskStatus.CONFIRMATION_REQUIRED
    assert provider.actions == []

    result = approve_and_resume(core.task_engine, pending)

    assert result.success is True
    assert provider.actions == [
        {
            "operation": "move_mouse",
            "data": {
                "simulated": True,
                "application_id": "editor",
                "x": 40,
                "y": 60,
            },
        }
    ]
    assert provider.actions[0]["data"]["simulated"] is True


@pytest.mark.parametrize(
    ("tool_name", "arguments", "operation", "preview"),
    [
        (
            "computer_mouse_click",
            {"application_id": "editor", "click_type": "left", "x": 1, "y": 2},
            "click",
            "JARVIS is requesting permission to left-click at coordinates (1, 2) in application editor. Do you approve?",
        ),
        (
            "computer_mouse_click",
            {"application_id": "editor", "click_type": "double", "x": 1, "y": 2},
            "double_click",
            "JARVIS is requesting permission to double-click at coordinates (1, 2) in application editor. Do you approve?",
        ),
        (
            "computer_mouse_click",
            {"application_id": "editor", "click_type": "right"},
            "right_click",
            "JARVIS is requesting permission to right-click at coordinates (0, 0) in application editor. Do you approve?",
        ),
        (
            "computer_vertical_scroll",
            {"application_id": "editor", "amount": 2},
            "scroll",
            "JARVIS is requesting permission to scroll up by 2 step(s) in application editor. Do you approve?",
        ),
        (
            "computer_type_text",
            {"application_id": "editor", "text": "hello"},
            "type_text",
            "JARVIS is requesting permission to type 'hello' in application editor. Do you approve?",
        ),
        (
            "computer_key_input",
            {"application_id": "editor", "key": "enter"},
            "press_key",
            "JARVIS is requesting permission to press Enter in application editor. Do you approve?",
        ),
        (
            "computer_key_input",
            {"application_id": "editor", "keys": ["ctrl", "c"]},
            "press_shortcut",
            "JARVIS is requesting permission to press Ctrl+C in application editor. Do you approve?",
        ),
    ],
)
def test_each_tool_executes_only_after_task_confirmation(
    tool_name: str,
    arguments: dict[str, Any],
    operation: str,
    preview: str,
) -> None:
    provider = MockComputerControlProvider(settings=enabled_settings())
    engine, _ = make_engine(provider)

    pending = engine.submit_plan(computer_plan(tool_name, arguments))

    assert pending.status == TaskStatus.CONFIRMATION_REQUIRED
    assert pending.message == preview
    assert provider.actions == []
    result = approve_and_resume(engine, pending)

    assert result.success is True
    assert provider.actions[-1]["operation"] == operation
    assert provider.actions[-1]["data"]["simulated"] is True


def test_permission_denial_prevents_confirmation_and_provider_invocation() -> None:
    class DenyPermissionValidator(PermissionValidator):
        def validate(self, required_level, requested_by="system"):
            return PermissionDecision(False, PermissionLevel.BLOCKED, "Denied by policy.")

    provider = MockComputerControlProvider(settings=enabled_settings())
    registry = ToolRegistry(permission_validator=DenyPermissionValidator())
    engine, _ = make_engine(provider, registry)

    result = engine.submit_plan(
        computer_plan(
            "computer_mouse_move",
            {"application_id": "editor", "x": 1, "y": 2},
        )
    )

    assert result.status == TaskStatus.FAILED
    assert result.error == "PERMISSION_DENIED"
    assert provider.actions == []


def test_permission_is_rechecked_after_confirmation_before_provider_invocation() -> None:
    provider = MockComputerControlProvider(settings=enabled_settings())
    engine, registry = make_engine(provider)
    pending = engine.submit_plan(
        computer_plan(
            "computer_mouse_move",
            {"application_id": "editor", "x": 1, "y": 2},
        )
    )
    token = pending.metadata["confirmation_token"]
    assert engine.approve_confirmation(token) is True
    registry.get("computer_mouse_move").permission_level = PermissionLevel.BLOCKED

    result = engine.resume_confirmation(token)

    assert result.success is False
    assert result.error == "PERMISSION_DENIED"
    assert provider.actions == []


def test_missing_or_unknown_application_authorization_fails_without_input() -> None:
    provider = MockComputerControlProvider(settings=enabled_settings())
    engine, _ = make_engine(provider)

    missing = engine.submit_plan(
        computer_plan(
            "computer_type_text",
            {"application_id": "", "text": "not typed"},
        )
    )
    unknown = engine.submit_plan(
        computer_plan(
            "computer_mouse_click",
            {"application_id": "unknown", "click_type": "left", "x": 1, "y": 2},
        )
    )
    assert missing.status == TaskStatus.FAILED
    assert missing.error == "INVALID_CONFIRMATION_PREVIEW"
    assert unknown.status == TaskStatus.FAILED
    assert unknown.error == "INVALID_CONFIRMATION_PREVIEW"
    assert provider.actions == []


def test_invalid_tool_arguments_are_rejected_without_provider_action() -> None:
    provider = MockComputerControlProvider(settings=enabled_settings())
    engine, registry = make_engine(provider)
    tool = registry.get("computer_mouse_move")

    direct = tool.execute(application_id="editor", x=1, y=1)
    pending = engine.submit_plan(
        computer_plan(
            "computer_mouse_move",
            {"application_id": "editor", "x": True, "y": 1},
        )
    )

    assert direct.success is False
    assert direct.error == "TASK_EXECUTOR_REQUIRED"
    assert pending.success is False
    assert pending.status == TaskStatus.FAILED
    assert pending.error == "INVALID_CONFIRMATION_PREVIEW"
    assert provider.actions == []


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        (
            "computer_mouse_move",
            {"application_id": "editor", "x": 1920, "y": 10},
        ),
        (
            "computer_type_text",
            {"application_id": "editor", "text": "x" * 10001},
        ),
        (
            "computer_key_input",
            {"application_id": "editor", "keys": ["ctrl", "alt", "delete"]},
        ),
    ],
)
def test_unapproved_action_arguments_fail_before_preview(
    tool_name: str,
    arguments: dict[str, Any],
) -> None:
    provider = MockComputerControlProvider(settings=enabled_settings())
    engine, _ = make_engine(provider)

    result = engine.submit_plan(computer_plan(tool_name, arguments))

    assert result.status == TaskStatus.FAILED
    assert result.error == "INVALID_CONFIRMATION_PREVIEW"
    assert "confirmation_token" not in result.metadata
    assert provider.actions == []


def test_confirmation_can_be_cancelled_and_cannot_be_reused() -> None:
    provider = MockComputerControlProvider(settings=enabled_settings())
    engine, _ = make_engine(provider)

    cancelled = engine.submit_plan(
        computer_plan(
            "computer_mouse_move",
            {"application_id": "editor", "x": 1, "y": 2},
        )
    )
    cancelled_token = cancelled.metadata["confirmation_token"]
    assert engine.cancel_confirmation(cancelled_token) is True
    assert engine.resume_confirmation(cancelled_token).error == "CONFIRMATION_INVALID"
    assert provider.actions == []

    pending = engine.submit_plan(
        computer_plan(
            "computer_mouse_move",
            {"application_id": "editor", "x": 3, "y": 4},
        )
    )
    token = pending.metadata["confirmation_token"]
    assert engine.approve_confirmation(token) is True
    completed = engine.resume_confirmation(token)
    replayed = engine.resume_confirmation(token)

    assert completed.success is True
    assert replayed.error == "CONFIRMATION_INVALID"
    assert len(provider.actions) == 1


def test_expired_confirmation_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = MockComputerControlProvider(settings=enabled_settings())
    engine, _ = make_engine(provider)
    pending = engine.submit_plan(
        computer_plan(
            "computer_type_text",
            {"application_id": "editor", "text": "approved once"},
        )
    )
    token = pending.metadata["confirmation_token"]
    assert engine.approve_confirmation(token) is True
    future = datetime.now(timezone.utc) + timedelta(minutes=5)
    monkeypatch.setattr(engine.executor, "_now", lambda: future)

    result = engine.resume_confirmation(token)

    assert result.success is False
    assert result.error == "CONFIRMATION_EXPIRED"
    assert provider.actions == []


def test_changed_arguments_after_confirmation_are_rejected() -> None:
    provider = MockComputerControlProvider(settings=enabled_settings())
    engine, _ = make_engine(provider)
    plan = computer_plan(
        "computer_mouse_move",
        {"application_id": "editor", "x": 1, "y": 2},
    )
    pending = engine.submit_plan(plan)
    token = pending.metadata["confirmation_token"]
    assert engine.approve_confirmation(token) is True
    plan.steps[0].parameters["x"] = 9

    result = engine.resume_confirmation(token)

    assert result.success is False
    assert result.error == "CONFIRMATION_OPERATION_CHANGED"
    assert provider.actions == []


def test_changed_implicit_click_target_requires_new_confirmation() -> None:
    provider = MockComputerControlProvider(settings=enabled_settings())
    engine, _ = make_engine(provider)
    pending = engine.submit_plan(
        computer_plan(
            "computer_mouse_click",
            {"application_id": "editor", "click_type": "left"},
        )
    )
    assert "coordinates (0, 0)" in pending.message
    provider.move_mouse(9, 10, application_id="editor")
    token = pending.metadata["confirmation_token"]
    assert engine.approve_confirmation(token) is True

    result = engine.resume_confirmation(token)

    assert result.error == "CONFIRMATION_OPERATION_CHANGED"
    assert all(action["operation"] != "click" for action in provider.actions)


def test_emergency_stop_is_checked_at_provider_invocation_after_approval() -> None:
    provider = MockComputerControlProvider(settings=enabled_settings())
    engine, _ = make_engine(provider)
    pending = engine.submit_plan(
        computer_plan(
            "computer_mouse_click",
            {"application_id": "editor", "click_type": "left", "x": 1, "y": 2},
        )
    )
    provider.activate_emergency_stop()

    result = approve_and_resume(engine, pending)

    assert result.success is False
    assert provider.actions == []
    rejected = provider.click(1, 2, application_id="editor")
    assert rejected.error is not None
    assert rejected.error.code == "emergency_stop_active"


def test_provider_failure_is_reported_as_failed_task() -> None:
    provider = MockComputerControlProvider(settings=enabled_settings(), available=False)
    engine, _ = make_engine(provider)
    pending = engine.submit_plan(
        computer_plan(
            "computer_mouse_move",
            {"application_id": "editor", "x": 1, "y": 2},
        )
    )

    assert pending.success is False
    assert pending.status == TaskStatus.FAILED
    assert pending.error == "INVALID_CONFIRMATION_PREVIEW"
    assert provider.actions == []


def test_invalid_or_expired_confirmation_cannot_execute_action() -> None:
    provider = MockComputerControlProvider(settings=enabled_settings())
    engine, _ = make_engine(provider)
    pending = engine.submit_plan(
        computer_plan(
            "computer_mouse_move",
            {"application_id": "editor", "x": 1, "y": 2},
        )
    )
    token = pending.metadata["confirmation_token"]
    assert engine.approve_confirmation("not-a-valid-token") is False
    assert engine.resume_confirmation("not-a-valid-token").error == "CONFIRMATION_INVALID"
    assert provider.actions == []

    future = datetime.now(timezone.utc) + timedelta(minutes=5)
    engine.executor._pending_confirmations[token].expires_at = future - timedelta(minutes=10)
    assert engine.approve_confirmation(token) is False
    assert engine.resume_confirmation(token).error == "CONFIRMATION_INVALID"
    assert provider.actions == []


def test_emergency_stop_before_preview_prevents_confirmation() -> None:
    provider = MockComputerControlProvider(settings=enabled_settings())
    engine, _ = make_engine(provider)
    provider.activate_emergency_stop()

    result = engine.submit_plan(
        computer_plan(
            "computer_mouse_move",
            {"application_id": "editor", "x": 1, "y": 2},
        )
    )

    assert result.status == TaskStatus.FAILED
    assert result.error == "INVALID_CONFIRMATION_PREVIEW"
    assert provider.actions == []


def test_state_inspection_reports_mock_state_without_mutating_it() -> None:
    provider = MockComputerControlProvider(settings=enabled_settings())
    provider.move_mouse(40, 60, application_id="editor")
    provider.type_text("private text", application_id="editor")
    actions_before = [dict(action) for action in provider.actions]
    stop_before = provider.emergency_stop_active

    result = provider.inspect_state()

    assert result.success is True
    assert result.data["pointer_coordinates"] == [40, 60]
    assert result.data["active_mock_application"] == "mock-app"
    assert result.data["last_authorized_application_id"] == "editor"
    assert result.data["last_authorized_application_enabled"] is True
    assert result.data["computer_control_enabled"] is True
    assert result.data["mouse_control_enabled"] is True
    assert result.data["typing_enabled"] is True
    assert result.data["emergency_stop_active"] is stop_before
    assert [action["operation"] for action in result.data["recent_actions"]] == [
        "move_mouse",
        "type_text",
    ]
    assert "private text" not in repr(result.data)
    assert provider.actions == actions_before
    assert provider.emergency_stop_active is stop_before
    assert provider.simulated_mouse_position() == (40, 60)


def test_state_inspection_sanitizes_action_history_and_reports_supported_capabilities() -> None:
    provider = MockComputerControlProvider(settings=enabled_settings())
    provider.actions.extend(
        [
            {"operation": "type_text", "data": {"text": "secret phrase"}},
            {"operation": "press_shortcut", "data": {"keys": ["ctrl", "v"]}},
            {"operation": "read_clipboard_text", "data": "private clipboard"},
        ]
    )

    result = provider.inspect_state()

    assert result.success is True
    assert result.data["supported_mock_capabilities"]
    serialized = repr(result.data)
    assert "secret phrase" not in serialized
    assert "private clipboard" not in serialized
    assert "ctrl" not in serialized
    assert {
        "simulated_mouse_movement",
        "simulated_mouse_clicks",
        "simulated_vertical_scrolling",
        "simulated_text_typing",
        "approved_key_presses",
        "allowlisted_shortcuts",
        "read_only_mock_state_inspection",
    }.issubset(set(result.data["supported_mock_capabilities"]))
    assert [action["operation"] for action in result.data["recent_actions"]] == [
        "type_text",
        "press_shortcut",
    ]
    assert all(set(action).issubset({"operation", "simulated", "x", "y", "button", "amount"})
               for action in result.data["recent_actions"])


def test_state_inspection_reports_disabled_settings_and_emergency_stop() -> None:
    provider = MockComputerControlProvider(
        settings=enabled_settings(
            computer_control_enabled=False,
            computer_control_mouse_enabled=False,
            computer_control_typing_enabled=False,
        )
    )
    provider.activate_emergency_stop()

    result = provider.inspect_state()

    assert result.success is True
    assert result.data["computer_control_enabled"] is False
    assert result.data["mouse_control_enabled"] is False
    assert result.data["typing_enabled"] is False
    assert result.data["emergency_stop_active"] is True


def test_state_inspection_reports_last_target_when_application_is_disabled() -> None:
    provider = MockComputerControlProvider(settings=enabled_settings())
    provider.move_mouse(1, 2, application_id="editor")
    provider.set_application_enabled("editor", False)

    result = provider.inspect_state()

    assert result.data["last_authorized_application_id"] == "editor"
    assert result.data["last_authorized_application_enabled"] is False


def test_state_inspection_is_read_only_and_needs_no_confirmation_token() -> None:
    provider = MockComputerControlProvider(settings=enabled_settings())
    engine, registry = make_engine(provider)
    assert registry.get("computer_state_inspection").permission_level == PermissionLevel.READ_ONLY

    result = engine.submit("Where is the mouse?")

    assert result.success is True
    assert result.status == TaskStatus.COMPLETED
    assert "confirmation_token" not in result.metadata
    assert "Simulated pointer position: (0, 0)." in result.message
    assert provider.actions == []


def test_unavailable_state_inspection_reports_unknown_runtime_state() -> None:
    provider = MockComputerControlProvider(settings=enabled_settings(), available=False)
    engine, _ = make_engine(provider)

    result = engine.submit("Is computer control enabled?")
    snapshot = provider.inspect_state()

    assert result.success is True
    assert "provider is unavailable" in result.message.casefold()
    assert "pointer position: unknown" in result.message.casefold()
    assert snapshot.data["pointer_coordinates"] is None
    assert snapshot.data["recent_actions"] is None
    assert provider.actions == []
