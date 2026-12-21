from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import pytest

from app.core.permissions import PermissionDecision, PermissionLevel, PermissionValidator
from app.core.tooling import BaseTool, ToolRegistry, ToolResult
from app.tasks import (
    ConfirmationPolicy,
    DeterministicTaskPlanner,
    ExecutionContext,
    ExecutionPlan,
    PlanValidator,
    RetryPolicy,
    StepState,
    TaskExecutor,
    TaskPriority,
    TaskSpecification,
    TaskStatus,
    TaskStep,
    TaskType,
)


class EchoTool(BaseTool):
    permission_level = PermissionLevel.READ_ONLY

    def __init__(self) -> None:
        super().__init__("echo", "Echo a value back.")

    def execute(self, **kwargs):
        return ToolResult(success=True, message="echo ok", data={"value": kwargs.get("value", "")})


class PermissionTestTool(BaseTool):
    def __init__(self, permission_level) -> None:
        super().__init__("permission_test", "Tool used to test permission enforcement.")
        self.permission_level = permission_level
        self.invocations = 0

    def execute(self, **kwargs):
        self.invocations += 1
        return ToolResult(success=True, message="permission test tool executed")


def permission_test_plan(
    *,
    task_confirmation_required: bool = False,
    max_attempts: int = 1,
) -> ExecutionPlan:
    step = TaskStep(
        id="step-1",
        description="Invoke the permission test tool",
        tool_name="permission_test",
    )
    return ExecutionPlan(
        task_id="task-permission-test",
        specification=TaskSpecification(
            goal="Invoke the permission test tool",
            steps=[step],
            user_request="Invoke the permission test tool",
            confirmation_policy=ConfirmationPolicy(always_required=task_confirmation_required),
            retry_policy=RetryPolicy(max_attempts=max_attempts),
        ),
        steps=[step],
    )


def test_task_planner_creates_a_reasonable_execution_plan() -> None:
    planner = DeterministicTaskPlanner()
    plan = planner.plan("Create a brief project status summary and save it to a file.")

    assert isinstance(plan, ExecutionPlan)
    assert plan.task_id
    assert len(plan.steps) >= 2
    assert plan.status == TaskStatus.PLANNED
    assert plan.priority in {TaskPriority.LOW, TaskPriority.MEDIUM, TaskPriority.HIGH}


def test_plan_validator_rejects_invalid_tasks() -> None:
    validator = PlanValidator()
    task = TaskSpecification(
        goal="   ",
        steps=[],
        user_request="Missing goal",
        confirmation_policy=ConfirmationPolicy(always_required=False),
        retry_policy=RetryPolicy(max_attempts=1),
    )

    issues = validator.validate(task)
    assert issues
    assert any("goal" in issue.lower() or "steps" in issue.lower() for issue in issues)


def test_executor_executes_step_plan_with_registered_tool() -> None:
    executor = TaskExecutor()
    executor.register_tool(EchoTool())
    plan = DeterministicTaskPlanner().plan("Echo the word ready.")
    context = ExecutionContext(session_id="session-1")

    result = executor.execute(plan, context)

    assert result.success is True
    assert result.plan_id == plan.task_id
    assert result.completed_steps >= 1
    assert result.status in {TaskStatus.COMPLETED, TaskStatus.RUNNING}


def test_executor_reports_unknown_tool_as_failed_task() -> None:
    executor = TaskExecutor()
    step = TaskStep(id="step-1", description="Call an unknown tool", tool_name="missing_tool")
    plan = ExecutionPlan(
        task_id="task-unknown-tool",
        specification=TaskSpecification(
            goal="Call an unknown tool",
            steps=[step],
            user_request="Call an unknown tool",
            confirmation_policy=ConfirmationPolicy(always_required=False),
            retry_policy=RetryPolicy(max_attempts=1),
        ),
        steps=[step],
    )

    result = executor.execute(plan)

    assert result.success is False
    assert result.status == TaskStatus.FAILED
    assert result.failed_steps == 1


def test_executor_allows_declared_read_only_tool_registered_directly() -> None:
    executor = TaskExecutor()
    tool = PermissionTestTool(PermissionLevel.READ_ONLY)
    executor.register_tool(tool)

    result = executor.execute(permission_test_plan(task_confirmation_required=True))

    assert result.success is True
    assert tool.invocations == 1


def test_low_risk_tool_follows_task_confirmation_policy() -> None:
    immediate_executor = TaskExecutor()
    immediate_tool = PermissionTestTool(PermissionLevel.LOW_RISK)
    immediate_executor.register_tool(immediate_tool)
    immediate = immediate_executor.execute(permission_test_plan())

    confirm_executor = TaskExecutor()
    confirm_tool = PermissionTestTool(PermissionLevel.LOW_RISK)
    confirm_executor.register_tool(confirm_tool)
    confirmation = confirm_executor.execute(permission_test_plan(task_confirmation_required=True))

    assert immediate.success is True
    assert immediate_tool.invocations == 1
    assert confirmation.status == TaskStatus.CONFIRMATION_REQUIRED
    assert confirm_tool.invocations == 0
    confirm_executor.cancel_confirmation(confirmation.metadata["confirmation_token"])


def test_executor_denies_blocked_tool_without_invoking_it() -> None:
    executor = TaskExecutor()
    tool = PermissionTestTool(PermissionLevel.BLOCKED)
    executor.register_tool(tool)

    result = executor.execute(permission_test_plan())

    assert result.success is False
    assert result.status == TaskStatus.FAILED
    assert result.error == "PERMISSION_DENIED"
    assert result.failed_steps == 1
    assert tool.invocations == 0


def test_high_risk_tool_requires_approval_even_if_context_boolean_is_true() -> None:
    executor = TaskExecutor()
    tool = PermissionTestTool(PermissionLevel.HIGH_RISK)
    executor.register_tool(tool)

    result = executor.execute(
        permission_test_plan(),
        ExecutionContext(confirmed=True),
    )

    assert result.status == TaskStatus.CONFIRMATION_REQUIRED
    assert result.error == "CONFIRMATION_REQUIRED"
    assert result.metadata["confirmation_token"]
    assert tool.invocations == 0
    executor.cancel_confirmation(result.metadata["confirmation_token"])


def test_explicit_approval_is_single_use() -> None:
    executor = TaskExecutor()
    tool = PermissionTestTool(PermissionLevel.HIGH_RISK)
    executor.register_tool(tool)
    requested = executor.execute(permission_test_plan())
    token = requested.metadata["confirmation_token"]

    assert executor.approve_confirmation(token) is True
    completed = executor.resume_confirmation(token)
    replayed = executor.resume_confirmation(token)

    assert completed.success is True
    assert tool.invocations == 1
    assert replayed.success is False
    assert replayed.error == "CONFIRMATION_INVALID"
    assert tool.invocations == 1


def test_approval_token_does_not_authorize_another_pending_operation() -> None:
    executor = TaskExecutor()
    tool = PermissionTestTool(PermissionLevel.HIGH_RISK)
    executor.register_tool(tool)
    first_plan = permission_test_plan()
    first_plan.task_id = "task-first-operation"
    first = executor.execute(first_plan)
    second_plan = permission_test_plan()
    second_plan.task_id = "task-second-operation"
    second = executor.execute(second_plan)
    first_token = first.metadata["confirmation_token"]
    second_token = second.metadata["confirmation_token"]

    assert executor.approve_confirmation(first_token) is True
    unauthorized = executor.resume_confirmation(second_token)
    authorized = executor.resume_confirmation(first_token)

    assert unauthorized.status == TaskStatus.CONFIRMATION_REQUIRED
    assert tool.invocations == 1
    assert authorized.success is True


def test_expired_confirmation_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = TaskExecutor()
    tool = PermissionTestTool(PermissionLevel.HIGH_RISK)
    executor.register_tool(tool)
    requested = executor.execute(permission_test_plan())
    token = requested.metadata["confirmation_token"]
    assert executor.approve_confirmation(token) is True
    future = datetime.now(timezone.utc) + timedelta(minutes=5)
    monkeypatch.setattr(executor, "_now", lambda: future)

    result = executor.resume_confirmation(token)

    assert result.success is False
    assert result.error == "CONFIRMATION_EXPIRED"
    assert tool.invocations == 0


def test_cancelled_confirmation_cannot_be_resumed() -> None:
    executor = TaskExecutor()
    tool = PermissionTestTool(PermissionLevel.HIGH_RISK)
    executor.register_tool(tool)
    requested = executor.execute(permission_test_plan())
    token = requested.metadata["confirmation_token"]

    assert executor.cancel_confirmation(token) is True
    result = executor.resume_confirmation(token)

    assert result.success is False
    assert result.error == "CONFIRMATION_INVALID"
    assert tool.invocations == 0


def test_confirmation_is_invalidated_when_arguments_change() -> None:
    executor = TaskExecutor()
    tool = PermissionTestTool(PermissionLevel.HIGH_RISK)
    executor.register_tool(tool)
    plan = permission_test_plan()
    plan.steps[0].parameters["target"] = "original"
    requested = executor.execute(plan)
    token = requested.metadata["confirmation_token"]
    assert executor.approve_confirmation(token) is True
    plan.steps[0].parameters["target"] = "changed"

    result = executor.resume_confirmation(token)

    assert result.success is False
    assert result.error == "CONFIRMATION_OPERATION_CHANGED"
    assert tool.invocations == 0


def test_permission_denial_is_not_overridden_by_confirmation() -> None:
    executor = TaskExecutor()
    tool = PermissionTestTool(PermissionLevel.HIGH_RISK)
    executor.register_tool(tool)
    requested = executor.execute(permission_test_plan())
    token = requested.metadata["confirmation_token"]
    assert executor.approve_confirmation(token) is True
    tool.permission_level = PermissionLevel.BLOCKED

    result = executor.resume_confirmation(token)

    assert result.success is False
    assert result.error == "PERMISSION_DENIED"
    assert tool.invocations == 0


def test_confirmed_sensitive_tool_is_not_retried() -> None:
    class SideEffectThenFailureTool(PermissionTestTool):
        def execute(self, **kwargs):
            self.invocations += 1
            return ToolResult(success=False, message="Result was uncertain.")

    executor = TaskExecutor()
    tool = SideEffectThenFailureTool(PermissionLevel.HIGH_RISK)
    executor.register_tool(tool)
    requested = executor.execute(permission_test_plan(max_attempts=3))
    token = requested.metadata["confirmation_token"]
    assert executor.approve_confirmation(token) is True

    result = executor.resume_confirmation(token)

    assert result.success is False
    assert tool.invocations == 1


@pytest.mark.parametrize("permission_level", [None, "INVALID"])
def test_executor_fails_closed_for_missing_or_invalid_permission(permission_level) -> None:
    executor = TaskExecutor()
    tool = PermissionTestTool(permission_level)
    executor.register_tool(tool)

    result = executor.execute(permission_test_plan())

    assert result.success is False
    assert result.status == TaskStatus.FAILED
    assert result.error == "PERMISSION_DENIED"
    assert tool.invocations == 0


def test_executor_does_not_invoke_tool_when_permission_policy_denies_it() -> None:
    class DenyPermissionValidator(PermissionValidator):
        def validate(self, required_level, requested_by="system"):
            return PermissionDecision(False, PermissionLevel.BLOCKED, "Denied by test policy.")

    registry = ToolRegistry(permission_validator=DenyPermissionValidator())
    executor = TaskExecutor(tool_registry=registry)
    tool = PermissionTestTool(PermissionLevel.READ_ONLY)
    executor.register_tool(tool)

    result = executor.execute(permission_test_plan())

    assert result.success is False
    assert result.error == "PERMISSION_DENIED"
    assert tool.invocations == 0


def test_task_specification_tracks_user_intent_and_confirmation_preferences() -> None:
    request = "Draft a short update and ask for approval before writing a file."
    spec = TaskSpecification.from_request(request)

    assert spec.goal
    assert spec.user_request == request
    assert spec.confirmation_policy is not None
    assert spec.retry_policy is not None
    assert spec.priority in {TaskPriority.LOW, TaskPriority.MEDIUM, TaskPriority.HIGH}


def test_executor_retries_failed_tool_calls() -> None:
    class FlakyTool(BaseTool):
        permission_level = PermissionLevel.READ_ONLY
        attempts = 0

        def __init__(self) -> None:
            super().__init__("flaky", "Fails once before succeeding.")

        def execute(self, **kwargs):
            type(self).attempts += 1
            if type(self).attempts == 1:
                return ToolResult(success=False, message="transient failure", error="TRANSIENT")
            return ToolResult(success=True, message="recovered", data={"value": kwargs.get("value", "")})

    executor = TaskExecutor()
    executor.register_tool(FlakyTool())
    plan = ExecutionPlan(
        task_id="task-retry",
        specification=TaskSpecification(
            goal="Retry a transient tool failure",
            steps=[
                TaskStep(id="step-1", description="Call flaky tool once", tool_name="flaky", parameters={"value": "retry"})
            ],
            user_request="Retry a transient tool failure",
            confirmation_policy=ConfirmationPolicy(always_required=False),
            retry_policy=RetryPolicy(max_attempts=2),
        ),
        steps=[
            TaskStep(id="step-1", description="Call flaky tool once", tool_name="flaky", parameters={"value": "retry"})
        ],
    )

    result = executor.execute(plan, ExecutionContext(session_id="retry-session", confirmed=True))

    assert result.success is True
    assert result.failed_steps == 0
    assert result.completed_steps == 1


def test_executor_times_out_and_reports_failure() -> None:
    class SlowTool(BaseTool):
        permission_level = PermissionLevel.READ_ONLY

        def __init__(self) -> None:
            super().__init__("slow", "Delays before returning.")

        def execute(self, **kwargs):
            time.sleep(0.25)
            return ToolResult(success=True, message="slow ok")

    executor = TaskExecutor()
    executor.register_tool(SlowTool())
    plan = ExecutionPlan(
        task_id="task-timeout",
        specification=TaskSpecification(
            goal="Execute a slow tool",
            steps=[TaskStep(id="step-1", description="Call slow tool with timeout", tool_name="slow", parameters={"timeout_seconds": 0.05})],
            user_request="Execute a slow tool",
            confirmation_policy=ConfirmationPolicy(always_required=False),
            retry_policy=RetryPolicy(max_attempts=1),
        ),
        steps=[TaskStep(id="step-1", description="Call slow tool with timeout", tool_name="slow", parameters={"timeout_seconds": 0.05})],
    )

    result = executor.execute(plan, ExecutionContext(session_id="timeout-session", confirmed=True))

    assert result.success is False
    assert result.status == TaskStatus.FAILED
    assert result.failed_steps >= 1


def test_executor_respects_confirmation_and_cancellation() -> None:
    executor = TaskExecutor()
    tool = PermissionTestTool(PermissionLevel.HIGH_RISK)
    executor.register_tool(tool)
    plan = permission_test_plan()
    requested = executor.execute(plan, ExecutionContext(session_id="confirmed-false"))
    assert requested.status == TaskStatus.CONFIRMATION_REQUIRED

    token = requested.metadata["confirmation_token"]
    cancelled = executor.execute(
        permission_test_plan(),
        ExecutionContext(session_id="cancelled-session", metadata={"cancelled": True}),
    )
    assert cancelled.status == TaskStatus.CANCELLED
    assert executor.cancel_confirmation(token) is True
    assert executor.resume_confirmation(token).error == "CONFIRMATION_INVALID"
    assert tool.invocations == 0


def test_executor_executes_dependent_steps_in_order() -> None:
    class SetValueTool(BaseTool):
        permission_level = PermissionLevel.READ_ONLY

        def __init__(self) -> None:
            super().__init__("set_value", "Store a value in the context.")

        def execute(self, **kwargs):
            return ToolResult(success=True, message="stored", data={"value": kwargs.get("value", "")})

    class EchoValueTool(BaseTool):
        permission_level = PermissionLevel.READ_ONLY

        def __init__(self) -> None:
            super().__init__("echo_value", "Echo a previously stored value.")

        def execute(self, **kwargs):
            return ToolResult(success=True, message="echoed", data={"value": kwargs.get("value", "")})

    executor = TaskExecutor()
    executor.register_tool(SetValueTool())
    executor.register_tool(EchoValueTool())

    step_1 = TaskStep(id="step-1", description="Set a value", tool_name="set_value", parameters={"value": "alpha"})
    step_2 = TaskStep(
        id="step-2",
        description="Echo the stored value",
        tool_name="echo_value",
        parameters={"value": "{{step-1.value}}"},
        depends_on=["step-1"],
    )
    plan = ExecutionPlan(
        task_id="task-deps",
        specification=TaskSpecification(
            goal="Store and echo a value",
            steps=[step_1, step_2],
            user_request="Store and echo a value",
            confirmation_policy=ConfirmationPolicy(always_required=False),
            retry_policy=RetryPolicy(max_attempts=1),
        ),
        steps=[step_1, step_2],
    )

    result = executor.execute(plan, ExecutionContext(session_id="dependency-session", confirmed=True))

    assert result.success is True
    assert [step.state for step in plan.steps] == [StepState.COMPLETED, StepState.COMPLETED]


def test_plan_validator_rejects_cycle_and_missing_dependency() -> None:
    validator = PlanValidator()
    step_a = TaskStep(id="step-1", description="First step", tool_name="echo", parameters={"value": "a"}, depends_on=["step-2"])
    step_b = TaskStep(id="step-2", description="Second step", tool_name="echo", parameters={"value": "b"}, depends_on=["step-1"])
    task = TaskSpecification(
        goal="Broken dependency graph",
        steps=[step_a, step_b],
        user_request="Broken dependency graph",
        confirmation_policy=ConfirmationPolicy(always_required=False),
        retry_policy=RetryPolicy(max_attempts=1),
    )

    issues = validator.validate(task)
    assert issues
    assert any("dependency" in issue.lower() or "cycle" in issue.lower() for issue in issues)


def test_web_research_request_creates_valid_read_only_task_plan() -> None:
    plan = DeterministicTaskPlanner().plan(
        "Find five sources about climate change."
    )

    assert plan.specification.task_type == TaskType.RESEARCH
    assert plan.specification.confirmation_policy.always_required is False
    assert len(plan.steps) == 1
    assert plan.steps[0].tool_name == "research_search"
    assert plan.steps[0].parameters == {
        "query": "climate change",
        "max_results": 5,
        "timeout_seconds": 16.0,
    }
    assert PlanValidator().validate(plan.specification) == []
