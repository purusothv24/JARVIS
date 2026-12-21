from __future__ import annotations

from typing import Optional

from app.ai.persona import CapabilityRegistry

from .executor import TaskExecutor
from .models import ExecutionContext, ExecutionPlan, TaskResult, TaskStatus
from .planner import DeterministicTaskPlanner, PlanValidator


class TaskEngine:
    def __init__(
        self,
        planner: Optional[DeterministicTaskPlanner] = None,
        executor: Optional[TaskExecutor] = None,
        validator: Optional[PlanValidator] = None,
        capability_registry: Optional[CapabilityRegistry] = None,
    ) -> None:
        self.planner = planner or DeterministicTaskPlanner()
        self.validator = validator or PlanValidator()
        self.executor = executor or TaskExecutor()
        self.capability_registry = capability_registry or CapabilityRegistry.default_registry()

    def submit(self, request: str, context: Optional[ExecutionContext] = None) -> TaskResult:
        if not request or not request.strip():
            return TaskResult(plan_id="task-empty", status=TaskStatus.FAILED, success=False, message="Request cannot be empty.")

        try:
            plan = self.planner.plan(request)
        except ValueError as exc:
            return TaskResult(plan_id="task-invalid", status=TaskStatus.FAILED, success=False, message=str(exc), error="INVALID_REQUEST")

        return self.submit_plan(plan, context)

    def submit_plan(
        self,
        plan: ExecutionPlan,
        context: Optional[ExecutionContext] = None,
    ) -> TaskResult:
        if plan.steps != plan.specification.steps:
            return TaskResult(
                plan_id=plan.task_id,
                status=TaskStatus.FAILED,
                success=False,
                message="Execution plan steps do not match the validated task specification.",
                error="VALIDATION_ERROR",
            )

        issues = self.validator.validate(plan.specification)
        if issues:
            return TaskResult(
                plan_id=plan.task_id,
                status=TaskStatus.FAILED,
                success=False,
                message="Plan validation failed: " + "; ".join(issues),
                metadata={"validation_issues": issues},
                error="VALIDATION_ERROR",
            )

        try:
            capability = self.capability_registry.get("task_execution")
        except KeyError:
            capability = None
        if capability is not None and not capability.enabled:
            return TaskResult(
                plan_id=plan.task_id,
                status=TaskStatus.BLOCKED,
                success=False,
                message="Task execution capability is disabled.",
                metadata={"capability": "task_execution"},
                error="CAPABILITY_DISABLED",
            )

        context = context or ExecutionContext()
        return self.executor.execute(plan, context)

    def handle_request(self, request: str, context: Optional[ExecutionContext] = None) -> TaskResult:
        return self.submit(request, context)

    def approve_confirmation(self, confirmation_token: str) -> bool:
        return self.executor.approve_confirmation(confirmation_token)

    def cancel_confirmation(self, confirmation_token: str) -> bool:
        return self.executor.cancel_confirmation(confirmation_token)

    def resume_confirmation(
        self,
        confirmation_token: str,
        context: Optional[ExecutionContext] = None,
    ) -> TaskResult:
        return self.executor.resume_confirmation(confirmation_token, context)
