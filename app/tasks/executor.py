from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from threading import Event, Lock
from typing import Any, Optional

from app.core.permissions import PermissionLevel, normalize_permission
from app.core.tooling import BaseTool, ToolRegistry, ToolResult
from app.tool_execution_context import _task_executor_invocation

from .models import ExecutionContext, ExecutionPlan, StepState, TaskResult, TaskStatus


@dataclass(slots=True)
class _PreparedTool:
    tool_name: str
    tool: BaseTool
    arguments: dict[str, Any]
    timeout_seconds: float
    permission_level: PermissionLevel
    requires_confirmation: bool


@dataclass(slots=True)
class _PendingConfirmation:
    plan: ExecutionPlan
    context: ExecutionContext
    fingerprint: str
    expires_at: datetime
    approved: bool = False


class TaskExecutor:
    def __init__(
        self,
        tool_registry: Optional[ToolRegistry] = None,
        *,
        confirmation_ttl_seconds: float = 120.0,
    ) -> None:
        if confirmation_ttl_seconds <= 0:
            raise ValueError("Confirmation token lifetime must be greater than zero.")
        self.tool_registry = tool_registry or ToolRegistry()
        self.confirmation_ttl_seconds = confirmation_ttl_seconds
        self._pending_confirmations: dict[str, _PendingConfirmation] = {}
        self._confirmation_lock = Lock()

    def register_tool(self, tool: BaseTool) -> None:
        self.tool_registry.register(tool)

    def _now(self) -> datetime:
        return datetime.now(timezone.utc)

    def _failure(
        self,
        plan: ExecutionPlan,
        context: ExecutionContext,
        error: str,
        message: str,
        *,
        step_index: Optional[int] = None,
        completed_steps: int = 0,
        failed_steps: int = 1,
        metadata: Optional[dict[str, Any]] = None,
    ) -> TaskResult:
        plan.status = TaskStatus.FAILED
        if step_index is not None and 0 <= step_index < len(plan.steps):
            plan.steps[step_index].state = StepState.FAILED
        result_metadata = {"session_id": context.session_id}
        if metadata:
            result_metadata.update(metadata)
        return TaskResult(
            plan_id=plan.task_id,
            status=TaskStatus.FAILED,
            success=False,
            message=message,
            completed_steps=completed_steps,
            failed_steps=failed_steps,
            metadata=result_metadata,
            error=error,
        )

    def _prepare_tools(
        self,
        plan: ExecutionPlan,
        context: ExecutionContext,
    ) -> tuple[list[Optional[_PreparedTool]], bool, Optional[TaskResult]]:
        prepared: list[Optional[_PreparedTool]] = []
        task_confirmation_required = bool(
            plan.specification.confirmation_policy
            and plan.specification.confirmation_policy.always_required
        )

        for index, step in enumerate(plan.steps):
            tool_name = step.tool_name or self._infer_tool_name(step.description)
            if tool_name is None:
                prepared.append(None)
                continue

            try:
                tool = self.tool_registry.get(tool_name)
            except KeyError:
                return [], False, self._failure(
                    plan,
                    context,
                    "UNKNOWN_TOOL",
                    f"Tool {tool_name!r} is not registered.",
                    step_index=index,
                )

            try:
                permission_level = normalize_permission(getattr(tool, "permission_level", None))
                permitted = self.tool_registry.validate_permission(tool_name, permission_level)
            except (AttributeError, KeyError, TypeError, ValueError):
                permitted = False
                permission_level = PermissionLevel.BLOCKED

            if permission_level == PermissionLevel.BLOCKED or not permitted:
                return [], False, self._failure(
                    plan,
                    context,
                    "PERMISSION_DENIED",
                    f"Permission validation denied execution of tool {tool_name!r}.",
                    step_index=index,
                    metadata={"tool": tool_name, "permission_validation": "denied"},
                )

            if getattr(tool, "name", None) != tool_name:
                return [], False, self._failure(
                    plan,
                    context,
                    "TOOL_IDENTITY_MISMATCH",
                    f"Registered tool identity does not match {tool_name!r}.",
                    step_index=index,
                )

            try:
                arguments = dict(step.parameters)
            except (TypeError, ValueError):
                return [], False, self._failure(
                    plan,
                    context,
                    "INVALID_TOOL_ARGUMENTS",
                    f"Arguments for tool {tool_name!r} are invalid.",
                    step_index=index,
                )
            if tool_name == "computer_managed_browser_form_draft":
                arguments["conversation_id"] = context.conversation_id

            if tool_name == "echo" and "value" not in arguments:
                match = re.search(r"(?i)(?:for|value|word)\s*[:=]?\s*([A-Za-z0-9 _-]+)", step.description)
                if match:
                    arguments["value"] = match.group(1).strip()

            try:
                tool_timeout = getattr(tool, "default_execution_timeout_seconds", 0.1)
                timeout_seconds = float(
                    arguments.pop(
                        "timeout_seconds",
                        context.timeout_seconds or tool_timeout,
                    )
                )
            except (TypeError, ValueError):
                return [], False, self._failure(
                    plan,
                    context,
                    "INVALID_TIMEOUT",
                    f"Timeout for tool {tool_name!r} is invalid.",
                    step_index=index,
                )
            if timeout_seconds <= 0:
                timeout_seconds = 0.1

            argument_binder = getattr(tool, "bind_confirmation_arguments", None)
            skip_browser_binding_for_dry_run = context.dry_run and tool_name in {
                "computer_managed_browser_tabs",
                "computer_managed_browser_tab_navigation",
            }
            if callable(argument_binder) and not (
                context.dry_run and tool_name == "computer_application_close"
            ) and not skip_browser_binding_for_dry_run:
                try:
                    if tool_name == "computer_application_close":
                        with _task_executor_invocation():
                            arguments = argument_binder(arguments)
                    else:
                        arguments = argument_binder(arguments)
                except (TypeError, ValueError) as exc:
                    clarification = getattr(exc, "clarification", None)
                    if isinstance(clarification, str) and clarification:
                        return [], False, self._failure(
                            plan,
                            context,
                            "CLARIFICATION_REQUIRED",
                            clarification,
                            step_index=index,
                            metadata={"tool": tool_name, "clarification_required": True},
                        )
                    if tool_name == "computer_application_close":
                        return [], False, self._failure(
                            plan,
                            context,
                            "APPLICATION_CLOSE_BLOCKED",
                            str(exc),
                            step_index=index,
                            metadata={"tool": tool_name},
                        )
                    return [], False, self._failure(
                        plan,
                        context,
                        "INVALID_TOOL_ARGUMENTS",
                        f"Arguments for tool {tool_name!r} are invalid.",
                        step_index=index,
                    )

            requires_confirmation = not context.dry_run and (
                permission_level in {PermissionLevel.CONFIRM_REQUIRED, PermissionLevel.HIGH_RISK}
                or (
                    permission_level == PermissionLevel.LOW_RISK
                    and task_confirmation_required
                )
            )
            prepared.append(
                _PreparedTool(
                    tool_name=tool_name,
                    tool=tool,
                    arguments=arguments,
                    timeout_seconds=timeout_seconds,
                    permission_level=permission_level,
                    requires_confirmation=requires_confirmation,
                )
            )

        return prepared, any(item and item.requires_confirmation for item in prepared), None

    @classmethod
    def _canonical_value(cls, value: Any) -> Any:
        if isinstance(value, Enum):
            return cls._canonical_value(value.value)
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("Non-finite numbers cannot be confirmed.")
            return value
        if isinstance(value, (list, tuple)):
            return [cls._canonical_value(item) for item in value]
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise ValueError("Tool argument keys must be strings.")
            return {key: cls._canonical_value(value[key]) for key in sorted(value)}
        raise ValueError("Tool arguments must be JSON-compatible values.")

    def _operation_fingerprint(
        self,
        plan: ExecutionPlan,
        context: ExecutionContext,
        prepared: list[Optional[_PreparedTool]],
    ) -> str:
        steps = []
        for index, step in enumerate(plan.steps):
            operation = prepared[index]
            step_data: dict[str, Any] = {
                "id": step.id,
                "description": step.description,
                "tool_name": step.tool_name,
                "parameters": self._canonical_value(step.parameters),
                "depends_on": list(step.depends_on),
            }
            if operation is not None:
                step_data["operation"] = {
                    "tool_name": operation.tool_name,
                    "tool_class": f"{type(operation.tool).__module__}.{type(operation.tool).__qualname__}",
                    "tool_instance": id(operation.tool),
                    "permission_level": operation.permission_level.value,
                    "arguments": self._canonical_value(operation.arguments),
                    "timeout_seconds": operation.timeout_seconds,
                }
            steps.append(step_data)

        policy = plan.specification.confirmation_policy
        payload = {
            "task_id": plan.task_id,
            "goal": plan.specification.goal,
            "user_request": plan.specification.user_request,
            "steps": steps,
            "confirmation_required_by_task_policy": bool(policy and policy.always_required),
            "retry_max_attempts": plan.specification.retry_policy.max_attempts,
            "session_id": context.session_id,
            "conversation_id": context.conversation_id,
            "dry_run": context.dry_run,
        }
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _copy_context(context: ExecutionContext) -> ExecutionContext:
        return ExecutionContext(
            session_id=context.session_id,
            conversation_id=context.conversation_id,
            metadata=dict(context.metadata),
            dry_run=context.dry_run,
            timeout_seconds=context.timeout_seconds,
        )

    def _request_confirmation(
        self,
        plan: ExecutionPlan,
        context: ExecutionContext,
        prepared: list[Optional[_PreparedTool]],
    ) -> TaskResult:
        previews: list[str] = []
        for index, operation in enumerate(prepared):
            if operation is None or not operation.requires_confirmation:
                continue
            preview_builder = getattr(operation.tool, "confirmation_preview", None)
            if not callable(preview_builder):
                continue
            try:
                previews.append(preview_builder(operation.arguments))
            except ValueError as exc:
                return self._failure(
                    plan,
                    context,
                    "INVALID_CONFIRMATION_PREVIEW",
                    str(exc),
                    step_index=index,
                    metadata={"tool": operation.tool_name},
                )

        try:
            fingerprint = self._operation_fingerprint(plan, context, prepared)
        except (TypeError, ValueError):
            return self._failure(
                plan,
                context,
                "INVALID_CONFIRMATION_OPERATION",
                "The operation cannot be safely bound to a confirmation request.",
            )

        now = self._now()
        expires_at = now + timedelta(seconds=self.confirmation_ttl_seconds)
        token = secrets.token_urlsafe(32)
        with self._confirmation_lock:
            for existing_token, pending in list(self._pending_confirmations.items()):
                if now >= pending.expires_at:
                    del self._pending_confirmations[existing_token]
            self._pending_confirmations[token] = _PendingConfirmation(
                plan=plan,
                context=self._copy_context(context),
                fingerprint=fingerprint,
                expires_at=expires_at,
            )

        plan.status = TaskStatus.CONFIRMATION_REQUIRED
        policy = plan.specification.confirmation_policy
        message = "\n".join(previews) if previews else (
            policy.confirmation_message
            if policy and policy.confirmation_message
            else "This operation requires explicit confirmation."
        )
        return TaskResult(
            plan_id=plan.task_id,
            status=TaskStatus.CONFIRMATION_REQUIRED,
            success=False,
            message=message,
            metadata={
                "confirmation_token": token,
                "confirmation_expires_at": expires_at.isoformat(),
            },
            error="CONFIRMATION_REQUIRED",
        )

    def approve_confirmation(self, confirmation_token: str) -> bool:
        with self._confirmation_lock:
            pending = self._pending_confirmations.get(confirmation_token)
            if pending is None:
                return False
            if self._now() >= pending.expires_at:
                del self._pending_confirmations[confirmation_token]
                return False
            if pending.approved:
                return False
            pending.approved = True
            return True

    def cancel_confirmation(self, confirmation_token: str) -> bool:
        with self._confirmation_lock:
            return self._pending_confirmations.pop(confirmation_token, None) is not None

    def resume_confirmation(
        self,
        confirmation_token: str,
        context: Optional[ExecutionContext] = None,
    ) -> TaskResult:
        with self._confirmation_lock:
            pending = self._pending_confirmations.get(confirmation_token)
            if pending is None:
                return TaskResult(
                    plan_id="confirmation-invalid",
                    status=TaskStatus.FAILED,
                    success=False,
                    message="Confirmation is invalid, cancelled, expired, or already used.",
                    error="CONFIRMATION_INVALID",
                )
            if self._now() >= pending.expires_at:
                del self._pending_confirmations[confirmation_token]
                return self._failure(
                    pending.plan,
                    pending.context,
                    "CONFIRMATION_EXPIRED",
                    "Confirmation has expired.",
                )
            if not pending.approved:
                return TaskResult(
                    plan_id=pending.plan.task_id,
                    status=TaskStatus.CONFIRMATION_REQUIRED,
                    success=False,
                    message="Explicit approval is required before execution.",
                    error="CONFIRMATION_REQUIRED",
                )
            del self._pending_confirmations[confirmation_token]

        plan = pending.plan
        execution_context = context or pending.context
        if (
            execution_context.session_id != pending.context.session_id
            or execution_context.conversation_id != pending.context.conversation_id
        ):
            return self._failure(
                plan,
                execution_context,
                "CONFIRMATION_OPERATION_CHANGED",
                "The operation context changed after confirmation was requested.",
            )
        if execution_context.metadata.get("cancelled") is True:
            plan.status = TaskStatus.CANCELLED
            return TaskResult(
                plan_id=plan.task_id,
                status=TaskStatus.CANCELLED,
                success=False,
                message="Confirmed operation was cancelled before execution.",
                metadata={"session_id": execution_context.session_id, "cancelled": True},
                error="CANCELLED",
            )

        prepared, _, error = self._prepare_tools(plan, execution_context)
        if error is not None:
            return error
        try:
            fingerprint = self._operation_fingerprint(plan, execution_context, prepared)
        except (TypeError, ValueError):
            return self._failure(
                plan,
                execution_context,
                "INVALID_CONFIRMATION_OPERATION",
                "The operation can no longer be safely matched to its confirmation.",
            )
        if fingerprint != pending.fingerprint:
            return self._failure(
                plan,
                execution_context,
                "CONFIRMATION_OPERATION_CHANGED",
                "The operation changed after confirmation was requested.",
            )
        return self._run_plan(plan, execution_context, prepared)

    def _infer_tool_name(self, step_description: str) -> Optional[str]:
        description = step_description.lower()
        if "echo" in description:
            return "echo"
        if "create" in description and ("folder" in description or "directory" in description):
            return "create_directory"
        if "file" in description or "write" in description or "save" in description:
            return "file"
        if "message" in description or "send" in description:
            return "message"
        return None

    def _execute_tool_with_timeout(self, tool: BaseTool, arguments: dict, timeout_seconds: float) -> ToolResult:
        cancel_event = Event()
        with ThreadPoolExecutor(max_workers=1) as executor:
            def invoke_tool() -> ToolResult:
                with _task_executor_invocation(cancel_event):
                    return tool.execute(**arguments)

            future = executor.submit(invoke_tool)
            try:
                result = future.result(timeout=max(timeout_seconds, 0.05))
                return result if isinstance(result, ToolResult) else ToolResult(success=False, message="Tool returned an unexpected result.", error="INVALID_RESULT")
            except FutureTimeoutError:
                cancel_event.set()
                return ToolResult(success=False, message=f"Tool execution timed out after {timeout_seconds} seconds.", error="TIMEOUT")

    def execute(self, plan: ExecutionPlan, context: Optional[ExecutionContext] = None) -> TaskResult:
        context = context or ExecutionContext()
        if context.metadata.get("cancelled") is True:
            plan.status = TaskStatus.CANCELLED
            return TaskResult(
                plan_id=plan.task_id,
                status=TaskStatus.CANCELLED,
                success=False,
                message="Task execution was cancelled before completion.",
                metadata={"session_id": context.session_id, "cancelled": True},
                error="CANCELLED",
            )

        prepared, requires_confirmation, error = self._prepare_tools(plan, context)
        if error is not None:
            return error
        if requires_confirmation:
            return self._request_confirmation(plan, context, prepared)
        return self._run_plan(plan, context, prepared)

    def _run_plan(
        self,
        plan: ExecutionPlan,
        context: ExecutionContext,
        prepared: list[Optional[_PreparedTool]],
    ) -> TaskResult:
        plan.status = TaskStatus.RUNNING
        completed = 0
        failed = 0
        task_result_message: Optional[str] = None
        task_result_error: Optional[str] = None
        task_result_data: dict[str, Any] = {}
        steps_by_id = {step.id: step for step in plan.steps}

        for index, step in enumerate(plan.steps):
            if context.metadata.get("cancelled") is True:
                step.state = StepState.SKIPPED
                plan.status = TaskStatus.CANCELLED
                return TaskResult(
                    plan_id=plan.task_id,
                    status=TaskStatus.CANCELLED,
                    success=False,
                    message="Task execution was cancelled.",
                    completed_steps=completed,
                    failed_steps=failed,
                    metadata={"session_id": context.session_id, "cancelled": True},
                    error="CANCELLED",
                )

            for dependency_id in step.depends_on:
                if dependency_id not in steps_by_id:
                    return self._failure(
                        plan,
                        context,
                        "VALIDATION_ERROR",
                        f"Missing dependency for step {step.id}: {dependency_id}",
                        step_index=index,
                        completed_steps=completed,
                        failed_steps=failed + 1,
                        metadata={"dependency_missing": dependency_id},
                    )

            step.state = StepState.RUNNING
            operation = prepared[index]
            if context.dry_run:
                step.state = StepState.COMPLETED
                completed += 1
                continue
            if operation is None:
                step.state = StepState.SKIPPED
                failed += 1
                continue

            attempt = 0
            max_attempts = 1 if operation.requires_confirmation else plan.specification.retry_policy.max_attempts
            while attempt < max_attempts:
                try:
                    registered_tool = self.tool_registry.get(operation.tool_name)
                    current_permission = normalize_permission(
                        getattr(operation.tool, "permission_level", None)
                    )
                    permitted = self.tool_registry.validate_permission(
                        operation.tool_name,
                        current_permission,
                    )
                except (AttributeError, KeyError, TypeError, ValueError):
                    registered_tool = None
                    current_permission = None
                    permitted = False
                if (
                    not permitted
                    or registered_tool is not operation.tool
                    or current_permission != operation.permission_level
                ):
                    return self._failure(
                        plan,
                        context,
                        "PERMISSION_DENIED",
                        f"Permission validation denied execution of tool {operation.tool_name!r}.",
                        step_index=index,
                        completed_steps=completed,
                        failed_steps=failed + 1,
                        metadata={"tool": operation.tool_name, "permission_validation": "denied"},
                    )

                attempt += 1
                result = self._execute_tool_with_timeout(
                    operation.tool,
                    dict(operation.arguments),
                    operation.timeout_seconds,
                )
                if result.success:
                    if (
                        getattr(operation.tool, "surface_task_result_message", False)
                        and isinstance(result.message, str)
                        and result.message
                    ):
                        task_result_message = result.message
                        task_result_error = None
                    if (
                        getattr(operation.tool, "surface_task_result_data", False)
                        and isinstance(result.data, dict)
                    ):
                        task_result_data.update(result.data)
                    step.state = StepState.COMPLETED
                    completed += 1
                    break
                if getattr(operation.tool, "surface_task_result_message", False):
                    task_result_message = result.message
                    task_result_error = result.error
                if (
                    getattr(operation.tool, "surface_task_result_data", False)
                    and isinstance(result.data, dict)
                ):
                    task_result_data.update(result.data)
                if attempt < max_attempts:
                    time.sleep(0.05 * attempt)
            else:
                step.state = StepState.FAILED
                failed += 1

        if failed == 0:
            plan.status = TaskStatus.COMPLETED
            metadata: dict[str, Any] = {
                "session_id": context.session_id,
                "dry_run": context.dry_run,
            }
            if task_result_data:
                metadata["tool_results"] = task_result_data
            return TaskResult(
                plan_id=plan.task_id,
                status=TaskStatus.COMPLETED,
                success=True,
                message=task_result_message or "Task completed successfully.",
                completed_steps=completed,
                failed_steps=0,
                metadata=metadata,
                error=None,
            )

        plan.status = TaskStatus.FAILED
        metadata: dict[str, Any] = {
            "session_id": context.session_id,
            "dry_run": context.dry_run,
        }
        if task_result_data:
            metadata["tool_results"] = task_result_data
        return TaskResult(
            plan_id=plan.task_id,
            status=TaskStatus.FAILED,
            success=False,
            message=task_result_message or f"Task completed with {failed} failed step(s).",
            completed_steps=completed,
            failed_steps=failed,
            metadata=metadata,
            error=task_result_error,
        )
