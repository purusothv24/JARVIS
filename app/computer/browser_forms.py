from __future__ import annotations

import re
import threading
import time
import datetime
import re
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Optional

from app.core.permissions import PermissionLevel
from app.core.tooling import BaseTool, ToolResult
from app.tool_execution_context import is_task_executor_invocation

from .models import ComputerControlResult


_SENSITIVE = re.compile(r"password|passwd|payment|card number|cvv|cvc|secret|token|authentication", re.I)


@dataclass(frozen=True, slots=True)
class FormField:
    field_id: str
    kind: str
    label: str
    required: bool
    disabled: bool
    constraints: tuple[str, ...]


@dataclass(slots=True)
class FormDraft:
    conversation_id: str
    session_id: str
    tab_id: str
    page_identity: str
    form_identity: str
    values: dict[str, str] = field(default_factory=dict)
    updated_at: float = field(default_factory=time.monotonic)


@dataclass(frozen=True, slots=True)
class FormFieldReference:
    field_id: str
    form_identity: str
    session_id: str
    tab_id: str
    page_identity: str
    label: str
    constraints: dict[str, Any]
    inspected_at: float


class FormFieldReferenceRegistry:
    def __init__(self, ttl_seconds: float = 1800.0, max_references: int = 200) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_references = max_references
        self._references: dict[str, FormFieldReference] = {}
        self._lock = threading.Lock()

    def register(
        self,
        *,
        session_id: str,
        tab_id: str,
        page_identity: str,
        form_identity: str,
        fields: list[dict[str, Any]],
    ) -> tuple[FormFieldReference, ...]:
        now = time.monotonic()
        registered: list[FormFieldReference] = []
        with self._lock:
            for field in fields:
                field_id = str(field.get("field_id") or "")
                if not field_id:
                    continue
                reference = FormFieldReference(
                    field_id=field_id,
                    form_identity=form_identity,
                    session_id=session_id,
                    tab_id=tab_id,
                    page_identity=page_identity,
                    label=str(field.get("label") or field_id),
                    constraints=dict(field.get("constraints") or {}),
                    inspected_at=now,
                )
                self._references[field_id] = reference
                registered.append(reference)
            while len(self._references) > self.max_references:
                oldest = next(iter(self._references))
                self._references.pop(oldest, None)
        return tuple(registered)

    def resolve(self, field_id: str) -> Optional[FormFieldReference]:
        with self._lock:
            reference = self._references.get(field_id)
            if reference is None:
                return None
            if time.monotonic() - reference.inspected_at > self.ttl_seconds:
                self._references.pop(field_id, None)
                return None
            return reference

    def invalidate_source(
        self,
        session_id: str,
        tab_id: Optional[str] = None,
        page_identity: Optional[str] = None,
        form_identity: Optional[str] = None,
    ) -> int:
        removed = 0
        with self._lock:
            for field_id, reference in list(self._references.items()):
                if (
                    reference.session_id == session_id
                    and (tab_id is None or reference.tab_id == tab_id)
                    and (page_identity is None or reference.page_identity == page_identity)
                    and (form_identity is None or reference.form_identity == form_identity)
                ):
                    self._references.pop(field_id, None)
                    removed += 1
        return removed


class FormDraftRegistry:
    def __init__(self, ttl_seconds: float = 1800.0, max_drafts: int = 20) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_drafts = max_drafts
        self._drafts: dict[tuple[str, str], FormDraft] = {}
        self._lock = threading.Lock()

    def get(self, conversation_id: str, form_identity: str) -> Optional[FormDraft]:
        key = (conversation_id, form_identity)
        with self._lock:
            draft = self._drafts.get(key)
            if draft is None:
                return None
            if time.monotonic() - draft.updated_at > self.ttl_seconds:
                self._drafts.pop(key, None)
                return None
            return draft

    def set(self, draft: FormDraft) -> None:
        with self._lock:
            if len(self._drafts) >= self.max_drafts:
                oldest = min(self._drafts, key=lambda key: self._drafts[key].updated_at)
                self._drafts.pop(oldest, None)
            self._drafts[(draft.conversation_id, draft.form_identity)] = draft

    def clear(self, conversation_id: str, form_identity: str) -> bool:
        with self._lock:
            return self._drafts.pop((conversation_id, form_identity), None) is not None

    def resolve_for_conversation(self, conversation_id: str) -> Optional[FormDraft]:
        with self._lock:
            drafts = [
                draft
                for (draft_conversation, _), draft in self._drafts.items()
                if draft_conversation == conversation_id
            ]
        if len(drafts) != 1:
            return None
        draft = drafts[0]
        if time.monotonic() - draft.updated_at > self.ttl_seconds:
            with self._lock:
                for key, candidate in list(self._drafts.items()):
                    if candidate is draft:
                        self._drafts.pop(key, None)
            return None
        return draft

    def rebind_identity(
        self,
        conversation_id: str,
        old_identity: str,
        form_identity: str,
        session_id: str,
        tab_id: str,
        page_identity: str,
    ) -> Optional[FormDraft]:
        with self._lock:
            draft = self._drafts.pop((conversation_id, old_identity), None)
            if draft is None:
                return None
            draft.form_identity = form_identity
            draft.session_id = session_id
            draft.tab_id = tab_id
            draft.page_identity = page_identity
            draft.updated_at = time.monotonic()
            self._drafts[(conversation_id, form_identity)] = draft
            return draft

    def invalidate_source(self, session_id: str, tab_id: Optional[str] = None, page_identity: Optional[str] = None) -> int:
        removed = 0
        with self._lock:
            for key, draft in list(self._drafts.items()):
                if draft.session_id and draft.session_id == session_id and (
                    tab_id is None or not draft.tab_id or draft.tab_id == tab_id
                ) and (
                    page_identity is None or not draft.page_identity or draft.page_identity == page_identity
                ):
                    self._drafts.pop(key, None)
                    removed += 1
        return removed

    def bind_source(
        self,
        conversation_id: str,
        form_identity: str,
        session_id: str,
        tab_id: str,
        page_identity: str,
    ) -> Optional[FormDraft]:
        draft = self.get(conversation_id, form_identity)
        if draft is None:
            return None
        if draft.session_id and (
            draft.session_id != session_id
            or draft.tab_id != tab_id
            or draft.page_identity != page_identity
        ):
            return None
        draft.session_id = session_id
        draft.tab_id = tab_id
        draft.page_identity = page_identity
        draft.updated_at = time.monotonic()
        self.set(draft)
        return draft


def validate_draft_value(
    value: str,
    constraints: dict[str, Any],
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not isinstance(value, str):
        return False, ["Value must be text."]
    if constraints.get("required") and not value.strip():
        errors.append("Value is required.")
    if "min_length" in constraints:
        minimum = constraints["min_length"]
        if isinstance(minimum, int) and len(value) < minimum:
            errors.append(f"Minimum length is {minimum}.")
    if "max_length" in constraints:
        maximum = constraints["max_length"]
        if isinstance(maximum, int) and len(value) > maximum:
            errors.append(f"Maximum length is {maximum}.")
    kind = str(constraints.get("kind", "")).casefold()
    if kind in {"number", "integer"} and value.strip():
        try:
            numeric = float(value)
        except ValueError:
            errors.append("Value must be numeric.")
        else:
            if "minimum" in constraints and numeric < float(constraints["minimum"]):
                errors.append(f"Minimum value is {constraints['minimum']}.")
            if "maximum" in constraints and numeric > float(constraints["maximum"]):
                errors.append(f"Maximum value is {constraints['maximum']}.")
            if kind == "integer" and not numeric.is_integer():
                errors.append("Value must be an integer.")
    if kind == "email" and value:
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value):
            errors.append("Value must be a valid email address.")
    if kind == "url" and value:
        parsed = urllib.parse.urlsplit(value)
        if parsed.scheme.lower() not in {"https"} or not parsed.hostname:
            errors.append("Value must be a valid HTTPS URL.")
    if kind == "date" and value:
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            errors.append("Value must use ISO date format YYYY-MM-DD.")
    if "options" in constraints:
        options = constraints["options"]
        if not isinstance(options, list):
            errors.append("Allowed options constraint is unsupported.")
        elif value not in options:
            errors.append("Value must match an allowed option.")
    if "unsupported" in constraints:
        errors.append("Unsupported constraint: " + str(constraints["unsupported"]))
    return not errors, errors


class ManagedBrowserFormInspectionTool(BaseTool):
    permission_level = PermissionLevel.READ_ONLY
    surface_task_result_data = True

    def __init__(self, provider: Any, settings: Any) -> None:
        super().__init__("computer_managed_browser_form_inspection", "Inspect visible managed-page form fields.")
        self.provider = provider
        self.settings = settings

    def execute(self, session_id: str, **kwargs: Any) -> ToolResult:
        if not is_task_executor_invocation():
            return ToolResult(False, "Managed form inspection must use TaskExecutor.", error="TASK_EXECUTOR_REQUIRED")
        if not getattr(self.settings, "computer_managed_browser_sessions_enabled", False):
            return ToolResult(False, "Managed browser sessions are disabled.", error="MANAGED_BROWSER_DISABLED")
        sessions = getattr(self.provider, "_sessions", None) or getattr(self.provider, "sessions", None)
        if not isinstance(sessions, dict) or session_id not in sessions:
            return ToolResult(False, "Managed browser session is unavailable.", error="SESSION_UNAVAILABLE")
        inspect = getattr(self.provider, "inspect_form", None)
        if callable(inspect):
            result = inspect(session_id)
        else:
            result = ComputerControlResult(True, "inspect_managed_browser_form", data={
                "fields": [],
                "content_available": False,
            })
        if not isinstance(result, ComputerControlResult) or not result.success:
            error = result.error if isinstance(result, ComputerControlResult) else None
            return ToolResult(False, error.message if error else "Form inspection failed.", error=(error.code if error else "FORM_FAILED").upper())
        return ToolResult(True, "Managed-page form fields inspected.", data={"browser_form_inspection": result.data})


class ManagedBrowserFormDraftTool(BaseTool):
    permission_level = PermissionLevel.READ_ONLY
    surface_task_result_data = True

    def __init__(self, drafts: FormDraftRegistry) -> None:
        super().__init__("computer_managed_browser_form_draft", "Prepare a process-local manual-entry form draft.")
        self.drafts = drafts

    def execute(
        self,
        action: str,
        conversation_id: str,
        form_identity: str,
        field_id: Optional[str] = None,
        value: Optional[str] = None,
        constraints: Optional[dict[str, Any]] = None,
        session_id: Optional[str] = None,
        tab_id: Optional[str] = None,
        page_identity: Optional[str] = None,
        **kwargs: Any,
    ) -> ToolResult:
        if not is_task_executor_invocation():
            return ToolResult(False, "Form drafts must use TaskExecutor.", error="TASK_EXECUTOR_REQUIRED")
        if action not in {"create", "update", "remove", "show", "clear"}:
            return ToolResult(False, "Form draft action is invalid.", error="INVALID_REQUEST")
        key_text = f"{field_id or ''} {form_identity}"
        if _SENSITIVE.search(key_text):
            return ToolResult(False, "Sensitive fields cannot be drafted.", error="SENSITIVE_FIELD")
        if action == "clear":
            return ToolResult(True, "Form draft cleared.", data={"cleared": self.drafts.clear(conversation_id, form_identity)})
        draft = self.drafts.get(conversation_id, form_identity)
        if draft is None and form_identity == "managed-current-form":
            draft = self.drafts.resolve_for_conversation(conversation_id)
        if action == "create":
            if draft is None:
                draft = FormDraft(
                    conversation_id,
                    session_id or "",
                    tab_id or "",
                    page_identity or "",
                    form_identity,
                )
                self.drafts.set(draft)
        elif draft is not None and (session_id or tab_id or page_identity):
            bound = self.drafts.bind_source(
                conversation_id,
                form_identity,
                session_id or draft.session_id,
                tab_id or draft.tab_id,
                page_identity or draft.page_identity,
            )
            if bound is None:
                return ToolResult(False, "Form draft source changed.", error="STALE_DRAFT")
            draft = bound
        if draft is None:
            return ToolResult(False, "There is no active form draft.", error="DRAFT_NOT_FOUND")
        if action == "show":
            return ToolResult(
                True,
                "Manual-entry form draft preview is available.",
                data={
                    "draft": dict(draft.values),
                    "browser_form_draft": {
                        "draft": dict(draft.values),
                        "explicit_preview": True,
                    },
                },
            )
        if action == "remove":
            if not field_id:
                return ToolResult(False, "Which field should I remove?", error="CLARIFICATION_REQUIRED")
            draft.values.pop(field_id, None)
            draft.updated_at = time.monotonic()
            self.drafts.set(draft)
            return ToolResult(True, "Form draft field removed.", data={"draft": dict(draft.values)})
        if action == "update":
            if not field_id:
                return ToolResult(False, "Which field should I update?", error="CLARIFICATION_REQUIRED")
            valid, validation_errors = validate_draft_value(
                "" if value is None else value,
                constraints or {},
            )
            if not valid:
                return ToolResult(False, "; ".join(validation_errors), error="INVALID_DRAFT_VALUE")
            draft.values[field_id] = "" if value is None else value
            draft.updated_at = time.monotonic()
            self.drafts.set(draft)
        return ToolResult(True, "Form draft prepared for manual entry.", data={"draft": dict(draft.values)})
