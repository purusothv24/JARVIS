from __future__ import annotations

import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional

from app.core.permissions import PermissionLevel
from app.core.tooling import BaseTool, ToolResult

from .browser_navigation import validate_browser_url


class BrowserWorkflowStatus(str, Enum):
    PENDING = "Pending"
    RUNNING = "Running"
    AWAITING_CONFIRMATION = "Awaiting confirmation"
    AWAITING_CLARIFICATION = "Awaiting clarification"
    COMPLETED = "Completed"
    FAILED = "Failed"
    CANCELLED = "Cancelled"
    TIMED_OUT = "Timed out"


class BrowserWorkflowStepStatus(str, Enum):
    PENDING = "Pending"
    RUNNING = "Running"
    AWAITING_CONFIRMATION = "Awaiting confirmation"
    COMPLETED = "Completed"
    FAILED = "Failed"
    SKIPPED = "Skipped"
    UNCERTAIN = "Uncertain"


@dataclass(slots=True)
class BrowserWorkflowStep:
    step_id: str
    description: str
    tool_name: str
    parameters: dict[str, Any]
    depends_on: tuple[str, ...] = ()
    required_capabilities: tuple[str, ...] = ()
    result_bindings: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    state: BrowserWorkflowStepStatus = BrowserWorkflowStepStatus.PENDING
    result: dict[str, Any] = field(default_factory=dict)
    operation_key: str = ""


@dataclass(slots=True)
class BrowserWorkflow:
    workflow_id: str
    objective: str
    conversation_id: str
    steps: list[BrowserWorkflowStep]
    created_at: datetime
    deadline: float
    status: BrowserWorkflowStatus = BrowserWorkflowStatus.PENDING
    current_step_index: int = 0
    pending_confirmation_token: Optional[str] = None
    pending_step_timeout_seconds: Optional[float] = None
    pending_clarification: Optional[str] = None
    cancellation: threading.Event = field(default_factory=threading.Event)
    intermediate_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    executed_operation_keys: set[str] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class BrowserWorkflowRequest:
    recognized: bool
    objective: str = ""
    steps: tuple[BrowserWorkflowStep, ...] = ()
    clarification: Optional[str] = None
    error: Optional[str] = None
    form_assistance: bool = False


class BrowserWorkflowRegistry:
    def __init__(self, *, clock: Callable[[], float] = time.monotonic, max_workflows: int = 50) -> None:
        if isinstance(max_workflows, bool) or not isinstance(max_workflows, int) or max_workflows < 1:
            raise ValueError("Browser workflow registry limit is invalid.")
        self.clock = clock
        self.max_workflows = max_workflows
        self._workflows: dict[str, BrowserWorkflow] = {}
        self._order: list[str] = []
        self._lock = threading.RLock()

    def create(
        self,
        request: BrowserWorkflowRequest,
        conversation_id: str,
        *,
        timeout_seconds: float,
        max_steps: int,
    ) -> BrowserWorkflow:
        if not request.recognized or (not request.steps and not request.clarification):
            raise ValueError("A recognized workflow or clarification is required.")
        if len(request.steps) > max_steps:
            raise ValueError(f"Workflow exceeds the configured maximum of {max_steps} steps.")
        now = self.clock()
        workflow = BrowserWorkflow(
            workflow_id=f"browser-workflow-{uuid.uuid4().hex[:12]}",
            objective=request.objective,
            conversation_id=conversation_id,
            steps=list(request.steps),
            created_at=datetime.now(timezone.utc),
            deadline=now + timeout_seconds,
            status=(
                BrowserWorkflowStatus.AWAITING_CLARIFICATION
                if request.clarification
                else BrowserWorkflowStatus.PENDING
            ),
            pending_clarification=request.clarification,
        )
        with self._lock:
            self._workflows[workflow.workflow_id] = workflow
            self._order.append(workflow.workflow_id)
            while len(self._order) > self.max_workflows:
                expired = self._order.pop(0)
                self._workflows.pop(expired, None)
        return workflow

    def set_plan(
        self,
        workflow: BrowserWorkflow,
        request: BrowserWorkflowRequest,
        *,
        max_steps: int,
    ) -> None:
        if not request.recognized or not request.steps:
            raise ValueError("A completed workflow plan must contain executable steps.")
        if len(request.steps) > max_steps:
            raise ValueError(f"Workflow exceeds the configured maximum of {max_steps} steps.")
        with self._lock:
            workflow.objective = request.objective
            workflow.steps = list(request.steps)
            workflow.current_step_index = 0
            workflow.pending_clarification = None
            workflow.status = BrowserWorkflowStatus.PENDING

    def get(self, workflow_id: str) -> Optional[BrowserWorkflow]:
        with self._lock:
            return self._workflows.get(workflow_id)

    def active_for_conversation(self, conversation_id: str) -> Optional[BrowserWorkflow]:
        terminal = {
            BrowserWorkflowStatus.COMPLETED,
            BrowserWorkflowStatus.FAILED,
            BrowserWorkflowStatus.CANCELLED,
            BrowserWorkflowStatus.TIMED_OUT,
        }
        with self._lock:
            for workflow_id in reversed(self._order):
                workflow = self._workflows.get(workflow_id)
                if (
                    workflow is not None
                    and workflow.conversation_id == conversation_id
                    and workflow.status not in terminal
                ):
                    return workflow
        return None

    def latest_for_conversation(self, conversation_id: str) -> Optional[BrowserWorkflow]:
        with self._lock:
            for workflow_id in reversed(self._order):
                workflow = self._workflows.get(workflow_id)
                if workflow is not None and workflow.conversation_id == conversation_id:
                    return workflow
        return None

    def cancel(self, workflow: BrowserWorkflow) -> None:
        with self._lock:
            workflow.cancellation.set()
            workflow.status = BrowserWorkflowStatus.CANCELLED
            workflow.pending_confirmation_token = None
            workflow.pending_step_timeout_seconds = None
            for step in workflow.steps:
                if step.state in {
                    BrowserWorkflowStepStatus.PENDING,
                    BrowserWorkflowStepStatus.AWAITING_CONFIRMATION,
                }:
                    step.state = BrowserWorkflowStepStatus.SKIPPED

    def snapshot(self, workflow: BrowserWorkflow) -> dict[str, Any]:
        with self._lock:
            current = (
                workflow.steps[workflow.current_step_index]
                if workflow.current_step_index < len(workflow.steps)
                else None
            )
            return {
                "workflow_id": workflow.workflow_id,
                "objective": workflow.objective,
                "status": workflow.status.value,
                "current_step": current.step_id if current else None,
                "current_step_index": workflow.current_step_index,
                "step_count": len(workflow.steps),
                "steps": [
                    {
                        "id": step.step_id,
                        "description": step.description,
                        "tool_name": step.tool_name,
                        "depends_on": list(step.depends_on),
                        "required_capabilities": list(step.required_capabilities),
                        "state": step.state.value,
                    }
                    for step in workflow.steps
                ],
                "pending_confirmation": workflow.pending_confirmation_token is not None,
                "pending_clarification": workflow.pending_clarification,
                "cancelled": workflow.cancellation.is_set(),
                "deadline": workflow.deadline,
            }


_SINGLE_SITE_REQUEST = re.compile(
    r"^(?:please\s+)?open\s+(?P<destination>.+?)(?:\s+and\s+|,\s*)"
    r"(?P<action>show\s+me\s+(?:the\s+)?available\s+links|"
    r"list\s+(?:its\s+)?headings|show\s+(?:me\s+)?(?:its\s+)?headings|"
    r"list\s+the\s+headings|inspect\s+(?:the\s+)?page|"
    r"read\s+(?:the\s+)?page|inspect\s+the\s+page\s+and\s+"
    r"show\s+me\s+its\s+available\s+links)[.!?]*$",
    re.IGNORECASE,
)
_MULTI_SITE_REQUEST = re.compile(
    r"^(?:please\s+)?open\s+(?P<first>.+?)\s+and\s+(?P<second>.+?)"
    r"\s+in\s+separate\s+tabs\s+and\s+show\s+(?:me\s+)?their\s+(?:page\s+)?titles[.!?]*$",
    re.IGNORECASE,
)
_MULTI_SESSION_REQUEST = re.compile(
    r"^(?:please\s+)?open\s+(?P<first>.+?)\s+and\s+(?P<second>.+?)"
    r"\s+in\s+separate\s+sessions\s+and\s+show\s+(?:me\s+)?their\s+(?:page\s+)?titles[.!?]*$",
    re.IGNORECASE,
)
_LINK_WORKFLOW_REQUEST = re.compile(
    r"^(?:please\s+)?follow\s+(?:the\s+)?(?P<reference>.+?)\s+link\s+and\s+"
    r"read\s+(?:the\s+)?destination\s+page[.!?]*$",
    re.IGNORECASE,
)
_SWITCH_INSPECT_REQUEST = re.compile(
    r"^(?:please\s+)?switch\s+to\s+(?:the\s+)?(?P<reference>.+?)\s+"
    r"tab\s+and\s+inspect\s+(?:the\s+)?(?:web)?page[.!?]*$",
    re.IGNORECASE,
)
_FORM_WORKFLOW_REQUEST = re.compile(
    r"^(?:please\s+)?open\s+(?:this|the)\s+form\s+and\s+help\s+me\s+"
    r"(?:prepare|provide)\s+(?:the\s+)?required\s+information[.!?]*$",
    re.IGNORECASE,
)
_GENERIC_SITE_REQUEST = re.compile(
    r"^(?:please\s+)?open\s+(?:a|the)\s+website\s+and\s+"
    r"(?:list|show)\s+(?:its\s+)?headings[.!?]*$",
    re.IGNORECASE,
)
_GENERIC_MULTI_SITE_REQUEST = re.compile(
    r"^(?:please\s+)?open\s+(?:two|2)\s+websites?\s+in\s+separate\s+tabs\s+"
    r"and\s+show\s+(?:me\s+)?their\s+(?:page\s+)?titles[.!?]*$",
    re.IGNORECASE,
)
_GENERIC_MULTI_SESSION_REQUEST = re.compile(
    r"^(?:please\s+)?open\s+(?:two|2)\s+websites?\s+in\s+separate\s+sessions\s+"
    r"and\s+show\s+(?:me\s+)?their\s+(?:page\s+)?titles[.!?]*$",
    re.IGNORECASE,
)


def _destination_url(value: str) -> str:
    destination = " ".join(value.strip().split()).rstrip(", .!?")
    if not destination or destination.casefold() in {
        "a website",
        "the website",
        "a page",
        "the page",
        "this form",
        "the form",
    }:
        raise ValueError("A specific public website destination is required.")
    if "://" not in destination:
        if " " in destination:
            raise ValueError("The website destination is ambiguous.")
        if "." not in destination:
            known_domains = {
                "github": "github.com",
                "python": "python.org",
                "wikipedia": "wikipedia.org",
                "mozilla": "mozilla.org",
                "example": "example.com",
            }
            destination = known_domains.get(destination.casefold(), f"{destination}.com")
        destination = f"https://{destination}"
    return validate_browser_url(destination)


def _step(
    step_id: str,
    description: str,
    tool_name: str,
    parameters: dict[str, Any],
    *,
    depends_on: tuple[str, ...] = (),
    bindings: Optional[dict[str, tuple[Any, ...]]] = None,
) -> BrowserWorkflowStep:
    return BrowserWorkflowStep(
        step_id=step_id,
        description=description,
        tool_name=tool_name,
        parameters=parameters,
        depends_on=depends_on,
        required_capabilities=("managed_browser_sessions",),
        result_bindings=bindings or {},
        operation_key=f"{tool_name}:{step_id}",
    )


def _active_session_ids(provider: Any) -> list[str]:
    sessions = getattr(provider, "_sessions", None)
    if sessions is None:
        sessions = getattr(provider, "sessions", None)
    if not isinstance(sessions, dict):
        return []
    return [
        session_id
        for session_id, session in sessions.items()
        if (
            session.get("active", True)
            if isinstance(session, dict)
            else getattr(session, "active", True)
        )
    ]


def _active_tab_id(provider: Any, session_id: str) -> Optional[str]:
    sessions = getattr(provider, "_sessions", None)
    if sessions is None:
        sessions = getattr(provider, "sessions", None)
    session = sessions.get(session_id) if isinstance(sessions, dict) else None
    if isinstance(session, dict):
        tab = session.get("tabs")
        if isinstance(tab, dict):
            return tab.get("tab_id")
        pages = session.get("pages")
        return next(iter(pages), None) if isinstance(pages, dict) else None
    selected_ids = getattr(provider, "selected_tab_ids", {})
    if isinstance(selected_ids, dict) and selected_ids.get(session_id):
        return selected_ids[session_id]
    tabs = getattr(session, "tabs", ())
    return tabs[0].tab_id if tabs else None


def _multi_session_steps(destinations: tuple[str, str]) -> tuple[BrowserWorkflowStep, ...]:
    steps: list[BrowserWorkflowStep] = []
    for index, destination in enumerate(destinations, 1):
        create_id = f"open-{index}"
        inspect_id = f"inspect-{index}"
        steps.append(
            _step(
                create_id,
                f"Open {destination} in its own JARVIS-managed session.",
                "computer_managed_browser_create",
                {"url": destination},
            )
        )
        steps.append(
            _step(
                inspect_id,
                f"Read the title of {destination}.",
                "computer_managed_browser_page_inspection",
                {"session_id": f"$result:{create_id}"},
                depends_on=(create_id,),
                bindings={"session_id": (create_id, "browser_session_created", "session_id")},
            )
        )
    return tuple(steps)


def _multi_tab_steps(
    destinations: tuple[str, str],
    *,
    provider: Any,
) -> tuple[Optional[tuple[BrowserWorkflowStep, ...]], Optional[str]]:
    session_ids = _active_session_ids(provider)
    if len(session_ids) > 1:
        return None, "There are multiple managed browser sessions. Close all but one or request separate sessions."

    first_url, second_url = destinations
    if session_ids:
        session_id = session_ids[0]
        first_tab_id = _active_tab_id(provider, session_id)
        if not isinstance(first_tab_id, str) or not first_tab_id:
            return None, "I couldn't identify the active tab in the managed browser session."
        first_step = _step(
            "navigate-first",
            f"Navigate the selected managed tab to {first_url}.",
            "computer_managed_browser_tab_navigation",
            {
                "session_id": session_id,
                "tab_id": first_tab_id,
                "destination": first_url,
            },
        )
        create_step = _step(
            "create-second-tab",
            "Create a second tab in the same managed browser session.",
            "computer_managed_browser_tabs",
            {"operation": "create", "reference": None},
            depends_on=("navigate-first",),
        )
        second_navigation = _step(
            "navigate-second",
            f"Navigate the new managed tab to {second_url}.",
            "computer_managed_browser_tab_navigation",
            {
                "session_id": session_id,
                "tab_id": "$result:create-second-tab",
                "destination": second_url,
            },
            depends_on=("create-second-tab",),
            bindings={"tab_id": ("create-second-tab", "managed_tabs", "selected_tab_id")},
        )
        first_inspection = _step(
            "inspect-first",
            f"Inspect the title of {first_url}.",
            "computer_managed_browser_page_inspection",
            {"session_id": session_id, "tab_id": first_tab_id},
            depends_on=("navigate-second",),
        )
        second_inspection = _step(
            "inspect-second",
            f"Inspect the title of {second_url}.",
            "computer_managed_browser_page_inspection",
            {"session_id": session_id, "tab_id": "$result:create-second-tab"},
            depends_on=("navigate-second",),
            bindings={"tab_id": ("create-second-tab", "managed_tabs", "selected_tab_id")},
        )
        return (
            first_step,
            create_step,
            second_navigation,
            first_inspection,
            second_inspection,
        ), None

    create_first = _step(
        "open-first",
        f"Open {first_url} in a JARVIS-managed browser session.",
        "computer_managed_browser_create",
        {"url": first_url},
    )
    create_second = _step(
        "create-second-tab",
        "Create a second tab in the same managed browser session.",
        "computer_managed_browser_tabs",
        {"operation": "create", "reference": None},
        depends_on=("open-first",),
    )
    navigate_second = _step(
        "navigate-second",
        f"Navigate the new managed tab to {second_url}.",
        "computer_managed_browser_tab_navigation",
        {
            "session_id": "$result:open-first",
            "tab_id": "$result:create-second-tab",
            "destination": second_url,
        },
        depends_on=("create-second-tab",),
        bindings={
            "session_id": ("open-first", "browser_session_created", "session_id"),
            "tab_id": ("create-second-tab", "managed_tabs", "selected_tab_id"),
        },
    )
    inspect_first = _step(
        "inspect-first",
        f"Inspect the title of {first_url}.",
        "computer_managed_browser_page_inspection",
        {
            "session_id": "$result:open-first",
            "tab_id": "$result:open-first",
        },
        depends_on=("navigate-second",),
        bindings={
            "session_id": ("open-first", "browser_session_created", "session_id"),
            "tab_id": ("open-first", "browser_session_created", "tabs", 0, "tab_id"),
        },
    )
    inspect_second = _step(
        "inspect-second",
        f"Inspect the title of {second_url}.",
        "computer_managed_browser_page_inspection",
        {
            "session_id": "$result:open-first",
            "tab_id": "$result:create-second-tab",
        },
        depends_on=("navigate-second",),
        bindings={
            "session_id": ("open-first", "browser_session_created", "session_id"),
            "tab_id": ("create-second-tab", "managed_tabs", "selected_tab_id"),
        },
    )
    return (
        create_first,
        create_second,
        navigate_second,
        inspect_first,
        inspect_second,
    ), None


def plan_browser_workflow(
    text: str,
    *,
    provider: Any,
    link_registry: Any,
) -> BrowserWorkflowRequest:
    if not isinstance(text, str):
        return BrowserWorkflowRequest(False)
    normalized = " ".join(text.strip().split())
    if (
        _GENERIC_MULTI_SITE_REQUEST.fullmatch(normalized)
        or _GENERIC_MULTI_SESSION_REQUEST.fullmatch(normalized)
    ):
        return BrowserWorkflowRequest(
            True,
            objective=normalized,
            clarification="Which two public websites should I open?",
        )
    if _GENERIC_SITE_REQUEST.fullmatch(normalized):
        return BrowserWorkflowRequest(
            True,
            objective=normalized,
            clarification="Which public website should I open?",
        )
    form_match = _FORM_WORKFLOW_REQUEST.fullmatch(normalized)
    if form_match:
        return BrowserWorkflowRequest(
            True,
            objective="Inspect the current managed form and prepare a manual-entry draft.",
            form_assistance=True,
        )

    multi_session = _MULTI_SESSION_REQUEST.fullmatch(normalized)
    multi_tabs = _MULTI_SITE_REQUEST.fullmatch(normalized)
    multi = multi_session or multi_tabs
    if multi:
        try:
            destinations = (
                _destination_url(multi.group("first")),
                _destination_url(multi.group("second")),
            )
        except ValueError as exc:
            return BrowserWorkflowRequest(True, objective=normalized, clarification=str(exc))
        if multi_session:
            steps = _multi_session_steps(destinations)
        else:
            steps, clarification = _multi_tab_steps(destinations, provider=provider)
            if clarification:
                return BrowserWorkflowRequest(True, objective=normalized, clarification=clarification)
            assert steps is not None
        return BrowserWorkflowRequest(
            True,
            objective=(
                "Open two websites in separate JARVIS-managed sessions and show their titles."
                if multi_session
                else "Open two websites in separate tabs in one JARVIS-managed session and show their titles."
            ),
            steps=steps,
        )

    link_match = _LINK_WORKFLOW_REQUEST.fullmatch(normalized)
    if link_match:
        reference = " ".join(link_match.group("reference").split())
        if reference.casefold() in {"docs", "doc"}:
            reference = "documentation"
        resolved, status = (
            link_registry.resolve(reference)
            if link_registry is not None
            else (None, "missing")
        )
        if resolved is None:
            clarification = (
                "Which documentation link should I follow?"
                if status == "ambiguous"
                else "I couldn't find a current inspected documentation link. Inspect the page first."
            )
            return BrowserWorkflowRequest(True, objective=normalized, clarification=clarification)
        navigate_id = "follow-link"
        inspect_id = "inspect-destination"
        return BrowserWorkflowRequest(
            True,
            objective=f"Follow the inspected {resolved.label} link and read its destination page.",
            steps=(
                _step(
                    navigate_id,
                    f"Navigate to the inspected link {resolved.label}.",
                    "computer_managed_browser_link_navigation",
                    {"reference": reference},
                ),
                _step(
                    inspect_id,
                    "Inspect the destination page after navigation.",
                    "computer_managed_browser_page_inspection",
                    {"session_id": resolved.session_id},
                    depends_on=(navigate_id,),
                ),
            ),
        )

    switch_match = _SWITCH_INSPECT_REQUEST.fullmatch(normalized)
    if switch_match:
        session_ids = _active_session_ids(provider)
        if not session_ids:
            return BrowserWorkflowRequest(
                True,
                objective=normalized,
                clarification="Open a JARVIS-managed browser session before switching tabs.",
            )
        if len(session_ids) != 1:
            return BrowserWorkflowRequest(
                True,
                objective=normalized,
                clarification="Tab switching requires one unambiguous JARVIS-managed session.",
            )
        switch_id = "switch-tab"
        inspect_id = "inspect-selected-tab"
        return BrowserWorkflowRequest(
            True,
            objective=normalized,
            steps=(
                _step(
                    switch_id,
                    f"Switch to the tab matching {switch_match.group('reference')}.",
                    "computer_managed_browser_tabs",
                    {"operation": "switch", "reference": switch_match.group("reference")},
                ),
                _step(
                    inspect_id,
                    "Inspect the selected managed webpage.",
                    "computer_managed_browser_page_inspection",
                    {"session_id": session_ids[0]},
                    depends_on=(switch_id,),
                ),
            ),
        )

    single = _SINGLE_SITE_REQUEST.fullmatch(normalized)
    if single:
        try:
            destination = _destination_url(single.group("destination"))
        except ValueError as exc:
            return BrowserWorkflowRequest(True, objective=normalized, clarification=str(exc))
        action = single.group("action").casefold()
        output = "available links" if "link" in action else "headings" if "heading" in action else "page content"
        create_id = "open-site"
        inspect_id = "inspect-site"
        return BrowserWorkflowRequest(
            True,
            objective=f"Open {destination} and show its {output}.",
            steps=(
                _step(
                    create_id,
                    f"Open {destination} in an isolated JARVIS-managed session.",
                    "computer_managed_browser_create",
                    {"url": destination},
                ),
                _step(
                    inspect_id,
                    f"Inspect the page for {output}.",
                    "computer_managed_browser_page_inspection",
                    {"session_id": f"$result:{create_id}"},
                    depends_on=(create_id,),
                    bindings={"session_id": (create_id, "browser_session_created", "session_id")},
                ),
            ),
        )
    return BrowserWorkflowRequest(False)


_LEGACY_WORKFLOW = re.compile(
    r"^(?:please\s+)?open\s+(?P<destination>.+?)\s*,?\s*"
    r"(?:inspect the page and show me its available links|inspect the page)[.!?]*$",
    re.IGNORECASE,
)


def parse_workflow_request(text: str) -> Optional[str]:
    if not isinstance(text, str):
        return None
    match = _LEGACY_WORKFLOW.fullmatch(" ".join(text.strip().split()))
    if match is None:
        return None
    try:
        return _destination_url(match.group("destination"))
    except ValueError:
        return None


class ManagedBrowserWorkflowTool(BaseTool):
    permission_level = PermissionLevel.HIGH_RISK

    def __init__(self, provider: Any, settings: Any) -> None:
        super().__init__("computer_managed_browser_workflow", "Run bounded managed-browser workflows.")
        self.provider = provider
        self.settings = settings

    def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(
            False,
            "Browser workflows must be coordinated as individual TaskEngine operations.",
            error="WORKFLOW_COORDINATOR_REQUIRED",
        )
