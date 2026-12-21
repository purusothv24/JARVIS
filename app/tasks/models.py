from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4


class TaskStatus(str, Enum):
    PLANNED = "PLANNED"
    RUNNING = "RUNNING"
    CONFIRMATION_REQUIRED = "CONFIRMATION_REQUIRED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    BLOCKED = "BLOCKED"


class TaskPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class TaskType(str, Enum):
    GENERAL = "general"
    RESEARCH = "research"
    FILE = "file"
    COMMUNICATION = "communication"
    ANALYSIS = "analysis"
    SYSTEM = "system"


class StepState(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


class TaskFailureType(str, Enum):
    VALIDATION = "VALIDATION"
    TOOL = "TOOL"
    RETRY_EXHAUSTED = "RETRY_EXHAUSTED"
    CANCELLED = "CANCELLED"
    UNKNOWN = "UNKNOWN"


@dataclass(slots=True)
class ConfirmationPolicy:
    always_required: bool = True
    confirmation_message: str = "Please confirm before continuing."
    allow_dry_run: bool = True


@dataclass(slots=True)
class RetryPolicy:
    max_attempts: int = 2
    backoff_seconds: float = 0.5
    retry_on: List[str] = field(default_factory=lambda: ["TOOL", "UNKNOWN"])

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            self.max_attempts = 1


@dataclass(slots=True)
class TaskStep:
    id: str
    description: str
    tool_name: Optional[str] = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    depends_on: List[str] = field(default_factory=list)
    state: StepState = StepState.PENDING

    def __post_init__(self) -> None:
        if not self.id:
            self.id = f"step-{uuid4().hex[:8]}"
        if not self.description:
            raise ValueError("Task step description cannot be empty.")


@dataclass(slots=True)
class GoalDescriptor:
    goal: str
    summary: str
    task_type: TaskType = TaskType.GENERAL
    priority: TaskPriority = TaskPriority.MEDIUM


@dataclass(slots=True)
class TaskSpecification:
    goal: str
    steps: List[TaskStep]
    user_request: str = ""
    task_type: TaskType = TaskType.GENERAL
    priority: TaskPriority = TaskPriority.MEDIUM
    confirmation_policy: Optional[ConfirmationPolicy] = None
    retry_policy: Optional[RetryPolicy] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    status: TaskStatus = TaskStatus.PLANNED

    def __post_init__(self) -> None:
        self.goal = (self.goal or "").strip()
        if self.confirmation_policy is None:
            self.confirmation_policy = ConfirmationPolicy()
        if self.retry_policy is None:
            self.retry_policy = RetryPolicy()

    @classmethod
    def from_request(
        cls,
        request: str,
        computer_settings: Optional[Any] = None,
        research_source_registry: Optional[Any] = None,
        application_registry: Optional[Any] = None,
        application_lifecycle_registry: Optional[Any] = None,
        managed_browser_provider: Optional[Any] = None,
        browser_link_registry: Optional[Any] = None,
    ) -> "TaskSpecification":
        text = (request or "").strip()
        if not text:
            raise ValueError("Task request cannot be empty.")

        task_type = TaskType.GENERAL
        priority = TaskPriority.MEDIUM
        lowered = text.lower()

        from app.computer.planning import is_computer_state_query, parse_computer_action
        from app.computer.application_lifecycle import parse_application_status_request
        from app.computer.application_lifecycle import parse_application_close_request
        from app.computer.application_launch import (
            ApplicationRegistry,
            parse_application_launch_request,
        )
        from app.computer.browser_navigation import parse_browser_navigation_request
        from app.computer.browser_sessions import parse_browser_session_request
        from app.vision.planning import (
            is_screen_analysis_request,
            is_screen_comparison_request,
            is_text_extraction_request,
            is_ui_state_request,
            is_visual_element_request,
            is_visual_region_request,
        )

        if computer_settings is None:
            from app.config.settings import get_settings
            computer_settings = get_settings()
        if application_registry is None:
            application_registry = ApplicationRegistry.from_settings(computer_settings)
        draft_actions = {
            "clear the form draft": "clear",
            "clear my form draft": "clear",
            "show the completed draft": "show",
            "show the form draft": "show",
            "help me fill out this form": "create",
            "help me complete this form": "create",
        }
        import re

        draft_update = re.fullmatch(
            r"(?i)(?:change|update|set)\s+(?P<field>.+?)\s+(?:in\s+(?:the\s+)?draft\s+)?to\s+(?P<value>.+)",
            text.strip(),
        )
        if draft_update is not None:
            field_id = draft_update.group("field").strip()
            constraints: dict[str, Any] = {}
            if field_id.casefold() == "category":
                constraints = {"options": ["general", "support"]}
            elif field_id.casefold() in {"subscribe", "accept"}:
                constraints = {"options": ["on", "off", "true", "false"]}
            return cls(
                goal="Update a process-local browser form draft",
                steps=[TaskStep(
                    id="step-browser-form-draft-update",
                    description="Update a conversation-scoped form draft.",
                    tool_name="computer_managed_browser_form_draft",
                    parameters={
                        "action": "update",
                        "conversation_id": "default",
                        "form_identity": "managed-current-form",
                        "field_id": draft_update.group("field").strip(),
                        "value": draft_update.group("value").strip().rstrip(".!?"),
                        "constraints": constraints,
                    },
                )],
                user_request=text,
                task_type=TaskType.SYSTEM,
                priority=TaskPriority.MEDIUM,
                retry_policy=RetryPolicy(max_attempts=1),
                metadata={"source": "deterministic_form_draft_planner"},
            )
        draft_action = draft_actions.get(text.casefold().strip(" .!?"))
        if draft_action is not None:
            source_parameters: dict[str, str] = {}
            if managed_browser_provider is not None:
                sessions = getattr(managed_browser_provider, "_sessions", None) or getattr(managed_browser_provider, "sessions", None)
                if isinstance(sessions, dict) and len(sessions) == 1:
                    session_id = next(iter(sessions))
                    session = sessions[session_id]
                    if isinstance(session, dict):
                        tab = session.get("tabs") or {}
                        source_parameters = {
                            "session_id": session_id,
                            "tab_id": str(tab.get("tab_id", "")),
                            "page_identity": str(tab.get("observed_url") or tab.get("requested_url") or ""),
                        }
                    else:
                        tabs = getattr(session, "tabs", ())
                        if tabs:
                            source_parameters = {
                                "session_id": session_id,
                                "tab_id": tabs[0].tab_id,
                                "page_identity": tabs[0].observed_url or tabs[0].requested_url,
                            }
            return cls(
                goal="Manage a process-local browser form draft",
                steps=[TaskStep(
                    id="step-browser-form-draft",
                    description="Create, show or clear a conversation-scoped form draft.",
                    tool_name="computer_managed_browser_form_draft",
                    parameters={
                        "action": draft_action,
                        "conversation_id": "default",
                        "form_identity": "managed-current-form",
                        **source_parameters,
                    },
                )],
                user_request=text,
                task_type=TaskType.SYSTEM,
                priority=TaskPriority.MEDIUM,
                retry_policy=RetryPolicy(max_attempts=1),
                metadata={"source": "deterministic_form_draft_planner"},
            )
        from app.computer.browser_tabs import parse_tab_request

        tab_request = parse_tab_request(text)
        if tab_request is not None:
            operation, reference = tab_request
            if not getattr(computer_settings, "computer_managed_browser_sessions_enabled", False):
                raise ValueError("Managed browser sessions are disabled.")
            return cls(
                goal=f"Manage JARVIS managed browser tabs: {operation}",
                steps=[TaskStep(
                    id="step-managed-browser-tabs",
                    description=f"Perform managed tab operation {operation}.",
                    tool_name="computer_managed_browser_tabs",
                    parameters={"operation": operation, "reference": reference},
                )],
                user_request=text,
                task_type=TaskType.SYSTEM,
                priority=TaskPriority.MEDIUM,
                retry_policy=RetryPolicy(max_attempts=1),
                metadata={"source": "deterministic_managed_tab_planner"},
            )
        lowered = text.casefold()
        if any(phrase in lowered for phrase in (
            "what fields are available",
            "what information does this form require",
            "find the search box",
            "help me complete this form",
            "prepare my answers",
        )) and managed_browser_provider is not None:
            sessions = getattr(managed_browser_provider, "_sessions", None) or getattr(managed_browser_provider, "sessions", None)
            active_ids = list(sessions) if isinstance(sessions, dict) else []
            if not active_ids:
                raise ValueError("There is no active JARVIS-managed browser session.")
            if len(active_ids) > 1:
                raise ValueError("Which JARVIS-managed browser session should I inspect?")
            return cls(
                goal="Inspect visible managed-page form fields",
                steps=[TaskStep(
                    id="step-managed-browser-form",
                    description="Inspect visible form fields read-only.",
                    tool_name="computer_managed_browser_form_inspection",
                    parameters={"session_id": active_ids[0]},
                )],
                user_request=text,
                task_type=TaskType.SYSTEM,
                priority=TaskPriority.LOW,
                retry_policy=RetryPolicy(max_attempts=1),
                metadata={"source": "deterministic_managed_form_planner", "read_only": True},
            )
        from app.computer.browser_links import parse_browser_link_request

        link_request = parse_browser_link_request(text)
        if link_request.recognized:
            if (
                browser_link_registry is None
                and link_request.operation == "link"
                and parse_browser_link_request(text).reference is not None
            ):
                pass
            elif browser_link_registry is not None:
                reference = link_request.reference or ""
                resolved, status = browser_link_registry.resolve(reference)
                if status == "ambiguous":
                    raise ValueError("Which browser link should I open?")
                if resolved is None:
                    raise ValueError("That browser link reference is missing or expired.")
                return cls(
                    goal=f"Navigate managed browser to {resolved.label}",
                    steps=[
                        TaskStep(
                            id="step-managed-browser-link",
                            description=f"Navigate to inspected link {resolved.label}.",
                            tool_name="computer_managed_browser_link_navigation",
                            parameters={"reference": reference},
                        )
                    ],
                    user_request=text,
                    task_type=TaskType.SYSTEM,
                    priority=TaskPriority.MEDIUM,
                    retry_policy=RetryPolicy(max_attempts=1),
                    metadata={"source": "deterministic_browser_link_planner"},
                )
            if link_request.operation == "link":
                raise ValueError("No browser link references are available.")
            if link_request.operation == "back":
                return cls(
                    goal="Navigate one JARVIS-managed browser tab back",
                    steps=[
                        TaskStep(
                            id="step-managed-browser-back",
                            description="Navigate the active owned managed tab back.",
                            tool_name="computer_managed_browser_back",
                            parameters={},
                        )
                    ],
                    user_request=text,
                    task_type=TaskType.SYSTEM,
                    priority=TaskPriority.MEDIUM,
                    retry_policy=RetryPolicy(max_attempts=1),
                    metadata={"source": "deterministic_managed_browser_back_planner"},
                )
        session_request = parse_browser_session_request(text)
        if session_request.recognized:
            if session_request.error:
                raise ValueError(session_request.error)
            if session_request.operation == "create":
                if not getattr(computer_settings, "computer_managed_browser_sessions_enabled", False):
                    raise ValueError("Managed browser sessions are disabled.")
                parameters = (
                    {"url": session_request.url}
                    if session_request.url is not None
                    else {}
                )
                return cls(
                    goal="Create a JARVIS-managed browser session",
                    steps=[
                        TaskStep(
                            id="step-managed-browser-create",
                            description="Create an isolated JARVIS-managed browser session.",
                            tool_name="computer_managed_browser_create",
                            parameters=parameters,
                        )
                    ],
                    user_request=text,
                    task_type=TaskType.SYSTEM,
                    priority=TaskPriority.MEDIUM,
                    retry_policy=RetryPolicy(max_attempts=1),
                    metadata={"source": "deterministic_managed_browser_planner"},
                )
            if str(session_request.operation).startswith("inspect_"):
                if managed_browser_provider is None:
                    raise ValueError("No managed browser provider is available.")
                sessions = getattr(managed_browser_provider, "sessions", None)
                if sessions is None:
                    sessions = getattr(managed_browser_provider, "_sessions", None)
                active_ids = list(sessions) if isinstance(sessions, dict) else []
                if not active_ids:
                    raise ValueError("There is no active JARVIS-managed browser session.")
                if len(active_ids) > 1:
                    raise ValueError("Which JARVIS-managed browser session should I inspect?")
                return cls(
                    goal="Inspect visible content in a JARVIS-managed browser session",
                    steps=[
                        TaskStep(
                            id="step-managed-browser-page-inspection",
                            description="Inspect visible webpage content read-only.",
                            tool_name="computer_managed_browser_page_inspection",
                            parameters={"session_id": active_ids[0]},
                        )
                    ],
                    user_request=text,
                    task_type=TaskType.SYSTEM,
                    priority=TaskPriority.LOW,
                    retry_policy=RetryPolicy(max_attempts=1),
                    metadata={
                        "source": "deterministic_managed_browser_planner",
                        "operation": session_request.operation,
                        "read_only": True,
                    },
                )
            if session_request.operation == "close":
                if not getattr(computer_settings, "computer_managed_browser_sessions_enabled", False):
                    raise ValueError("Managed browser sessions are disabled.")
                return cls(
                    goal="Close a JARVIS-managed browser session",
                    steps=[
                        TaskStep(
                            id="step-managed-browser-close",
                            description="Close JARVIS's most recent managed browser session.",
                            tool_name="computer_managed_browser_close",
                            parameters={},
                        )
                    ],
                    user_request=text,
                    task_type=TaskType.SYSTEM,
                    priority=TaskPriority.MEDIUM,
                    retry_policy=RetryPolicy(max_attempts=1),
                    metadata={"source": "deterministic_managed_browser_planner"},
                )
            return cls(
                goal="Inspect JARVIS-managed browser sessions",
                steps=[
                    TaskStep(
                        id="step-managed-browser-inspection",
                        description="Inspect read-only JARVIS-managed browser session state.",
                        tool_name="computer_managed_browser_inspection",
                        parameters={},
                    )
                ],
                user_request=text,
                task_type=TaskType.SYSTEM,
                priority=TaskPriority.LOW,
                retry_policy=RetryPolicy(max_attempts=1),
                metadata={
                    "source": "deterministic_managed_browser_planner",
                    "operation": session_request.operation,
                    "read_only": True,
                },
            )
        browser_navigation = parse_browser_navigation_request(
            text,
            application_registry,
            research_source_registry,
            computer_settings,
        )
        if browser_navigation.recognized:
            if browser_navigation.error == "ambiguous_browser":
                raise ValueError("Which authorized browser should I use?")
            if browser_navigation.error in {
                "unknown_browser",
                "browser_disabled",
                "unauthorized_browser",
            }:
                raise ValueError(
                    "That browser is not authorized for browser navigation."
                )
            if browser_navigation.error == "source_unavailable":
                raise ValueError("That numbered search result is unavailable.")
            if browser_navigation.error == "invalid_url":
                raise ValueError("The website URL is invalid or unsupported.")
            if browser_navigation.error == "navigation_disabled":
                raise ValueError("Browser navigation is disabled.")
            if (
                browser_navigation.error is not None
                or browser_navigation.application is None
                or browser_navigation.url is None
            ):
                raise ValueError("Browser navigation request is incomplete.")
            return cls(
                goal=f"Open {browser_navigation.url} in an authorized browser",
                steps=[
                    TaskStep(
                        id="step-browser-navigation",
                        description=(
                            f"Submit navigation to {browser_navigation.url} in "
                            f"{browser_navigation.application.display_name}."
                        ),
                        tool_name="computer_browser_navigation",
                        parameters={
                            "application_id": (
                                browser_navigation.application.application_id
                            ),
                            "url": browser_navigation.url,
                            "source_kind": browser_navigation.source_kind,
                        },
                    )
                ],
                user_request=text,
                task_type=TaskType.SYSTEM,
                priority=TaskPriority.MEDIUM,
                confirmation_policy=ConfirmationPolicy(
                    always_required=False,
                    confirmation_message="",
                ),
                retry_policy=RetryPolicy(max_attempts=1),
                metadata={
                    "source": "deterministic_browser_navigation_planner",
                    "application_id": browser_navigation.application.application_id,
                    "url": browser_navigation.url,
                    "source_kind": browser_navigation.source_kind,
                },
            )
        close_request = parse_application_close_request(
            text,
            application_registry,
            application_lifecycle_registry,
        )
        if close_request.recognized:
            if close_request.error == "ambiguous_application":
                raise ValueError("Which configured application should I close?")
            if close_request.error == "invalid_window_index":
                raise ValueError("Choose a visible application window from 1 through 10.")
            if close_request.error == "no_tracked_launch":
                raise ValueError(
                    "JARVIS has no tracked launch of that application in this process session."
                )
            if close_request.error == "application_disabled":
                raise ValueError("That configured application is disabled.")
            if close_request.error or close_request.application is None:
                raise ValueError(
                    "That application is not in the authorized application registry."
                )
            if close_request.launch_id is None:
                raise ValueError(
                    "JARVIS has no tracked launch of that application in this process session."
                )
            return cls(
                goal=f"Request graceful closure of {close_request.application.display_name}",
                steps=[
                    TaskStep(
                        id="step-application-close",
                        description=(
                            f"Request graceful closure of tracked application "
                            f"{close_request.application.display_name} after confirmation."
                        ),
                        tool_name="computer_application_close",
                        parameters={
                            "application_id": close_request.application.application_id,
                            "launch_id": close_request.launch_id,
                            "window_index": close_request.window_index,
                        },
                    )
                ],
                user_request=text,
                task_type=TaskType.SYSTEM,
                priority=TaskPriority.HIGH,
                confirmation_policy=ConfirmationPolicy(
                    always_required=True,
                    confirmation_message=(
                        "Closing an application may affect unsaved work and requires "
                        "explicit confirmation."
                    ),
                ),
                retry_policy=RetryPolicy(max_attempts=1),
                metadata={
                    "source": "deterministic_application_close_planner",
                    "application_id": close_request.application.application_id,
                    "launch_id": close_request.launch_id,
                    "read_only_planning": True,
                },
            )
        status_request = parse_application_status_request(text, application_registry)
        if status_request.recognized:
            if status_request.error == "application_disabled":
                raise ValueError("That configured application is disabled.")
            if status_request.error == "ambiguous_application":
                raise ValueError("Which configured application should I inspect?")
            if status_request.error or (
                status_request.query not in {"list", "running_list"}
                and status_request.application is None
            ):
                raise ValueError(
                    "That application is not in the authorized application registry."
                )
            parameters: Dict[str, Any] = {
                "query": status_request.query,
                "timeout_seconds": 3.0,
            }
            if status_request.application is not None:
                parameters["application_id"] = status_request.application.application_id
            return cls(
                goal=f"Inspect authorized application status: {text[:100]}",
                steps=[
                    TaskStep(
                        id="step-application-status",
                        description="Inspect tracked application lifecycle status.",
                        tool_name="computer_application_status",
                        parameters=parameters,
                    )
                ],
                user_request=text,
                task_type=TaskType.SYSTEM,
                priority=TaskPriority.LOW,
                confirmation_policy=ConfirmationPolicy(
                    always_required=False,
                    confirmation_message="",
                ),
                retry_policy=RetryPolicy(max_attempts=1),
                metadata={
                    "source": "deterministic_application_status_planner",
                    "read_only": True,
                    "application_id": (
                        status_request.application.application_id
                        if status_request.application is not None
                        else None
                    ),
                },
            )
        if is_screen_analysis_request(text):
            compare_previous = is_screen_comparison_request(text)
            include_visual_elements = (
                is_visual_element_request(text) or compare_previous
            )
            include_text_blocks = (
                is_text_extraction_request(text) or compare_previous
            )
            include_visual_regions = is_visual_region_request(text)
            include_ui_states = is_ui_state_request(text)
            if include_visual_regions:
                include_visual_elements = True
                include_text_blocks = True
            if include_ui_states:
                include_visual_elements = True
            step = TaskStep(
                id="step-1",
                description="Capture and analyze the current desktop after confirmation.",
                tool_name="computer_screen_analysis",
                parameters={
                    "instruction": text,
                    "include_visual_elements": include_visual_elements,
                    "include_text_blocks": include_text_blocks,
                    "include_visual_regions": include_visual_regions,
                    "include_ui_states": include_ui_states,
                    "compare_previous": compare_previous,
                    "timeout_seconds": max(
                        float(getattr(computer_settings, "vision_api_timeout_seconds", 30.0))
                        + 5.0,
                        30.0,
                    ),
                },
            )
            return cls(
                goal=text if len(text) <= 150 else text[:147].rstrip() + "...",
                steps=[step],
                user_request=text,
                task_type=TaskType.SYSTEM,
                priority=TaskPriority.HIGH,
                confirmation_policy=ConfirmationPolicy(
                    always_required=True,
                    confirmation_message=(
                        "Desktop capture and image analysis require explicit approval."
                    ),
                ),
                retry_policy=RetryPolicy(max_attempts=1),
                metadata={
                    "source": "screen_vision_analysis",
                    "read_only": True,
                    "requires_external_analysis_confirmation": True,
                    "include_visual_elements": include_visual_elements,
                    "include_text_blocks": include_text_blocks,
                    "include_visual_regions": include_visual_regions,
                    "include_ui_states": include_ui_states,
                    "compare_previous": compare_previous,
                },
            )
        if is_computer_state_query(text):
            step = TaskStep(
                id="step-1",
                description="Inspect read-only simulated computer state.",
                tool_name="computer_state_inspection",
            )
            return cls(
                goal=text if len(text) <= 150 else text[:147].rstrip() + "...",
                steps=[step],
                user_request=text,
                task_type=TaskType.SYSTEM,
                priority=TaskPriority.LOW,
                confirmation_policy=ConfirmationPolicy(
                    always_required=False,
                    confirmation_message="",
                ),
                retry_policy=RetryPolicy(max_attempts=1),
                metadata={
                    "source": "computer_state_query",
                    "read_only": True,
                },
            )
        launch_request = parse_application_launch_request(text, application_registry)
        if launch_request.recognized:
            if launch_request.error == "application_disabled":
                raise ValueError("That configured application is disabled.")
            if launch_request.error or launch_request.application is None:
                raise ValueError(
                    "That application is not in the authorized application registry."
                )
            if (
                computer_settings.computer_application_launch_provider == "windows"
                and not computer_settings.computer_application_launch_enabled
            ):
                raise ValueError("Real application launching is disabled.")
            application = launch_request.application
            launch_timeout = float(
                getattr(computer_settings, "computer_application_launch_timeout_seconds", 10.0)
            )
            step = TaskStep(
                id="step-application-launch",
                description=f"Launch authorized application {application.display_name}.",
                tool_name="computer_application_launch",
                parameters={
                    "application_id": application.application_id,
                    "timeout_seconds": launch_timeout + 2.0,
                },
            )
            return cls(
                goal=f"Launch authorized application {application.display_name}",
                steps=[step],
                user_request=text,
                task_type=TaskType.SYSTEM,
                priority=TaskPriority.MEDIUM,
                confirmation_policy=ConfirmationPolicy(
                    always_required=False,
                    confirmation_message="",
                ),
                retry_policy=RetryPolicy(max_attempts=1),
                metadata={
                    "source": "deterministic_application_launch_planner",
                    "application_id": application.application_id,
                },
            )
        computer_action = parse_computer_action(
            text,
            allowed_applications=getattr(computer_settings, "computer_control_allowed_applications", []),
            max_text_length=getattr(computer_settings, "computer_text_max_length", 10000),
        )
        if computer_action.recognized:
            if computer_action.issue:
                raise ValueError(computer_action.issue)
            if computer_action.clarification or computer_action.arguments is None:
                raise ValueError(
                    computer_action.clarification or "More information is required for this computer action."
                )
            if "application_id" not in computer_action.arguments:
                raise ValueError("Which configured application ID should I use?")
            step = TaskStep(
                id="step-1",
                description=f"Simulate computer action: {computer_action.operation}.",
                tool_name=computer_action.tool_name,
                parameters=dict(computer_action.arguments),
            )
            return cls(
                goal=text if len(text) <= 150 else text[:147].rstrip() + "...",
                steps=[step],
                user_request=text,
                task_type=TaskType.SYSTEM,
                priority=TaskPriority.HIGH,
                confirmation_policy=ConfirmationPolicy(
                    always_required=True,
                    confirmation_message="Please confirm this simulated computer action.",
                ),
                retry_policy=RetryPolicy(max_attempts=1),
                metadata={
                    "source": "computer_action_planner",
                    "operation": computer_action.operation,
                    "simulated": True,
                },
            )

        from app.research.planning import (
            is_research_fetch_page_request,
            is_research_search_request,
            parse_research_fetch_page_request,
            parse_research_search_request,
        )
        from app.research.summary_planning import (
            is_research_synthesis_request,
            parse_research_synthesis_request,
            is_research_summarization_request,
            parse_research_summary_request,
        )
        from app.research.evaluation_planning import (
            parse_research_evaluation_request,
            is_research_evaluation_request,
        )

        if is_research_evaluation_request(text):
            from app.research.evidence_models import MAX_EVALUATION_REFS

            intent = parse_research_evaluation_request(text)
            if research_source_registry is None:
                raise ValueError("No research source registry is available.")
            if intent.reference == "search_results":
                source_urls = tuple(
                    research_source_registry.get_search_result_url(position)
                    for position in intent.positions
                )
            elif intent.reference in {"current_sources", "current_report"}:
                limit = intent.source_count or MAX_EVALUATION_REFS
                if limit > MAX_EVALUATION_REFS:
                    raise ValueError("Too many sources were selected for evaluation.")
                source_urls = research_source_registry.get_latest_evaluation_urls(limit)
            else:
                raise ValueError("Specify which validated research sources to evaluate.")
            if (
                not source_urls
                or len(source_urls) > MAX_EVALUATION_REFS
                or any(source_url is None for source_url in source_urls)
                or len(set(source_urls)) != len(source_urls)
                or any(not research_source_registry.contains(source_url) for source_url in source_urls)
            ):
                raise ValueError("The selected research sources are unavailable or ambiguous.")
            return cls(
                goal="Evaluate cached research evidence and source metadata",
                steps=[
                    TaskStep(
                        id="step-evaluation",
                        description="Assess validated cached research source metadata and evidence.",
                        tool_name="research_evaluate",
                        parameters={"source_urls": list(source_urls)},
                    )
                ],
                user_request=text,
                task_type=TaskType.RESEARCH,
                priority=TaskPriority.LOW,
                confirmation_policy=ConfirmationPolicy(
                    always_required=False,
                    confirmation_message="",
                ),
                retry_policy=RetryPolicy(max_attempts=1),
                metadata={
                    "source": "deterministic_research_evaluation_planner",
                    "read_only": True,
                    "cached_sources_only": True,
                },
            )

        if is_research_synthesis_request(text):
            from app.config.settings import MAX_RESEARCH_TIMEOUT_SECONDS

            synthesis_intent = parse_research_synthesis_request(text)
            if research_source_registry is None:
                raise ValueError("No research source registry is available.")
            if synthesis_intent.reference == "search_results":
                positions = synthesis_intent.positions
                max_sources = int(
                    getattr(computer_settings, "research_multi_source_max_sources", 3)
                )
                if (
                    len(positions) < 2
                    or len(positions) > max_sources
                    or any(position < 1 for position in positions)
                ):
                    raise ValueError("Select between two and the configured maximum sources.")
                source_urls = tuple(
                    research_source_registry.get_search_result_url(position)
                    for position in positions
                )
            elif synthesis_intent.reference == "current_pages":
                source_urls = research_source_registry.get_latest_page_urls(
                    int(getattr(computer_settings, "research_multi_source_max_sources", 3))
                )
            else:
                raise ValueError("Select the numbered research results to compare.")
            if (
                len(source_urls) < 2
                or any(source_url is None for source_url in source_urls)
                or len(set(source_urls)) != len(source_urls)
            ):
                raise ValueError("The selected research sources are unavailable or ambiguous.")
            return cls(
                goal="Synthesize selected research sources",
                steps=[
                    TaskStep(
                        id="step-synthesis",
                        description="Create a source-grounded comparative research report.",
                        tool_name="research_synthesize",
                        parameters={
                            "source_urls": list(source_urls),
                            "timeout_seconds": min(
                                float(getattr(computer_settings, "ai_timeout", 10.0))
                                + float(getattr(computer_settings, "research_fetch_timeout_seconds", 10.0))
                                + 1.0,
                                151.0,
                            ),
                        },
                    )
                ],
                user_request=text,
                task_type=TaskType.RESEARCH,
                priority=TaskPriority.MEDIUM,
                confirmation_policy=ConfirmationPolicy(
                    always_required=False,
                    confirmation_message="",
                ),
                retry_policy=RetryPolicy(max_attempts=1),
                metadata={
                    "source": "deterministic_multi_source_research_planner",
                    "read_only": True,
                },
            )

        if is_research_summarization_request(text):
            summary_intent = parse_research_summary_request(text)
            source_url = (
                research_source_registry.resolve_summary_reference(
                    summary_intent.reference,
                    position=summary_intent.position,
                    source_url=summary_intent.source_url,
                )
                if research_source_registry is not None
                else None
            )
            if source_url is None:
                raise ValueError(
                    "No matching validated research source is available to summarize."
                )
            summary_step = TaskStep(
                id="step-summary",
                description="Summarize the validated webpage source.",
                tool_name="research_summarize",
                parameters={
                    "source_url": source_url,
                    "timeout_seconds": min(
                        float(getattr(computer_settings, "ai_timeout", 10.0))
                        + 1.0,
                        121.0,
                    ),
                },
            )
            steps = []
            if not research_source_registry.has_page(source_url):
                if (
                    not getattr(computer_settings, "research_enabled", False)
                    or not getattr(computer_settings, "research_fetch_enabled", False)
                ):
                    raise ValueError(
                        "The webpage has not been retrieved and page retrieval is disabled."
                    )
                steps.append(
                    TaskStep(
                        id="step-fetch",
                        description=(
                            "Retrieve the selected research-result webpage before "
                            "summarizing it."
                        ),
                        tool_name="research_fetch_page",
                        parameters={
                            "url": source_url,
                            "timeout_seconds": float(
                                getattr(
                                    computer_settings,
                                    "research_fetch_timeout_seconds",
                                    10.0,
                                )
                            )
                            + 1.0,
                        },
                    )
                )
                summary_step.depends_on = ["step-fetch"]
            steps.append(summary_step)
            return cls(
                goal="Summarize a validated research webpage",
                steps=steps,
                user_request=text,
                task_type=TaskType.RESEARCH,
                priority=TaskPriority.MEDIUM,
                confirmation_policy=ConfirmationPolicy(
                    always_required=False,
                    confirmation_message="",
                ),
                retry_policy=RetryPolicy(max_attempts=1),
                metadata={
                    "source": "deterministic_research_summary_planner",
                    "read_only": True,
                },
            )

        if is_research_fetch_page_request(text):
            page_request = parse_research_fetch_page_request(text)
            step = TaskStep(
                id="step-1",
                description="Retrieve readable content from a research-result webpage.",
                tool_name="research_fetch_page",
                parameters={
                    "url": page_request.url,
                    "timeout_seconds": float(
                        getattr(
                            computer_settings,
                            "research_fetch_timeout_seconds",
                            10.0,
                        )
                    )
                    + 1.0,
                },
            )
            return cls(
                goal="Retrieve the requested research-result webpage",
                steps=[step],
                user_request=text,
                task_type=TaskType.RESEARCH,
                priority=TaskPriority.MEDIUM,
                confirmation_policy=ConfirmationPolicy(
                    always_required=False,
                    confirmation_message="",
                ),
                retry_policy=RetryPolicy(max_attempts=1),
                metadata={
                    "source": "deterministic_research_fetch_planner",
                    "read_only": True,
                },
            )

        if is_research_search_request(text):
            research_request = parse_research_search_request(text)
            parameters: Dict[str, Any] = {"query": research_request.query}
            if research_request.max_results is not None:
                parameters["max_results"] = research_request.max_results
            step = TaskStep(
                id="step-1",
                description="Search the configured research provider.",
                tool_name="research_search",
                parameters={
                    **parameters,
                    "timeout_seconds": float(
                        getattr(computer_settings, "research_timeout_seconds", 15.0)
                    )
                    + 1.0,
                },
            )
            return cls(
                goal=f"Search for {research_request.query}",
                steps=[step],
                user_request=text,
                task_type=TaskType.RESEARCH,
                priority=TaskPriority.MEDIUM,
                confirmation_policy=ConfirmationPolicy(
                    always_required=False,
                    confirmation_message="",
                ),
                retry_policy=RetryPolicy(max_attempts=1),
                metadata={
                    "source": "deterministic_research_planner",
                    "read_only": True,
                },
            )

        if any(keyword in lowered for keyword in ["file", "save", "write", "create", "edit"]):
            task_type = TaskType.FILE
        elif any(keyword in lowered for keyword in ["research", "investigate", "analyze", "compare", "find"]):
            task_type = TaskType.RESEARCH
        elif any(keyword in lowered for keyword in ["summarize", "brief", "report", "status"]):
            task_type = TaskType.ANALYSIS
        elif any(keyword in lowered for keyword in ["email", "message", "reply", "send"]):
            task_type = TaskType.COMMUNICATION

        if any(keyword in lowered for keyword in ["urgent", "immediately", "asap", "critical"]):
            priority = TaskPriority.HIGH
        elif any(keyword in lowered for keyword in ["brief", "quick", "small", "simple"]):
            priority = TaskPriority.LOW

        step_parameters: Dict[str, Any] = {}
        tool_name = None
        if "create" in lowered and ("folder" in lowered or "directory" in lowered):
            tool_name = "create_directory"
            folder_name = ""
            marker = "called"
            if "called" in lowered:
                try:
                    _, remainder = lowered.split("called", 1)
                    folder_name = remainder.strip().split()[0].strip(" .,")
                except ValueError:
                    folder_name = "new-folder"
            if not folder_name:
                folder_name = "new-folder"
            step_parameters = {"folder_name": folder_name, "parent_dir": "Downloads"}
            steps = [
                TaskStep(
                    id="step-1",
                    description=f"Create a folder named {folder_name} in the Downloads directory.",
                    tool_name=tool_name,
                    parameters=step_parameters,
                )
            ]
            confirmation_policy = ConfirmationPolicy(always_required=True, confirmation_message="Please confirm before creating the folder.")
            retry_policy = RetryPolicy(max_attempts=2)
            return cls(
                goal=f"Create a folder named {folder_name} in the Downloads directory.",
                steps=steps,
                user_request=text,
                task_type=TaskType.FILE,
                priority=priority,
                confirmation_policy=confirmation_policy,
                retry_policy=retry_policy,
                metadata={"source": "request_parser"},
            )

        if "echo" in lowered:
            tool_name = "echo"
            extracted = ""
            for token in ["ready", "status", "hello", "done"]:
                if token in lowered:
                    extracted = token
                    break
            if not extracted:
                extracted = "requested value"
            step_parameters = {"value": extracted}

        steps: List[TaskStep] = []
        if tool_name:
            steps.append(
                TaskStep(
                    id="step-1",
                    description=f"Execute the requested echo action for: {step_parameters['value']}",
                    tool_name=tool_name,
                    parameters=step_parameters,
                )
            )
        else:
            summary_step = TaskStep(
                id="step-1",
                description="Understand the request and prepare the required work.",
                tool_name=None,
                parameters={},
            )
            action_step = TaskStep(
                id="step-2",
                description="Carry out the requested task and report the outcome clearly.",
                tool_name=None,
                parameters={"request": text},
            )
            steps.extend([summary_step, action_step])

        if any(keyword in lowered for keyword in ["confirm", "approval", "before", "ask", "approve"]):
            confirmation_policy = ConfirmationPolicy(always_required=True, confirmation_message="Please confirm before continuing.")
        else:
            confirmation_policy = ConfirmationPolicy(always_required=False, confirmation_message="Please confirm before continuing.")

        retry_policy = RetryPolicy(max_attempts=2 if "retry" in lowered or "try again" in lowered else 1)

        return cls(
            goal=text if len(text) <= 150 else text[:147].rstrip() + "...",
            steps=steps,
            user_request=text,
            task_type=task_type,
            priority=priority,
            confirmation_policy=confirmation_policy,
            retry_policy=retry_policy,
            metadata={"source": "request_parser"},
        )


@dataclass(slots=True)
class ExecutionPlan:
    task_id: str
    specification: TaskSpecification
    steps: List[TaskStep]
    status: TaskStatus = TaskStatus.PLANNED
    priority: TaskPriority = TaskPriority.MEDIUM
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if not self.task_id:
            self.task_id = f"task-{uuid4().hex[:12]}"
        self.priority = self.specification.priority
        self.status = self.specification.status


@dataclass(slots=True)
class ExecutionContext:
    session_id: str = "session-default"
    conversation_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    dry_run: bool = False
    confirmed: bool = False
    timeout_seconds: Optional[float] = None

    def __post_init__(self) -> None:
        if self.metadata is None:
            self.metadata = {}
        if self.metadata.get("cancelled") is True or self.metadata.get("cancellation_requested") is True:
            self.metadata["cancelled"] = True
            self.metadata["cancellation_requested"] = True


@dataclass(slots=True)
class TaskResult:
    plan_id: str
    status: TaskStatus = TaskStatus.RUNNING
    success: bool = False
    message: str = ""
    completed_steps: int = 0
    failed_steps: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass(slots=True)
class ExecutionFailure:
    failure_type: TaskFailureType = TaskFailureType.UNKNOWN
    message: str = ""
    step_id: Optional[str] = None
