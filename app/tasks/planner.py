from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, List, Optional

if TYPE_CHECKING:
    from app.computer.browser_workflows import BrowserWorkflowRequest

from .models import ExecutionPlan, GoalDescriptor, TaskPriority, TaskSpecification, TaskStatus, TaskType


class TaskPlanner(ABC):
    @abstractmethod
    def plan(self, request: str) -> ExecutionPlan:
        raise NotImplementedError


class GoalAnalyzer:
    def analyze(self, request: str) -> GoalDescriptor:
        text = (request or "").strip()
        if not text:
            raise ValueError("Request cannot be empty.")

        lowered = text.lower()
        from app.research.planning import (
            is_research_fetch_page_request,
            is_research_search_request,
        )
        from app.research.summary_planning import is_research_summarization_request
        from app.research.evaluation_planning import is_research_evaluation_request

        if (
            is_research_fetch_page_request(text)
            or is_research_search_request(text)
            or is_research_evaluation_request(text)
            or is_research_summarization_request(text)
        ):
            task_type = TaskType.RESEARCH
        elif any(keyword in lowered for keyword in ["file", "write", "save", "create"]):
            task_type = TaskType.FILE
        elif any(keyword in lowered for keyword in ["research", "find", "investigate", "compare"]):
            task_type = TaskType.RESEARCH
        elif any(keyword in lowered for keyword in ["summary", "report", "status"]):
            task_type = TaskType.ANALYSIS
        else:
            task_type = TaskType.GENERAL

        if any(keyword in lowered for keyword in ["urgent", "asap", "immediately", "critical"]):
            priority = TaskPriority.HIGH
        elif any(keyword in lowered for keyword in ["quick", "brief", "simple"]):
            priority = TaskPriority.LOW
        else:
            priority = TaskPriority.MEDIUM

        goal = text if len(text) <= 120 else text[:117].rstrip() + "..."
        return GoalDescriptor(goal=goal, summary=f"Perform the requested {task_type.value} task.", task_type=task_type, priority=priority)


class PlanValidator:
    def validate(self, task: TaskSpecification) -> List[str]:
        issues: List[str] = []
        if not task.goal or not task.goal.strip():
            issues.append("Task goal is empty.")
        if not task.steps:
            issues.append("Task must define at least one step.")

        step_map = {step.id: step for step in task.steps}
        for step in task.steps:
            if not step.description or not step.description.strip():
                issues.append(f"Step {step.id} has an empty description.")
            if step.tool_name is not None and not step.tool_name.strip():
                issues.append(f"Step {step.id} has an invalid tool name.")
            if step.tool_name == "research_search":
                from app.research.models import ResearchRequest
                from app.config.settings import MAX_RESEARCH_TIMEOUT_SECONDS

                allowed_parameters = {
                    "query",
                    "max_results",
                    "provider_timeout_seconds",
                    "timeout_seconds",
                }
                if not isinstance(step.parameters, dict) or set(step.parameters) - allowed_parameters:
                    issues.append(f"Step {step.id} has invalid research parameters.")
                else:
                    try:
                        ResearchRequest(
                            query=step.parameters.get("query"),
                            max_results=step.parameters.get("max_results"),
                            timeout_seconds=step.parameters.get(
                                "provider_timeout_seconds"
                            ),
                        )
                        executor_timeout = step.parameters.get("timeout_seconds")
                        if executor_timeout is not None and (
                            isinstance(executor_timeout, bool)
                            or not isinstance(executor_timeout, (int, float))
                            or not 0 < executor_timeout <= MAX_RESEARCH_TIMEOUT_SECONDS + 1
                        ):
                            raise ValueError("Invalid research execution timeout.")
                    except (TypeError, ValueError):
                        issues.append(f"Step {step.id} has invalid research parameters.")
            if step.tool_name == "research_fetch_page":
                from app.research.page_models import PageFetchRequest

                allowed_parameters = {"url", "timeout_seconds"}
                if (
                    not isinstance(step.parameters, dict)
                    or set(step.parameters) - allowed_parameters
                ):
                    issues.append(
                        f"Step {step.id} has invalid webpage retrieval parameters."
                    )
                else:
                    try:
                        PageFetchRequest(url=step.parameters.get("url"))
                        executor_timeout = step.parameters.get("timeout_seconds")
                        if executor_timeout is not None and (
                            isinstance(executor_timeout, bool)
                            or not isinstance(executor_timeout, (int, float))
                            or not 0 < executor_timeout <= 31
                        ):
                            raise ValueError("Invalid retrieval execution timeout.")
                    except (TypeError, ValueError):
                        issues.append(
                            f"Step {step.id} has invalid webpage retrieval parameters."
                        )
            if step.tool_name == "research_summarize":
                from app.research.summary_models import ResearchSummaryRequest
                from app.config.settings import MAX_RESEARCH_TIMEOUT_SECONDS

                allowed_parameters = {"source_url", "timeout_seconds"}
                if (
                    not isinstance(step.parameters, dict)
                    or set(step.parameters) - allowed_parameters
                ):
                    issues.append(
                        f"Step {step.id} has invalid webpage summary parameters."
                    )
                else:
                    try:
                        ResearchSummaryRequest(
                            source_url=step.parameters.get("source_url")
                        )
                        executor_timeout = step.parameters.get("timeout_seconds")
                        if executor_timeout is not None and (
                            isinstance(executor_timeout, bool)
                            or not isinstance(executor_timeout, (int, float))
                            or not 0 < executor_timeout <= MAX_RESEARCH_TIMEOUT_SECONDS + 1
                        ):
                            raise ValueError("Invalid summary execution timeout.")
                    except (TypeError, ValueError):
                        issues.append(
                            f"Step {step.id} has invalid webpage summary parameters."
                        )
            if step.tool_name == "research_synthesize":
                from app.config.settings import (
                    MAX_RESEARCH_FETCH_TIMEOUT_SECONDS as _MAX_FETCH_TIMEOUT,
                    MAX_RESEARCH_TIMEOUT_SECONDS as _MAX_RESEARCH_TIMEOUT,
                )
                from app.research.synthesis_models import ResearchSynthesisRequest

                allowed_parameters = {"source_urls", "timeout_seconds"}
                if (
                    not isinstance(step.parameters, dict)
                    or set(step.parameters) - allowed_parameters
                ):
                    issues.append(
                        f"Step {step.id} has invalid multi-source synthesis parameters."
                    )
                else:
                    try:
                        raw_urls = step.parameters.get("source_urls")
                        if not isinstance(raw_urls, list):
                            raise ValueError("Selected URLs must be a list.")
                        ResearchSynthesisRequest(source_urls=tuple(raw_urls))
                        executor_timeout = step.parameters.get("timeout_seconds")
                        maximum_timeout = (
                            _MAX_RESEARCH_TIMEOUT
                            + _MAX_FETCH_TIMEOUT
                            + 1
                        )
                        if executor_timeout is not None and (
                            isinstance(executor_timeout, bool)
                            or not isinstance(executor_timeout, (int, float))
                            or not 0 < executor_timeout <= maximum_timeout
                        ):
                            raise ValueError("Invalid synthesis execution timeout.")
                    except (TypeError, ValueError):
                        issues.append(
                            f"Step {step.id} has invalid multi-source synthesis parameters."
                        )
            if step.tool_name == "research_evaluate":
                from app.research.evidence_models import ResearchEvaluationRequest

                if (
                    not isinstance(step.parameters, dict)
                    or set(step.parameters) != {"source_urls"}
                ):
                    issues.append(
                        f"Step {step.id} has invalid research evaluation parameters."
                    )
                else:
                    try:
                        raw_urls = step.parameters.get("source_urls")
                        if not isinstance(raw_urls, list):
                            raise ValueError("Selected URLs must be a list.")
                        ResearchEvaluationRequest(source_urls=tuple(raw_urls))
                    except (TypeError, ValueError):
                        issues.append(
                            f"Step {step.id} has invalid research evaluation parameters."
                        )
            if step.tool_name == "computer_application_launch":
                from app.computer.input_validation import is_valid_application_id

                if (
                    not isinstance(step.parameters, dict)
                    or set(step.parameters) != {"application_id", "timeout_seconds"}
                    or not is_valid_application_id(step.parameters.get("application_id"))
                    or isinstance(step.parameters.get("timeout_seconds"), bool)
                    or not isinstance(step.parameters.get("timeout_seconds"), (int, float))
                    or not 0 < step.parameters.get("timeout_seconds") <= 12
                ):
                    issues.append(
                        f"Step {step.id} has invalid application launch parameters."
                    )
            if step.tool_name in {
                "computer_managed_browser_create",
                "computer_managed_browser_inspection",
                "computer_managed_browser_close",
                "computer_managed_browser_page_inspection",
            }:
                if step.tool_name == "computer_managed_browser_page_inspection":
                    if (
                        not isinstance(step.parameters, dict)
                        or set(step.parameters) not in (
                            {"session_id"},
                            {"session_id", "tab_id"},
                        )
                        or not isinstance(step.parameters.get("session_id"), str)
                        or not step.parameters["session_id"]
                        or (
                            "tab_id" in step.parameters
                            and (
                                not isinstance(step.parameters.get("tab_id"), str)
                                or not step.parameters["tab_id"]
                            )
                        )
                    ):
                        issues.append(
                            f"Step {step.id} has invalid managed-browser page inspection parameters."
                        )
                    continue
                if step.tool_name == "computer_managed_browser_inspection":
                    if not isinstance(step.parameters, dict) or step.parameters:
                        issues.append(
                            f"Step {step.id} has invalid managed-browser inspection parameters."
                        )
                elif step.tool_name == "computer_managed_browser_create" and (
                    not isinstance(step.parameters, dict)
                    or frozenset(step.parameters) not in {frozenset(), frozenset({"url"})}
                    or (
                        "url" in step.parameters
                        and not isinstance(step.parameters.get("url"), str)
                    )
                ):
                    issues.append(
                        f"Step {step.id} has invalid managed-browser creation parameters."
                    )
                elif step.tool_name == "computer_managed_browser_close":
                    if not isinstance(step.parameters, dict) or step.parameters:
                        issues.append(
                            f"Step {step.id} has invalid managed-browser close parameters."
                        )
            if step.tool_name == "computer_managed_browser_link_navigation":
                if (
                    not isinstance(step.parameters, dict)
                    or set(step.parameters) != {"reference"}
                    or not isinstance(step.parameters.get("reference"), str)
                    or not step.parameters["reference"].strip()
                ):
                    issues.append(
                        f"Step {step.id} has invalid managed-browser link parameters."
                    )
            if step.tool_name == "computer_managed_browser_tab_navigation":
                from app.computer.browser_navigation import validate_browser_url

                if (
                    not isinstance(step.parameters, dict)
                    or set(step.parameters) != {"session_id", "tab_id", "destination"}
                    or any(
                        not isinstance(step.parameters.get(key), str)
                        or not step.parameters[key]
                        for key in ("session_id", "tab_id", "destination")
                    )
                ):
                    issues.append(
                        f"Step {step.id} has invalid managed-browser tab navigation parameters."
                    )
                else:
                    try:
                        validate_browser_url(step.parameters["destination"])
                    except ValueError:
                        issues.append(
                            f"Step {step.id} has an invalid managed-browser tab destination."
                        )
            if step.tool_name == "computer_managed_browser_back":
                if not isinstance(step.parameters, dict) or step.parameters:
                    issues.append(
                        f"Step {step.id} has invalid managed-browser back parameters."
                    )
            if step.tool_name == "computer_managed_browser_tabs":
                if (
                    not isinstance(step.parameters, dict)
                    or set(step.parameters) != {"operation", "reference"}
                    or step.parameters.get("operation") not in {
                        "create",
                        "list",
                        "switch",
                        "switch_previous",
                        "refresh",
                        "forward",
                        "back",
                        "close",
                    }
                    or (
                        step.parameters.get("reference") is not None
                        and not isinstance(step.parameters.get("reference"), str)
                    )
                ):
                    issues.append(
                        f"Step {step.id} has invalid managed-browser tab parameters."
                    )
            if step.tool_name == "computer_managed_browser_workflow":
                if (
                    not isinstance(step.parameters, dict)
                    or set(step.parameters) != {"destination"}
                    or not isinstance(step.parameters.get("destination"), str)
                ):
                    issues.append(
                        f"Step {step.id} has invalid managed-browser workflow parameters."
                    )
            if step.tool_name == "computer_managed_browser_form_draft":
                if (
                    not isinstance(step.parameters, dict)
                    or not {"action", "conversation_id", "form_identity"} <= set(step.parameters)
                    or step.parameters.get("action") not in {"create", "update", "remove", "show", "clear"}
                ):
                    issues.append(
                        f"Step {step.id} has invalid managed-browser form draft parameters."
                    )
                elif step.parameters.get("action") == "update" and not (
                    isinstance(step.parameters.get("field_id"), str)
                    and step.parameters["field_id"].strip()
                    and "value" in step.parameters
                ):
                    issues.append(
                        f"Step {step.id} has invalid managed-browser form draft update parameters."
                    )
            if step.tool_name == "computer_browser_navigation":
                from app.computer.browser_navigation import validate_browser_url
                from app.computer.input_validation import is_valid_application_id

                if (
                    not isinstance(step.parameters, dict)
                    or set(step.parameters)
                    != {"application_id", "url", "source_kind"}
                    or not is_valid_application_id(
                        step.parameters.get("application_id")
                    )
                    or step.parameters.get("source_kind") not in {"user", "research"}
                ):
                    issues.append(
                        f"Step {step.id} has invalid browser-navigation parameters."
                    )
                else:
                    try:
                        validate_browser_url(step.parameters.get("url"))
                    except (TypeError, ValueError):
                        issues.append(
                            f"Step {step.id} has an invalid browser-navigation URL."
                        )
            if step.tool_name == "computer_application_status":
                from app.computer.input_validation import is_valid_application_id

                allowed_parameters = {
                    "query",
                    "application_id",
                    "timeout_seconds",
                }
                if (
                    not isinstance(step.parameters, dict)
                    or set(step.parameters) - allowed_parameters
                    or step.parameters.get("query")
                    not in {"list", "running_list", "running", "foreground"}
                    or (
                        step.parameters.get("query") in {"list", "running_list"}
                        and set(step.parameters) != {"query", "timeout_seconds"}
                    )
                    or (
                        step.parameters.get("query") not in {"list", "running_list"}
                        and (
                            set(step.parameters)
                            != {"query", "application_id", "timeout_seconds"}
                            or not is_valid_application_id(
                                step.parameters.get("application_id")
                            )
                        )
                    )
                    or isinstance(step.parameters.get("timeout_seconds"), bool)
                    or not isinstance(step.parameters.get("timeout_seconds"), (int, float))
                    or not 0 < step.parameters.get("timeout_seconds") <= 5
                ):
                    issues.append(
                        f"Step {step.id} has invalid application status parameters."
                    )
            if step.tool_name == "computer_application_close":
                from app.computer.input_validation import is_valid_application_id

                window_index = (
                    step.parameters.get("window_index")
                    if isinstance(step.parameters, dict)
                    else None
                )
                if (
                    not isinstance(step.parameters, dict)
                    or set(step.parameters)
                    != {"application_id", "launch_id", "window_index"}
                    or not is_valid_application_id(
                        step.parameters.get("application_id")
                    )
                    or not isinstance(step.parameters.get("launch_id"), str)
                    or not step.parameters["launch_id"]
                    or len(step.parameters["launch_id"]) > 64
                    or (
                        window_index is not None
                        and (
                            isinstance(window_index, bool)
                            or not isinstance(window_index, int)
                            or not 1 <= window_index <= 10
                        )
                    )
                ):
                    issues.append(
                        f"Step {step.id} has invalid application close parameters."
                    )

            for dependency in step.depends_on:
                if dependency not in step_map:
                    issues.append(f"Step {step.id} depends on missing step {dependency!r}.")

        for step in task.steps:
            visited: set[str] = set()
            stack: set[str] = set()
            if self._has_cycle(step.id, step_map, visited, stack):
                issues.append(f"Dependency cycle detected involving step {step.id}.")
                break

        return issues

    def _has_cycle(self, step_id: str, step_map: dict[str, object], visited: set[str], stack: set[str]) -> bool:
        if step_id in stack:
            return True
        if step_id in visited:
            return False

        visited.add(step_id)
        stack.add(step_id)
        step = step_map.get(step_id)
        if step is not None:
            for dependency in getattr(step, "depends_on", []) or []:
                if dependency in step_map and self._has_cycle(dependency, step_map, visited, stack):
                    return True
        stack.remove(step_id)
        return False


class DeterministicTaskPlanner(TaskPlanner):
    def __init__(
        self,
        analyzer: Optional[GoalAnalyzer] = None,
        settings: Optional[Any] = None,
        research_source_registry: Optional[Any] = None,
        application_registry: Optional[Any] = None,
        application_lifecycle_registry: Optional[Any] = None,
        managed_browser_provider: Optional[Any] = None,
        browser_link_registry: Optional[Any] = None,
    ) -> None:
        self.analyzer = analyzer or GoalAnalyzer()
        self.settings = settings
        self.research_source_registry = research_source_registry
        self.application_registry = application_registry
        self.application_lifecycle_registry = application_lifecycle_registry
        self.managed_browser_provider = managed_browser_provider
        self.browser_link_registry = browser_link_registry

    def _application_registry(self) -> Any:
        if self.application_registry is not None:
            return self.application_registry
        from app.computer.application_launch import ApplicationRegistry
        from app.config.settings import get_settings

        return ApplicationRegistry.from_settings(self.settings or get_settings())

    def plan(self, request: str) -> ExecutionPlan:
        text = (request or "").strip()
        if not text:
            raise ValueError("Request cannot be empty.")

        descriptor = self.analyzer.analyze(text)
        specification = TaskSpecification.from_request(
            text,
            computer_settings=self.settings,
            research_source_registry=self.research_source_registry,
            application_registry=self._application_registry(),
            application_lifecycle_registry=self.application_lifecycle_registry,
            managed_browser_provider=self.managed_browser_provider,
            browser_link_registry=self.browser_link_registry,
        )
        specification.goal = descriptor.goal
        specification.task_type = (
            TaskType.SYSTEM
            if any(
                step.tool_name in {
                    "computer_application_launch",
                    "computer_application_status",
                    "computer_application_close",
                    "computer_browser_navigation",
                    "computer_managed_browser_create",
                    "computer_managed_browser_inspection",
                    "computer_managed_browser_close",
                    "computer_managed_browser_page_inspection",
                    "computer_managed_browser_link_navigation",
                    "computer_managed_browser_back",
                    "computer_managed_browser_workflow",
                    "computer_managed_browser_tabs",
                }
                for step in specification.steps
            )
            else descriptor.task_type
        )
        specification.priority = descriptor.priority
        specification.status = TaskStatus.PLANNED

        plan = ExecutionPlan(
            task_id=f"task-{abs(hash(text)) % 1000000:06d}",
            specification=specification,
            steps=specification.steps,
            status=TaskStatus.PLANNED,
            priority=descriptor.priority,
        )
        return plan

    def plan_browser_workflow(self, request: str) -> "BrowserWorkflowRequest":
        from app.computer.browser_workflows import plan_browser_workflow

        return plan_browser_workflow(
            request,
            provider=self.managed_browser_provider,
            link_registry=self.browser_link_registry,
        )
