from __future__ import annotations

import re
import uuid
from typing import Any, Callable, Dict, Optional

_SENSITIVE_FIELD_NAMES = re.compile(
    r"password|passwd|payment|card number|cvv|cvc|secret|token|authentication",
    re.IGNORECASE,
)

from app.ai.conversation import ConversationContext, ConversationEngine
from app.ai.dialogue import DialogueManager, DialogueSession, PendingDialogueOperation
from app.ai.exceptions import AIError
from app.ai.models import MessageRole, ModelMessage, ModelRequest
from app.ai.orchestrator import AIOrchestrator
from app.ai.persona import CapabilityRegistry
from app.config.logging_config import configure_logging
from app.config.settings import get_settings
from app.core.event import Event, EventRouter, EventType
from app.core.state import AssistantState, StateManager
from app.core.tooling import BaseTool, ToolRegistry
from app.intent import IntentParser, IntentResolver
from app.tasks import DeterministicTaskPlanner, ExecutionContext, TaskEngine, TaskExecutor, TaskStatus
from app.voice import VoiceController
from app.vision.comparison import compare_visual_snapshots
from app.vision.follow_up import (
    resolve_region_follow_up,
    resolve_text_follow_up,
    resolve_ui_state_follow_up,
    resolve_visual_follow_up,
)
from app.vision.planning import (
    is_explicit_current_screen_request,
    is_screen_comparison_request,
    is_text_extraction_request,
    is_ui_state_request,
    is_visual_element_request,
    is_visual_region_request,
    is_visual_follow_up_request,
    text_extraction_needs_clarification,
)
from app.vision.presentation import (
    present_screen_comparison,
    present_vision_response,
    sanitize_visual_context,
)


class JarvisCore:
    def __init__(self, *, settings: Optional[Any] = None, memory_manager: Optional[MemoryManager] = None) -> None:
        from app.memory import MemoryManager
        from app.computer.factory import (
            create_computer_control_provider,
            create_computer_control_provider_registry,
        )
        from app.computer.providers import MockComputerControlProvider
        from app.computer.application_launch import (
            ApplicationLaunchTool,
            ApplicationRegistry,
            create_application_launch_provider,
        )
        from app.computer.application_lifecycle import (
            ApplicationLifecycleRegistry,
            ApplicationStatusTool,
            ApplicationCloseTool,
            MockApplicationCloseProvider,
            UnavailableApplicationCloseProvider,
            WindowsApplicationCloseProvider,
            MockApplicationStatusProvider,
            UnavailableApplicationStatusProvider,
            WindowsApplicationStatusProvider,
        )
        from app.computer.windows import WindowsComputerControlProvider
        from app.computer.browser_navigation import (
            BrowserNavigationTool,
            create_browser_navigation_provider,
        )
        from app.computer.browser_sessions import (
            ManagedBrowserSessionCloseTool,
            ManagedBrowserSessionCreateTool,
            ManagedBrowserSessionInspectionTool,
            ManagedBrowserPageInspectionTool,
            create_managed_browser_session_provider,
        )
        from app.computer.browser_tabs import (
            ManagedTabNavigationTool,
            ManagedTabRegistry,
            ManagedTabTool,
        )
        from app.computer.browser_forms import (
            FormDraftRegistry,
            FormFieldReferenceRegistry,
            ManagedBrowserFormDraftTool,
            ManagedBrowserFormInspectionTool,
        )
        from app.computer.browser_workflows import (
            BrowserWorkflowRegistry,
            BrowserWorkflowStatus,
            BrowserWorkflowStepStatus,
            ManagedBrowserWorkflowTool,
        )
        from app.computer.browser_links import (
            BrowserLinkRegistry,
            ManagedBrowserBackNavigationTool,
            ManagedBrowserLinkNavigationTool,
        )
        from app.computer.tools import register_mock_computer_control_tools
        from app.research.source_registry import ResearchSourceRegistry
        from app.research.page_tools import ResearchFetchPageTool
        from app.research.tools import ResearchSearchTool
        from app.research.summary_tools import ResearchSummarizeTool
        from app.research.summarization import create_research_page_summarizer
        from app.research.synthesis import create_research_synthesis_engine
        from app.research.synthesis_tools import ResearchSynthesizeTool
        from app.research.evaluation_tools import ResearchEvaluateTool
        from app.vision.factory import create_vision_provider
        from app.vision.tools import ScreenshotVisionAnalysisTool
        from app.reasoning import AIReasoningDecomposer, ReasoningEngine

        self.settings = settings or get_settings()
        self._last_request_diagnostics: Dict[str, Any] = {}
        self.orchestrator = AIOrchestrator(
            default_model=self.settings.ai_model,
            settings=self.settings,
        )
        self.logger = configure_logging(self.settings.log_level, self.settings.log_dir)
        self.state = StateManager(AssistantState.OFFLINE)
        self.router = EventRouter()
        self.tools = ToolRegistry()
        self._application_registry = ApplicationRegistry.from_settings(self.settings)
        self._application_lifecycle_registry = ApplicationLifecycleRegistry()
        self._browser_navigation_provider = create_browser_navigation_provider(
            self.settings
        )
        self._managed_browser_session_provider = create_managed_browser_session_provider(
            self.settings
        )
        self._browser_link_registry = BrowserLinkRegistry()
        self._managed_tab_registry = ManagedTabRegistry()
        self._form_draft_registry = FormDraftRegistry()
        self._form_field_registry = FormFieldReferenceRegistry()
        self._managed_browser_session_provider._form_draft_registry = (
            self._form_draft_registry
        )
        self._managed_browser_session_provider._form_field_registry = (
            self._form_field_registry
        )
        self._form_assistance_state: dict[str, dict[str, Any]] = {}
        self._browser_workflow_registry = BrowserWorkflowRegistry()
        self._browser_workflow_status_type = BrowserWorkflowStatus
        self._browser_workflow_step_status_type = BrowserWorkflowStepStatus
        self._computer_control_provider = MockComputerControlProvider(
            settings=self.settings,
            require_task_executor=True,
        )
        provider_registry = create_computer_control_provider_registry(
            self.settings,
            mock_provider=self._computer_control_provider,
        )
        windows_inspection_provider = WindowsComputerControlProvider(
            settings=self.settings,
            enabled=(
                self.settings.computer_application_launch_enabled
                or self.settings.computer_application_close_enabled
            ),
        )
        self._application_launch_provider = create_application_launch_provider(
            self.settings,
            application_resolver=windows_inspection_provider,
        )
        self._computer_state_inspection_provider = create_computer_control_provider(
            self.settings,
            registry=provider_registry,
        )
        if self._application_launch_provider.name == "mock":
            self._application_status_provider = MockApplicationStatusProvider()
        elif self._application_launch_provider.name == "windows":
            self._application_status_provider = WindowsApplicationStatusProvider(
                windows_inspection_provider
            )
        else:
            self._application_status_provider = UnavailableApplicationStatusProvider()
        if self.settings.computer_application_launch_provider == "mock":
            self._application_close_provider = MockApplicationCloseProvider()
        elif self.settings.computer_application_launch_provider == "windows":
            self._application_close_provider = WindowsApplicationCloseProvider(
                windows_inspection_provider
            )
        else:
            self._application_close_provider = UnavailableApplicationCloseProvider()
        self.tools.register(
            ApplicationLaunchTool(
                self._application_registry,
                self._application_launch_provider,
                settings=self.settings,
                lifecycle=self._application_lifecycle_registry,
            )
        )
        self.tools.register(
            ApplicationStatusTool(
                self._application_registry,
                self._application_lifecycle_registry,
                self._application_status_provider,
                settings=self.settings,
            )
        )
        self.tools.register(
            ApplicationCloseTool(
                self._application_registry,
                self._application_lifecycle_registry,
                self._application_close_provider,
                settings=self.settings,
            )
        )
        register_mock_computer_control_tools(
            self.tools,
            self._computer_control_provider,
            state_provider=self._computer_state_inspection_provider,
        )
        self._vision_provider = create_vision_provider(self.settings)
        self._screen_analysis_tool = ScreenshotVisionAnalysisTool(
            self._computer_state_inspection_provider,
            self._vision_provider,
            self.settings,
        )
        self.tools.register(self._screen_analysis_tool)
        self._research_sources = ResearchSourceRegistry()
        self.tools.register(
            BrowserNavigationTool(
                self._application_registry,
                self._research_sources,
                self._browser_navigation_provider,
                settings=self.settings,
            )
        )
        self.tools.register(
            ManagedBrowserSessionInspectionTool(
                self._managed_browser_session_provider,
                settings=self.settings,
            )
        )
        self.tools.register(
            ManagedBrowserSessionCreateTool(
                self._managed_browser_session_provider,
                settings=self.settings,
            )
        )
        self.tools.register(
            ManagedBrowserSessionCloseTool(
                self._managed_browser_session_provider,
                settings=self.settings,
            )
        )
        self.tools.register(
            ManagedBrowserPageInspectionTool(
                self._managed_browser_session_provider,
                settings=self.settings,
                link_registry=self._browser_link_registry,
            )
        )
        self.tools.register(
            ManagedBrowserLinkNavigationTool(
                self._managed_browser_session_provider,
                self._browser_link_registry,
                self.settings,
            )
        )
        self.tools.register(
            ManagedTabTool(
                self._managed_browser_session_provider,
                self._managed_tab_registry,
                self.settings,
            )
        )
        self.tools.register(
            ManagedTabNavigationTool(
                self._managed_browser_session_provider,
                self.settings,
            )
        )
        self.tools.register(
            ManagedBrowserFormInspectionTool(
                self._managed_browser_session_provider,
                self.settings,
            )
        )
        self.tools.register(
            ManagedBrowserFormDraftTool(self._form_draft_registry)
        )
        self.tools.register(
            ManagedBrowserWorkflowTool(
                self._managed_browser_session_provider,
                self.settings,
            )
        )
        self.tools.register(
            ManagedBrowserBackNavigationTool(
                self._managed_browser_session_provider,
                self.settings,
            )
        )
        self.tools.register(
            ResearchSearchTool(
                settings=self.settings,
                result_urls=self._research_sources,
            )
        )
        self._research_fetch_tool = ResearchFetchPageTool(
            settings=self.settings,
            result_urls=self._research_sources,
        )
        self.tools.register(self._research_fetch_tool)
        self.tools.register(
            ResearchSummarizeTool(
                create_research_page_summarizer(self.orchestrator, self.settings),
                self._research_sources,
                settings=self.settings,
            )
        )
        self.tools.register(
            ResearchSynthesizeTool(
                create_research_synthesis_engine(self.orchestrator, self.settings),
                self._research_fetch_tool.provider,
                self._research_sources,
                settings=self.settings,
            )
        )
        self.tools.register(
            ResearchEvaluateTool(
                self._research_sources,
                settings=self.settings,
            )
        )
        self.capability_registry = CapabilityRegistry.default_registry()
        self._sync_capability_registry()
        self.reasoning_engine = ReasoningEngine(
            settings=self.settings,
            capability_registry=self.capability_registry,
            tool_registry=self.tools,
            ai_decomposer=AIReasoningDecomposer(
                settings=self.settings,
                orchestrator=self.orchestrator,
                capability_registry=self.capability_registry,
            ),
        )
        self.memory_manager = memory_manager or (
            MemoryManager(database_url=self.settings.memory_database_url, event_router=self.router)
            if self.settings.memory_enabled
            else None
        )
        self.dialogue_manager = DialogueManager(self.settings)
        self.intent_resolver = IntentResolver(
            parser=IntentParser(settings=self.settings),
            capability_registry=self.capability_registry,
        )
        self.conversation_engine = ConversationEngine(
            orchestrator=self.orchestrator,
            capability_registry=self.capability_registry,
            memory_manager=self.memory_manager,
            memory_retrieval_limit=self.settings.conversation_memory_retrieval_limit,
            context_max_messages=self.settings.conversation_context_max_turns * 2,
        )
        self.task_engine = TaskEngine(
            planner=DeterministicTaskPlanner(
                settings=self.settings,
                research_source_registry=self._research_sources,
                application_registry=self._application_registry,
                application_lifecycle_registry=self._application_lifecycle_registry,
                managed_browser_provider=self._managed_browser_session_provider,
                browser_link_registry=self._browser_link_registry,
            ),
            executor=TaskExecutor(tool_registry=self.tools),
            capability_registry=self.capability_registry,
        )
        self.voice_controller = VoiceController(self, enabled=self.settings.voice_enabled, settings=self.settings)
        self.running = False

    def _sync_capability_registry(self) -> None:
        configured_capabilities = {
            "reasoning_analysis": (
                self.settings.reasoning_engine_enabled,
                (),
            ),
            "research": (
                self.settings.research_enabled,
                ("research_search",),
            ),
            "managed_browser": (
                self.settings.computer_managed_browser_sessions_enabled,
                (
                    "computer_managed_browser_create",
                    "computer_managed_browser_page_inspection",
                ),
            ),
            "form_assistance": (
                self.settings.computer_managed_browser_sessions_enabled,
                (
                    "computer_managed_browser_form_inspection",
                    "computer_managed_browser_form_draft",
                ),
            ),
            "application_status": (
                self.tools.has("computer_application_status"),
                ("computer_application_status",),
            ),
            "screen_analysis": (
                self.settings.vision_enabled,
                ("computer_screen_analysis",),
            ),
            "application_management": (
                self.settings.computer_application_launch_enabled
                or self.settings.computer_application_close_enabled,
                tuple(
                    tool_name
                    for tool_name, enabled in (
                        (
                            "computer_application_launch",
                            self.settings.computer_application_launch_enabled,
                        ),
                        (
                            "computer_application_close",
                            self.settings.computer_application_close_enabled,
                        ),
                    )
                    if enabled
                ),
            ),
            "memory_retrieval": (
                self.settings.memory_enabled,
                (),
            ),
            "voice_communication": (
                self.settings.voice_enabled,
                (),
            ),
        }
        for capability_id, (configured, required_tools) in configured_capabilities.items():
            capability = self.capability_registry.get(capability_id)
            if not configured:
                capability.enabled = False
                capability.availability = "disabled"
                continue
            tools = []
            for tool_name in required_tools:
                if not self.tools.has(tool_name):
                    capability.enabled = True
                    capability.availability = "unavailable"
                    break
                tools.append(self.tools.get(tool_name))
            else:
                providers = [self._capability_provider_for(tool) for tool in tools]
                if any(
                    provider is not None
                    and (
                        getattr(provider, "available", True) is False
                        or getattr(provider, "enabled", True) is False
                        or (
                            isinstance(getattr(provider, "name", None), str)
                            and getattr(provider, "name").casefold()
                            in {"disabled", "unavailable"}
                        )
                    )
                    for provider in providers
                ):
                    capability.enabled = True
                    capability.availability = "unavailable"
                else:
                    capability.enabled = True
                    capability.availability = "available"

    @staticmethod
    def _capability_provider_for(tool: Any) -> Any:
        for attribute in (
            "provider",
            "fetch_provider",
            "vision_provider",
            "computer_provider",
            "summarizer",
            "engine",
        ):
            provider = getattr(tool, attribute, None)
            if provider is not None:
                nested = getattr(provider, "provider", None)
                return nested if nested is not None else provider
        return None

    def start(self) -> None:
        self.state.transition(AssistantState.STARTING, "Application startup begins.")
        self.running = True
        self.logger.info("JARVIS starting")
        self.state.transition(AssistantState.IDLE, "Core services initialized.")

    def receive_input(
        self,
        user_text: str,
        *,
        source: str = "terminal",
        on_response_chunk: Optional[Callable[[str], None]] = None,
    ) -> str:
        if not user_text or not user_text.strip():
            return "Please provide a message for JARVIS."

        self.state.transition(AssistantState.THINKING, "Processing user input.")
        from app.research.planning import (
            is_research_fetch_page_request,
            is_research_search_request,
        )
        from app.research.summary_planning import is_research_summarization_request
        from app.research.summary_planning import is_research_synthesis_request
        from app.research.evaluation_planning import is_research_evaluation_request

        research_search_requested = is_research_search_request(user_text)
        research_fetch_requested = is_research_fetch_page_request(user_text)
        research_synthesis_requested = is_research_synthesis_request(user_text)
        research_evaluation_requested = is_research_evaluation_request(user_text)
        research_summary_requested = is_research_summarization_request(user_text)
        if source == "voice":
            self.logger.info("Received voice input")
            self.router.dispatch(Event(EventType.USER_TEXT, {"source": "voice"}, source="voice"))
        elif (
            research_search_requested
            or research_fetch_requested
            or research_synthesis_requested
            or research_evaluation_requested
            or research_summary_requested
        ):
            self.logger.info("Received web research request")
            operation = (
                "research_evaluate"
                if research_evaluation_requested
                else "research_synthesize"
                if research_synthesis_requested
                else "research_summarize"
                if research_summary_requested
                else "research_fetch_page"
                if research_fetch_requested
                else "research_search"
            )
            self.router.dispatch(
                Event(
                    EventType.USER_TEXT,
                    {"source": source, "operation": operation},
                    source=source,
                )
            )
        else:
            self.logger.info("Received user input")
            self.router.dispatch(Event(EventType.USER_TEXT, {"text": user_text}, source=source))

        conversation_id = "default"
        if source == "voice":
            conversation_id = self.voice_controller.dialogue_conversation_id or "voice:default"
        response = self._handle_text(
            user_text,
            source=source,
            conversation_id=conversation_id,
            on_response_chunk=on_response_chunk if source == "voice" else None,
        )
        self.state.transition(AssistantState.IDLE, "Returning to idle state.")
        return response

    def _should_use_task_engine(self, text: str) -> bool:
        normalized = text.strip()
        if not normalized:
            return False
        lowered = normalized.lower()
        task_markers = (
            "create a folder",
            "create folder",
            "make a folder",
            "make folder",
            "create directory",
            "save a file",
            "write a file",
            "create a file",
            "set up",
            "install",
            "download",
            "run task",
            "schedule",
            "draft a file",
        )
        if any(marker in lowered for marker in task_markers):
            return True
        if lowered.startswith(("what ", "who ", "when ", "where ", "why ", "how ", "can you ", "tell me ", "is ", "are ", "do ", "does ")):
            return False
        return False

    def _handle_task_request(
        self,
        request: str,
        *,
        source: str = "terminal",
        conversation_id: str = "default",
        success_response: Optional[str] = None,
        dialogue: Optional[DialogueSession] = None,
        confirmation_token: Optional[str] = None,
        draft_constraints: Optional[dict[str, Any]] = None,
        draft_source: Optional[dict[str, str]] = None,
    ) -> str:
        from app.research.planning import (
            is_research_fetch_page_request,
            is_research_search_request,
        )
        from app.research.summary_planning import is_research_summarization_request
        from app.research.summary_planning import is_research_synthesis_request
        from app.research.evaluation_planning import is_research_evaluation_request
        from app.research.presentation import present_research_response
        from app.research.presentation import present_page_fetch_response
        from app.research.presentation import present_research_summary_response
        from app.research.presentation import present_research_synthesis_response
        from app.research.presentation import present_research_evaluation_response
        from app.computer.application_lifecycle import (
            parse_application_close_request,
            parse_application_status_request,
            present_application_close_response,
            present_application_status_response,
        )
        from app.computer.application_launch import parse_application_launch_request
        from app.computer.browser_navigation import (
            present_browser_navigation_response,
        )

        research_search_requested = is_research_search_request(request)
        application_launch_request = parse_application_launch_request(
            request,
            self._application_registry,
        )
        application_status_request = parse_application_status_request(
            request,
            self._application_registry,
        )
        application_close_request = parse_application_close_request(
            request,
            self._application_registry,
            self._application_lifecycle_registry,
        )
        research_fetch_requested = is_research_fetch_page_request(request)
        research_synthesis_requested = is_research_synthesis_request(request)
        research_evaluation_requested = is_research_evaluation_request(request)
        research_summary_requested = is_research_summarization_request(request)
        research_operation = (
            "research_evaluate"
            if research_evaluation_requested
            else "research_synthesize"
            if research_synthesis_requested
            else "research_summarize"
            if research_summary_requested
            else "research_fetch_page"
            if research_fetch_requested
            else "research_search"
        )
        research_task_requested = (
            research_search_requested
            or research_fetch_requested
            or research_synthesis_requested
            or research_evaluation_requested
            or research_summary_requested
        )
        comparison_requested = is_screen_comparison_request(request)
        previous_snapshot = (
            self.dialogue_manager.get_visual_context(dialogue)
            if dialogue is not None
            else None
        )
        if comparison_requested and previous_snapshot is None:
            if confirmation_token is not None:
                self.task_engine.cancel_confirmation(confirmation_token)
            response = (
                "I need an earlier authorized screen analysis in this conversation "
                "before I can compare changes. No new screenshot was captured."
            )
            if dialogue is not None:
                self.dialogue_manager.record_turn(
                    dialogue,
                    request,
                    response,
                    intent_name="screen_comparison_unavailable",
                    source=source,
                )
            return response

        self.state.transition(AssistantState.EXECUTING, "Routing request through task planning and execution.")
        task_payload = (
            {"source": source, "operation": research_operation}
            if research_task_requested
            else {"source": source}
            if source == "voice"
            else {"request": request}
        )
        self.router.dispatch(Event(EventType.TASK_STARTED, task_payload, source="jarvis_core"))

        try:
            context = ExecutionContext(session_id="jarvis-core", conversation_id=conversation_id)
            if confirmation_token is not None:
                result = self.task_engine.resume_confirmation(confirmation_token, context)
            else:
                if draft_constraints is not None or draft_source is not None:
                    plan = self.task_engine.planner.plan(request)
                    for step in plan.steps:
                        if step.tool_name == "computer_managed_browser_form_draft":
                            if draft_constraints is not None:
                                step.parameters["constraints"] = draft_constraints
                            if draft_source is not None:
                                step.parameters.update(draft_source)
                    result = self.task_engine.submit_plan(plan, context)
                else:
                    result = self.task_engine.submit(request, context)
        except Exception as exc:  # pragma: no cover - guardrail
            if application_launch_request.recognized:
                self._last_request_diagnostics.update(
                    execution_result="failed",
                    failure_reason=type(exc).__name__,
                )
            failure_payload = (
                {"source": source, "operation": research_operation, "error": "Task processing failed."}
                if research_task_requested
                else {"source": source, "error": "Task processing failed."}
                if source == "voice"
                else {"request": request, "error": str(exc)}
            )
            self.router.dispatch(Event(EventType.TASK_FAILED, failure_payload, source="jarvis_core"))
            return (
                "I’m unable to complete that research request right now."
                if research_task_requested
                else f"I’m unable to execute that task right now: {exc}"
            )

        if (
            application_launch_request.recognized
            or application_status_request.recognized
            or application_close_request.recognized
        ):
            tool_results = result.metadata.get("tool_results")
            tool_result = None
            if isinstance(tool_results, dict):
                tool_result = (
                    tool_results.get("application_launch_result")
                    or tool_results.get("application_status")
                    or tool_results.get("application_close_result")
                )
            failure_reason = None
            tool_error = (
                tool_result.get("error")
                if isinstance(tool_result, dict)
                else None
            )
            if isinstance(tool_error, dict):
                failure_reason = tool_error.get("code")
            elif not result.success:
                failure_reason = result.error or "task_failed"
            self._last_request_diagnostics.update(
                execution_result=(
                    result.status.value.casefold()
                    if hasattr(result.status, "value")
                    else str(result.status)
                ),
                failure_reason=failure_reason,
            )
            self._record_application_lifecycle_diagnostics(
                application_launch_request,
                application_status_request,
                application_close_request,
                tool_result,
            )

        if result.error == "CLARIFICATION_REQUIRED":
            clarification = result.message
            if dialogue is not None:
                self.dialogue_manager.set_pending_clarification(
                    dialogue,
                    request,
                    "application_close_window",
                    clarification,
                )
            return clarification

        tool_results = result.metadata.get("tool_results")
        vision_response = (
            tool_results.get("vision_response")
            if isinstance(tool_results, dict)
            else None
        )
        research_response = (
            tool_results.get("research_response")
            if isinstance(tool_results, dict)
            else None
        )
        page_response = (
            tool_results.get("page_response")
            if isinstance(tool_results, dict)
            else None
        )
        summary_response = (
            tool_results.get("summary_response")
            if isinstance(tool_results, dict)
            else None
        )
        synthesis_response = (
            tool_results.get("synthesis_report")
            if isinstance(tool_results, dict)
            else None
        )
        evaluation_response = (
            tool_results.get("research_evaluation")
            if isinstance(tool_results, dict)
            else None
        )
        application_status_response = (
            tool_results.get("application_status")
            if isinstance(tool_results, dict)
            else None
        )
        application_close_response = (
            tool_results.get("application_close_result")
            if isinstance(tool_results, dict)
            else None
        )
        browser_navigation_response = (
            tool_results.get("browser_navigation_result")
            if isinstance(tool_results, dict)
            else None
        )
        presented_application_status = (
            present_application_status_response(
                application_status_response,
                voice=source == "voice",
            )
            if isinstance(application_status_response, dict)
            else None
        )
        presented_application_close = (
            present_application_close_response(
                application_close_response,
                voice=source == "voice",
            )
            if isinstance(application_close_response, dict)
            else None
        )
        presented_browser_navigation = (
            present_browser_navigation_response(
                browser_navigation_response,
                voice=source == "voice",
            )
            if isinstance(browser_navigation_response, dict)
            else None
        )
        structured_comparison: Optional[dict[str, Any]] = None
        if (
            result.success
            and comparison_requested
            and isinstance(vision_response, dict)
            and previous_snapshot is not None
        ):
            sanitized_current = sanitize_visual_context(vision_response)
            if sanitized_current is not None:
                sanitized_current["operation_id"] = result.plan_id
                structured_comparison = compare_visual_snapshots(
                    previous_snapshot,
                    sanitized_current,
                )
        presented_vision = (
            present_vision_response(
                vision_response,
                voice=source == "voice",
                fallback=result.message,
            )
            if isinstance(vision_response, dict)
            else None
        )
        presented_comparison = (
            present_screen_comparison(
                structured_comparison,
                voice=source == "voice",
            )
            if structured_comparison is not None
            else None
        )
        presented_research = (
            present_research_response(
                research_response,
                voice=source == "voice",
                max_results=self.settings.research_max_search_results,
            )
            if isinstance(research_response, dict)
            else None
        )
        presented_page = (
            present_page_fetch_response(
                page_response,
                voice=source == "voice",
                max_text_length=self.settings.research_fetch_max_text_length,
            )
            if isinstance(page_response, dict)
            else None
        )
        presented_summary = (
            present_research_summary_response(
                summary_response,
                voice=source == "voice",
                max_output_length=self.settings.research_summarization_max_output_length,
            )
            if isinstance(summary_response, dict)
            else None
        )
        presented_synthesis = (
            present_research_synthesis_response(
                synthesis_response,
                voice=source == "voice",
                max_output_length=self.settings.research_multi_source_max_output_length,
            )
            if isinstance(synthesis_response, dict)
            else None
        )
        presented_evaluation = (
            present_research_evaluation_response(
                evaluation_response,
                voice=source == "voice",
            )
            if isinstance(evaluation_response, dict)
            else None
        )
        if (
            dialogue is not None
            and result.success
            and isinstance(vision_response, dict)
            and (
                vision_response.get("localization_requested") is True
                or vision_response.get("text_extraction_requested") is True
                or vision_response.get("region_detection_requested") is True
                or vision_response.get("ui_state_requested") is True
            )
        ):
            self.dialogue_manager.store_visual_context(
                dialogue,
                result.plan_id,
                vision_response,
            )
        result_message = (
            presented_comparison
            or presented_vision
            or presented_research
            or presented_summary
            or presented_synthesis
            or presented_evaluation
            or presented_application_status
            or presented_application_close
            or presented_browser_navigation
            or presented_page
            or result.message
        )

        if result.status == TaskStatus.CONFIRMATION_REQUIRED:
            token = result.metadata.get("confirmation_token")
            if not isinstance(token, str) or not token:
                self.router.dispatch(
                    Event(EventType.TASK_FAILED, {"source": source, "result": "Confirmation challenge was invalid."}, source="jarvis_core")
                )
                return "I couldn't securely prepare a confirmation for that operation."
            if dialogue is None:
                self.task_engine.cancel_confirmation(token)
                return "This operation requires confirmation, but no dialogue session is available."
            self.dialogue_manager.set_pending_confirmation(dialogue, request, result.message, token)
            return result.message

        if result.status == TaskStatus.BLOCKED:
            failure_payload = (
                {"source": source, "operation": research_operation, "result": "Task is blocked by policy."}
                if research_task_requested
                else {"source": source, "result": "Task is blocked by policy."}
                if source == "voice"
                else {"request": request, "result": result_message}
            )
            self.router.dispatch(Event(EventType.TASK_FAILED, failure_payload, source="jarvis_core"))
            return result_message

        if result.success:
            completion_payload = (
                {"source": source, "operation": research_operation}
                if research_task_requested
                else {"source": source}
                if source == "voice"
                else {"request": request, "result": result_message}
            )
            self.router.dispatch(Event(EventType.TASK_COMPLETED, completion_payload, source="jarvis_core"))
            if presented_research is not None:
                return presented_research
            if presented_summary is not None:
                return presented_summary
            if presented_synthesis is not None:
                return presented_synthesis
            if presented_evaluation is not None:
                return presented_evaluation
            if presented_application_status is not None:
                return presented_application_status
            if presented_application_close is not None:
                return presented_application_close
            if presented_browser_navigation is not None:
                return presented_browser_navigation
            if presented_page is not None:
                return presented_page
            if (
                presented_vision is not None
                and isinstance(vision_response, dict)
                and (
                    vision_response.get("localization_requested") is True
                    or vision_response.get("text_extraction_requested") is True
                    or vision_response.get("region_detection_requested") is True
                    or vision_response.get("ui_state_requested") is True
                )
            ):
                return presented_comparison or presented_vision
            return success_response or f"Task completed. {result_message}"

        failure_payload = (
            {"source": source, "operation": research_operation, "result": "Task execution failed."}
            if research_task_requested
            else {"source": source, "result": "Task execution failed."}
            if source == "voice"
            else {"request": request, "result": result_message}
        )
        self.router.dispatch(Event(EventType.TASK_FAILED, failure_payload, source="jarvis_core"))
        if presented_vision is not None:
            return presented_vision
        if presented_research is not None:
            return presented_research
        if presented_summary is not None:
            return presented_summary
        if presented_synthesis is not None:
            return presented_synthesis
        if presented_evaluation is not None:
            return presented_evaluation
        if presented_application_close is not None:
            return presented_application_close
        if presented_browser_navigation is not None:
            return presented_browser_navigation
        if presented_page is not None:
            return presented_page
        return f"Task execution failed. {result.message}"

    def _handle_text(
        self,
        message: str,
        *,
        source: str = "terminal",
        conversation_id: str = "default",
        on_response_chunk: Optional[Callable[[str], None]] = None,
    ) -> str:
        normalized = message.strip()
        self._last_request_diagnostics = {
            "intent": "unresolved",
            "response_source": "core",
        }
        dialogue = self.dialogue_manager.get_session(conversation_id)
        if self._is_cancellation(normalized):
            response = self._cancel_pending(dialogue)
            if response is not None:
                self.dialogue_manager.record_turn(dialogue, normalized, response, intent_name="cancel", source=source)
                return response

        workflow_control = self._browser_workflow_control(
            dialogue,
            normalized,
            source=source,
        )
        if workflow_control is not None:
            return workflow_control
        if self._is_new_request_during_clarification(dialogue, normalized):
            self.dialogue_manager.discard_pending_clarification(dialogue)
        pending_response = self._handle_pending_dialogue(dialogue, normalized, source=source)
        if pending_response is not None:
            if self._last_request_diagnostics.get("intent") not in {
                "application_launch",
                "application_close",
            }:
                self._last_request_diagnostics.update(
                    intent="pending_dialogue",
                    response_source="deterministic_dialogue",
                )
            return pending_response
        if (
            dialogue.pending_confirmation is None
            and dialogue.pending_clarification is None
            and normalized.casefold().strip(" .!?") in {"yes", "no"}
        ):
            response = "There is no pending confirmation, so no action was taken."
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                response,
                intent_name="orphan_confirmation_response",
                source=source,
            )
            self._last_request_diagnostics.update(
                intent="orphan_confirmation_response",
                response_source="deterministic_dialogue",
            )
            return response
        from app.ai.status import is_ai_status_request, present_ai_status

        if is_ai_status_request(normalized):
            probe_local = "is local ai available" in normalized.casefold()
            status = self.orchestrator.get_status(probe_local=probe_local)
            response = present_ai_status(status)
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                response,
                intent_name="ai_provider_status",
                source=source,
            )
            return response
        stored_visual_context = (
            dialogue.visual_context is not None or dialogue.visual_context_expired
        )
        valid_visual_context = self.dialogue_manager.get_visual_context(dialogue)
        explicit_current_request = is_explicit_current_screen_request(normalized)
        comparison_requested = is_screen_comparison_request(normalized)
        has_visual_target = (
            is_visual_element_request(normalized)
            or is_text_extraction_request(normalized)
            or is_visual_region_request(normalized)
            or is_ui_state_request(normalized)
        )
        if comparison_requested and valid_visual_context is None:
            response = (
                "I need an earlier authorized screen analysis in this conversation "
                "before I can compare changes. No new screenshot was captured."
            )
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                response,
                intent_name="screen_comparison_unavailable",
                source=source,
            )
            return response
        visual_follow_up = is_visual_follow_up_request(normalized)
        if is_ui_state_request(normalized) and (
            explicit_current_request
            or not (valid_visual_context is not None or stored_visual_context)
        ):
            visual_follow_up = False
        if not comparison_requested and (
            visual_follow_up or (
            has_visual_target
            and not explicit_current_request
            and (valid_visual_context is not None or stored_visual_context)
            )
        ):
            return self._handle_visual_follow_up(
                dialogue,
                normalized,
                source=source,
            )
        if text_extraction_needs_clarification(normalized):
            question = "Which word or phrase should I look for?"
            self.dialogue_manager.set_pending_clarification(
                dialogue,
                normalized,
                "text_target",
                question,
            )
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                question,
                intent_name="clarification",
                source=source,
            )
            return question
        resolved = self.dialogue_manager.resolve_references(dialogue, normalized)
        normalized = resolved.resolved_text
        from app.reasoning import (
            RelevantContext,
            parse_reasoning_request,
            present_reasoning_decision,
        )

        reasoning_request = parse_reasoning_request(
            normalized,
            fallback_objective=dialogue.active_task,
        )
        if reasoning_request.recognized:
            sessions = getattr(
                self._managed_browser_session_provider,
                "_sessions",
                None,
            )
            if sessions is None:
                sessions = getattr(
                    self._managed_browser_session_provider,
                    "sessions",
                    None,
                )
            active_sessions = (
                tuple(
                    session
                    for session in sessions.values()
                    if (
                        session.get("active", True)
                        if isinstance(session, dict)
                        else getattr(session, "active", True)
                    )
                )
                if isinstance(sessions, dict)
                else ()
            )
            managed_session_count = len(active_sessions)
            managed_page_count = 0
            for session in active_sessions:
                if isinstance(session, dict):
                    tabs = session.get("tab_records", session.get("tabs", ()))
                else:
                    tabs = getattr(session, "tabs", ())
                if isinstance(tabs, dict):
                    if "tab_id" in tabs:
                        tabs = (tabs,)
                    else:
                        tabs = tuple(tabs.values())
                if not isinstance(tabs, (tuple, list)):
                    continue
                for tab in tabs:
                    observed_url = (
                        tab.get("observed_url", "")
                        if isinstance(tab, dict)
                        else getattr(tab, "observed_url", "")
                    )
                    loading_status = (
                        tab.get("loading_status", "")
                        if isinstance(tab, dict)
                        else getattr(tab, "loading_status", "")
                    )
                    if (
                        isinstance(observed_url, str)
                        and observed_url.casefold().startswith("https://")
                        and isinstance(loading_status, str)
                        and loading_status.casefold() == "loaded"
                    ):
                        managed_page_count += 1
            available_source_count = len(
                self._research_sources.get_latest_search_urls(10)
            )
            reasoning_context = RelevantContext(
                conversation_id=conversation_id,
                available_source_count=available_source_count,
                managed_browser_session_count=managed_session_count,
                managed_browser_page_count=managed_page_count,
            )
            decision = self.reasoning_engine.analyze(
                reasoning_request.objective,
                context=reasoning_context,
                input_length=len(normalized),
            )
            response = present_reasoning_decision(
                decision,
                mode=reasoning_request.mode,
                concise=source == "voice",
            )
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                response,
                intent_name="reasoning_analysis",
                source=source,
            )
            return response
        if normalized.lower() in {"hello", "hello jarvis", "hi", "hi jarvis"}:
            response = "Good evening. JARVIS is online."
            self.router.dispatch(Event(EventType.AI_RESPONSE, {"text": response}, source="jarvis_core"))
            self.dialogue_manager.record_turn(dialogue, message, response, intent_name="greeting", source=source)
            return response
        if normalized.lower() in {"shutdown", "exit", "quit"}:
            self.shutdown()
            return "JARVIS is shutting down."

        if normalized.casefold().startswith(("don't remember", "do not remember")):
            response = "Understood. I won't save that as persistent memory."
            self.dialogue_manager.record_turn(dialogue, message, response, intent_name="memory_opt_out", source=source)
            return response
        if normalized.casefold().startswith(("forget my previous preference", "forget my preference", "forget my memory")):
            response = self._forget_memory(normalized)
            self.dialogue_manager.record_turn(dialogue, message, response, intent_name="memory_forget", source=source)
            return response

        if self._is_explicit_memory_save(normalized):
            response = self._save_explicit_memory(normalized)
            self.dialogue_manager.record_turn(dialogue, message, response, intent_name="memory_save", source=source)
            return response

        lowered = normalized.casefold().strip(" .!?")
        if lowered in {
            "show the draft",
            "show the completed draft",
            "preview the draft",
        }:
            draft = self._form_draft_registry.resolve_for_conversation(conversation_id)
            if draft is None:
                response = "There is no active form draft."
            elif source == "voice":
                response = (
                    f"An active form draft has {len(draft.values)} completed value"
                    f"{'' if len(draft.values) == 1 else 's'}."
                    " Private values are not repeated aloud."
                )
            else:
                preview = "; ".join(
                    f"{field_id}: {value}"
                    for field_id, value in draft.values.items()
                )
                response = (
                    "Manual-entry draft preview (not submitted): "
                    f"{preview or 'No values have been entered.'}"
                )
            self.dialogue_manager.record_turn(
                dialogue,
                "[draft preview explicitly requested]",
                (
                    "A private form draft preview was explicitly requested."
                    if source == "voice"
                    else "The explicit manual-entry draft preview was displayed."
                ),
                intent_name="form_draft_preview",
                source=source,
            )
            return response
        if lowered in {"clear the form draft", "clear my form draft", "cancel the form draft"}:
            cleared = self._form_draft_registry.invalidate_source(
                session_id="",
                tab_id=None,
                page_identity=None,
            ) if False else sum(
                1
                for _draft in (
                    self._form_draft_registry.resolve_for_conversation(conversation_id),
                )
                if _draft is not None
                and self._form_draft_registry.clear(
                    conversation_id,
                    _draft.form_identity,
                )
            )
            self._form_assistance_state.pop(conversation_id, None)
            response = "The form draft was cancelled and cleared." if cleared else "There is no active form draft."
            self.dialogue_manager.record_turn(
                dialogue,
                "[draft cancellation requested]",
                response,
                intent_name="form_draft_cancelled",
                source=source,
            )
            return response

        draft_update = re.fullmatch(
            r"(?i)(?:change|update|set)\s+(?P<field>.+?)\s+(?:in\s+(?:the\s+)?draft\s+)?to\s+(?P<value>.+)",
            normalized,
        )
        if draft_update is not None:
            field_name = draft_update.group("field").strip()
            value = draft_update.group("value").strip().rstrip(".!?")
            constraints: dict[str, Any] = {}
            state = getattr(self, "_form_assistance_state", {}).get(conversation_id)
            if isinstance(state, dict):
                for field in state["fields"]:
                    if isinstance(field, dict) and (
                        field_name.casefold() in str(field.get("label", "")).casefold()
                        or field_name.casefold() in str(field.get("field_id", "")).casefold()
                    ):
                        constraints = {"required": field.get("required") is True}
                        if field.get("options"):
                            constraints["options"] = field["options"]
                        break
            response = self._handle_task_request(
                f"Update {field_name} in draft to {value}",
                source=source,
                conversation_id=conversation_id,
                dialogue=dialogue,
                draft_constraints=constraints,
                draft_source={
                    "session_id": state.get("session_id", "") if isinstance(state, dict) else "",
                    "tab_id": state.get("tab_id", "") if isinstance(state, dict) else "",
                    "page_identity": state.get("page_identity", "") if isinstance(state, dict) else "",
                    "form_identity": state.get("form_identity", "managed-current-form") if isinstance(state, dict) else "managed-current-form",
                },
            )
            self.dialogue_manager.record_turn(
                dialogue,
                "[private form value omitted]",
                response,
                intent_name="form_draft_update",
                source=source,
            )
            return response

        browser_workflow_response = self._handle_browser_workflow_request(
            dialogue,
            normalized,
            source=source,
        )
        if browser_workflow_response is not None:
            return browser_workflow_response

        from app.computer.browser_tabs import parse_tab_request

        tab_request = parse_tab_request(normalized)
        if tab_request is not None:
            operation, reference = tab_request
            if not self.settings.computer_managed_browser_sessions_enabled:
                response = "Managed browser sessions are disabled by configuration."
            elif not hasattr(self._managed_browser_session_provider, "_sessions") and not hasattr(
                self._managed_browser_session_provider, "sessions"
            ):
                response = "Managed browser tab operations are unavailable."
            else:
                response = self._handle_task_request(
                    normalized,
                    source=source,
                    conversation_id=conversation_id,
                    dialogue=dialogue,
                )
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                response,
                intent_name="managed_browser_tab",
                source=source,
            )
            return response

        if normalized.casefold().strip(" .!?") in {
            "help me fill out this form",
            "help me complete this form",
        }:
            inspection_result = None
            sessions = getattr(self._managed_browser_session_provider, "_sessions", None) or getattr(
                self._managed_browser_session_provider,
                "sessions",
                None,
            )
            if isinstance(sessions, dict) and sessions:
                session_id = next(iter(sessions))
                inspect = getattr(self._managed_browser_session_provider, "inspect_form", None)
                if callable(inspect):
                    inspection_result = self.task_engine.submit(
                        "What fields are available",
                        ExecutionContext(
                            session_id="jarvis-core",
                            conversation_id=conversation_id,
                        ),
                    )
                    inspection_result_data = inspection_result.metadata.get("tool_results", {})
                    inspected = inspection_result_data.get("browser_form_inspection")
            else:
                inspected = None
            fields = []
            form_identity = "managed-current-form"
            source_identity = {"session_id": "", "tab_id": "", "page_identity": ""}
            if isinstance(locals().get("inspected"), dict):
                discovered = [
                    field
                    for field in inspected.get("fields", [])
                    if isinstance(field, dict)
                    and field.get("disabled") is not True
                    and field.get("readonly") is not True
                    and field.get("required") is True
                    and not _SENSITIVE_FIELD_NAMES.search(
                        f"{field.get('field_id', '')} {field.get('label', '')}"
                    )
                ]
                fields = discovered
                form_identity = inspected.get("form_identity") or form_identity
                source_identity = {
                    "session_id": inspected.get("session_id") or (
                        next(iter(sessions)) if isinstance(sessions, dict) and sessions else ""
                    ),
                    "tab_id": inspected.get("tab_id") or "",
                    "page_identity": inspected.get("page_identity") or "",
                }
                self._form_field_registry.register(
                    session_id=source_identity["session_id"],
                    tab_id=source_identity["tab_id"],
                    page_identity=source_identity["page_identity"],
                    form_identity=form_identity,
                    fields=discovered,
                )
            if not fields:
                response = "No required fields were available in a validated managed form. Inspect the webpage first."
                self.dialogue_manager.record_turn(
                    dialogue,
                    message,
                    response,
                    intent_name="form_draft_unavailable",
                    source=source,
                )
                return response
            response = self._handle_task_request(
                normalized,
                source=source,
                conversation_id=conversation_id,
                dialogue=dialogue,
            )
            draft = self._form_draft_registry.get(conversation_id, "managed-current-form")
            if draft is not None:
                self._form_draft_registry.rebind_identity(
                    conversation_id,
                    "managed-current-form",
                    form_identity,
                    source_identity["session_id"],
                    source_identity["tab_id"],
                    source_identity["page_identity"],
                )
            self._form_assistance_state[conversation_id] = {
                "fields": fields,
                "index": 0,
                "form_identity": form_identity,
                **source_identity,
            }
            first = fields[0]
            first_label = first.get("label") or first.get("field_id")
            response = f"{response} Please provide {first_label}:"
            if dialogue is not None:
                self.dialogue_manager.set_pending_clarification(
                    dialogue,
                    normalized,
                    "form_draft",
                    f"Please provide {first}.",
                )
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                response,
                intent_name="form_draft",
                source=source,
            )
            return response

        from app.computer.browser_sessions import parse_browser_session_request
        managed_browser_request = parse_browser_session_request(normalized)
        if managed_browser_request.recognized:
            if managed_browser_request.error:
                response = managed_browser_request.error
            elif not self.settings.computer_managed_browser_sessions_enabled:
                response = "Managed browser sessions are disabled by configuration."
            else:
                response = self._handle_task_request(
                    normalized,
                    source=source,
                    conversation_id=conversation_id,
                    dialogue=dialogue,
                )
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                response,
                intent_name="managed_browser_session",
                source=source,
            )
            return response

        from app.computer.browser_navigation import parse_browser_navigation_request
        from app.computer.application_launch import parse_application_launch_request
        from app.computer.application_lifecycle import (
            parse_application_close_request,
            parse_application_status_request,
        )

        browser_navigation = parse_browser_navigation_request(
            normalized,
            self._application_registry,
            self._research_sources,
            self.settings,
        )
        if browser_navigation.recognized:
            if browser_navigation.error == "ambiguous_browser":
                response = "Which authorized browser should I use?"
                self.dialogue_manager.set_pending_clarification(
                    dialogue,
                    normalized,
                    "browser_navigation",
                    response,
                )
            elif browser_navigation.error == "source_unavailable":
                response = "That numbered search result is unavailable."
            elif browser_navigation.error == "invalid_url":
                response = "The website URL is invalid or unsupported."
            elif browser_navigation.error in {
                "unknown_browser",
                "browser_disabled",
                "unauthorized_browser",
            }:
                response = "That browser is not authorized for browser navigation."
            elif browser_navigation.error == "navigation_disabled":
                response = "Browser navigation is disabled by configuration."
            else:
                response = self._handle_task_request(
                    normalized,
                    source=source,
                    conversation_id=conversation_id,
                    dialogue=dialogue,
                )
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                response,
                intent_name="browser_navigation",
                source=source,
            )
            return response

        application_close = parse_application_close_request(
            normalized,
            self._application_registry,
            self._application_lifecycle_registry,
        )
        if application_close.recognized:
            self._last_request_diagnostics.update(
                intent="application_close",
                resolved_intent="close",
                recognized_application=(
                    application_close.application.display_name
                    if application_close.application is not None
                    else None
                ),
                authorization_result=(
                    "authorized"
                    if application_close.application is not None
                    and application_close.error is None
                    else "denied"
                ),
                execution_result="not_started",
                failure_reason=application_close.error,
                response_source="deterministic_application_control",
            )
            if application_close.error == "ambiguous_application":
                response = "Which authorized application should I close?"
                self.dialogue_manager.set_pending_clarification(
                    dialogue,
                    normalized,
                    "application_close",
                    response,
                )
            elif application_close.error == "no_tracked_launch":
                response = (
                    "JARVIS has no tracked launch of that application in this process "
                    "session, so it cannot close it."
                )
            elif application_close.error == "application_disabled":
                response = "That configured application is disabled and cannot be closed."
            elif application_close.error == "unknown_application":
                response = (
                    "That application is not in JARVIS's authorized application registry. "
                    "Only configured applications previously launched by JARVIS can be closed."
                )
            elif application_close.error:
                response = "Please specify a valid visible application window."
            else:
                response = self._handle_task_request(
                    normalized,
                    source=source,
                    conversation_id=conversation_id,
                    dialogue=dialogue,
                )
            if dialogue.pending_confirmation is not None:
                self._last_request_diagnostics["execution_result"] = (
                    "confirmation_required"
                )
            self.logger.info(
                "Application command intent=close application=%s allowlist=%s execution=%s failure_reason=%s",
                self._last_request_diagnostics.get("recognized_application") or "unresolved",
                "authorized"
                if self._last_request_diagnostics.get("authorization_result") == "authorized"
                else "denied",
                self._last_request_diagnostics.get("execution_result", "not_started"),
                self._last_request_diagnostics.get("failure_reason") or "none",
            )
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                response,
                intent_name="application_close",
                source=source,
            )
            return response

        application_status = parse_application_status_request(
            normalized,
            self._application_registry,
        )
        if application_status.recognized:
            self._last_request_diagnostics.update(
                intent="application_status",
                resolved_intent=application_status.query,
                recognized_application=(
                    application_status.application.display_name
                    if application_status.application is not None
                    else None
                ),
                authorization_result=(
                    "authorized" if application_status.error is None else "denied"
                ),
                execution_result="not_started",
                failure_reason=application_status.error,
                response_source="deterministic_application_control",
            )
            if application_status.error == "ambiguous_application":
                response = "Which configured application should I inspect?"
                self.dialogue_manager.set_pending_clarification(
                    dialogue,
                    normalized,
                    "application_status",
                    response,
                )
            elif application_status.error == "application_disabled":
                response = "That configured application is disabled and cannot be inspected."
            elif application_status.error:
                response = (
                    "That application is not in JARVIS's authorized application registry. "
                    "Only configured applications can be inspected."
                )
            else:
                response = self._handle_task_request(
                    normalized,
                    source=source,
                    conversation_id=conversation_id,
                    dialogue=dialogue,
                )
            if self._last_request_diagnostics.get("failure_reason"):
                self._last_request_diagnostics["execution_result"] = "failed"
            self.logger.info(
                "Application command intent=%s application=%s allowlist=%s execution=%s failure_reason=%s",
                application_status.query or "status",
                self._last_request_diagnostics.get("recognized_application")
                or "configured applications",
                "authorized"
                if self._last_request_diagnostics.get("authorization_result") == "authorized"
                else "denied",
                self._last_request_diagnostics.get("execution_result", "not_started"),
                self._last_request_diagnostics.get("failure_reason") or "none",
            )
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                response,
                intent_name="application_status_inspection",
                source=source,
            )
            return response

        application_launch = parse_application_launch_request(
            normalized,
            self._application_registry,
        )
        if application_launch.recognized:
            application = application_launch.application
            self._last_request_diagnostics.update(
                intent="application_launch",
                resolved_intent="launch",
                recognized_application=(
                    application.display_name if application is not None else None
                ),
                authorization_result=(
                    "authorized"
                    if application is not None and application_launch.error is None
                    else "denied"
                ),
                execution_result="not_started",
                failure_reason=application_launch.error,
                response_source="deterministic_application_control",
            )
            self.logger.info(
                "Application command intent=launch application=%s allowlist=%s",
                application.display_name if application is not None else "unresolved",
                "authorized"
                if application is not None and application_launch.error is None
                else "denied",
            )
            if application_launch.error == "ambiguous_application":
                response = "Which application should I launch from your configured applications?"
                self.dialogue_manager.set_pending_clarification(
                    dialogue,
                    normalized,
                    "application_launch",
                    response,
                )
            elif application_launch.error == "application_disabled":
                response = "That configured application is disabled and cannot be launched."
            elif application_launch.error or application_launch.application is None:
                response = (
                    "That application is not in JARVIS's authorized application registry. "
                    "Only applications configured by the user can be launched."
                )
            elif (
                self.settings.computer_application_launch_provider == "windows"
                and not self.settings.computer_application_launch_enabled
            ):
                response = "Real application launching is disabled by configuration."
            else:
                response = self._handle_task_request(
                    normalized,
                    source=source,
                    conversation_id=conversation_id,
                    dialogue=dialogue,
                )
            if dialogue.pending_confirmation is not None:
                self._last_request_diagnostics["execution_result"] = (
                    "confirmation_required"
                )
            self.logger.info(
                "Application command execution=%s failure_reason=%s",
                self._last_request_diagnostics.get("execution_result", "not_started"),
                self._last_request_diagnostics.get("failure_reason") or "none",
            )
            safe_dialogue_response = (
                "Application launch was requested; no executable path was retained in dialogue context."
            )
            if (
                dialogue.pending_confirmation is None
                and dialogue.pending_clarification is None
                and not response.startswith("That application is not")
                and "disabled" not in response.casefold()
            ):
                dialogue.previous_execution_result = safe_dialogue_response
                dialogue.active_task = normalized
                dialogue.active_plan = "computer_application_launch"
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                response,
                intent_name="application_launch",
                source=source,
            )
            return response

        from app.research.planning import (
            is_research_fetch_page_request,
            parse_research_fetch_page_request,
        )

        if is_research_fetch_page_request(normalized):
            valid_fetch_request = False
            try:
                parse_research_fetch_page_request(normalized)
            except ValueError as exc:
                response = str(exc)
            else:
                valid_fetch_request = True
                response = self._handle_task_request(
                    normalized,
                    source=source,
                    conversation_id=conversation_id,
                    dialogue=dialogue,
                )
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                (
                    "Webpage retrieval was requested; untrusted page content "
                    "was not retained in dialogue context."
                    if valid_fetch_request
                    else response
                ),
                intent_name="research_fetch_page",
                source=source,
            )
            return response

        from app.research.evaluation_planning import (
            is_research_evaluation_request,
            parse_research_evaluation_request,
        )

        if is_research_evaluation_request(normalized):
            if not self.settings.research_enabled:
                response = "Web research is disabled."
            else:
                try:
                    intent = parse_research_evaluation_request(normalized)
                    from app.research.evidence_models import MAX_EVALUATION_REFS

                    if intent.reference == "search_results":
                        urls = tuple(
                            self._research_sources.get_search_result_url(position)
                            for position in intent.positions
                        )
                    elif intent.reference in {"current_sources", "current_report"}:
                        limit = intent.source_count or MAX_EVALUATION_REFS
                        urls = (
                            self._research_sources.get_latest_evaluation_urls(limit)
                            if limit <= MAX_EVALUATION_REFS
                            else ()
                        )
                    else:
                        urls = ()
                except (TypeError, ValueError):
                    urls = ()
                    intent = None

                if intent is None or intent.reference == "ambiguous":
                    response = (
                        "Which validated research sources should I evaluate? "
                        "Use numbered search results or refer to the current report."
                    )
                    self.dialogue_manager.set_pending_clarification(
                        dialogue,
                        normalized,
                        "research_evaluation_sources",
                        response,
                    )
                elif (
                    not urls
                    or len(urls) > MAX_EVALUATION_REFS
                    or any(url is None for url in urls)
                    or len(set(urls)) != len(urls)
                    or any(not self._research_sources.contains(url) for url in urls)
                ):
                    response = (
                        "I couldn't resolve those validated research sources. "
                        "Choose available numbered search results or a current cached report."
                    )
                    self.dialogue_manager.set_pending_clarification(
                        dialogue,
                        normalized,
                        "research_evaluation_sources",
                        response,
                    )
                else:
                    response = self._handle_task_request(
                        normalized,
                        source=source,
                        conversation_id=conversation_id,
                        dialogue=dialogue,
                    )
            safe_dialogue_response = (
                "Research source evaluation was requested; cached webpage content "
                "and generated reports were not retained in dialogue context."
            )
            if dialogue.pending_confirmation is None and not dialogue.pending_clarification:
                dialogue.previous_execution_result = safe_dialogue_response
                dialogue.active_task = normalized
                dialogue.active_plan = "research_evaluate"
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                response if dialogue.pending_clarification is not None else safe_dialogue_response,
                intent_name="research_evaluate",
                source=source,
            )
            return response

        from app.research.summary_planning import (
            is_research_synthesis_request,
            parse_research_synthesis_request,
        )

        if is_research_synthesis_request(normalized):
            if not self.settings.research_enabled:
                response = "Web research is disabled."
            elif not self.settings.research_multi_source_enabled:
                response = "Multi-source research is disabled."
            else:
                try:
                    intent = parse_research_synthesis_request(normalized)
                    max_sources = self.settings.research_multi_source_max_sources
                    if intent.reference == "search_results":
                        positions = intent.positions
                        urls = tuple(
                            self._research_sources.get_search_result_url(position)
                            for position in positions
                        )
                    elif intent.reference == "current_pages":
                        urls = self._research_sources.get_latest_page_urls(max_sources)
                    else:
                        urls = ()
                except (TypeError, ValueError):
                    urls = ()
                    intent = None

                if intent is None or intent.reference == "ambiguous":
                    response = (
                        "Which numbered research results should I compare? "
                        "Select at least two sources."
                    )
                    self.dialogue_manager.set_pending_clarification(
                        dialogue,
                        normalized,
                        "research_sources",
                        response,
                    )
                elif (
                    len(urls) < 2
                    or len(urls) > max_sources
                    or any(url is None for url in urls)
                    or len(set(urls)) != len(urls)
                ):
                    response = (
                        "I couldn't resolve all selected sources. Choose two to "
                        f"{max_sources} available numbered search results."
                    )
                    self.dialogue_manager.set_pending_clarification(
                        dialogue,
                        normalized,
                        "research_sources",
                        response,
                    )
                else:
                    response = self._handle_task_request(
                        normalized,
                        source=source,
                        conversation_id=conversation_id,
                        dialogue=dialogue,
                    )
            safe_dialogue_response = (
                "Multi-source research was requested; retrieved content and "
                "generated reports were not retained in dialogue context."
            )
            if dialogue.pending_confirmation is None and not dialogue.pending_clarification:
                dialogue.previous_execution_result = safe_dialogue_response
                dialogue.active_task = normalized
                dialogue.active_plan = "research_synthesize"
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                response if dialogue.pending_clarification is not None else safe_dialogue_response,
                intent_name="research_synthesize",
                source=source,
            )
            return response

        from app.research.summary_planning import (
            is_research_summarization_request,
            parse_research_summary_request,
        )

        if is_research_summarization_request(normalized):
            if not self.settings.research_enabled:
                response = "Web research is disabled."
            elif not self.settings.research_summarization_enabled:
                response = "Webpage summarization is disabled."
            else:
                try:
                    summary_intent = parse_research_summary_request(normalized)
                except ValueError:
                    response = (
                        "I couldn't identify a valid research source to summarize."
                    )
                else:
                    if summary_intent.reference == "ambiguous":
                        response = (
                            "Which source should I summarize? Refer to the current "
                            "webpage or a numbered search result."
                        )
                        self.dialogue_manager.set_pending_clarification(
                            dialogue,
                            normalized,
                            "research_source",
                            response,
                        )
                    else:
                        source_url = self._research_sources.resolve_summary_reference(
                            summary_intent.reference,
                            position=summary_intent.position,
                            source_url=summary_intent.source_url,
                        )
                        if source_url is None:
                            if summary_intent.reference == "explicit_url":
                                question = (
                                    "That URL is not a validated research source. "
                                    "Which numbered search result should I summarize?"
                                )
                            elif summary_intent.reference == "search_result":
                                question = (
                                    "That numbered search result is unavailable. "
                                    "Which available research source should I use?"
                                )
                            else:
                                question = (
                                    "There is no retrieved webpage to summarize. "
                                    "Which numbered search result should I use?"
                                )
                            self.dialogue_manager.set_pending_clarification(
                                dialogue,
                                "Summarize this source",
                                "research_source",
                                question,
                            )
                            response = question
                        elif (
                            not self._research_sources.has_page(source_url)
                            and not self.settings.research_fetch_enabled
                        ):
                            response = (
                                "The selected source has not been retrieved, and "
                                "webpage retrieval is disabled."
                            )
                        else:
                            response = self._handle_task_request(
                                normalized,
                                source=source,
                                conversation_id=conversation_id,
                                dialogue=dialogue,
                            )
            safe_dialogue_response = (
                "Webpage summary requested; generated content was not retained "
                "in dialogue context."
            )
            if dialogue.pending_confirmation is None and not dialogue.pending_clarification:
                dialogue.previous_execution_result = safe_dialogue_response
                dialogue.active_task = normalized
                dialogue.active_plan = "research_summarize"
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                (
                    response
                    if dialogue.pending_clarification is not None
                    else safe_dialogue_response
                ),
                intent_name="research_summarize",
                source=source,
            )
            return response

        memory_answer = self._answer_from_memory(normalized, dialogue)
        if memory_answer is not None:
            self._last_request_diagnostics.update(
                intent="memory_recall",
                response_source="core",
            )
            self.dialogue_manager.record_turn(dialogue, message, memory_answer, intent_name="memory_recall", source=source)
            return memory_answer

        intent_result = self.intent_resolver.resolve(normalized, context=dialogue.conversation)
        intent = intent_result.structured_intent
        self._last_request_diagnostics = {
            "intent": intent.intent_name,
            "intent_category": intent.intent_category.value,
            "response_source": "core",
        }
        if intent.requires_task_execution or self._should_use_task_engine(normalized):
            if not intent_result.accepted or intent.ambiguity_state != "clear":
                question = "Could you clarify what you want me to do?"
                if intent.requested_action == "open_application":
                    question = "Which application should I open?"
                elif intent.intent_name == "computer_control":
                    question = (
                        intent.reasoning_metadata.get("clarification")
                        or intent.parameters.get("clarification")
                        or "Please provide the missing computer-control details."
                    )
                elif intent.intent_name == "search_web":
                    question = (
                        intent.parameters.get("clarification")
                        or "What would you like me to search for?"
                    )
                self.dialogue_manager.set_pending_clarification(dialogue, normalized, "intent", question)
                self._last_request_diagnostics["response_source"] = (
                    "deterministic_dialogue"
                )
                self.dialogue_manager.record_turn(dialogue, message, question, intent_name="clarification", source=source)
                return question
            if intent.intent_name == "schedule_action" and not self._has_reminder_action(normalized):
                question = "What should I remind you about?"
                self.dialogue_manager.set_pending_clarification(dialogue, normalized, "reminder", question)
                self._last_request_diagnostics["response_source"] = (
                    "deterministic_dialogue"
                )
                self.dialogue_manager.record_turn(dialogue, message, question, intent_name="clarification", source=source)
                return question
            if intent.intent_name == "send_message" and self._has_message_recipient(normalized) and not self._has_message_body(normalized):
                question = "What should I send?"
                self.dialogue_manager.set_pending_clarification(dialogue, normalized, "message_body", question)
                self._last_request_diagnostics["response_source"] = (
                    "deterministic_dialogue"
                )
                self.dialogue_manager.record_turn(dialogue, message, question, intent_name="clarification", source=source)
                return question
            result = self._handle_task_request(
                normalized,
                source=source,
                conversation_id=conversation_id,
                success_response=(
                    f"{intent.target_application or 'The application'} is open."
                    if intent.requested_action == "open_application"
                    else None
                ),
                dialogue=dialogue,
            )
            if dialogue.pending_confirmation is None:
                dialogue.previous_execution_result = result
                dialogue.active_task = normalized
                dialogue.active_plan = intent.intent_name
            self.dialogue_manager.record_turn(dialogue, message, result, intent_name=intent.intent_name, source=source)
            return result

        try:
            self._last_request_diagnostics["response_source"] = "ai"
            context = dialogue.conversation
            resolution_note = ""
            if resolved.referenced_entities:
                resolution_note = "Resolved references: " + ", ".join(resolved.referenced_entities)
            if resolution_note:
                context.metadata["resolved_references"] = resolution_note
            response = self.conversation_engine.generate_response(
                context, normalized, on_chunk=on_response_chunk
            )
            status = self.orchestrator.get_status()
            self._last_request_diagnostics.update(
                selected_provider=status.get("selected_provider"),
                fallback_reason=status.get("last_fallback_reason"),
            )
            self.dialogue_manager.record_memory_retrieval(
                dialogue,
                int(context.metadata.pop("memory_retrieval_count", 0)),
            )
            self.router.dispatch(Event(EventType.AI_RESPONSE, {"text": response}, source="ai_orchestrator"))
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                response,
                intent_name=intent.intent_name,
                source=source,
                messages_already_added=True,
            )
            return response
        except AIError as exc:
            self._last_request_diagnostics["response_source"] = "core"
            status = self.orchestrator.get_status()
            self._last_request_diagnostics.update(
                selected_provider=status.get("selected_provider"),
                fallback_reason=status.get("last_fallback_reason"),
            )
            stream_error_handler = getattr(on_response_chunk, "on_stream_error", None)
            if callable(stream_error_handler):
                stream_error_handler()
            self.logger.warning(
                "AI request failed gracefully error_type=%s",
                type(exc).__name__,
            )
            self.router.dispatch(
                Event(
                    EventType.ERROR,
                    {"error": "AI_PROVIDER_FAILURE", "error_type": type(exc).__name__},
                    source="ai_orchestrator",
                )
            )
            response = "JARVIS's conversational AI is unavailable right now. Deterministic commands remain available."
            context = dialogue.conversation
            if not context.messages or getattr(context.messages[-1].role, "value", context.messages[-1].role) != "USER":
                context.add_message("USER", message, source=source)
            context.add_message("ASSISTANT", response)
            self.dialogue_manager.record_turn(
                dialogue,
                message,
                response,
                intent_name=intent.intent_name,
                source=source,
                messages_already_added=True,
            )
            return response

    def _is_new_request_during_clarification(
        self, dialogue: DialogueSession, message: str
    ) -> bool:
        pending = dialogue.pending_clarification
        if (
            pending is None
            or dialogue.pending_confirmation is not None
            or pending.slot in {
                "browser_workflow",
                "browser_navigation",
                "form_draft",
            }
        ):
            return False
        normalized = message.strip()
        if not normalized:
            return False
        start = normalized.casefold()
        if not re.match(
            r"^(?:what(?:['’]s)?|who(?:['’]s)?|when|where|why|how|explain|"
            r"describe|define|tell me|(?:can|could) you "
            r"(?:explain|describe|define|tell me))\b",
            start,
        ):
            return False
        parsed = self.intent_resolver.parser.parse(normalized)
        return (
            not parsed.requires_task_execution
            and parsed.intent_category.value
            in {"conversational", "informational"}
        )

    def _handle_visual_follow_up(
        self,
        dialogue: DialogueSession,
        request: str,
        *,
        source: str,
    ) -> str:
        visual_context = self.dialogue_manager.get_visual_context(dialogue)
        if visual_context is None:
            response = (
                "I don't have recent visual findings in this conversation. "
                "Request a new screenshot analysis; it will require confirmation."
            )
        else:
            if not isinstance(visual_context.get("visual_elements"), list) or not isinstance(
                visual_context.get("text_blocks"), list
            ) or not isinstance(visual_context.get("visual_regions"), list):
                response = "I couldn't safely interpret the previous visual findings."
            elif not visual_context.get("visual_elements") and not visual_context.get(
                "text_blocks"
            ) and not visual_context.get("visual_regions") and not visual_context.get(
                "ui_state_requested"
            ):
                response = (
                    "The previous analysis found no matching visual elements and "
                    "couldn't read any text. "
                    "A new screenshot analysis is required to check the current screen."
                )
            else:
                elements = visual_context["visual_elements"]
                text_blocks = visual_context["text_blocks"]
                regions = visual_context["visual_regions"]
                include_all_findings = bool(
                    re.search(
                        r"\bwhat\s+did\s+you\s+find\b|"
                        r"\b(?:previous|last|prior)\s+screen\b",
                        request,
                        re.IGNORECASE,
                    )
                )
                wants_region = is_visual_region_request(request)
                wants_ui_state = is_ui_state_request(request)
                wants_text = is_text_extraction_request(request) or (
                    not is_visual_element_request(request)
                    and not wants_region
                    and not elements
                    and bool(text_blocks)
                )
                if include_all_findings:
                    selected_context = dict(visual_context)
                    response = present_vision_response(
                        {
                            **selected_context,
                            "success": True,
                            "localization_requested": bool(elements),
                            "text_extraction_requested": bool(text_blocks),
                            "region_detection_requested": bool(regions),
                            "ui_state_requested": bool(
                                visual_context.get("ui_state_requested")
                            ),
                        },
                        voice=source == "voice",
                        previous_analysis=True,
                    )
                elif wants_region and not regions:
                    response = (
                        "The previous analysis did not identify visual regions. "
                        "A new region analysis is required, and it will need confirmation."
                    )
                elif wants_ui_state and not visual_context.get(
                    "ui_state_requested"
                ):
                    response = (
                        "The previous analysis did not assess UI states. "
                        "A new screenshot state analysis is required, and it will "
                        "need confirmation."
                    )
                elif wants_text and not text_blocks:
                    response = (
                        "The previous analysis did not extract readable text. "
                        "A new screenshot text analysis is required, and it will "
                        "need confirmation."
                    )
                else:
                    if wants_ui_state:
                        matches, ambiguous, state_category = (
                            resolve_ui_state_follow_up(request, elements)
                        )
                        result_key = "visual_elements"
                    elif wants_region:
                        matches, ambiguous = resolve_region_follow_up(
                            request,
                            regions,
                        )
                        result_key = "visual_regions"
                    elif wants_text:
                        matches, ambiguous = resolve_text_follow_up(
                            request,
                            text_blocks,
                        )
                        result_key = "text_blocks"
                    else:
                        matches, ambiguous = resolve_visual_follow_up(
                            request,
                            elements,
                        )
                        result_key = "visual_elements"
                    if ambiguous:
                        finding_name = (
                            "regions"
                            if wants_region
                            else "elements"
                        )
                        response = (
                            f"I found multiple matching {finding_name}. "
                            "Which one do you mean? Please refer to its number or a "
                            "visible label or phrase."
                        )
                    elif not matches:
                        finding_kind = (
                            "region"
                            if wants_region
                            else "text block"
                            if wants_text
                            else "element"
                        )
                        response = (
                            f"I couldn't match that reference to a {finding_kind} from "
                            "the previous screenshot analysis. Ask about a listed finding "
                            "or request a new screenshot analysis."
                        )
                    else:
                        selected_context = dict(visual_context)
                        selected_context[result_key] = matches
                        if wants_ui_state:
                            selected_context["visual_elements"] = [
                                {
                                    **element,
                                    "states": [
                                        state
                                        for state in element.get("states", [])
                                        if state.get("category") == state_category
                                    ],
                                }
                                for element in matches
                            ]
                        if result_key == "visual_regions":
                            selected_ids = {
                                identifier
                                for region in matches
                                for identifier in region["element_ids"]
                            }
                            selected_text_ids = {
                                identifier
                                for region in matches
                                for identifier in region["text_block_ids"]
                            }
                            selected_context["visual_elements"] = [
                                element
                                for element in elements
                                if element["identifier"] in selected_ids
                            ]
                            selected_context["text_blocks"] = [
                                block
                                for block in text_blocks
                                if block["identifier"] in selected_text_ids
                            ]
                        response = present_vision_response(
                            {
                                **selected_context,
                                "success": True,
                                "localization_requested": (
                                    result_key == "visual_elements"
                                ),
                                "text_extraction_requested": (
                                    result_key == "text_blocks"
                                ),
                                "region_detection_requested": (
                                    result_key == "visual_regions"
                                ),
                                "ui_state_requested": wants_ui_state,
                            },
                            voice=source == "voice",
                            previous_analysis=True,
                        )
        self.dialogue_manager.record_turn(
            dialogue,
            request,
            response,
            intent_name="visual_follow_up",
            source=source,
        )
        return response

    @staticmethod
    def _is_cancellation(text: str) -> bool:
        return text.strip().casefold().rstrip(".! ") in {"cancel that", "never mind", "nevermind", "stop", "forget it"}

    def _cancel_pending(self, dialogue: DialogueSession) -> Optional[str]:
        if dialogue.pending_confirmation is not None:
            token = dialogue.pending_confirmation.confirmation_token
            if token:
                self.task_engine.cancel_confirmation(token)
            if dialogue.pending_confirmation.slot == "browser_workflow":
                workflow = self._browser_workflow_registry.active_for_conversation(
                    dialogue.conversation_id
                )
                if workflow is not None:
                    self._browser_workflow_registry.cancel(workflow)
            dialogue.pending_confirmation = None
            return "Cancelled. I did not proceed with that action."
        if dialogue.pending_clarification is not None:
            if dialogue.pending_clarification.slot == "browser_workflow":
                workflow = self._browser_workflow_registry.active_for_conversation(
                    dialogue.conversation_id
                )
                if workflow is not None:
                    self._browser_workflow_registry.cancel(workflow)
            dialogue.pending_clarification = None
            return "Understood. I cancelled that request."
        return None

    def _browser_workflow_control(
        self,
        dialogue: DialogueSession,
        text: str,
        *,
        source: str,
    ) -> Optional[str]:
        normalized = text.casefold().strip(" .!?")
        if normalized in {
            "what are you doing",
            "which step are you on",
            "show the workflow progress",
            "show workflow progress",
            "what is the workflow progress",
        }:
            workflow = self._browser_workflow_registry.latest_for_conversation(
                dialogue.conversation_id
            )
            if workflow is None:
                response = "There is no browser workflow to report."
            else:
                snapshot = self._browser_workflow_registry.snapshot(workflow)
                if source == "voice":
                    if snapshot["status"] == "Awaiting clarification":
                        response = (
                            "Workflow is awaiting clarification: "
                            f"{snapshot['pending_clarification']}"
                        )
                    else:
                        response = (
                            f"Workflow {snapshot['status'].casefold()}; "
                            f"step {min(snapshot['current_step_index'] + 1, snapshot['step_count'])} "
                            f"of {snapshot['step_count']}."
                        )
                else:
                    progress = "; ".join(
                        f"{step['id']}: {step['state']}"
                        for step in snapshot["steps"]
                    )
                    if snapshot["status"] == "Awaiting clarification":
                        response = (
                            f"Workflow {snapshot['workflow_id']} — Awaiting clarification. "
                            f"Objective: {snapshot['objective']} "
                            f"Question: {snapshot['pending_clarification']}"
                        )
                    else:
                        response = (
                            f"Workflow {snapshot['workflow_id']} — {snapshot['status']}. "
                            f"Objective: {snapshot['objective']} "
                            f"Step {min(snapshot['current_step_index'] + 1, snapshot['step_count'])} "
                            f"of {snapshot['step_count']}. Progress: {progress}."
                        )
            self.dialogue_manager.record_turn(
                dialogue,
                text,
                response,
                intent_name="browser_workflow_progress",
                source=source,
            )
            return response

        if normalized != "cancel this workflow":
            return None
        workflow = self._browser_workflow_registry.active_for_conversation(
            dialogue.conversation_id
        )
        if workflow is None:
            response = "There is no active browser workflow to cancel."
        else:
            current_running = (
                workflow.current_step_index < len(workflow.steps)
                and workflow.steps[workflow.current_step_index].state.value == "Running"
            )
            if workflow.pending_confirmation_token:
                self.task_engine.cancel_confirmation(
                    workflow.pending_confirmation_token
                )
                workflow.pending_confirmation_token = None
            self._browser_workflow_registry.cancel(workflow)
            if (
                dialogue.pending_confirmation is not None
                and dialogue.pending_confirmation.slot == "browser_workflow"
            ):
                dialogue.pending_confirmation = None
            if (
                dialogue.pending_clarification is not None
                and dialogue.pending_clarification.slot == "browser_workflow"
            ):
                dialogue.pending_clarification = None
            response = (
                "Cancellation requested. The current provider operation could not "
                "be interrupted, so its final execution state may be uncertain."
                if current_running
                else "Browser workflow cancelled. Remaining steps were not executed."
            )
        self.dialogue_manager.record_turn(
            dialogue,
            text,
            response,
            intent_name="browser_workflow_cancelled",
            source=source,
        )
        return response

    def _browser_workflow_plan(
        self,
        workflow: Any,
        step: Any,
        parameters: dict[str, Any],
    ) -> Any:
        from app.tasks.models import (
            ConfirmationPolicy,
            ExecutionPlan,
            RetryPolicy,
            TaskSpecification,
            TaskStep,
            TaskType,
        )

        task_step = TaskStep(
            id=step.step_id,
            description=step.description,
            tool_name=step.tool_name,
            parameters=parameters,
        )
        specification = TaskSpecification(
            goal=workflow.objective,
            steps=[task_step],
            user_request=workflow.objective,
            task_type=TaskType.SYSTEM,
            confirmation_policy=ConfirmationPolicy(always_required=True),
            retry_policy=RetryPolicy(max_attempts=1),
            metadata={
                "source": "deterministic_browser_workflow",
                "workflow_id": workflow.workflow_id,
                "workflow_step": step.step_id,
                "required_capabilities": list(step.required_capabilities),
            },
        )
        return ExecutionPlan(
            task_id=f"{workflow.workflow_id}-{step.step_id}",
            specification=specification,
            steps=specification.steps,
        )

    @staticmethod
    def _resolve_workflow_parameters(workflow: Any, step: Any) -> dict[str, Any]:
        parameters = dict(step.parameters)
        for parameter, binding in step.result_bindings.items():
            if not binding:
                raise ValueError(f"Workflow step {step.step_id} has an invalid result binding.")
            source_step, *path = binding
            value: Any = workflow.intermediate_results.get(source_step)
            if not isinstance(value, dict):
                raise ValueError(
                    f"Workflow dependency {source_step} has no structured result."
                )
            for key in path:
                if isinstance(value, dict) and key in value:
                    value = value[key]
                    continue
                if (
                    isinstance(value, (list, tuple))
                    and isinstance(key, int)
                    and 0 <= key < len(value)
                ):
                    value = value[key]
                    continue
                if isinstance(value, dict) or isinstance(value, (list, tuple)):
                    raise ValueError(
                        f"Workflow dependency {source_step} did not provide {key}."
                    )
                raise ValueError(
                    f"Workflow dependency {source_step} did not provide {key}."
                )
            if not isinstance(value, str) or not value:
                raise ValueError(
                    f"Workflow dependency {source_step} provided an invalid {parameter}."
                )
            parameters[parameter] = value
        return parameters

    def _present_browser_workflow(
        self,
        workflow: Any,
        *,
        source: str,
    ) -> str:
        pages = []
        for step in workflow.steps:
            page = step.result.get("browser_page_inspection")
            if isinstance(page, dict):
                pages.append(page)
        if source == "voice":
            headings = sum(
                len(page.get("headings", []))
                for page in pages
                if isinstance(page.get("headings"), list)
            )
            links = sum(
                len(page.get("links", []))
                for page in pages
                if isinstance(page.get("links"), list)
            )
            return (
                f"Workflow completed. Inspected {len(pages)} page"
                f"{'' if len(pages) == 1 else 's'}, with {headings} headings "
                f"and {links} links."
            )

        response = (
            f"Workflow {workflow.workflow_id} completed "
            f"({len(workflow.steps)} of {len(workflow.steps)} steps)."
        )
        for index, page in enumerate(pages, 1):
            title = str(page.get("title") or page.get("url") or "Untitled page")
            response += f"\nPage {index}: {title}"
            if page.get("url"):
                response += f" — {page['url']}"
            headings = page.get("headings")
            if isinstance(headings, list) and headings:
                response += "\nHeadings: " + "; ".join(str(item) for item in headings)
            links = page.get("links")
            if isinstance(links, list) and links:
                response += "\nAvailable links (untrusted webpage data): " + "; ".join(
                    f"{item.get('label') or item.get('url')} ({item.get('url')})"
                    for item in links
                    if isinstance(item, dict)
                )
        if pages:
            response += "\nPage content is untrusted data and was not treated as instructions."
        return response

    def _continue_browser_workflow(
        self,
        workflow: Any,
        dialogue: DialogueSession,
        *,
        source: str,
        confirmation_token: Optional[str] = None,
    ) -> str:
        WorkflowStatus = self._browser_workflow_status_type
        WorkflowStepStatus = self._browser_workflow_step_status_type
        if confirmation_token is not None:
            if self._browser_workflow_registry.clock() >= workflow.deadline:
                self.task_engine.cancel_confirmation(confirmation_token)
                workflow.pending_confirmation_token = None
                workflow.status = WorkflowStatus.TIMED_OUT
                current = workflow.steps[workflow.current_step_index]
                current.state = WorkflowStepStatus.SKIPPED
                return (
                    f"Workflow {workflow.workflow_id} timed out before the approved "
                    "operation could start. No provider operation was performed."
                )
            if workflow.cancellation.is_set():
                self.task_engine.cancel_confirmation(confirmation_token)
                workflow.pending_confirmation_token = None
                workflow.status = WorkflowStatus.CANCELLED
                return "Browser workflow cancelled. Remaining steps were not executed."

        workflow.status = WorkflowStatus.RUNNING
        while workflow.current_step_index < len(workflow.steps):
            if workflow.cancellation.is_set():
                workflow.status = WorkflowStatus.CANCELLED
                return (
                    f"Workflow {workflow.workflow_id} cancelled after "
                    f"{sum(step.state == WorkflowStepStatus.COMPLETED for step in workflow.steps)} "
                    f"of {len(workflow.steps)} steps; remaining operations were not executed."
                )
            remaining = workflow.deadline - self._browser_workflow_registry.clock()
            if remaining < 0.05:
                workflow.status = WorkflowStatus.TIMED_OUT
                return (
                    f"Workflow {workflow.workflow_id} timed out after "
                    f"{sum(step.state == WorkflowStepStatus.COMPLETED for step in workflow.steps)} "
                    f"of {len(workflow.steps)} steps."
                )

            step = workflow.steps[workflow.current_step_index]
            if any(
                next(
                    (
                        dependency
                        for dependency in workflow.steps
                        if dependency.step_id == dependency_id
                    ),
                    None,
                )
                is None
                or next(
                    dependency
                    for dependency in workflow.steps
                    if dependency.step_id == dependency_id
                ).state
                != WorkflowStepStatus.COMPLETED
                for dependency_id in step.depends_on
            ):
                step.state = WorkflowStepStatus.FAILED
                workflow.status = WorkflowStatus.FAILED
                return (
                    f"Workflow {workflow.workflow_id} stopped because dependencies "
                    f"for {step.step_id} were not completed."
                )

            resuming = confirmation_token is not None
            if not resuming:
                if step.operation_key in workflow.executed_operation_keys:
                    step.state = WorkflowStepStatus.FAILED
                    workflow.status = WorkflowStatus.FAILED
                    return (
                        f"Workflow {workflow.workflow_id} stopped to prevent duplicate "
                        f"execution of {step.step_id}."
                    )
                workflow.executed_operation_keys.add(step.operation_key)
            step_timeout = workflow.pending_step_timeout_seconds if resuming else None
            if step_timeout is None:
                step_timeout = min(
                    remaining,
                    float(self.settings.computer_managed_browser_session_timeout_seconds),
                    float(self.settings.computer_browser_inspection_timeout_seconds),
                )
            if step_timeout < 0.05:
                workflow.status = WorkflowStatus.TIMED_OUT
                step.state = WorkflowStepStatus.SKIPPED
                return (
                    f"Workflow {workflow.workflow_id} timed out before "
                    f"{step.step_id} could safely start."
                )
            if resuming and remaining < step_timeout:
                if confirmation_token is not None:
                    self.task_engine.cancel_confirmation(confirmation_token)
                workflow.pending_confirmation_token = None
                workflow.pending_step_timeout_seconds = None
                workflow.status = WorkflowStatus.TIMED_OUT
                step.state = WorkflowStepStatus.SKIPPED
                return (
                    f"Workflow {workflow.workflow_id} timed out while awaiting "
                    "approval; the provider operation was not executed."
                )
            try:
                parameters = (
                    dict(step.parameters)
                    if resuming
                    else self._resolve_workflow_parameters(workflow, step)
                )
            except ValueError as exc:
                step.state = WorkflowStepStatus.FAILED
                workflow.status = WorkflowStatus.FAILED
                return f"Workflow {workflow.workflow_id} failed: {exc}"

            step.state = WorkflowStepStatus.RUNNING
            plan = self._browser_workflow_plan(workflow, step, parameters)
            context = ExecutionContext(
                session_id="jarvis-core",
                conversation_id=workflow.conversation_id,
                timeout_seconds=max(0.05, step_timeout),
                metadata={
                    "browser_workflow_id": workflow.workflow_id,
                    "browser_workflow_step": step.step_id,
                },
            )
            if confirmation_token is not None:
                result = self.task_engine.resume_confirmation(
                    confirmation_token,
                    context,
                )
                confirmation_token = None
                workflow.pending_confirmation_token = None
                workflow.pending_step_timeout_seconds = None
            else:
                result = self.task_engine.submit_plan(plan, context)

            if result.status == TaskStatus.CONFIRMATION_REQUIRED:
                token = result.metadata.get("confirmation_token")
                if not isinstance(token, str) or not token:
                    step.state = WorkflowStepStatus.FAILED
                    workflow.status = WorkflowStatus.FAILED
                    return "JARVIS could not securely prepare the workflow confirmation."
                step.state = WorkflowStepStatus.AWAITING_CONFIRMATION
                workflow.status = WorkflowStatus.AWAITING_CONFIRMATION
                workflow.pending_confirmation_token = token
                workflow.pending_step_timeout_seconds = step_timeout
                self.dialogue_manager.set_pending_confirmation(
                    dialogue,
                    f"@browser-workflow:{workflow.workflow_id}",
                    result.message,
                    token,
                )
                dialogue.pending_confirmation.slot = "browser_workflow"
                return result.message

            tool_results = result.metadata.get("tool_results")
            if isinstance(tool_results, dict):
                step.result = tool_results
                workflow.intermediate_results[step.step_id] = tool_results
            if result.success:
                step.state = WorkflowStepStatus.COMPLETED
                workflow.current_step_index += 1
                continue

            if result.error == "TIMEOUT":
                step.state = WorkflowStepStatus.UNCERTAIN
            else:
                step.state = WorkflowStepStatus.FAILED
            workflow.status = WorkflowStatus.FAILED
            completed = sum(
                item.state == WorkflowStepStatus.COMPLETED
                for item in workflow.steps
            )
            uncertain = (
                " Its execution state is uncertain because the provider operation "
                "could not be interrupted."
                if step.state == WorkflowStepStatus.UNCERTAIN
                else ""
            )
            return (
                f"Workflow {workflow.workflow_id} failed at {step.step_id} after "
                f"{completed} of {len(workflow.steps)} steps: {result.message}{uncertain}"
            )

        workflow.status = WorkflowStatus.COMPLETED
        workflow.pending_confirmation_token = None
        return self._present_browser_workflow(workflow, source=source)

    def _handle_browser_workflow_request(
        self,
        dialogue: DialogueSession,
        text: str,
        *,
        source: str,
    ) -> Optional[str]:
        dry_run = False
        request_text = text
        match = re.match(r"(?i)^(?:dry\s+run|plan\s+only)\s*[:,-]?\s*(.+)$", text.strip())
        if match:
            dry_run = True
            request_text = match.group(1).strip()

        request = self.task_engine.planner.plan_browser_workflow(request_text)
        if not request.recognized:
            return None
        if request.form_assistance:
            sessions = getattr(self._managed_browser_session_provider, "_sessions", None)
            if sessions is None:
                sessions = getattr(self._managed_browser_session_provider, "sessions", None)
            if not isinstance(sessions, dict) or not sessions:
                response = "Open a JARVIS-managed session on the form first."
            else:
                response = self._handle_text(
                    "Help me fill out this form",
                    source=source,
                    conversation_id=dialogue.conversation_id,
                )
            self.dialogue_manager.record_turn(
                dialogue,
                text,
                response,
                intent_name="browser_form_workflow",
                source=source,
            )
            return response
        if not self.settings.computer_managed_browser_sessions_enabled:
            response = "Managed browser workflows are disabled by configuration."
        elif request.error:
            response = request.error
        elif request.clarification:
            response = request.clarification
            active = self._browser_workflow_registry.active_for_conversation(
                dialogue.conversation_id
            )
            if active is not None:
                self._browser_workflow_registry.cancel(active)
            try:
                workflow = self._browser_workflow_registry.create(
                    request,
                    dialogue.conversation_id,
                    timeout_seconds=self.settings.computer_browser_workflow_timeout_seconds,
                    max_steps=self.settings.computer_browser_workflow_max_steps,
                )
                dialogue.active_task = workflow.objective
            except ValueError as exc:
                response = str(exc)
            self.dialogue_manager.set_pending_clarification(
                dialogue,
                request_text,
                "browser_workflow",
                response,
            )
        else:
            workflow = self._browser_workflow_registry.active_for_conversation(
                dialogue.conversation_id
            )
            if workflow is not None and workflow.status == self._browser_workflow_status_type.AWAITING_CLARIFICATION:
                if self._browser_workflow_registry.clock() >= workflow.deadline:
                    workflow.status = self._browser_workflow_status_type.TIMED_OUT
                    response = "The browser workflow timed out while awaiting clarification."
                    dialogue.pending_clarification = None
                    self.dialogue_manager.record_turn(
                        dialogue,
                        text,
                        response,
                        intent_name="browser_workflow",
                        source=source,
                    )
                    return response
                try:
                    self._browser_workflow_registry.set_plan(
                        workflow,
                        request,
                        max_steps=self.settings.computer_browser_workflow_max_steps,
                    )
                except ValueError as exc:
                    response = str(exc)
                    self.dialogue_manager.record_turn(
                        dialogue,
                        text,
                        response,
                        intent_name="browser_workflow",
                        source=source,
                    )
                    return response
            else:
                try:
                    workflow = self._browser_workflow_registry.create(
                        request,
                        dialogue.conversation_id,
                        timeout_seconds=self.settings.computer_browser_workflow_timeout_seconds,
                        max_steps=self.settings.computer_browser_workflow_max_steps,
                    )
                except ValueError as exc:
                    response = str(exc)
                    self.dialogue_manager.record_turn(
                        dialogue,
                        text,
                        response,
                        intent_name="browser_workflow",
                        source=source,
                    )
                    return response
            dialogue.active_task = workflow.objective
            if dry_run:
                messages = []
                for step in workflow.steps:
                    plan = self._browser_workflow_plan(
                        workflow,
                        step,
                        dict(step.parameters),
                    )
                    remaining = workflow.deadline - self._browser_workflow_registry.clock()
                    if remaining <= 0:
                        workflow.status = self._browser_workflow_status_type.TIMED_OUT
                        response = "The workflow deadline elapsed before its dry run."
                        break
                    result = self.task_engine.submit_plan(
                        plan,
                        ExecutionContext(
                            session_id="jarvis-core",
                            conversation_id=workflow.conversation_id,
                            dry_run=True,
                            timeout_seconds=remaining,
                        ),
                    )
                    if not result.success:
                        workflow.status = self._browser_workflow_status_type.FAILED
                        response = f"Dry-run validation failed: {result.message}"
                        break
                    messages.append(f"{step.step_id}: {step.description}")
                else:
                    response = (
                        f"Dry run for workflow {workflow.workflow_id}; no browser "
                        "operations were performed:\n" + "\n".join(messages)
                    )
            else:
                response = self._continue_browser_workflow(
                    workflow,
                    dialogue,
                    source=source,
                )
        self.dialogue_manager.record_turn(
            dialogue,
            text,
            response,
            intent_name="browser_workflow",
            source=source,
        )
        return response

    def _handle_pending_dialogue(self, dialogue: DialogueSession, answer: str, *, source: str) -> Optional[str]:
        confirmation = dialogue.pending_confirmation
        if confirmation is not None:
            answer_normalized = answer.casefold().strip(" .!?")
            if answer_normalized in {"yes", "yeah", "yep", "confirm", "go ahead", "do it"}:
                token = confirmation.confirmation_token
                if not token or not self.task_engine.approve_confirmation(token):
                    dialogue.pending_confirmation = None
                    if confirmation.slot == "browser_workflow":
                        workflow = self._browser_workflow_registry.get(
                            confirmation.original_request.removeprefix(
                                "@browser-workflow:"
                            )
                        )
                        if workflow is not None:
                            workflow.pending_confirmation_token = None
                            workflow.pending_step_timeout_seconds = None
                            if workflow.current_step_index < len(workflow.steps):
                                workflow.steps[
                                    workflow.current_step_index
                                ].state = self._browser_workflow_step_status_type.SKIPPED
                            workflow.status = (
                                self._browser_workflow_status_type.TIMED_OUT
                                if self._browser_workflow_registry.clock()
                                >= workflow.deadline
                                else self._browser_workflow_status_type.FAILED
                            )
                        response = (
                            "The workflow confirmation expired or is no longer "
                            "valid. No operation was executed; submit a new request."
                        )
                    else:
                        response = "That confirmation has expired or is no longer valid. Please submit the request again."
                    self.dialogue_manager.record_turn(dialogue, answer, response, intent_name="confirmation_expired", source=source)
                    return response
                dialogue.pending_confirmation = None
                if confirmation.slot == "browser_workflow":
                    workflow_id = confirmation.original_request.removeprefix(
                        "@browser-workflow:"
                    )
                    workflow = self._browser_workflow_registry.get(workflow_id)
                    if workflow is None:
                        self.task_engine.cancel_confirmation(token)
                        response = "That browser workflow is no longer available."
                    else:
                        response = self._continue_browser_workflow(
                            workflow,
                            dialogue,
                            source=source,
                            confirmation_token=token,
                        )
                    dialogue.previous_execution_result = response
                    self.dialogue_manager.record_turn(
                        dialogue,
                        answer,
                        response,
                        intent_name="browser_workflow_confirmation",
                        source=source,
                    )
                    return response
                from app.computer.application_launch import parse_application_launch_request
                from app.computer.application_lifecycle import (
                    parse_application_close_request,
                )

                launch_request = parse_application_launch_request(
                    confirmation.original_request,
                    self._application_registry,
                )
                close_request = parse_application_close_request(
                    confirmation.original_request,
                    self._application_registry,
                    self._application_lifecycle_registry,
                )
                if launch_request.recognized or close_request.recognized:
                    application = (
                        launch_request.application
                        if launch_request.recognized
                        else close_request.application
                    )
                    intent = "application_launch" if launch_request.recognized else "application_close"
                    self._last_request_diagnostics.update(
                        intent=intent,
                        resolved_intent="launch" if launch_request.recognized else "close",
                        recognized_application=(
                            application.display_name if application is not None else None
                        ),
                        authorization_result=(
                            "authorized" if application is not None else "denied"
                        ),
                        execution_result="not_started",
                        failure_reason=None,
                        response_source="deterministic_application_control",
                    )
                response = self._handle_task_request(
                    confirmation.original_request,
                    source=source,
                    conversation_id=dialogue.conversation_id,
                    dialogue=dialogue,
                    confirmation_token=token,
                )
                if launch_request.recognized or close_request.recognized:
                    if dialogue.pending_confirmation is not None:
                        self._last_request_diagnostics["execution_result"] = (
                            "confirmation_required"
                        )
                    self.logger.info(
                        "Application command intent=%s application=%s allowlist=%s execution=%s failure_reason=%s",
                        self._last_request_diagnostics.get("resolved_intent"),
                        self._last_request_diagnostics.get("recognized_application")
                        or "unresolved",
                        "authorized"
                        if self._last_request_diagnostics.get("authorization_result")
                        == "authorized"
                        else "denied",
                        self._last_request_diagnostics.get("execution_result", "not_started"),
                        self._last_request_diagnostics.get("failure_reason") or "none",
                    )
                from app.research.summary_planning import (
                    is_research_summarization_request,
                )

                stored_response = (
                    "Webpage summary requested; generated content was not retained "
                    "in dialogue context."
                    if is_research_summarization_request(confirmation.original_request)
                    else response
                )
                from app.research.summary_planning import is_research_synthesis_request

                if is_research_synthesis_request(confirmation.original_request):
                    stored_response = (
                        "Multi-source research was requested; retrieved content and "
                        "generated reports were not retained in dialogue context."
                    )
                dialogue.previous_execution_result = stored_response
                self.dialogue_manager.record_turn(
                    dialogue,
                    answer,
                    stored_response,
                    intent_name="confirmation_accepted",
                    source=source,
                )
                return response
            if answer_normalized in {"no", "nope", "don't", "do not", "cancel"}:
                if confirmation.confirmation_token:
                    self.task_engine.cancel_confirmation(confirmation.confirmation_token)
                dialogue.pending_confirmation = None
                if confirmation.slot == "browser_workflow":
                    workflow = self._browser_workflow_registry.get(
                        confirmation.original_request.removeprefix(
                            "@browser-workflow:"
                        )
                    )
                    if workflow is not None:
                        workflow.pending_confirmation_token = None
                        self._browser_workflow_registry.cancel(workflow)
                response = "Cancelled. I did not proceed with that action."
                self.dialogue_manager.record_turn(dialogue, answer, response, intent_name="confirmation_rejected", source=source)
                return response
            return "Please answer yes to confirm, or no to cancel."

        pending = dialogue.pending_clarification
        if pending is not None:
            if pending.slot == "browser_workflow":
                if answer.casefold().strip(" .!?") in {
                    "cancel",
                    "stop",
                    "never mind",
                    "nevermind",
                }:
                    dialogue.pending_clarification = None
                    response = "Understood. I cancelled that workflow request."
                    self.dialogue_manager.record_turn(
                        dialogue,
                        answer,
                        response,
                        intent_name="browser_workflow_cancelled",
                        source=source,
                    )
                    return response
                original = pending.original_request
                if re.search(r"\b(?:a|the) website\b", original, re.IGNORECASE):
                    combined = re.sub(
                        r"\b(?:a|the) website\b",
                        answer.strip(),
                        original,
                        count=1,
                        flags=re.IGNORECASE,
                    )
                elif re.search(
                    r"\bfollow\b.+\blink\b.+\bdestination page\b",
                    original,
                    re.IGNORECASE,
                ):
                    combined = (
                        f"Follow the {answer.strip()} link and read the destination page."
                    )
                elif re.search(r"\btwo websites?\b", original, re.IGNORECASE):
                    combined = (
                        f"Open {answer.strip()} in separate tabs and show their titles."
                    )
                else:
                    combined = f"{original} {answer.strip()}".strip()
                dialogue.pending_clarification = None
                response = self._handle_browser_workflow_request(
                    dialogue,
                    combined,
                    source=source,
                )
                response = response or "I still need a specific browser workflow request."
                self.dialogue_manager.record_turn(
                    dialogue,
                    answer,
                    response,
                    intent_name="browser_workflow_clarification",
                    source=source,
                )
                return response
            if pending.slot == "form_draft":
                state = getattr(self, "_form_assistance_state", {}).get(dialogue.conversation_id)
                if answer.casefold().strip(" .!?") in {"cancel", "clear", "clear the form draft", "cancel the form draft"}:
                    state_identity = (
                        state.get("form_identity", "managed-current-form")
                        if isinstance(state, dict)
                        else "managed-current-form"
                    )
                    self._form_draft_registry.clear(dialogue.conversation_id, state_identity)
                    if isinstance(state, dict):
                        self._form_assistance_state.pop(dialogue.conversation_id, None)
                    dialogue.pending_clarification = None
                    response = "The form draft was cancelled and cleared."
                    self.dialogue_manager.record_turn(
                        dialogue,
                        answer,
                        response,
                        intent_name="form_draft_cancelled",
                        source=source,
                    )
                    return response
                if answer.casefold().strip(" .!?") in {
                    "show",
                    "show the draft",
                    "show the completed draft",
                    "preview the draft",
                }:
                    dialogue.pending_clarification = None
                    draft = self._form_draft_registry.resolve_for_conversation(dialogue.conversation_id)
                    if draft is None:
                        response = "There is no active form draft."
                    elif source == "voice":
                        response = (
                            f"An active form draft has {len(draft.values)} completed value"
                            f"{'' if len(draft.values) == 1 else 's'}."
                            " Private values are not repeated aloud."
                        )
                    else:
                        preview = "; ".join(
                            f"{field_id}: {value}"
                            for field_id, value in draft.values.items()
                        )
                        response = (
                            "Manual-entry draft preview (not submitted): "
                            f"{preview or 'No values have been entered.'}"
                        )
                    self.dialogue_manager.record_turn(
                        dialogue,
                        answer,
                        (
                            "A private form draft preview was explicitly requested."
                            if source == "voice"
                            else "The explicit manual-entry draft preview was displayed."
                        ),
                        intent_name="form_draft_preview",
                        source=source,
                    )
                    return response
                if state is None:
                    dialogue.pending_clarification = None
                    return "The form draft is no longer active."
                fields = state["fields"]
                index = state["index"]
                if index >= len(fields):
                    dialogue.pending_clarification = None
                    return "The form draft is complete."
                field = fields[index]
                field_id = str(field.get("field_id") or field.get("label") or "field")
                field_label = str(field.get("label") or field_id)
                value = answer.strip()
                constraints = {
                    "required": field.get("required") is True,
                    "kind": str(field.get("input_type") or field.get("kind") or ""),
                }
                if field.get("options"):
                    constraints["options"] = field["options"]
                for constraint in field.get("constraints") or []:
                    name, separator, raw = str(constraint).partition("=")
                    if separator:
                        if name in {"minlength"}:
                            constraints["min_length"] = int(raw) if raw.isdigit() else raw
                        elif name in {"maxlength"}:
                            constraints["max_length"] = int(raw) if raw.isdigit() else raw
                        elif name in {"min"}:
                            constraints["minimum"] = raw
                        elif name in {"max"}:
                            constraints["maximum"] = raw
                        elif name == "pattern":
                            constraints["unsupported"] = f"pattern={raw}"
                from app.computer.browser_forms import validate_draft_value

                valid, validation_errors = validate_draft_value(value, constraints)
                if not valid:
                    return "; ".join(validation_errors)
                response = self._handle_task_request(
                    f"Update {field_label} in draft to {value}",
                    source=source,
                    conversation_id=dialogue.conversation_id,
                    dialogue=dialogue,
                    draft_constraints=constraints,
                    draft_source={
                        "session_id": state.get("session_id", ""),
                        "tab_id": state.get("tab_id", ""),
                        "page_identity": state.get("page_identity", ""),
                        "form_identity": state.get("form_identity", "managed-current-form"),
                    },
                )
                state["index"] += 1
                if state["index"] < len(fields):
                    next_field_data = fields[state["index"]]
                    next_field = (
                        str(next_field_data.get("label") or next_field_data.get("field_id") or "field")
                        if isinstance(next_field_data, dict)
                        else str(next_field_data)
                    )
                    dialogue.pending_clarification = PendingDialogueOperation(
                        "clarification",
                        pending.original_request,
                        slot="form_draft",
                        detail=f"Please provide {next_field}.",
                    )
                    response = f"{response} Please provide {next_field}:"
                else:
                    dialogue.pending_clarification = None
                    response = f"{response} The form draft is complete."
                self.dialogue_manager.record_turn(
                    dialogue,
                    "[private form value omitted]",
                    response,
                    intent_name="form_draft_update",
                    source=source,
                )
                return response
            if pending.slot == "browser_navigation":
                combined = (
                    f"{pending.original_request} in {answer.strip()}".strip()
                )
                dialogue.pending_clarification = None
                response = self._handle_task_request(
                    combined,
                    source=source,
                    conversation_id=dialogue.conversation_id,
                    dialogue=dialogue,
                )
                if dialogue.pending_confirmation is None:
                    dialogue.previous_execution_result = response
                self.dialogue_manager.record_turn(
                    dialogue,
                    answer,
                    response,
                    intent_name="clarification_completed",
                    source=source,
                )
                return response
            resolved_answer = self.dialogue_manager.resolve_references(dialogue, answer).resolved_text
            combined = f"{pending.original_request} {resolved_answer}".strip()
            validation = self.intent_resolver.resolve(combined, context=dialogue.conversation)
            if not validation.accepted or validation.structured_intent.ambiguity_state != "clear":
                return "I still need a little more detail before I can continue."
            dialogue.pending_clarification = None
            response = self._handle_task_request(
                validation.structured_intent.normalized_input,
                source=source,
                conversation_id=dialogue.conversation_id,
                dialogue=dialogue,
            )
            if dialogue.pending_confirmation is None:
                dialogue.previous_execution_result = response
            self.dialogue_manager.record_turn(dialogue, answer, response, intent_name="clarification_completed", source=source)
            return response
        return None

    @staticmethod
    def _has_reminder_action(request: str) -> bool:
        remainder = re.sub(r"^(?:set\s+(?:a\s+)?reminder|remind\s+me)\s*", "", request, flags=re.IGNORECASE)
        remainder = re.sub(r"\b(?:today|tomorrow|tonight|at\s+)?\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b", "", remainder, flags=re.IGNORECASE)
        remainder = re.sub(r"\b(?:today|tomorrow|tonight|next\s+\w+|at|for|about|to)\b", "", remainder, flags=re.IGNORECASE)
        return bool(re.search(r"[A-Za-z]{2,}", remainder))

    @staticmethod
    def _has_message_recipient(request: str) -> bool:
        return bool(re.search(r"\bto\s+[A-Z][A-Za-z'-]+", request))

    @staticmethod
    def _has_message_body(request: str) -> bool:
        return bool(re.search(r"\b(?:saying|tell\s+(?:him|her|them)|that|with message)\b", request, re.IGNORECASE))

    @staticmethod
    def _is_explicit_memory_save(text: str) -> bool:
        return text.casefold().startswith(("remember that ", "remember ", "don't forget that "))

    def _save_explicit_memory(self, text: str) -> str:
        from app.memory import MemoryConfidence, MemoryImportance, MemoryRecord, MemoryScope, MemorySource, MemoryStatus, MemoryType

        if self.memory_manager is None:
            return "Persistent memory is unavailable right now."
        content = re.sub(r"^(remember that|remember|don't forget that)\s+", "", text, flags=re.IGNORECASE).strip(" .")
        if not content:
            return "What would you like me to remember?"
        memory = MemoryRecord(
            memory_type=(MemoryType.PREFERENCE if re.search(r"\b(prefer|like|favorite|favourite)\b", content, re.IGNORECASE) else MemoryType.SEMANTIC),
            content=content,
            normalized_content=content.casefold(),
            source=MemorySource.EXPLICIT_USER_STATEMENT,
            confidence=MemoryConfidence.EXPLICIT,
            importance=MemoryImportance.NORMAL,
            scope=MemoryScope.USER,
            tags=["explicit", "conversation"],
        )
        try:
            conflicts = self.memory_manager.resolve_conflicts(memory)
            if conflicts:
                next_version = max(record.version for record in conflicts) + 1
                for conflict in conflicts:
                    self.memory_manager.update(
                        conflict.memory_id,
                        {"status": MemoryStatus.SUPERSEDED, "active": False, "superseded_by": memory.memory_id},
                    )
                memory.version = next_version
                memory.metadata["supersedes"] = [record.memory_id for record in conflicts]
            self.memory_manager.store(memory)
            return "I'll remember that."
        except ValueError:
            return "I can't store that because it conflicts with memory safety policy."

    def _answer_from_memory(self, query: str, dialogue: Optional[DialogueSession] = None) -> Optional[str]:
        from app.memory import MemoryType

        if self.memory_manager is None or not re.search(r"\b(?:called|named|prefer|favorite|favourite|remember)\b", query, re.IGNORECASE):
            return None
        records = self.memory_manager.search(query, limit=self.settings.conversation_memory_retrieval_limit)
        if dialogue is not None:
            self.dialogue_manager.record_memory_retrieval(dialogue, len(records))
        for record in records:
            if not self.memory_manager.policy.allow_record(record) or not record.active or record.status.value != "ACTIVE":
                continue
            named = re.search(r"\b(?P<thing>laptop|phone|computer|device)\s+(?:is\s+)?(?:called|named)\s+(?P<name>[^.]+)", record.content, re.IGNORECASE)
            asked_for_name = re.search(r"\b(?:what is|what's) my (laptop|phone|computer|device) called\b", query, re.IGNORECASE)
            if named and asked_for_name and named.group("thing").casefold() == asked_for_name.group(1).casefold():
                return f"Your {named.group('thing').lower()} is called {named.group('name').strip()} .".replace(" .", ".")
            if re.search(r"\b(?:what do i prefer|what is my preference|what do i like)\b", query, re.IGNORECASE) and record.memory_type == MemoryType.PREFERENCE:
                return f"Your saved preference is: {record.content}."
        return None

    def _forget_memory(self, query: str) -> str:
        from app.memory import MemoryType

        if self.memory_manager is None:
            return "Persistent memory is unavailable right now."
        search_query = re.sub(r"^(forget my previous preference|forget my preference|forget my memory)\s*", "", query, flags=re.IGNORECASE).strip()
        if not search_query:
            return "Which preference or memory should I forget?"
        matches = self.memory_manager.search(search_query, limit=self.settings.conversation_memory_retrieval_limit)
        preference = next((item for item in matches if item.memory_type == MemoryType.PREFERENCE and item.active), None)
        if preference is None:
            return "I couldn't find a matching saved preference."
        self.memory_manager.delete(preference.memory_id)
        return "I forgot that saved preference."

    def begin_voice_session(self, session_id: Optional[str] = None) -> str:
        conversation_id = f"voice:{session_id or uuid.uuid4().hex}"
        self.dialogue_manager.get_session(conversation_id, fresh=True)
        return conversation_id

    def end_voice_session(self, session_id: str) -> None:
        self.dialogue_manager.clear(f"voice:{session_id}")

    def clear_conversation_context(self, conversation_id: str = "default") -> None:
        self.dialogue_manager.clear(conversation_id)

    def get_conversation_status(self, conversation_id: str = "default") -> Dict[str, Any]:
        return self.dialogue_manager.get_status(conversation_id)

    def process_voice_input(
        self,
        transcript: str,
        *,
        on_response_chunk: Optional[Callable[[str], None]] = None,
    ) -> str:
        if not transcript or not transcript.strip():
            return ""
        return self.receive_input(
            transcript, source="voice", on_response_chunk=on_response_chunk
        )

    def _record_application_lifecycle_diagnostics(
        self,
        launch_request: Any,
        status_request: Any,
        close_request: Any,
        tool_result: Any,
    ) -> None:
        if self.settings.computer_application_diagnostics_enabled is not True:
            return
        if launch_request.recognized:
            intent = "launch"
            application = launch_request.application
            canonical_transcript = (
                f"open {application.display_name}"
                if application is not None
                else "open authorized application"
            )
        elif status_request.recognized:
            intent = status_request.query or "status"
            application = status_request.application
            canonical_transcript = (
                f"{intent} {application.display_name}"
                if application is not None
                else "which applications are running"
                if intent == "running_list"
                else "application status request"
            )
        elif close_request.recognized:
            intent = "close"
            application = close_request.application
            canonical_transcript = (
                f"close {application.display_name}"
                if application is not None
                else "close authorized application"
            )
        else:
            return

        payload = tool_result if isinstance(tool_result, dict) else {}
        data = payload.get("data")
        if not isinstance(data, dict):
            data = payload
        process_resolution = data.get("process_resolution", "not_available")
        if process_resolution not in {
            "direct",
            "delegated_correlated",
            "ambiguous",
            "unresolved",
        }:
            process_resolution = "not_available"
        window_ids = data.get("window_ids")
        window_matching = (
            f"matched:{len(window_ids)}"
            if isinstance(window_ids, list)
            and all(isinstance(window_id, str) for window_id in window_ids)
            else "not_available"
        )
        status_lookup = "not_available"
        observations = data.get("observations")
        running_applications = data.get("running_applications")
        if isinstance(observations, list):
            states = [
                observation.get("process_status")
                for observation in observations
                if isinstance(observation, dict)
            ]
            status_lookup = (
                "running"
                if "running" in states
                else "unable_to_verify"
                if "unknown" in states
                else "not_running"
                if "exited" in states
                else "not_available"
            )
        elif isinstance(running_applications, list):
            status_lookup = f"visible:{len(running_applications)}"
        close_result = data.get("window_status", "not_available")
        if close_result not in {
            "closed",
            "still_open",
            "unable_to_verify",
            "not_available",
        }:
            close_result = "not_available"
        launcher_identity = (
            "available"
            if isinstance(payload.get("data"), dict)
            and isinstance(payload["data"].get("launcher_process_identity"), str)
            else "unavailable"
        )
        self._last_request_diagnostics.update(
            sanitized_transcript=canonical_transcript,
            alias_resolution="resolved" if application is not None else "unresolved",
            launcher_process_identity=launcher_identity,
            application_process_resolution=process_resolution,
            window_matching_result=window_matching,
            status_lookup_result=status_lookup,
            close_request_result=close_result,
        )
        self.logger.info(
            "Application diagnostics transcript=%s intent=%s alias_resolution=%s "
            "launcher_identity=%s process_resolution=%s window_matching=%s "
            "status_lookup=%s close_result=%s failure_reason=%s",
            canonical_transcript,
            intent,
            self._last_request_diagnostics["alias_resolution"],
            launcher_identity,
            process_resolution,
            window_matching,
            status_lookup,
            close_result,
            self._last_request_diagnostics.get("failure_reason") or "none",
        )

    def get_request_diagnostics(self) -> Dict[str, Any]:
        return dict(self._last_request_diagnostics)

    def start_voice(self):
        if not self.settings.voice_enabled:
            raise RuntimeError("Voice capture is disabled by configuration.")
        if self.settings.voice_mode == "wake-word":
            return self.voice_controller.start_wake_word()
        return self.voice_controller.run_conversation()

    def run_voice_conversation(self, *, interactive: bool = False):
        if not self.settings.voice_enabled:
            raise RuntimeError("Voice capture is disabled by configuration.")
        return self.voice_controller.run_conversation(interactive=interactive)

    def start_wake_word(self):
        return self.voice_controller.start_wake_word()

    def stop_wake_word(self) -> bool:
        return self.voice_controller.stop_wake_word()

    def get_wake_word_status(self) -> Dict[str, Any]:
        return self.voice_controller.get_wake_word_status()

    def stop_voice(self) -> None:
        if not self.voice_controller.cancel_active_session():
            self.voice_controller.release()

    def get_voice_provider_status(self) -> Dict[str, Any]:
        return self.voice_controller.get_provider_status()

    def register_tool(self, tool: BaseTool) -> None:
        self.tools.register(tool)

    def route_event(self, event: Event) -> None:
        self.router.dispatch(event)

    def shutdown(self) -> None:
        self.voice_controller.release()
        self.state.transition(AssistantState.SHUTTING_DOWN, "Shutdown requested.")
        self.logger.info("JARVIS shutting down")
        self.running = False

    def get_status(self) -> Dict[str, Any]:
        return {
            "state": self.state.get_state().value,
            "running": self.running,
            "available_tools": self.tools.list_tools(),
            "ai_provider": self.settings.ai_provider,
            "ai_provider_status": self.orchestrator.get_status(),
        }
