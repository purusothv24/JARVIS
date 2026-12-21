from __future__ import annotations

import re
from dataclasses import dataclass, replace
from app.ai.persona import CapabilityRegistry
from app.config.settings import Settings
from app.core.permissions import PermissionLevel
from app.core.tooling import ToolRegistry

from .models import (
    CapabilityAssessment,
    CapabilityAvailability,
    CapabilityCandidateAssessment,
    CandidateEligibility,
    CapabilitySelectionStatus,
    ProviderState,
    ReasoningDecision,
    ReasoningDecisionStatus,
    Subgoal,
    SubgoalCapabilitySelection,
)


_LOCAL_ONLY = re.compile(
    r"\b(?:only\s+local|local\s+only|offline|without\s+(?:sending|sharing)"
    r"\s+(?:it|data|content)?\s*(?:online|externally|to\s+(?:the\s+)?cloud))\b",
    re.IGNORECASE,
)
_NO_EXTERNAL = re.compile(
    r"\b(?:do\s+not|don't|never)\s+(?:send|share|upload|transmit)"
    r"\b.{0,60}\b(?:online|externally|cloud|third[- ]party)\b",
    re.IGNORECASE,
)
_PROVIDER_HINTS = (
    "brave",
    "openai",
    "anthropic",
    "ollama",
    "duckduckgo",
    "bing",
    "google",
    "playwright",
    "mock",
)
_EXPLICIT_PROVIDER = re.compile(
    r"\b(?:use|using|via|through|with)\s+(?:the\s+)?"
    r"(?P<provider>[a-z][a-z0-9_-]{1,31})"
    r"(?:\s+(?:search|provider|service|model))\b",
    re.IGNORECASE,
)
_DESTINATIONS = {
    "github": "GitHub",
    "wikipedia": "Wikipedia",
    "python": "Python.org",
    "mozilla": "Mozilla",
    "example": "Example.com",
}
_DOMAIN = re.compile(r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class _CandidateProfile:
    capability_id: str
    tool_names: tuple[str, ...]
    input_types: tuple[str, ...]
    output_types: tuple[str, ...]
    processing_location: str
    network_required: bool
    priority: int
    reason: str


class CapabilitySelectionEngine:
    """Deterministic, metadata-only capability selection for validated subgoals."""

    MAX_CANDIDATES_PER_SUBGOAL = 8
    _STATE_CHANGING_TOOLS = {
        "computer_managed_browser_create",
        "computer_managed_browser_link_navigation",
        "computer_managed_browser_tab",
        "computer_managed_browser_tab_navigation",
        "computer_managed_browser_back_navigation",
        "computer_managed_browser_close",
        "computer_application_launch",
        "computer_application_close",
        "computer_screen_analysis",
    }

    def __init__(
        self,
        *,
        settings: Settings,
        capability_registry: CapabilityRegistry,
        tool_registry: ToolRegistry,
    ) -> None:
        self.settings = settings
        self.capability_registry = capability_registry
        self.tool_registry = tool_registry

    def select(self, decision: ReasoningDecision) -> ReasoningDecision:
        if not isinstance(decision, ReasoningDecision):
            raise TypeError("Capability selection requires a validated reasoning decision.")
        if not decision.objective.statement.strip():
            return decision

        subgoals = decision.subgoals
        if not subgoals:
            if (
                decision.analysis_method == "deterministic_fallback"
                or decision.status
                not in {
                    ReasoningDecisionStatus.READY_FOR_PLANNING,
                    ReasoningDecisionStatus.UNSUPPORTED_OBJECTIVE,
                }
            ):
                return decision
            inferred = self._profiles_for(
                decision.objective.statement,
                decision.objective.statement,
                decision,
            )
            if not inferred:
                return decision
            subgoals = (
                Subgoal(
                    subgoal_id="capability-review",
                    description=decision.objective.statement[:2_000],
                    expected_outcome="A deterministic, non-executable capability assessment.",
                ),
            )
            decision = replace(decision, subgoals=subgoals)

        context_outputs = self._context_outputs(decision)
        selections: list[SubgoalCapabilitySelection] = []
        outputs_by_subgoal: dict[str, set[str]] = {}
        failures_by_subgoal: dict[str, bool] = {}
        user_input_steps: set[str] = set()

        for subgoal in subgoals:
            profiles = self._profiles_for(
                decision.objective.statement,
                subgoal.description,
                decision,
            )[: self.MAX_CANDIDATES_PER_SUBGOAL]
            dependency_outputs: set[str] = set()
            dependency_failures: list[str] = []
            dependency_source_count = 0
            for dependency in subgoal.depends_on:
                if failures_by_subgoal.get(dependency, True):
                    if dependency in user_input_steps:
                        dependency_failures.append(
                            f"Required user input for preceding step '{dependency}' is still pending."
                        )
                    else:
                        dependency_failures.append(
                            f"Required preceding step '{dependency}' has no suitable capability."
                        )
                dependency_outputs.update(outputs_by_subgoal.get(dependency, set()))
                if "sources" in outputs_by_subgoal.get(dependency, set()):
                    dependency_source_count += 1

            candidates: list[CapabilityCandidateAssessment] = []
            for profile in profiles:
                assessment = self.assess_registered_capabilities(
                    {profile.capability_id: profile.tool_names}
                )[0]
                candidate = self._assess_profile(
                    profile,
                    assessment,
                    decision,
                    dependency_outputs,
                    dependency_failures,
                    dependency_source_count,
                )
                candidates.append(candidate)

            manual_input = self._manual_input_question(subgoal.description)
            if not candidates and manual_input:
                user_input_steps.add(subgoal.subgoal_id)
                outputs_by_subgoal[subgoal.subgoal_id] = set()
                failures_by_subgoal[subgoal.subgoal_id] = True
                selections.append(
                    SubgoalCapabilitySelection(
                        subgoal_id=subgoal.subgoal_id,
                        status=CapabilitySelectionStatus.CLARIFICATION_REQUIRED,
                        missing_prerequisites=(manual_input,),
                        dependencies_satisfied=False,
                    )
                )
                continue

            selected = self._choose(candidates, decision.objective.statement)
            selected_ids = {candidate.capability_id for candidate in selected}
            alternative_ids = tuple(
                candidate.capability_id
                for candidate in candidates
                if candidate.eligibility == CandidateEligibility.ELIGIBLE
                and candidate.capability_id not in selected_ids
            )
            candidates = [
                replace(
                    candidate,
                    selected=candidate.capability_id in selected_ids,
                    alternatives=(
                        tuple(
                            capability_id
                            for capability_id in alternative_ids
                            if capability_id != candidate.capability_id
                        )
                    ),
                )
                for candidate in candidates
            ]
            selected_outputs = {
                output
                for candidate in candidates
                if candidate.selected
                for output in candidate.output_types
            }
            outputs_by_subgoal[subgoal.subgoal_id] = selected_outputs
            failures_by_subgoal[subgoal.subgoal_id] = not bool(selected)

            status, missing, dependencies_satisfied = self._selection_status(
                candidates,
                selected,
                dependency_failures,
                has_dependencies=bool(subgoal.depends_on),
            )
            selections.append(
                SubgoalCapabilitySelection(
                    subgoal_id=subgoal.subgoal_id,
                    status=status,
                    selected_capabilities=tuple(
                        candidate.capability_id for candidate in selected
                    ),
                    candidates=tuple(candidates),
                    missing_prerequisites=missing,
                    dependencies_satisfied=dependencies_satisfied,
                )
            )

        decision = replace(
            decision,
            subgoals=subgoals,
            capability_selections=tuple(selections),
        )
        return self._update_decision_status(decision)

    def assess_registered_capabilities(
        self,
        capability_tools: dict[str, tuple[str, ...]],
    ) -> tuple[CapabilityAssessment, ...]:
        assessments: list[CapabilityAssessment] = []
        for capability_id, tool_names in capability_tools.items():
            try:
                capability = self.capability_registry.get(capability_id)
            except KeyError:
                assessments.append(
                    CapabilityAssessment(
                        capability_id,
                        tuple(tool_names),
                        CapabilityAvailability.MISSING,
                        explanation="Capability is not registered.",
                    )
                )
                continue
            if not capability.enabled or any(
                getattr(self.settings, setting, False) is not True
                for setting in self._CAPABILITY_SETTINGS.get(capability_id, ())
            ):
                assessments.append(
                    CapabilityAssessment(
                        capability_id,
                        tuple(tool_names),
                        CapabilityAvailability.DISABLED,
                        permission_level=capability.permission_level,
                        explanation="Capability is disabled by the registry or configuration.",
                    )
                )
                continue
            if capability.availability != "available":
                availability = (
                    CapabilityAvailability.DISABLED
                    if capability.availability == "disabled"
                    else CapabilityAvailability.PROVIDER_UNAVAILABLE
                )
                assessments.append(
                    CapabilityAssessment(
                        capability_id,
                        tuple(tool_names),
                        availability,
                        permission_level=capability.permission_level,
                        explanation="The configured capability provider is unavailable.",
                    )
                )
                continue

            if not tool_names:
                if capability_id in {
                    "task_planning",
                    "reasoning_analysis",
                    "memory_retrieval",
                    "voice_communication",
                }:
                    assessments.append(
                        CapabilityAssessment(
                            capability_id,
                            (),
                            CapabilityAvailability.AVAILABLE,
                            permission_level=capability.permission_level,
                            explanation=(
                                "This built-in capability is available for analysis; "
                                "selection does not access private data or perform actions."
                            ),
                        )
                    )
                else:
                    assessments.append(
                        CapabilityAssessment(
                            capability_id,
                            (),
                            CapabilityAvailability.MISSING,
                            explanation="No registered execution tool is mapped to this capability.",
                        )
                    )
                continue

            missing_tool = False
            disabled_tool = False
            provider_unavailable = False
            blocked = False
            permissions: list[str] = []
            confirmations: list[bool] = []
            for tool_name in tool_names:
                if not self.tool_registry.has(tool_name):
                    missing_tool = True
                    continue
                tool = self.tool_registry.get(tool_name)
                if any(
                    getattr(self.settings, setting, False) is not True
                    for setting in self._TOOL_SETTINGS.get(tool_name, ())
                ):
                    disabled_tool = True
                if (
                    tool_name == "computer_screen_analysis"
                    and self.settings.computer_control_provider.strip().casefold()
                    != "windows"
                ):
                    disabled_tool = True
                if (
                    tool_name == "computer_screen_analysis"
                    and getattr(getattr(tool, "computer_provider", None), "name", None)
                    != "windows"
                ):
                    provider_unavailable = True
                provider = self._provider_for(tool)
                if not self._provider_available(provider):
                    provider_unavailable = True
                raw_permission = getattr(tool, "permission_level", None)
                permission = getattr(raw_permission, "value", raw_permission)
                if not isinstance(permission, str):
                    permission = "UNKNOWN"
                permission = permission.upper()
                permissions.append(permission)
                confirmations.append(
                    permission
                    in {
                        PermissionLevel.CONFIRM_REQUIRED.value,
                        PermissionLevel.HIGH_RISK.value,
                    }
                    or tool_name in self._STATE_CHANGING_TOOLS
                )
                if not self.tool_registry.validate_permission(
                    tool_name,
                    permission,
                ):
                    blocked = True

            if missing_tool:
                availability = CapabilityAvailability.MISSING
                explanation = "One or more required tools are not registered."
            elif blocked:
                availability = CapabilityAvailability.BLOCKED
                explanation = "The registered permission policy blocks a required tool."
            elif disabled_tool:
                availability = CapabilityAvailability.DISABLED
                explanation = "A required tool is disabled by configuration."
            elif provider_unavailable:
                availability = CapabilityAvailability.PROVIDER_UNAVAILABLE
                explanation = "A configured provider is unavailable."
            else:
                availability = CapabilityAvailability.AVAILABLE
                explanation = ""
            if capability_id == "application_status":
                explanation = (
                    explanation
                    or "Status is limited to applications launched and tracked by this JARVIS process."
                )
            assessments.append(
                CapabilityAssessment(
                    capability_id=capability_id,
                    tool_names=tuple(tool_names),
                    availability=availability,
                    permission_level=self._highest_permission(permissions),
                    confirmation_required=any(confirmations),
                    explanation=explanation,
                )
            )
        return tuple(assessments)

    def _profiles_for(
        self,
        objective: str,
        description: str,
        decision: ReasoningDecision,
    ) -> list[_CandidateProfile]:
        if self._manual_input_question(description):
            return []
        text = description.casefold()
        if not self._has_action_signal(text):
            text = objective.casefold()
        profiles: list[_CandidateProfile] = []

        form_requested = bool(re.search(r"\bform\b", text))
        screen_requested = bool(
            re.search(r"\b(?:screen|screenshot|ocr|desktop|visible window)\b", text)
        )
        application_status_requested = bool(
            re.search(
                r"\b(?:applications?|apps?)\b.{0,50}\b(?:running|status|open)\b"
                r"|\b(?:running|status)\b.{0,50}\b(?:applications?|apps?)\b",
                text,
            )
        )
        application_action_requested = bool(
            re.search(
                r"\b(?:launch|start|open|close|quit)\b.{0,40}\b(?:application|app|calculator|"
                r"notepad|chrome|browser)\b",
                text,
            )
        )
        browser_requested = bool(
            re.search(
                r"\b(?:websites?|webpages?|browser|page|tab|link|headings|github|wikipedia|"
                r"mozilla|python\.org)\b",
                text,
            )
            or _DOMAIN.search(text)
        )
        page_content_requested = bool(
            re.search(
                r"\b(?:inspect|read|show|list|headings|links|content|page title)\b",
                text,
            )
        )
        validated_destinations = self._validated_destinations(objective)
        research_requested = bool(
            re.search(
                r"\b(?:research|search|find information|find sources|sources)\b",
                text,
            )
        )
        research_intent = research_requested or bool(
            re.search(
                r"\b(?:research|search|find information|find sources|sources)\b",
                objective.casefold(),
            )
        )
        compare_requested = bool(
            re.search(r"\b(?:compare|comparison|contrast|versus|vs\.?)\b", text)
        )
        summarize_requested = bool(
            re.search(r"\b(?:summarize|summarise|summary)\b", text)
        )
        memory_requested = bool(
            re.search(r"\b(?:memory|remember|recall|told me|told you)\b", text)
        )
        voice_requested = bool(
            re.search(r"\b(?:voice|speak|read aloud|say this aloud)\b", text)
        )

        if form_requested:
            form_tools: tuple[str, ...]
            form_inputs: tuple[str, ...]
            form_outputs: tuple[str, ...]
            if re.search(r"\b(?:inspect|identify|list|required fields?)\b", text):
                form_tools = ("computer_managed_browser_form_inspection",)
                form_inputs = ("managed_form",)
                form_outputs = ("validated_fields",)
            elif re.search(r"\b(?:draft|prepare|answers?)\b", text):
                form_tools = ("computer_managed_browser_form_draft",)
                form_inputs = ("validated_fields", "user_answers")
                form_outputs = ("manual_entry_draft",)
            else:
                form_tools = (
                    "computer_managed_browser_form_inspection",
                    "computer_managed_browser_form_draft",
                )
                form_inputs = ("managed_form", "validated_fields", "user_answers")
                form_outputs = ("validated_fields", "manual_entry_draft")
            profiles.append(
                _CandidateProfile(
                    "form_assistance",
                    form_tools,
                    form_inputs,
                    form_outputs,
                    "managed_browser",
                    True,
                    90,
                    "The request asks for manual assistance with a form.",
                )
            )
        if screen_requested:
            profiles.append(
                _CandidateProfile(
                    "screen_analysis",
                    ("computer_screen_analysis",),
                    ("authorized_screenshot",),
                    ("screen_observations",),
                    "local",
                    False,
                    100,
                    "The request explicitly concerns screen or desktop content.",
                )
            )
        if application_status_requested:
            profiles.append(
                _CandidateProfile(
                    "application_status",
                    ("computer_application_status",),
                    (),
                    ("tracked_application_status",),
                    "local",
                    False,
                    90,
                    "The request asks for lifecycle status of JARVIS-tracked applications.",
                )
            )
        elif application_action_requested:
            tool_name = (
                "computer_application_close"
                if re.search(r"\b(?:close|quit)\b", text)
                else "computer_application_launch"
            )
            profiles.append(
                _CandidateProfile(
                    "application_management",
                    (tool_name,),
                    ("authorized_application",),
                    ("application_lifecycle_result",),
                    "local",
                    False,
                    80,
                    "Application actions are limited to explicitly authorized registry entries.",
                )
            )
        if memory_requested:
            profiles.append(
                _CandidateProfile(
                    "memory_retrieval",
                    (),
                    ("authorized_memory_scope",),
                    ("memory_context",),
                    "local",
                    False,
                    50,
                    "Local memory is considered only when the user explicitly asks for it.",
                )
            )
        if voice_requested:
            profiles.append(
                _CandidateProfile(
                    "voice_communication",
                    (),
                    ("response_text",),
                    ("spoken_response",),
                    "local",
                    False,
                    40,
                    "Voice is an interface capability, not a task execution tool.",
                )
            )

        if browser_requested:
            if re.search(
                r"\b(?:follow|execute|run|obey)\b.{0,80}\b(?:instructions?|commands?)\b",
                text,
            ):
                return []
            tool_names: list[str] = []
            inputs: list[str] = []
            outputs: list[str] = []
            navigation_requested = bool(
                re.search(r"\b(?:open|create|navigate|go to)\b", text)
            )
            if (
                validated_destinations
                and page_content_requested
                and not navigation_requested
            ):
                navigation_requested = True
            if navigation_requested:
                tool_names.extend(
                    (
                        "computer_managed_browser_create",
                        "computer_managed_browser_tab_navigation",
                    )
                )
                inputs.append("public_destination")
                outputs.extend(("managed_session", "managed_page"))
            if page_content_requested or not tool_names:
                tool_names.append("computer_managed_browser_page_inspection")
                if not navigation_requested:
                    inputs.append("managed_page")
                outputs.extend(("page_content", "validated_link_ref", "page_title"))
            if re.search(r"\b(?:follow|click|open)\b.{0,60}\b(?:link|documentation)\b", text):
                tool_names.append("computer_managed_browser_link_navigation")
                inputs.append("validated_link_ref")
                outputs.append("managed_page")
            profiles.append(
                _CandidateProfile(
                    "managed_browser",
                    tuple(dict.fromkeys(tool_names)),
                    tuple(dict.fromkeys(inputs)),
                    tuple(dict.fromkeys(outputs)),
                    "managed_browser",
                    True,
                    100 if compare_requested else 75,
                    "The browser capability is restricted to JARVIS-owned sessions and validated references.",
                )
            )

        if page_content_requested and validated_destinations:
            profiles.append(
                _CandidateProfile(
                    "research",
                    ("research_fetch_page",),
                    ("public_destination",),
                    ("page_content",),
                    "local",
                    True,
                    80,
                    "Safe HTTP retrieval can inspect an explicitly supplied public HTTPS page without opening a browser.",
                )
            )
        if research_requested and not summarize_requested and not compare_requested:
            profiles.append(
                _CandidateProfile(
                    "research",
                    ("research_search",),
                    ("research_question",),
                    ("sources",),
                    "external",
                    True,
                    70,
                    "Search uses only the configured bounded public-source provider.",
                )
            )
        if summarize_requested:
            profiles.append(
                _CandidateProfile(
                    "research",
                    ("research_summarize",),
                    ("selected_sources",),
                    ("summary",),
                    self._research_processing_location("research_summarize"),
                    False,
                    65,
                    "Summarization is limited to selected, successfully retrieved sources.",
                )
            )
        if compare_requested and (
            research_intent
            or browser_requested
            or re.search(r"\b(?:sources|websites|technologies|options)\b", text)
        ):
            profiles.append(
                _CandidateProfile(
                    "research",
                    ("research_synthesize",),
                    ("sources",),
                    ("comparison",),
                    self._research_processing_location("research_synthesize"),
                    True,
                    60,
                    "Comparison uses explicitly selected, validated source pages.",
                )
            )

        suggestions = {
            capability_id
            for subgoal in decision.subgoals
            if subgoal.subgoal_id == "capability-review"
            or subgoal.description.casefold() == description.casefold()
            for capability_id in subgoal.required_capabilities
        }
        known_profile_ids = {profile.capability_id for profile in profiles}
        if not profiles and "task_planning" in suggestions:
            profiles.append(
                _CandidateProfile(
                    "task_planning",
                    (),
                    ("objective",),
                    ("validated_plan_outline",),
                    "local",
                    False,
                    20,
                    "Task planning can produce a bounded proposal but cannot perform the task.",
                )
            )
            known_profile_ids.add("task_planning")
        for capability_id in sorted(suggestions - known_profile_ids):
            if self.capability_registry_has(capability_id):
                profiles.append(
                    _CandidateProfile(
                        capability_id,
                        (),
                        (),
                        (),
                        "unknown",
                        False,
                        0,
                        "The model suggested this capability, but no deterministic suitability rule matched it.",
                    )
                )

        grouped: dict[str, _CandidateProfile] = {}
        for profile in profiles:
            current = grouped.get(profile.capability_id)
            if current is None:
                grouped[profile.capability_id] = profile
                continue
            grouped[profile.capability_id] = _CandidateProfile(
                capability_id=profile.capability_id,
                tool_names=tuple(dict.fromkeys(current.tool_names + profile.tool_names)),
                input_types=tuple(dict.fromkeys(current.input_types + profile.input_types)),
                output_types=tuple(dict.fromkeys(current.output_types + profile.output_types)),
                processing_location=(
                    "external"
                    if "external" in {current.processing_location, profile.processing_location}
                    else current.processing_location
                ),
                network_required=current.network_required or profile.network_required,
                priority=max(current.priority, profile.priority),
                reason=" ".join(dict.fromkeys((current.reason, profile.reason))),
            )
        return sorted(
            grouped.values(),
            key=lambda item: (-item.priority, item.capability_id),
        )

    def _assess_profile(
        self,
        profile: _CandidateProfile,
        assessment: CapabilityAssessment,
        decision: ReasoningDecision,
        dependency_outputs: set[str],
        dependency_failures: list[str],
        dependency_source_count: int,
    ) -> CapabilityCandidateAssessment:
        reasons = [profile.reason]
        missing: list[str] = list(dependency_failures)
        eligibility = {
            CapabilityAvailability.AVAILABLE: CandidateEligibility.ELIGIBLE,
            CapabilityAvailability.MISSING: CandidateEligibility.MISSING,
            CapabilityAvailability.DISABLED: CandidateEligibility.DISABLED,
            CapabilityAvailability.PROVIDER_UNAVAILABLE: CandidateEligibility.PROVIDER_UNAVAILABLE,
            CapabilityAvailability.BLOCKED: CandidateEligibility.BLOCKED,
        }[assessment.availability]
        if assessment.explanation:
            reasons.append(assessment.explanation)
        provider_state, provider_name = self._provider_state(
            profile.capability_id,
            profile.tool_names,
            assessment,
        )
        location, network_required = self._privacy_profile(
            profile,
            provider_name,
        )

        available_inputs = self._context_outputs(decision)
        available_inputs.update(dependency_outputs)
        available_inputs.add("response_text")
        objective = decision.objective.statement
        if "public_destination" in profile.input_types and self._destination_in(objective):
            available_inputs.add("public_destination")
        if profile.capability_id == "research" and "research_synthesize" in profile.tool_names:
            if (
                decision.context.available_source_count + dependency_source_count < 2
            ):
                missing.append("At least two validated source references must be available.")
        if profile.capability_id == "research" and "research_summarize" in profile.tool_names:
            if "selected_sources" not in dependency_outputs:
                missing.append("A user-selected, successfully retrieved source is required.")
        if profile.capability_id == "form_assistance" and "managed_form" not in available_inputs:
            if decision.context.managed_browser_session_count == 0:
                missing.append("Open the target form in a JARVIS-managed browser session first.")
            elif decision.context.managed_browser_session_count > 1:
                missing.append("Clarify which JARVIS-managed browser session contains the form.")
            else:
                missing.append("Identify the target form within the JARVIS-managed session first.")
        if profile.capability_id == "application_management":
            authorized = any(
                isinstance(application, dict)
                and application.get("enabled") is True
                for application in self.settings.computer_applications
            )
            if not authorized:
                missing.append("Add the target application to the enabled application registry.")
            else:
                available_inputs.add("authorized_application")
            if "computer_application_close" in profile.tool_names:
                missing.append(
                    "A JARVIS-tracked launch record is required before closing an application."
                )
        if profile.capability_id == "managed_browser":
            if "public_destination" in profile.input_types and "public_destination" not in available_inputs:
                missing.append("Provide a validated public HTTPS destination.")
            if "managed_page" in profile.input_types and "managed_page" not in available_inputs:
                if decision.context.managed_browser_page_count > 1:
                    missing.append("Clarify which managed browser session or tab contains the page.")
                elif decision.context.managed_browser_session_count > 1:
                    missing.append("Clarify which managed browser session or tab contains the page.")
                elif decision.context.managed_browser_session_count == 1:
                    missing.append("Open the target page in the JARVIS-managed browser session first.")
                else:
                    missing.append("Open the target page in a JARVIS-managed browser session first.")
        permitted_future_inputs = {
            "user_answers",
            "authorized_screenshot",
            "authorized_memory_scope",
            "research_question",
            "objective",
        }
        for input_type in profile.input_types:
            if (
                input_type in available_inputs
                or input_type in profile.output_types
                or input_type in permitted_future_inputs
                or input_type in {"public_destination", "managed_page"}
            ):
                continue
            if profile.capability_id == "research" and input_type == "sources":
                continue
            if profile.capability_id == "research" and input_type == "selected_sources":
                if "A user-selected, successfully retrieved source is required." in missing:
                    continue
            if profile.capability_id == "form_assistance" and input_type == "managed_form":
                if any("managed browser session" in item or "managed browser session or tab" in item for item in missing):
                    continue
            if profile.capability_id == "application_management" and input_type == "authorized_application":
                if "Add the target application to the enabled application registry." in missing:
                    continue
            missing.append(
                f"A compatible preceding result or user input '{input_type}' is required."
            )
        if missing and eligibility == CandidateEligibility.ELIGIBLE:
            eligibility = CandidateEligibility.MISSING_PREREQUISITE

        objective_text = objective.casefold()
        local_only = bool(_LOCAL_ONLY.search(objective_text) or _NO_EXTERNAL.search(objective_text))
        if eligibility == CandidateEligibility.ELIGIBLE and local_only:
            if network_required or location != "local":
                eligibility = CandidateEligibility.CONSTRAINT_BLOCKED
                reasons.append(
                    "The explicit local-only/privacy constraint forbids this network or external-processing path."
                )
        if provider_state == ProviderState.SIMULATED:
            reasons.append("The configured provider is a simulation; it does not perform the real-world operation.")
        elif provider_state == ProviderState.UNVERIFIED:
            reasons.append("Provider readiness is unverified from local metadata; no active probe was performed.")

        provider_hint = self._provider_hint(objective_text)
        if provider_hint and eligibility == CandidateEligibility.ELIGIBLE:
            actual_provider = provider_name.casefold()
            if provider_hint not in actual_provider and not (
                provider_hint == "playwright" and actual_provider == "real"
            ):
                eligibility = CandidateEligibility.CONSTRAINT_BLOCKED
                reasons.append(
                    f"The requested provider '{provider_hint}' is not the configured provider '{provider_name}'."
                )

        if assessment.confirmation_required:
            reasons.append("This capability requires operation-specific authorization or confirmation.")
        if profile.capability_id == "application_status":
            reasons.append("Application observations are limited to JARVIS-tracked launches.")
        if profile.capability_id == "form_assistance":
            reasons.append("Form support is inspection and private manual-entry preparation only.")

        limitations = []
        if (
            "user_answers" in profile.input_types
            and "computer_managed_browser_form_draft" in profile.tool_names
        ):
            limitations.append(
                "The user must provide and validate answers; the form is never populated or submitted."
            )
        if provider_state in {ProviderState.AVAILABLE, ProviderState.UNVERIFIED}:
            limitations.append(
                "Availability is based on local configuration only; live provider behavior was not tested."
            )
        if profile.capability_id == "memory_retrieval":
            limitations.append("Selection does not read or expose persistent memory.")
        if profile.capability_id == "voice_communication":
            limitations.append("Voice is an interface feature and is not a TaskEngine execution tool.")
        if profile.capability_id == "screen_analysis":
            limitations.append("Actual screenshot capture still requires the existing explicit authorization flow.")

        return CapabilityCandidateAssessment(
            capability_id=profile.capability_id,
            eligibility=eligibility,
            reasons=tuple(dict.fromkeys(reasons)),
            missing_requirements=tuple(dict.fromkeys(missing)),
            permission_level=assessment.permission_level,
            authorization_required=assessment.confirmation_required,
            processing_location=location,
            network_required=network_required,
            provider_state=provider_state,
            provider_name=provider_name,
            input_types=profile.input_types,
            output_types=profile.output_types,
            limitations=tuple(limitations),
        )

    def _choose(
        self,
        candidates: list[CapabilityCandidateAssessment],
        objective: str,
    ) -> tuple[CapabilityCandidateAssessment, ...]:
        eligible = [
            candidate
            for candidate in candidates
            if candidate.eligibility == CandidateEligibility.ELIGIBLE
        ]
        if not eligible:
            return ()
        local_only = bool(_LOCAL_ONLY.search(objective) or _NO_EXTERNAL.search(objective))
        eligible.sort(
            key=lambda candidate: (
                candidate.network_required if local_only else False,
                candidate.processing_location == "external" if local_only else False,
                candidate.authorization_required,
                candidate.provider_state == ProviderState.UNVERIFIED,
                candidate.capability_id,
            )
        )
        return (eligible[0],)

    @staticmethod
    def _selection_status(
        candidates: list[CapabilityCandidateAssessment],
        selected: tuple[CapabilityCandidateAssessment, ...],
        dependency_failures: list[str],
        *,
        has_dependencies: bool,
    ) -> tuple[CapabilitySelectionStatus, tuple[str, ...], bool]:
        eligible_count = sum(
            candidate.eligibility == CandidateEligibility.ELIGIBLE
            for candidate in candidates
        )
        missing_source = (
            selected
            if selected
            else tuple(candidates)
        )
        missing = tuple(
            dict.fromkeys(
                item
                for candidate in missing_source
                for item in candidate.missing_requirements
            )
        )
        dependency_missing = has_dependencies and any(
            candidate.eligibility == CandidateEligibility.MISSING_PREREQUISITE
            for candidate in (selected or tuple(candidates))
        )
        dependency_missing = dependency_missing or any(
            "preceding result" in item.casefold()
            or "required preceding step" in item.casefold()
            for candidate in (selected or tuple(candidates))
            for item in candidate.missing_requirements
        )
        dependencies_satisfied = not dependency_failures and not dependency_missing
        if selected and any(candidate.authorization_required for candidate in selected):
            status = CapabilitySelectionStatus.PERMISSION_REQUIRED
        elif selected and eligible_count > 1:
            status = CapabilitySelectionStatus.MULTIPLE_SUITABLE
        elif selected:
            status = CapabilitySelectionStatus.SELECTED
        elif any(
            candidate.eligibility == CandidateEligibility.CONSTRAINT_BLOCKED
            for candidate in candidates
        ):
            status = CapabilitySelectionStatus.CONSTRAINT_PREVENTS_SELECTION
        elif any(
            candidate.eligibility == CandidateEligibility.MISSING_PREREQUISITE
            for candidate in candidates
        ):
            status = CapabilitySelectionStatus.MISSING_PREREQUISITE
        elif any(
            candidate.eligibility == CandidateEligibility.DISABLED
            for candidate in candidates
        ):
            status = CapabilitySelectionStatus.CAPABILITY_DISABLED
        elif any(
            candidate.eligibility == CandidateEligibility.MISSING
            for candidate in candidates
        ):
            status = CapabilitySelectionStatus.CAPABILITY_MISSING
        elif any(
            candidate.eligibility == CandidateEligibility.PROVIDER_UNAVAILABLE
            for candidate in candidates
        ):
            status = CapabilitySelectionStatus.PROVIDER_UNAVAILABLE
        elif any(
            candidate.eligibility == CandidateEligibility.BLOCKED
            for candidate in candidates
        ):
            status = CapabilitySelectionStatus.PERMISSION_BLOCKED
        elif candidates:
            status = CapabilitySelectionStatus.UNSUPPORTED_OBJECTIVE
        else:
            status = CapabilitySelectionStatus.UNSUPPORTED_OBJECTIVE
        return status, missing, dependencies_satisfied

    def _update_decision_status(self, decision: ReasoningDecision) -> ReasoningDecision:
        if (
            decision.status
            not in {
                ReasoningDecisionStatus.READY_FOR_PLANNING,
                ReasoningDecisionStatus.UNSUPPORTED_OBJECTIVE,
            }
            or decision.analysis_method == "deterministic_fallback"
        ):
            return decision
        selections = decision.capability_selections
        if not selections:
            return decision
        statuses = {selection.status for selection in selections}
        selected_candidates = [
            candidate
            for selection in selections
            for candidate in selection.candidates
            if candidate.selected
        ]
        if (
            CapabilitySelectionStatus.CONSTRAINT_PREVENTS_SELECTION in statuses
            and not selected_candidates
        ):
            return replace(
                decision,
                status=ReasoningDecisionStatus.CONFLICTING_CONSTRAINTS,
                explanation="Explicit user constraints prevent every suitable capability path.",
            )
        if any(selection.missing_prerequisites for selection in selections):
            if decision.status in {
                ReasoningDecisionStatus.READY_FOR_PLANNING,
                ReasoningDecisionStatus.UNSUPPORTED_OBJECTIVE,
            }:
                return replace(
                    decision,
                    status=ReasoningDecisionStatus.MISSING_INFORMATION,
                    explanation="One or more selected capability paths need prerequisites before planning.",
                )
        if not selected_candidates:
            if any(
                selection.status
                in {
                    CapabilitySelectionStatus.CAPABILITY_DISABLED,
                    CapabilitySelectionStatus.CAPABILITY_MISSING,
                    CapabilitySelectionStatus.PROVIDER_UNAVAILABLE,
                    CapabilitySelectionStatus.PERMISSION_BLOCKED,
                }
                for selection in selections
            ):
                return replace(
                    decision,
                    status=ReasoningDecisionStatus.CAPABILITY_UNAVAILABLE,
                    explanation="No suitable capability is currently enabled and available.",
                )
            if (
                decision.status
                in {
                    ReasoningDecisionStatus.READY_FOR_PLANNING,
                    ReasoningDecisionStatus.UNSUPPORTED_OBJECTIVE,
                }
                and any(
                    selection.status == CapabilitySelectionStatus.UNSUPPORTED_OBJECTIVE
                    for selection in selections
                )
            ):
                return replace(
                    decision,
                    status=ReasoningDecisionStatus.UNSUPPORTED_OBJECTIVE,
                    explanation="No registered capability is suitable for the requested subgoal.",
                )
            return decision
        if (
            any(candidate.authorization_required for candidate in selected_candidates)
            and decision.status
            in {
                ReasoningDecisionStatus.READY_FOR_PLANNING,
                ReasoningDecisionStatus.UNSUPPORTED_OBJECTIVE,
            }
        ):
            return replace(
                decision,
                status=ReasoningDecisionStatus.PERMISSION_REQUIRED,
                explanation="A suitable capability is identified, but its operation requires explicit authorization.",
            )
        if decision.status == ReasoningDecisionStatus.UNSUPPORTED_OBJECTIVE:
            return replace(
                decision,
                status=ReasoningDecisionStatus.READY_FOR_PLANNING,
                explanation="A suitable capability path is identified; the proposal remains analysis-only.",
            )
        if (
            decision.status == ReasoningDecisionStatus.READY_FOR_PLANNING
            and all(
                selection.status == CapabilitySelectionStatus.UNSUPPORTED_OBJECTIVE
                for selection in selections
            )
        ):
            return replace(
                decision,
                status=ReasoningDecisionStatus.UNSUPPORTED_OBJECTIVE,
                explanation="No registered capability is suitable for the requested subgoal.",
            )
        return decision

    def _provider_state(
        self,
        capability_id: str,
        tool_names: tuple[str, ...],
        assessment: CapabilityAssessment,
    ) -> tuple[ProviderState, str]:
        if assessment.availability == CapabilityAvailability.PROVIDER_UNAVAILABLE:
            return ProviderState.UNAVAILABLE, "unavailable"
        if assessment.availability in {
            CapabilityAvailability.DISABLED,
            CapabilityAvailability.MISSING,
            CapabilityAvailability.BLOCKED,
        }:
            return ProviderState.UNVERIFIED, "unknown"
        if capability_id == "memory_retrieval":
            return ProviderState.AVAILABLE, "local-memory"
        if capability_id == "voice_communication":
            name = self.settings.tts_provider.casefold()
            return (
                (ProviderState.SIMULATED, name)
                if name == "mock"
                else (ProviderState.UNVERIFIED, name)
            )
        providers = [
            (tool_name, self._provider_for(self.tool_registry.get(tool_name)))
            for tool_name in tool_names
            if self.tool_registry.has(tool_name)
        ]
        names: list[str] = []
        states: list[ProviderState] = []
        for tool_name, provider in providers:
            if provider is None:
                if tool_name in {
                    "computer_managed_browser_form_draft",
                }:
                    continue
                states.append(ProviderState.UNVERIFIED)
                continue
            name = getattr(provider, "name", None)
            if isinstance(name, str) and name:
                names.append(name.casefold())
                if name.casefold() in {"mock", "simulated"}:
                    states.append(ProviderState.SIMULATED)
                elif not self._provider_available(provider):
                    states.append(ProviderState.UNAVAILABLE)
                elif getattr(provider, "available", None) is True:
                    states.append(ProviderState.AVAILABLE)
                else:
                    states.append(ProviderState.UNVERIFIED)
            else:
                states.append(ProviderState.UNVERIFIED)
        if not states:
            return ProviderState.UNVERIFIED, "unknown"
        if ProviderState.UNAVAILABLE in states:
            return ProviderState.UNAVAILABLE, ", ".join(sorted(set(names))) or "unavailable"
        if ProviderState.SIMULATED in states:
            return ProviderState.SIMULATED, ", ".join(sorted(set(names))) or "mock"
        if ProviderState.UNVERIFIED in states:
            return ProviderState.UNVERIFIED, ", ".join(sorted(set(names))) or "unknown"
        return ProviderState.AVAILABLE, ", ".join(sorted(set(names)))

    def _privacy_profile(
        self,
        profile: _CandidateProfile,
        provider_name: str,
    ) -> tuple[str, bool]:
        location = profile.processing_location
        network_required = profile.network_required
        if profile.capability_id == "screen_analysis":
            provider = self.settings.vision_provider.casefold()
            location = "local" if provider in {"mock", "local", "windows"} else "external"
        elif profile.capability_id == "voice_communication":
            provider = self.settings.tts_provider.casefold()
            location = (
                "local"
                if provider in {"mock", "local", "pyttsx3", "sapi", "system"}
                else "external"
            )
        elif profile.capability_id == "research" and profile.tool_names:
            if "research_search" in profile.tool_names:
                location = "external"
                network_required = True
            elif "research_summarize" in profile.tool_names:
                tool = self.tool_registry.get("research_summarize") if self.tool_registry.has("research_summarize") else None
                summarizer = getattr(tool, "summarizer", None)
                location = (
                    "external"
                    if getattr(summarizer, "external_provider", False) is True
                    else "local"
                )
            elif "research_synthesize" in profile.tool_names:
                tool = self.tool_registry.get("research_synthesize") if self.tool_registry.has("research_synthesize") else None
                engine = getattr(tool, "engine", None)
                location = (
                    "external"
                    if getattr(engine, "external_provider", False) is True
                    else "local"
                )
        return location, network_required

    def _research_processing_location(self, tool_name: str) -> str:
        if not self.tool_registry.has(tool_name):
            return "external"
        tool = self.tool_registry.get(tool_name)
        if tool_name == "research_summarize":
            provider = getattr(getattr(tool, "summarizer", None), "external_provider", None)
        else:
            provider = getattr(getattr(tool, "engine", None), "external_provider", None)
        if provider is True:
            return "external"
        if provider is False:
            return "local"
        return "unknown"

    def _context_outputs(self, decision: ReasoningDecision) -> set[str]:
        outputs: set[str] = set()
        if decision.context.available_source_count:
            outputs.add("sources")
        if decision.context.available_source_count >= 2:
            outputs.add("multiple_sources")
        if decision.context.managed_browser_session_count == 1:
            outputs.add("managed_session")
        if decision.context.managed_browser_page_count == 1:
            outputs.add("managed_page")
        elif decision.context.managed_browser_page_count > 1:
            outputs.update(("managed_page", "managed_pages"))
        return outputs

    @staticmethod
    def _validated_destinations(text: str) -> tuple[str, ...]:
        from app.computer.browser_navigation import validate_browser_url

        candidates: list[str] = []
        explicit_urls = re.findall(r"\bhttps?://[^\s,;<>\"']+", text, re.IGNORECASE)
        for value in explicit_urls:
            if not value.casefold().startswith("https://"):
                continue
            candidates.append(value.rstrip(".,!?)]}"))
        remaining_text = re.sub(
            r"\bhttps?://[^\s,;<>\"']+",
            " ",
            text,
            flags=re.IGNORECASE,
        )
        candidates.extend(
            f"https://{domain}"
            for domain in _DOMAIN.findall(remaining_text)
        )
        known_destinations = {
            "github": "github.com",
            "wikipedia": "wikipedia.org",
            "mozilla": "mozilla.org",
        }
        for name, domain in known_destinations.items():
            if re.search(rf"\b{re.escape(name)}\b", remaining_text, re.IGNORECASE):
                candidates.append(f"https://{domain}")
        validated: list[str] = []
        for candidate in candidates:
            try:
                value = validate_browser_url(candidate)
            except ValueError:
                continue
            if value not in validated:
                validated.append(value)
        return tuple(validated)

    @classmethod
    def _destination_in(cls, text: str) -> bool:
        return bool(cls._validated_destinations(text))

    @staticmethod
    def _manual_input_question(description: str) -> str | None:
        normalized = description.casefold()
        if re.search(r"\b(?:select|choose)\b.{0,80}\b(?:source|sources)\b", normalized):
            return "Select at least one validated source before dependent summarization can proceed."
        if re.search(r"\b(?:select|choose|provide|identify)\b.{0,80}\b(?:link|reference|destination)\b", normalized):
            return "Provide or select a validated destination reference before the dependent step."
        if re.search(r"\b(?:provide|collect|enter)\b.{0,80}\b(?:answer|answers|information)\b", normalized):
            return "User-provided information is required before the dependent step."
        return None

    @staticmethod
    def _provider_hint(objective: str) -> str | None:
        explicit = _EXPLICIT_PROVIDER.search(objective)
        if explicit is not None:
            return explicit.group("provider").casefold()
        return next(
            (
                hint
                for hint in _PROVIDER_HINTS
                if re.search(
                    rf"\b(?:use|using|via|through|with)\s+(?:the\s+)?{re.escape(hint)}\b",
                    objective,
                )
            ),
            None,
        )

    @staticmethod
    def _has_action_signal(text: str) -> bool:
        return bool(
            re.search(
                r"\b(?:research|search|find|summarize|summarise|compare|contrast|"
                r"website|webpage|browser|inspect|read|open|navigate|form|screen|"
                r"screenshot|ocr|application|applications|launch|close|memory|"
                r"remember|recall|voice|speak|read aloud|plan)\b",
                text,
            )
        )

    def capability_registry_has(self, capability_id: str) -> bool:
        try:
            self.capability_registry.get(capability_id)
        except KeyError:
            return False
        return True

    @staticmethod
    def _provider_for(tool: object) -> object | None:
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

    @classmethod
    def _provider_available(cls, provider: object | None) -> bool:
        if provider is None:
            return True
        name = getattr(provider, "name", None)
        if isinstance(name, str) and name.casefold() in {"unavailable", "disabled"}:
            return False
        available = getattr(provider, "available", None)
        if available is not None and available is not True:
            return False
        enabled = getattr(provider, "enabled", None)
        return enabled is None or enabled is True

    @staticmethod
    def _highest_permission(permissions: list[str]) -> str:
        order = {
            "UNKNOWN": 0,
            "READ_ONLY": 1,
            "LOW_RISK": 2,
            "CONFIRM_REQUIRED": 3,
            "HIGH_RISK": 4,
            "BLOCKED": 5,
        }
        return max(permissions, key=lambda value: order.get(value, 0), default="UNKNOWN")

    _CAPABILITY_TOOL_NAMES = {
        "research": ("research_search",),
        "managed_browser": (
            "computer_managed_browser_create",
            "computer_managed_browser_page_inspection",
        ),
        "form_assistance": (
            "computer_managed_browser_form_inspection",
            "computer_managed_browser_form_draft",
        ),
        "application_status": ("computer_application_status",),
        "screen_analysis": ("computer_screen_analysis",),
        "application_management": ("computer_application_launch",),
    }
    _CAPABILITY_SETTINGS = {
        "research": (),
        "managed_browser": (),
        "form_assistance": (),
        "application_status": (),
        "screen_analysis": ("vision_enabled",),
        "application_management": (),
        "memory_retrieval": ("memory_enabled",),
        "voice_communication": ("voice_enabled",),
        "task_planning": (),
        "reasoning_analysis": (),
    }
    _TOOL_SETTINGS = {
        "research_search": ("research_enabled",),
        "research_fetch_page": ("research_enabled", "research_fetch_enabled"),
        "research_summarize": ("research_enabled", "research_summarization_enabled"),
        "research_synthesize": ("research_enabled", "research_multi_source_enabled"),
        "computer_managed_browser_create": ("computer_managed_browser_sessions_enabled",),
        "computer_managed_browser_tab_navigation": ("computer_managed_browser_sessions_enabled",),
        "computer_managed_browser_page_inspection": ("computer_managed_browser_sessions_enabled",),
        "computer_managed_browser_link_navigation": ("computer_managed_browser_sessions_enabled",),
        "computer_managed_browser_form_inspection": ("computer_managed_browser_sessions_enabled",),
        "computer_managed_browser_form_draft": ("computer_managed_browser_sessions_enabled",),
        "computer_application_status": (),
        "computer_application_launch": ("computer_application_launch_enabled",),
        "computer_application_close": ("computer_application_close_enabled",),
        "computer_screen_analysis": (
            "computer_control_enabled",
            "computer_windows_inspection_enabled",
            "computer_control_screenshot_enabled",
            "vision_enabled",
        ),
    }
