from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Optional

from app.ai.persona import CapabilityRegistry
from app.core.tooling import ToolRegistry
from app.config.settings import Settings

from .ai_decomposer import AIReasoningDecomposer, AIReasoningError
from .capability_selection import CapabilitySelectionEngine
from .models import (
    CapabilityAssessment,
    ExplicitConstraint,
    ProposedAction,
    ReasoningDecision,
    ReasoningDecisionStatus,
    RelevantContext,
    RequiredInformation,
    Subgoal,
    UserObjective,
)


@dataclass(frozen=True, slots=True)
class ReasoningRequest:
    recognized: bool
    objective: str = ""
    mode: str = "steps"


@dataclass(frozen=True, slots=True)
class _GoalDraft:
    subgoal_id: str
    description: str
    capability_id: str
    tool_name: Optional[str]
    parameters: tuple[tuple[str, str], ...]
    expected_outcome: str
    depends_on: tuple[str, ...] = ()


_REASONING_REQUESTS = (
    (
        "steps",
        re.compile(
            r"^(?:please\s+)?how would you complete (?:this|the) task"
            r"(?:\s*[:\-]\s*|\?\s*)(?P<objective>.+?)[.!?]*$",
            re.IGNORECASE,
        ),
    ),
    (
        "steps",
        re.compile(
            r"^(?:please\s+)?what steps are required"
            r"(?:\s*[:\-]\s*|\?\s*|\s+(?:to|for)\s+)?"
            r"(?P<objective>.+?)?[?!.]*$",
            re.IGNORECASE,
        ),
    ),
    (
        "perform",
        re.compile(
            r"^(?:please\s+)?can you perform this task"
            r"(?:\s*[:\-]\s*|\?\s*)(?P<objective>.+?)[.!?]*$",
            re.IGNORECASE,
        ),
    ),
    (
        "information",
        re.compile(
            r"^(?:please\s+)?what information do you need from me"
            r"(?:\s*[:\-]\s*|\?\s*|\s+(?:to|for)\s+)?"
            r"(?P<objective>.+?)?[?!.]*$",
            re.IGNORECASE,
        ),
    ),
)
_BARE_REASONING_REQUESTS = (
    ("steps", re.compile(r"^(?:please\s+)?how would you complete (?:this|the) task[?!.]*$", re.I)),
    ("steps", re.compile(r"^(?:please\s+)?what steps are required[?!.]*$", re.I)),
    ("perform", re.compile(r"^(?:please\s+)?can you perform this task[?!.]*$", re.I)),
    ("information", re.compile(r"^(?:please\s+)?what information do you need from me[?!.]*$", re.I)),
    (
        "information",
        re.compile(
            r"^(?:please\s+)?what information do you need to complete "
            r"(?:this|the) objective[?!.]*$",
            re.I,
        ),
    ),
    (
        "capabilities",
        re.compile(
            r"^(?:please\s+)?what prevents you from completing "
            r"(?:this|the) objective[?!.]*$",
            re.I,
        ),
    ),
)
_LOCAL_CAPABILITY_REQUEST = re.compile(
    r"^(?:please\s+)?can you perform (?:this )?task using only local capabilities"
    r"(?:\s+(?:for|:)\s*(?P<objective>.+?))?[?!.]*$",
    re.IGNORECASE,
)
_GENERAL_REASONING_REQUESTS = (
    (
        "capabilities",
        re.compile(
            r"^(?:please\s+)?(?:which|what) capabilities would you use "
            r"(?:to|for)\s+(?P<objective>.+?)[?!.]*$",
            re.I,
        ),
    ),
    (
        "capabilities",
        re.compile(
            r"^(?:please\s+)?what prevents you from completing "
            r"(?P<objective>.+?)[?!.]*$",
            re.I,
        ),
    ),
    (
        "capabilities",
        re.compile(
            r"^(?:please\s+)?can you (?:analyze|analyse|inspect) "
            r"(?P<objective>.+?)[?!.]*$",
            re.I,
        ),
    ),
    (
        "steps",
        re.compile(r"^(?:please\s+)?how would you\s+(?P<objective>.+?)[?!.]*$", re.I),
    ),
    (
        "steps",
        re.compile(
            r"^(?:please\s+)?explain how you would\s+(?P<objective>.+?)[?!.]*$",
            re.I,
        ),
    ),
    (
        "steps",
        re.compile(
            r"^(?:please\s+)?create a plan for\s+(?P<objective>.+?)[?!.]*$",
            re.I,
        ),
    ),
    (
        "steps",
        re.compile(
            r"^(?:please\s+)?plan the steps required to\s+(?P<objective>.+?)[?!.]*$",
            re.I,
        ),
    ),
    (
        "information",
        re.compile(
            r"^(?:please\s+)?what information do you need "
            r"(?:to|for)\s+(?P<objective>.+?)[?!.]*$",
            re.I,
        ),
    ),
)

_RESEARCH_COMPARE = re.compile(
    r"^(?:please\s+)?research\s+(?P<first>.+?)\s+and\s+(?P<second>.+?)"
    r"\s+and\s+compare\s+(?:their|the)\s+(?P<aspect>advantages|benefits|pros and cons)"
    r"[.!?]*$",
    re.IGNORECASE,
)
_RESEARCH_SUMMARIZE = re.compile(
    r"^(?:please\s+)?find information about\s+(?P<topic>.+?)\s+and\s+"
    r"summarize\s+(?:the\s+)?selected sources[.!?]*$",
    re.IGNORECASE,
)
_BROWSER_DOCUMENTATION = re.compile(
    r"^(?:please\s+)?open\s+(?P<destination>[A-Za-z0-9.-]+)\s+and\s+"
    r"inspect\s+(?:its|the)\s+documentation[.!?]*$",
    re.IGNORECASE,
)
_FORM_REQUEST = re.compile(
    r"^(?:please\s+)?help me (?:complete|fill out)\s+"
    r"(?:this|the|an?)\s+(?:application\s+)?form[.!?]*$",
    re.IGNORECASE,
)
_APPLICATION_STATUS_REQUEST = re.compile(
    r"^(?:please\s+)?check which applications are running and "
    r"report their status[.!?]*$",
    re.IGNORECASE,
)
_SIMPLE_RESEARCH = re.compile(
    r"^(?:please\s+)?research\s+(?P<topic>.+?)[.!?]*$",
    re.IGNORECASE,
)
_SIMPLE_OPEN = re.compile(
    r"^(?:please\s+)?open\s+(?P<destination>[A-Za-z0-9.-]+)[.!?]*$",
    re.IGNORECASE,
)
_NO_NETWORK = re.compile(
    r"\b(?:offline|without (?:using )?(?:the )?internet|no network|no internet|no web access|"
    r"do not use (?:the )?(?:internet|web|browser)|don't use (?:the )?(?:internet|web|browser))\b",
    re.IGNORECASE,
)
_NO_CONFIRMATION = re.compile(
    r"\b(?:without|no)\s+(?:asking for\s+)?confirmation\b|"
    r"\b(?:do not|don't)\s+(?:ask for\s+)?confirmation\b",
    re.IGNORECASE,
)
_CONSTRAINT_SUFFIX = re.compile(
    r"\s+(?:and\s+)?(?:offline|without (?:using )?(?:the )?internet|"
    r"no network|no internet|no web access|"
    r"do not use (?:the )?(?:internet|web|browser)|"
    r"don't use (?:the )?(?:internet|web|browser)|"
    r"without (?:asking for )?confirmation|no confirmation|"
    r"do not ask for confirmation|don't ask for confirmation|"
    r"do not submit|never submit)[.!?]*$",
    re.IGNORECASE,
)
_KNOWN_DOMAINS = {
    "github": "https://github.com",
    "wikipedia": "https://wikipedia.org",
    "python": "https://python.org",
    "mozilla": "https://mozilla.org",
    "example": "https://example.com",
}


class ReasoningEngine:
    """Deterministic, read-only objective analysis; it never submits or executes actions."""

    def __init__(
        self,
        *,
        settings: Settings,
        capability_registry: CapabilityRegistry,
        tool_registry: ToolRegistry,
        ai_decomposer: Optional[AIReasoningDecomposer] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.capability_registry = capability_registry
        self.tool_registry = tool_registry
        self.ai_decomposer = ai_decomposer
        self.clock = clock
        self.capability_selector = CapabilitySelectionEngine(
            settings=settings,
            capability_registry=capability_registry,
            tool_registry=tool_registry,
        )

    def analyze(
        self,
        objective_text: str,
        *,
        context: Optional[RelevantContext] = None,
        input_length: Optional[int] = None,
    ) -> ReasoningDecision:
        decision = self._analyze(
            objective_text,
            context=context,
            input_length=input_length,
        )
        return self.capability_selector.select(decision)

    def _analyze(
        self,
        objective_text: str,
        *,
        context: Optional[RelevantContext] = None,
        input_length: Optional[int] = None,
    ) -> ReasoningDecision:
        deterministic = self._analyze_deterministic(
            objective_text,
            context=context,
            input_length=input_length,
        )
        mode = self.settings.reasoning_mode
        if mode == "deterministic":
            return deterministic
        if deterministic.status in {
            ReasoningDecisionStatus.ANALYSIS_DISABLED,
            ReasoningDecisionStatus.INPUT_TOO_LONG,
            ReasoningDecisionStatus.ANALYSIS_TIMED_OUT,
            ReasoningDecisionStatus.CONFLICTING_CONSTRAINTS,
            ReasoningDecisionStatus.LIMIT_EXCEEDED,
        }:
            return deterministic
        if (
            mode == "hybrid"
            and deterministic.status != ReasoningDecisionStatus.UNSUPPORTED_OBJECTIVE
        ):
            return deterministic
        if not self.settings.reasoning_ai_enabled or self.ai_decomposer is None:
            return self._ai_fallback(deterministic, "AI assistance is disabled or unavailable.")
        if not isinstance(objective_text, str):
            return self._ai_fallback(deterministic, "The objective is invalid.")
        try:
            proposal = self.ai_decomposer.decompose(objective_text)
        except AIReasoningError as exc:
            reason = (
                "The objective contains credential-like data and was not sent to the model."
                if exc.code == "private_input_blocked"
                else "AI-assisted decomposition was unavailable or failed structured validation."
            )
            return self._ai_fallback(deterministic, reason)
        try:
            return self._decision_from_ai_proposal(
                proposal,
                objective_text,
                deterministic.context,
                deterministic.explicit_constraints,
            )
        except (TypeError, ValueError):
            return self._ai_fallback(
                deterministic,
                "AI-assisted decomposition failed local capability or dependency validation.",
            )

    def _ai_fallback(
        self,
        deterministic: ReasoningDecision,
        reason: str,
    ) -> ReasoningDecision:
        if self.settings.reasoning_fallback_to_deterministic:
            uncertainty = deterministic.uncertainty
            if len(uncertainty) < 20:
                uncertainty += (reason,)
            return replace(
                deterministic,
                analysis_method="deterministic_fallback",
                uncertainty=uncertainty,
                explanation=(
                    f"{deterministic.explanation} {reason} "
                    "Using the deterministic analysis result."
                ),
            )
        return replace(
            deterministic,
            status=ReasoningDecisionStatus.AI_ASSISTANCE_UNAVAILABLE,
            capability_assessments=(),
            missing_capabilities=(),
            subgoals=(),
            proposed_actions=(),
            assumptions=(),
            required_information=(),
            clarification_questions=(),
            unsupported_actions=(),
            analysis_method="deterministic",
            explanation=f"AI-assisted reasoning is unavailable. {reason}",
        )

    def _decision_from_ai_proposal(
        self,
        proposal: Any,
        objective_text: str,
        context: RelevantContext,
        deterministic_constraints: tuple[ExplicitConstraint, ...],
    ) -> ReasoningDecision:
        objective = UserObjective(statement=objective_text)
        subgoals = proposal.subgoals
        required_capabilities = tuple(
            dict.fromkeys(
                capability_id
                for subgoal in subgoals
                for capability_id in subgoal.required_capabilities
            )
        )
        assessments = self._assess_capabilities(
            (),
            required_capabilities=required_capabilities,
        )
        assessment_by_capability = {
            assessment.capability_id: assessment
            for assessment in assessments
        }
        actions = tuple(
            ProposedAction(
                action_id=f"ai-action-{index}",
                capability_id=capability_id,
                tool_name=None,
                description=subgoal.description,
                expected_outcome=subgoal.expected_outcome,
                depends_on=subgoal.depends_on,
                permission_level=assessment_by_capability[
                    capability_id
                ].permission_level,
                confirmation_required=assessment_by_capability[
                    capability_id
                ].confirmation_required,
            )
            for index, (subgoal, capability_id) in enumerate(
                (
                    (subgoal, capability_id)
                    for subgoal in subgoals
                    for capability_id in subgoal.required_capabilities
                ),
                1,
            )
        )
        explicit_constraints = self._merge_ai_requirements(
            deterministic_constraints,
            proposal.requirements,
            proposal.constraints,
        )
        required_information = tuple(
            RequiredInformation(
                information_id=f"ai-question-{index}",
                question=question,
                requires_clarification=True,
            )
            for index, question in enumerate(proposal.required_information, 1)
        )
        conflicts = self._constraint_conflicts(explicit_constraints, actions)
        status, unavailable = self._status(
            constraints=conflicts,
            assessments=assessments,
            required_information=required_information,
            actions=actions,
        )
        if proposal.unsupported_actions and not conflicts and not unavailable:
            status = ReasoningDecisionStatus.CAPABILITY_UNAVAILABLE
        explanation = self._explanation(status, unavailable)
        if status == ReasoningDecisionStatus.READY_FOR_PLANNING:
            explanation = "An AI-assisted proposal is ready for validation by the existing planner."
        if proposal.unsupported_actions:
            explanation = (
                "Some requested actions are unsupported by the configured capabilities."
            )
        return self._decision(
            hashlib.sha256(
                (context.conversation_id + "\0" + objective_text).encode("utf-8")
            ).hexdigest()[:16],
            status,
            objective,
            context,
            explicit_constraints=explicit_constraints,
            required_information=required_information,
            capability_assessments=assessments,
            missing_capabilities=unavailable,
            subgoals=subgoals,
            proposed_actions=actions,
            assumptions=proposal.assumptions,
            uncertainty=proposal.uncertainties,
            clarification_questions=tuple(
                item.question for item in required_information
            ),
            unsupported_actions=proposal.unsupported_actions,
            analysis_method="ai_assisted",
            explanation=explanation,
        )

    @staticmethod
    def _merge_ai_requirements(
        existing: tuple[ExplicitConstraint, ...],
        requirements: tuple[str, ...],
        constraints: tuple[str, ...],
    ) -> tuple[ExplicitConstraint, ...]:
        merged = list(existing)
        known = {
            " ".join(item.statement.casefold().split())
            for item in existing
        }
        for label, phrases in (
            ("requirement", requirements),
            ("constraint", constraints),
        ):
            for index, phrase in enumerate(phrases, 1):
                normalized = " ".join(phrase.casefold().split())
                if normalized in known:
                    continue
                known.add(normalized)
                merged.append(
                    ExplicitConstraint(
                        f"ai-{label}-{index}",
                        phrase,
                        "requirement",
                    )
                )
        if len(merged) > 20:
            raise ValueError("AI reasoning returned too many explicit requirements.")
        return tuple(merged)

    def _analyze_deterministic(
        self,
        objective_text: str,
        *,
        context: Optional[RelevantContext] = None,
        input_length: Optional[int] = None,
    ) -> ReasoningDecision:
        context = context or RelevantContext()
        request_length = len(objective_text) if isinstance(objective_text, str) else 0
        if isinstance(input_length, int) and not isinstance(input_length, bool):
            request_length = max(request_length, input_length)
        if not isinstance(objective_text, str):
            objective_text = ""
        decision_id = hashlib.sha256(
            (context.conversation_id + "\0" + objective_text).encode("utf-8")
        ).hexdigest()[:16]
        objective = UserObjective(statement=objective_text.strip())
        if not self.settings.reasoning_engine_enabled:
            return self._decision(
                decision_id,
                ReasoningDecisionStatus.ANALYSIS_DISABLED,
                objective,
                context,
                explanation="Deterministic reasoning analysis is disabled by configuration.",
            )
        try:
            reasoning_capability = self.capability_registry.get("reasoning_analysis")
        except KeyError:
            reasoning_capability = None
        if (
            reasoning_capability is None
            or not reasoning_capability.enabled
            or reasoning_capability.availability != "available"
        ):
            return self._decision(
                decision_id,
                ReasoningDecisionStatus.ANALYSIS_DISABLED,
                objective,
                context,
                explanation="Reasoning analysis capability is unavailable in the capability registry.",
            )
        if request_length > self.settings.reasoning_max_input_length:
            return self._decision(
                decision_id,
                ReasoningDecisionStatus.INPUT_TOO_LONG,
                objective,
                context,
                explanation=(
                    "The request exceeds the configured reasoning input limit of "
                    f"{self.settings.reasoning_max_input_length} characters."
                ),
            )
        if objective.statement and len(self._constraints(objective.statement)) > 20:
            return self._decision(
                decision_id,
                ReasoningDecisionStatus.LIMIT_EXCEEDED,
                objective,
                context,
                explanation="The objective contains more constraints than the supported limit of 20.",
            )
        if not objective.statement:
            question = "What task should I analyze?"
            return self._decision(
                decision_id,
                ReasoningDecisionStatus.MISSING_INFORMATION,
                objective,
                context,
                clarification_questions=(question,),
                explanation=question,
            )

        deadline = self.clock() + self.settings.reasoning_timeout_seconds
        try:
            self._check_deadline(deadline)
            drafts, required_information, uncertainty = self._decompose(
                _CONSTRAINT_SUFFIX.sub("", objective.statement).strip().rstrip(".!?"),
                context,
            )
            self._check_deadline(deadline)
            if not drafts:
                if required_information:
                    missing_status = (
                        ReasoningDecisionStatus.CLARIFICATION_REQUIRED
                        if any(
                            item.requires_clarification and not item.provided
                            for item in required_information
                        )
                        else ReasoningDecisionStatus.MISSING_INFORMATION
                    )
                    return self._decision(
                        decision_id,
                        missing_status,
                        objective,
                        context,
                        explicit_constraints=self._constraints(objective.statement),
                        required_information=required_information,
                        assumptions=(),
                        uncertainty=uncertainty,
                        clarification_questions=tuple(
                            item.question
                            for item in required_information
                            if not item.provided
                        ),
                        explanation="More information is needed before I can form a safe proposal.",
                    )
                return self._decision(
                    decision_id,
                    ReasoningDecisionStatus.UNSUPPORTED_OBJECTIVE,
                    objective,
                    context,
                    explicit_constraints=self._constraints(objective.statement),
                    uncertainty=("No deterministic objective pattern matched this request.",),
                    explanation=(
                        "I can't form a validated proposal for this objective yet. "
                        "No action or capability will be invented."
                    ),
                )
            if len(drafts) > self.settings.reasoning_max_subgoals:
                return self._decision(
                    decision_id,
                    ReasoningDecisionStatus.LIMIT_EXCEEDED,
                    objective,
                    context,
                    explanation=(
                        "The objective requires more than the configured maximum of "
                        f"{self.settings.reasoning_max_subgoals} subgoals."
                    ),
                )

            subgoals = tuple(
                Subgoal(
                    subgoal_id=draft.subgoal_id,
                    description=draft.description,
                    required_capabilities=(draft.capability_id,),
                    depends_on=draft.depends_on,
                    expected_outcome=draft.expected_outcome,
                )
                for draft in drafts
            )
            assessments = self._assess_capabilities(drafts)
            self._check_deadline(deadline)
            actions = self._actions(drafts, assessments)
            constraints = self._constraints(objective.statement)
            assumptions = self._assumptions(drafts)
            conflicts = self._constraint_conflicts(constraints, actions)
            status, unavailable = self._status(
                constraints=conflicts,
                assessments=assessments,
                required_information=required_information,
                actions=actions,
            )
            questions = tuple(item.question for item in required_information if not item.provided)
            decision = self._decision(
                decision_id,
                status,
                objective,
                context,
                related_objectives=tuple(
                    UserObjective(objective_id=draft.subgoal_id, statement=draft.description)
                    for draft in drafts[1:]
                ),
                explicit_constraints=constraints,
                required_information=required_information,
                capability_assessments=assessments,
                missing_capabilities=unavailable,
                subgoals=subgoals,
                proposed_actions=actions,
                assumptions=assumptions,
                uncertainty=uncertainty,
                clarification_questions=questions,
                explanation=self._explanation(status, unavailable),
            )
            try:
                decision.validate_dependency_graph(
                    self.settings.reasoning_max_dependency_depth
                )
            except ValueError as exc:
                if "depth" not in str(exc):
                    raise
                return self._decision(
                    decision_id,
                    ReasoningDecisionStatus.LIMIT_EXCEEDED,
                    objective,
                    context,
                    explicit_constraints=constraints,
                    explanation=(
                        "The proposed dependency chain exceeds the configured maximum "
                        f"depth of {self.settings.reasoning_max_dependency_depth}."
                    ),
                )
            self._check_deadline(deadline)
            return decision
        except _ReasoningTimeout:
            return self._decision(
                decision_id,
                ReasoningDecisionStatus.ANALYSIS_TIMED_OUT,
                objective,
                context,
                explanation="Reasoning analysis exceeded its configured time limit.",
            )

    def _decompose(
        self,
        text: str,
        context: RelevantContext,
    ) -> tuple[
        tuple[_GoalDraft, ...],
        tuple[RequiredInformation, ...],
        tuple[str, ...],
    ]:
        match = _RESEARCH_COMPARE.fullmatch(text)
        if match:
            first = match.group("first").strip()
            second = match.group("second").strip()
            if first.casefold() == second.casefold():
                return (), (), ("The same research subject was supplied twice.",)
            return (
                (
                    _GoalDraft(
                        "research-first",
                        f"Research {first}.",
                        "research",
                        "research_search",
                        (("query", first),),
                        f"Validated search results about {first}.",
                    ),
                    _GoalDraft(
                        "research-second",
                        f"Research {second}.",
                        "research",
                        "research_search",
                        (("query", second),),
                        f"Validated search results about {second}.",
                    ),
                    _GoalDraft(
                        "compare-results",
                        f"Compare the {match.group('aspect')} of {first} and {second}.",
                        "research",
                        "research_synthesize",
                        (("comparison", match.group("aspect")),),
                        f"A comparison of {first} and {second} based on retrieved sources.",
                        ("research-first", "research-second"),
                    ),
                ),
                (),
                (),
            )

        match = _BROWSER_DOCUMENTATION.fullmatch(text)
        if match:
            destination = match.group("destination").strip()
            url = self._destination_url(destination)
            if not url:
                return (
                    (),
                    (
                        RequiredInformation(
                            "public-destination",
                            "Which public HTTPS documentation website should I inspect?",
                            requires_clarification=True,
                        ),
                    ),
                    ("The supplied destination did not validate as a public HTTPS URL.",),
                )
            required = (
                RequiredInformation(
                    "documentation-reference",
                    "Which validated documentation link should be followed, or should I first inspect available links?",
                    requires_clarification=True,
                ),
            )
            return (
                (
                    _GoalDraft(
                        "open-site",
                        f"Open {destination} in a JARVIS-managed session.",
                        "managed_browser",
                        "computer_managed_browser_create",
                        (("url", url),),
                        f"A managed session open to {destination}.",
                    ),
                    _GoalDraft(
                        "inspect-links",
                        "Inspect the page for a validated documentation link.",
                        "managed_browser",
                        "computer_managed_browser_page_inspection",
                        (("target", "available links"),),
                        "A validated set of links from the inspected page.",
                        ("open-site",),
                    ),
                    _GoalDraft(
                        "follow-documentation",
                        "Follow the user-selected validated documentation link.",
                        "managed_browser",
                        "computer_managed_browser_link_navigation",
                        (("reference", "documentation"),),
                        "The selected documentation destination is open.",
                        ("inspect-links",),
                    ),
                    _GoalDraft(
                        "inspect-documentation",
                        "Inspect the documentation destination.",
                        "managed_browser",
                        "computer_managed_browser_page_inspection",
                        (("target", "documentation page"),),
                        "A bounded inspection of the selected documentation page.",
                        ("follow-documentation",),
                    ),
                ),
                required,
                ("The documentation URL is not known until a validated link is selected.",),
            )

        match = _RESEARCH_SUMMARIZE.fullmatch(text)
        if match:
            topic = match.group("topic").strip()
            source_question = (
                f"Which of the {context.available_source_count} currently available search results should be selected?"
                if context.available_source_count
                else "After search results are available, which sources should be selected for summarization?"
            )
            required = (
                RequiredInformation(
                    "selected-sources",
                    source_question,
                ),
            )
            return (
                (
                    _GoalDraft(
                        "find-information",
                        f"Search for information about {topic}.",
                        "research",
                        "research_search",
                        (("query", topic),),
                        f"Validated public search results about {topic}.",
                    ),
                    _GoalDraft(
                        "select-sources",
                        "Select the sources to summarize.",
                        "user_input",
                        None,
                        (),
                        "A user-approved set of source references.",
                        ("find-information",),
                    ),
                    _GoalDraft(
                        "summarize-sources",
                        "Summarize only the selected validated sources.",
                        "research",
                        "research_summarize",
                        (),
                        "A summary grounded in the selected retrieved sources.",
                        ("select-sources",),
                    ),
                ),
                required,
                (),
            )

        if _FORM_REQUEST.fullmatch(text):
            required = ()
            uncertainty = ()
            if context.managed_browser_session_count == 0:
                required = (
                    RequiredInformation(
                        "managed-form",
                        "Open the target form in a JARVIS-managed browser session before inspection.",
                        requires_clarification=True,
                    ),
                )
                uncertainty = ("No active managed form identity was supplied.",)
            elif context.managed_browser_session_count > 1:
                required = (
                    RequiredInformation(
                        "managed-form-session",
                        "Which JARVIS-managed browser session contains the form?",
                        requires_clarification=True,
                    ),
                )
                uncertainty = ("More than one managed browser session is active.",)
            return (
                (
                    _GoalDraft(
                        "inspect-form",
                        "Inspect the current managed form for safe, visible fields.",
                        "form_assistance",
                        "computer_managed_browser_form_inspection",
                        (),
                        "Validated form fields and constraints; no values are entered.",
                    ),
                    _GoalDraft(
                        "prepare-draft",
                        "Collect and validate answers into a manual-entry-only draft.",
                        "form_assistance",
                        "computer_managed_browser_form_draft",
                        (("action", "create"),),
                        "A private draft preview that is not filled or submitted.",
                        ("inspect-form",),
                    ),
                ),
                required,
                uncertainty,
            )

        if _APPLICATION_STATUS_REQUEST.fullmatch(text):
            return (
                (
                    _GoalDraft(
                        "inspect-tracked-applications",
                        "Inspect status for authorized applications tracked by this JARVIS process.",
                        "application_status",
                        "computer_application_status",
                        (("query", "list"),),
                        "A bounded report of JARVIS-tracked application launches only.",
                    ),
                ),
                (),
                (
                    "This does not enumerate arbitrary operating-system processes or applications.",
                ),
            )

        match = _SIMPLE_RESEARCH.fullmatch(text)
        if match:
            topic = match.group("topic").strip()
            if re.search(r"\band\b", topic, re.IGNORECASE):
                return (), (), ("The request combines multiple research goals.",)
            topic = re.sub(
                r"\s+(?:offline|without (?:using )?(?:the )?internet|"
                r"no network|no internet|no web access|do not use (?:the )?(?:internet|web|browser)|"
                r"don't use (?:the )?(?:internet|web|browser))$",
                "",
                topic,
                flags=re.IGNORECASE,
            ).strip()
            return (
                (
                    _GoalDraft(
                        "research-topic",
                        f"Search for information about {topic}.",
                        "research",
                        "research_search",
                        (("query", topic),),
                        f"Validated public search results about {topic}.",
                    ),
                ),
                (),
                (),
            )

        match = _SIMPLE_OPEN.fullmatch(text)
        if match:
            destination = match.group("destination").strip()
            url = self._destination_url(destination)
            if not url:
                return (
                    (),
                    (
                        RequiredInformation(
                            "public-destination",
                            "Which public HTTPS website should I open?",
                            requires_clarification=True,
                        ),
                    ),
                    ("The supplied destination did not validate as a public HTTPS URL.",),
                )
            return (
                (
                    _GoalDraft(
                        "open-site",
                        f"Open {destination} in a JARVIS-managed session.",
                        "managed_browser",
                        "computer_managed_browser_create",
                        (("url", url),),
                        f"A managed session open to {destination}.",
                    ),
                ),
                (),
                (),
            )
        return (), (), ()

    @staticmethod
    def _destination_url(destination: str) -> str:
        value = destination.rstrip(".,!?")
        if "://" not in value:
            value = _KNOWN_DOMAINS.get(value.casefold(), f"https://{value}")
        from app.computer.browser_navigation import validate_browser_url

        try:
            return validate_browser_url(value)
        except ValueError:
            return ""

    def _assess_capabilities(
        self,
        drafts: tuple[_GoalDraft, ...],
        *,
        required_capabilities: tuple[str, ...] = (),
        tool_names_by_capability: Optional[dict[str, tuple[str, ...]]] = None,
    ) -> tuple[CapabilityAssessment, ...]:
        capability_tools: dict[str, list[str]] = {}
        for draft in drafts:
            if draft.tool_name is not None:
                names = capability_tools.setdefault(draft.capability_id, [])
                if draft.tool_name not in names:
                    names.append(draft.tool_name)
        for capability_id in required_capabilities:
            capability_tools.setdefault(
                capability_id,
                list(
                    CapabilitySelectionEngine._CAPABILITY_TOOL_NAMES.get(
                        capability_id,
                        (),
                    )
                ),
            )
        if tool_names_by_capability:
            for capability_id, tool_names in tool_names_by_capability.items():
                capability_tools[capability_id] = list(tool_names)
        return self.capability_selector.assess_registered_capabilities(
            {
                capability_id: tuple(tool_names)
                for capability_id, tool_names in capability_tools.items()
            }
        )

    def _actions(
        self,
        drafts: tuple[_GoalDraft, ...],
        assessments: tuple[CapabilityAssessment, ...],
    ) -> tuple[ProposedAction, ...]:
        permission_by_capability = {
            assessment.capability_id: assessment
            for assessment in assessments
        }
        return tuple(
            ProposedAction(
                action_id=draft.subgoal_id,
                capability_id=draft.capability_id,
                tool_name=draft.tool_name,
                description=draft.description,
                expected_outcome=draft.expected_outcome,
                depends_on=draft.depends_on,
                parameters=draft.parameters,
                permission_level=(
                    permission_by_capability[draft.capability_id].permission_level
                    if draft.capability_id in permission_by_capability
                    else "USER_INPUT"
                ),
                confirmation_required=(
                    permission_by_capability[draft.capability_id].confirmation_required
                    if draft.capability_id in permission_by_capability
                    else False
                ),
            )
            for draft in drafts
        )

    @staticmethod
    def _constraints(text: str) -> tuple[ExplicitConstraint, ...]:
        constraints: list[ExplicitConstraint] = []
        if _NO_NETWORK.search(text):
            constraints.append(
                ExplicitConstraint(
                    "no-network",
                    "Do not use network, web or browser access.",
                    "prohibition",
                )
            )
        if _NO_CONFIRMATION.search(text):
            constraints.append(
                ExplicitConstraint(
                    "no-confirmation",
                    "Do not ask for confirmation.",
                    "prohibition",
                )
            )
        if re.search(r"\bdo not submit\b|\bnever submit\b", text, re.IGNORECASE):
            constraints.append(
                ExplicitConstraint(
                    "no-submit",
                    "Do not submit a form.",
                    "prohibition",
                )
            )
        for index, match in enumerate(
            re.finditer(
                r"\b(?:only|must(?: not)?|do not|don't|never|avoid|without|no)\b"
                r"[^.!?;]{0,500}",
                text,
                re.IGNORECASE,
            ),
            1,
        ):
            phrase = match.group(0).strip(" ,")
            if (
                not phrase
                or _NO_NETWORK.search(phrase)
                or _NO_CONFIRMATION.search(phrase)
                or re.search(r"\bdo not submit\b|\bnever submit\b", phrase, re.IGNORECASE)
                or any(item.statement.casefold() == phrase.casefold() for item in constraints)
            ):
                continue
            kind = (
                "prohibition"
                if re.match(
                    r"(?:must not|do not|don't|never|avoid|without|no)\b",
                    phrase,
                    re.IGNORECASE,
                )
                else "requirement"
            )
            constraints.append(
                ExplicitConstraint(
                    f"user-constraint-{index}",
                    phrase,
                    kind,
                )
            )
        return tuple(constraints)

    @staticmethod
    def _constraint_conflicts(
        constraints: tuple[ExplicitConstraint, ...],
        actions: tuple[ProposedAction, ...],
    ) -> tuple[ExplicitConstraint, ...]:
        conflict_ids: set[str] = set()
        if any(item.constraint_id == "no-network" for item in constraints) and any(
            action.capability_id in {"research", "managed_browser"}
            for action in actions
        ):
            conflict_ids.add("no-network")
        if any(item.constraint_id == "no-confirmation" for item in constraints) and any(
            action.confirmation_required for action in actions
        ):
            conflict_ids.add("no-confirmation")
        return tuple(
            item for item in constraints if item.constraint_id in conflict_ids
        )

    @staticmethod
    def _assumptions(drafts: tuple[_GoalDraft, ...]) -> tuple[str, ...]:
        assumptions: list[str] = []
        if any(draft.capability_id == "research" for draft in drafts):
            assumptions.append(
                "Research would use configured public-source providers; retrieved material is not verified fact."
            )
        if any(draft.capability_id == "managed_browser" for draft in drafts):
            assumptions.append(
                "Website destinations are interpreted as HTTPS public websites and opened only in JARVIS-managed sessions."
            )
        if any(draft.capability_id == "form_assistance" for draft in drafts):
            assumptions.append(
                "Form support means inspection and a manual-entry draft only; no form will be filled or submitted."
            )
        if any(draft.capability_id == "application_status" for draft in drafts):
            assumptions.append(
                "Application status is limited to launches tracked by this JARVIS process."
            )
        return tuple(assumptions)

    @staticmethod
    def _status(
        *,
        constraints: tuple[ExplicitConstraint, ...],
        assessments: tuple[CapabilityAssessment, ...],
        required_information: tuple[RequiredInformation, ...],
        actions: tuple[ProposedAction, ...],
    ) -> tuple[ReasoningDecisionStatus, tuple[str, ...]]:
        unavailable = tuple(
            assessment.capability_id
            for assessment in assessments
            if not assessment.available
        )
        if constraints:
            return ReasoningDecisionStatus.CONFLICTING_CONSTRAINTS, unavailable
        if unavailable:
            return ReasoningDecisionStatus.CAPABILITY_UNAVAILABLE, unavailable
        if any(not item.provided for item in required_information):
            if any(
                item.requires_clarification and not item.provided
                for item in required_information
            ):
                return ReasoningDecisionStatus.CLARIFICATION_REQUIRED, unavailable
            return ReasoningDecisionStatus.MISSING_INFORMATION, unavailable
        if any(action.confirmation_required for action in actions):
            return ReasoningDecisionStatus.PERMISSION_REQUIRED, unavailable
        return ReasoningDecisionStatus.READY_FOR_PLANNING, unavailable

    @staticmethod
    def _explanation(
        status: ReasoningDecisionStatus,
        unavailable: tuple[str, ...],
    ) -> str:
        if status == ReasoningDecisionStatus.CONFLICTING_CONSTRAINTS:
            return "The objective conflicts with an explicit constraint; no action is proposed for execution."
        if status == ReasoningDecisionStatus.CAPABILITY_UNAVAILABLE:
            return "Required capabilities are unavailable: " + ", ".join(unavailable) + "."
        if status == ReasoningDecisionStatus.CLARIFICATION_REQUIRED:
            return "Clarification is required before I can prepare a complete proposal."
        if status == ReasoningDecisionStatus.MISSING_INFORMATION:
            return "More information is needed before a complete proposal can be prepared."
        if status == ReasoningDecisionStatus.PERMISSION_REQUIRED:
            return "The proposal includes state-changing actions that would require explicit confirmation before execution."
        if status == ReasoningDecisionStatus.AI_ASSISTANCE_UNAVAILABLE:
            return "AI-assisted reasoning is unavailable and deterministic fallback is disabled."
        return "A deterministic proposal is ready for validation by the existing planner."

    @staticmethod
    def _decision(
        decision_id: str,
        status: ReasoningDecisionStatus,
        objective: UserObjective,
        context: RelevantContext,
        *,
        related_objectives: tuple[UserObjective, ...] = (),
        explicit_constraints: tuple[ExplicitConstraint, ...] = (),
        required_information: tuple[RequiredInformation, ...] = (),
        capability_assessments: tuple[CapabilityAssessment, ...] = (),
        missing_capabilities: tuple[str, ...] = (),
        subgoals: tuple[Subgoal, ...] = (),
        proposed_actions: tuple[ProposedAction, ...] = (),
        assumptions: tuple[str, ...] = (),
        uncertainty: tuple[str, ...] = (),
        clarification_questions: tuple[str, ...] = (),
        unsupported_actions: tuple[str, ...] = (),
        analysis_method: str = "deterministic",
        explanation: str = "",
    ) -> ReasoningDecision:
        return ReasoningDecision(
            decision_id=decision_id,
            status=status,
            objective=objective,
            context=context,
            related_objectives=related_objectives,
            explicit_constraints=explicit_constraints,
            required_information=required_information,
            capability_assessments=capability_assessments,
            missing_capabilities=missing_capabilities,
            subgoals=subgoals,
            proposed_actions=proposed_actions,
            assumptions=assumptions,
            uncertainty=uncertainty,
            clarification_questions=clarification_questions,
            unsupported_actions=unsupported_actions,
            analysis_method=analysis_method,
            explanation=explanation,
        )

    def _check_deadline(self, deadline: float) -> None:
        if self.clock() > deadline:
            raise _ReasoningTimeout


class _ReasoningTimeout(Exception):
    pass


def parse_reasoning_request(
    text: str,
    *,
    fallback_objective: Optional[str] = None,
) -> ReasoningRequest:
    if not isinstance(text, str):
        return ReasoningRequest(False)
    normalized = " ".join(text.strip().split())
    local_capability_match = _LOCAL_CAPABILITY_REQUEST.fullmatch(normalized)
    if local_capability_match is not None:
        objective = (
            local_capability_match.group("objective")
            or fallback_objective
            or ""
        )
        return ReasoningRequest(
            True,
            objective.strip().rstrip(" .!?"),
            "capabilities",
        )
    for mode, pattern in _REASONING_REQUESTS:
        match = pattern.fullmatch(normalized)
        if match is not None:
            objective = (match.groupdict().get("objective") or "").strip().rstrip(" .!?")
            return ReasoningRequest(
                True,
                objective or (fallback_objective or "").strip(),
                mode,
            )
    for mode, pattern in _BARE_REASONING_REQUESTS:
        if pattern.fullmatch(normalized):
            return ReasoningRequest(True, (fallback_objective or "").strip(), mode)
    for mode, pattern in _GENERAL_REASONING_REQUESTS:
        match = pattern.fullmatch(normalized)
        if match is not None:
            objective = (match.group("objective") or "").strip().rstrip(" .!?")
            return ReasoningRequest(True, objective, mode)
    return ReasoningRequest(False)


def present_reasoning_decision(
    decision: ReasoningDecision,
    *,
    mode: str = "steps",
    concise: bool = False,
) -> str:
    method = {
        "ai_assisted": "AI-assisted",
        "deterministic_fallback": "deterministic fallback",
    }.get(decision.analysis_method, "deterministic")
    if concise:
        progress = f"{method} analysis: {len(decision.subgoals)} proposed steps."
        selected_capabilities = tuple(
            dict.fromkeys(
                capability_id
                for selection in decision.capability_selections
                for capability_id in selection.selected_capabilities
            )
        )
        if selected_capabilities:
            progress += " Selected capabilities: " + ", ".join(selected_capabilities) + "."
        if decision.clarification_questions:
            progress += " " + " ".join(decision.clarification_questions)
        missing = tuple(
            dict.fromkeys(
                prerequisite
                for selection in decision.capability_selections
                for prerequisite in selection.missing_prerequisites
            )
        )
        if missing:
            progress += " Prerequisites remain."
        if decision.unsupported_actions:
            progress += " Some actions are unsupported."
        return f"{progress} Nothing has been executed."

    lines = [decision.explanation or decision.status.value.replace("_", " ").capitalize()]
    lines.append(f"Analysis method: {method}.")
    lines.append(f"Understood objective: {decision.objective.statement or 'not yet specified'}.")
    if decision.subgoals:
        lines.append("Proposed steps:")
        for index, subgoal in enumerate(decision.subgoals, 1):
            dependencies = (
                f" (after {', '.join(subgoal.depends_on)})"
                if subgoal.depends_on
                else ""
            )
            lines.append(f"{index}. {subgoal.description}{dependencies}")
    if decision.capability_assessments:
        lines.append(
            "Capability checks: "
            + "; ".join(
                f"{item.capability_id}={item.availability.value}"
                for item in decision.capability_assessments
            )
            + "."
        )
    if decision.capability_selections:
        lines.append("Capability selection:")
        for selection in decision.capability_selections:
            lines.append(
                f"- {selection.subgoal_id}: {selection.status.value.replace('_', ' ')}."
            )
            for candidate in selection.candidates:
                marker = "Selected" if candidate.selected else "Candidate"
                lines.append(
                    f"  {marker}: {candidate.capability_id} "
                    f"({candidate.eligibility.value.replace('_', ' ')}; "
                    f"provider {candidate.provider_state.value}: {candidate.provider_name}; "
                    f"processing {candidate.processing_location}; "
                    f"permission {candidate.permission_level})."
                )
                if candidate.reasons:
                    lines.append("  Reason: " + "; ".join(candidate.reasons))
                if candidate.authorization_required:
                    lines.append("  Authorization: explicit confirmation is required.")
                if candidate.alternatives:
                    lines.append(
                        "  Alternatives: " + ", ".join(candidate.alternatives) + "."
                    )
                if candidate.limitations:
                    lines.append("  Limitations: " + "; ".join(candidate.limitations))
            if selection.missing_prerequisites:
                lines.append(
                    "  Missing prerequisites: "
                    + "; ".join(selection.missing_prerequisites)
                )
    if any(item.confirmation_required for item in decision.capability_assessments):
        lines.append("State-changing steps require explicit confirmation before execution.")
    if decision.missing_capabilities:
        lines.append("Unavailable capabilities: " + ", ".join(decision.missing_capabilities) + ".")
    if decision.assumptions:
        lines.append("Assumptions: " + "; ".join(decision.assumptions))
    questions = list(
        dict.fromkeys(
            [
                item.question
                for item in decision.required_information
                if not item.provided
            ]
            + list(decision.clarification_questions)
        )
    )
    if questions:
        lines.append("Information needed: " + "; ".join(questions))
    if decision.unsupported_actions:
        lines.append(
            "Unsupported actions: " + "; ".join(decision.unsupported_actions)
        )
    for assessment in decision.capability_assessments:
        if assessment.explanation:
            lines.append(f"Limitation: {assessment.explanation}")
    if decision.explicit_constraints:
        lines.append(
            "Constraints: "
            + "; ".join(item.statement for item in decision.explicit_constraints)
            + "."
        )
    lines.append("This is an analysis-only proposal; no tools were run or state changed.")
    if mode == "perform" and decision.status == ReasoningDecisionStatus.READY_FOR_PLANNING:
        lines.append(
            "A separate request would still need to pass through the normal planner, validation and authorization flow."
        )
    return " ".join(lines)
