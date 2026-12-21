from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


_MAX_TEXT_LENGTH = 2_000
_MAX_OBJECTIVE_LENGTH = 20_000
_MAX_ITEMS = 20
_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class ReasoningDecisionStatus(str, Enum):
    READY_FOR_PLANNING = "ready_for_planning"
    CLARIFICATION_REQUIRED = "clarification_required"
    MISSING_INFORMATION = "missing_information"
    CAPABILITY_UNAVAILABLE = "capability_unavailable"
    PERMISSION_REQUIRED = "permission_required"
    UNSUPPORTED_OBJECTIVE = "unsupported_objective"
    CONFLICTING_CONSTRAINTS = "conflicting_constraints"
    ANALYSIS_DISABLED = "analysis_disabled"
    AI_ASSISTANCE_UNAVAILABLE = "ai_assistance_unavailable"
    ANALYSIS_TIMED_OUT = "analysis_timed_out"
    INPUT_TOO_LONG = "input_too_long"
    LIMIT_EXCEEDED = "limit_exceeded"


class CapabilityAvailability(str, Enum):
    AVAILABLE = "available"
    MISSING = "missing"
    DISABLED = "disabled"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    BLOCKED = "blocked"


class CandidateEligibility(str, Enum):
    ELIGIBLE = "eligible"
    DISABLED = "disabled"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    MISSING = "missing"
    BLOCKED = "blocked"
    CONSTRAINT_BLOCKED = "constraint_blocked"
    MISSING_PREREQUISITE = "missing_prerequisite"
    NOT_SUITABLE = "not_suitable"


class CapabilitySelectionStatus(str, Enum):
    SELECTED = "selected"
    MULTIPLE_SUITABLE = "multiple_suitable"
    CLARIFICATION_REQUIRED = "clarification_required"
    MISSING_PREREQUISITE = "missing_prerequisite"
    CAPABILITY_DISABLED = "capability_disabled"
    CAPABILITY_MISSING = "capability_missing"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    PERMISSION_REQUIRED = "permission_required"
    PERMISSION_BLOCKED = "permission_blocked"
    CONSTRAINT_PREVENTS_SELECTION = "constraint_prevents_selection"
    UNSUPPORTED_OBJECTIVE = "unsupported_objective"


class ProviderState(str, Enum):
    AVAILABLE = "available"
    SIMULATED = "simulated"
    UNAVAILABLE = "unavailable"
    UNVERIFIED = "unverified"


def _validate_text(value: Any, label: str, *, allow_empty: bool = False) -> None:
    if not isinstance(value, str) or len(value) > _MAX_TEXT_LENGTH:
        raise ValueError(f"{label} must be a string of at most {_MAX_TEXT_LENGTH} characters.")
    if not allow_empty and not value.strip():
        raise ValueError(f"{label} cannot be empty.")


def _validate_id(value: Any, label: str) -> None:
    if not isinstance(value, str) or not _ID_PATTERN.fullmatch(value):
        raise ValueError(f"{label} is invalid.")


def _validate_tuple_strings(values: Any, label: str, *, allow_empty: bool = False) -> None:
    if not isinstance(values, tuple) or len(values) > _MAX_ITEMS:
        raise ValueError(f"{label} must be a bounded tuple.")
    for value in values:
        _validate_text(value, label, allow_empty=allow_empty)


@dataclass(frozen=True, slots=True)
class UserObjective:
    objective_id: str = "primary"
    statement: str = ""

    def __post_init__(self) -> None:
        _validate_id(self.objective_id, "Objective ID")
        if not isinstance(self.statement, str) or len(self.statement) > _MAX_OBJECTIVE_LENGTH:
            raise ValueError(
                f"Objective must be a string of at most {_MAX_OBJECTIVE_LENGTH} characters."
            )


@dataclass(frozen=True, slots=True)
class RelevantContext:
    conversation_id: str = "default"
    current_topic: str = ""
    available_source_count: int = 0
    managed_browser_session_count: int = 0
    managed_browser_page_count: int = 0

    def __post_init__(self) -> None:
        _validate_text(self.conversation_id, "Conversation ID")
        _validate_text(self.current_topic, "Current topic", allow_empty=True)
        if (
            isinstance(self.available_source_count, bool)
            or not isinstance(self.available_source_count, int)
            or not 0 <= self.available_source_count <= 100
        ):
            raise ValueError("Available source count is invalid.")
        if (
            isinstance(self.managed_browser_session_count, bool)
            or not isinstance(self.managed_browser_session_count, int)
            or not 0 <= self.managed_browser_session_count <= 20
        ):
            raise ValueError("Managed browser session count is invalid.")
        if (
            isinstance(self.managed_browser_page_count, bool)
            or not isinstance(self.managed_browser_page_count, int)
            or not 0 <= self.managed_browser_page_count <= 100
        ):
            raise ValueError("Managed browser page count is invalid.")

    @property
    def has_managed_browser_session(self) -> bool:
        return self.managed_browser_session_count > 0


@dataclass(frozen=True, slots=True)
class ExplicitConstraint:
    constraint_id: str
    statement: str
    kind: str = "requirement"

    def __post_init__(self) -> None:
        _validate_id(self.constraint_id, "Constraint ID")
        _validate_text(self.statement, "Constraint")
        if self.kind not in {"requirement", "prohibition", "preference"}:
            raise ValueError("Constraint kind is invalid.")


@dataclass(frozen=True, slots=True)
class RequiredInformation:
    information_id: str
    question: str
    provided: bool = False
    requires_clarification: bool = False

    def __post_init__(self) -> None:
        _validate_id(self.information_id, "Required-information ID")
        _validate_text(self.question, "Required-information question")
        if not isinstance(self.provided, bool):
            raise ValueError("Required-information state must be a boolean.")
        if not isinstance(self.requires_clarification, bool):
            raise ValueError("Clarification state must be a boolean.")


@dataclass(frozen=True, slots=True)
class CapabilityAssessment:
    capability_id: str
    tool_names: tuple[str, ...]
    availability: CapabilityAvailability
    permission_level: str = "UNKNOWN"
    confirmation_required: bool = False
    alternatives: tuple[str, ...] = ()
    explanation: str = ""

    def __post_init__(self) -> None:
        _validate_id(self.capability_id, "Capability ID")
        if not isinstance(self.tool_names, tuple) or len(self.tool_names) > _MAX_ITEMS:
            raise ValueError("Capability tool names must be a bounded tuple.")
        for tool_name in self.tool_names:
            _validate_text(tool_name, "Tool name")
        if not isinstance(self.availability, CapabilityAvailability):
            try:
                object.__setattr__(
                    self,
                    "availability",
                    CapabilityAvailability(self.availability),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("Capability availability is invalid.") from exc
        _validate_text(self.permission_level, "Permission level")
        if not isinstance(self.confirmation_required, bool):
            raise ValueError("Confirmation state must be a boolean.")
        _validate_tuple_strings(self.alternatives, "Capability alternative")
        _validate_text(self.explanation, "Capability explanation", allow_empty=True)

    @property
    def available(self) -> bool:
        return self.availability == CapabilityAvailability.AVAILABLE


@dataclass(frozen=True, slots=True)
class CapabilityCandidateAssessment:
    capability_id: str
    eligibility: CandidateEligibility
    selected: bool = False
    reasons: tuple[str, ...] = ()
    missing_requirements: tuple[str, ...] = ()
    permission_level: str = "UNKNOWN"
    authorization_required: bool = False
    processing_location: str = "unknown"
    network_required: bool = False
    provider_state: ProviderState = ProviderState.UNVERIFIED
    provider_name: str = "unknown"
    input_types: tuple[str, ...] = ()
    output_types: tuple[str, ...] = ()
    alternatives: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_id(self.capability_id, "Candidate capability ID")
        if not isinstance(self.eligibility, CandidateEligibility):
            try:
                object.__setattr__(
                    self,
                    "eligibility",
                    CandidateEligibility(self.eligibility),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("Candidate eligibility is invalid.") from exc
        if not isinstance(self.selected, bool):
            raise ValueError("Candidate selected state must be a boolean.")
        if self.selected and self.eligibility != CandidateEligibility.ELIGIBLE:
            raise ValueError("Only eligible capabilities can be selected.")
        for label, values in (
            ("Candidate reason", self.reasons),
            ("Missing candidate requirement", self.missing_requirements),
            ("Candidate input type", self.input_types),
            ("Candidate output type", self.output_types),
            ("Candidate alternative", self.alternatives),
            ("Candidate limitation", self.limitations),
        ):
            _validate_tuple_strings(values, label)
        _validate_text(self.permission_level, "Candidate permission level")
        if not isinstance(self.authorization_required, bool):
            raise ValueError("Candidate authorization state must be a boolean.")
        _validate_text(self.processing_location, "Processing location")
        if not isinstance(self.network_required, bool):
            raise ValueError("Candidate network state must be a boolean.")
        if not isinstance(self.provider_state, ProviderState):
            try:
                object.__setattr__(
                    self,
                    "provider_state",
                    ProviderState(self.provider_state),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("Provider state is invalid.") from exc
        _validate_text(self.provider_name, "Provider name")


@dataclass(frozen=True, slots=True)
class SubgoalCapabilitySelection:
    subgoal_id: str
    status: CapabilitySelectionStatus
    selected_capabilities: tuple[str, ...] = ()
    candidates: tuple[CapabilityCandidateAssessment, ...] = ()
    missing_prerequisites: tuple[str, ...] = ()
    dependencies_satisfied: bool = True

    def __post_init__(self) -> None:
        _validate_id(self.subgoal_id, "Selection subgoal ID")
        if not isinstance(self.status, CapabilitySelectionStatus):
            try:
                object.__setattr__(
                    self,
                    "status",
                    CapabilitySelectionStatus(self.status),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("Capability-selection status is invalid.") from exc
        _validate_tuple_strings(self.selected_capabilities, "Selected capability")
        if len(set(self.selected_capabilities)) != len(self.selected_capabilities):
            raise ValueError("Selected capability IDs must be unique.")
        if not isinstance(self.candidates, tuple) or len(self.candidates) > 10:
            raise ValueError("Capability candidates must be a bounded tuple.")
        if any(
            not isinstance(candidate, CapabilityCandidateAssessment)
            for candidate in self.candidates
        ):
            raise ValueError("Capability candidates must be validated records.")
        candidate_ids = [candidate.capability_id for candidate in self.candidates]
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("Capability candidates must be unique.")
        selected_ids = {
            candidate.capability_id
            for candidate in self.candidates
            if candidate.selected
        }
        if selected_ids != set(self.selected_capabilities):
            raise ValueError("Selected capabilities must match selected candidates.")
        _validate_tuple_strings(self.missing_prerequisites, "Missing prerequisite")
        if not isinstance(self.dependencies_satisfied, bool):
            raise ValueError("Dependency state must be a boolean.")


@dataclass(frozen=True, slots=True)
class Subgoal:
    subgoal_id: str
    description: str
    required_capabilities: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    expected_outcome: str = ""

    def __post_init__(self) -> None:
        _validate_id(self.subgoal_id, "Subgoal ID")
        _validate_text(self.description, "Subgoal description")
        _validate_tuple_strings(self.required_capabilities, "Required capability")
        _validate_tuple_strings(self.depends_on, "Subgoal dependency")
        _validate_text(self.expected_outcome, "Expected outcome", allow_empty=True)


@dataclass(frozen=True, slots=True)
class ProposedAction:
    action_id: str
    capability_id: str
    tool_name: str | None
    description: str
    expected_outcome: str
    depends_on: tuple[str, ...] = ()
    parameters: tuple[tuple[str, str], ...] = ()
    permission_level: str = "UNKNOWN"
    confirmation_required: bool = False

    def __post_init__(self) -> None:
        _validate_id(self.action_id, "Action ID")
        _validate_id(self.capability_id, "Action capability ID")
        if self.tool_name is not None:
            _validate_text(self.tool_name, "Action tool name")
        _validate_text(self.description, "Action description")
        _validate_text(self.expected_outcome, "Action expected outcome")
        _validate_tuple_strings(self.depends_on, "Action dependency")
        if not isinstance(self.parameters, tuple) or len(self.parameters) > _MAX_ITEMS:
            raise ValueError("Action parameters must be a bounded tuple.")
        parameter_names: set[str] = set()
        for parameter in self.parameters:
            if (
                not isinstance(parameter, tuple)
                or len(parameter) != 2
                or not all(isinstance(part, str) for part in parameter)
            ):
                raise ValueError("Action parameters must be string pairs.")
            name, value = parameter
            _validate_text(name, "Action parameter name")
            _validate_text(value, "Action parameter value", allow_empty=True)
            if name in parameter_names:
                raise ValueError("Action parameter names must be unique.")
            parameter_names.add(name)
        _validate_text(self.permission_level, "Action permission level")
        if not isinstance(self.confirmation_required, bool):
            raise ValueError("Action confirmation state must be a boolean.")


@dataclass(frozen=True, slots=True)
class ReasoningDecision:
    decision_id: str
    status: ReasoningDecisionStatus
    objective: UserObjective
    context: RelevantContext = field(default_factory=RelevantContext)
    related_objectives: tuple[UserObjective, ...] = ()
    explicit_constraints: tuple[ExplicitConstraint, ...] = ()
    required_information: tuple[RequiredInformation, ...] = ()
    capability_assessments: tuple[CapabilityAssessment, ...] = ()
    capability_selections: tuple[SubgoalCapabilitySelection, ...] = ()
    missing_capabilities: tuple[str, ...] = ()
    subgoals: tuple[Subgoal, ...] = ()
    proposed_actions: tuple[ProposedAction, ...] = ()
    assumptions: tuple[str, ...] = ()
    uncertainty: tuple[str, ...] = ()
    clarification_questions: tuple[str, ...] = ()
    unsupported_actions: tuple[str, ...] = ()
    analysis_method: str = "deterministic"
    explanation: str = ""

    def __post_init__(self) -> None:
        _validate_id(self.decision_id, "Decision ID")
        if not isinstance(self.status, ReasoningDecisionStatus):
            try:
                object.__setattr__(
                    self,
                    "status",
                    ReasoningDecisionStatus(self.status),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("Reasoning decision status is invalid.") from exc
        if not isinstance(self.objective, UserObjective):
            raise ValueError("A validated user objective is required.")
        if not isinstance(self.context, RelevantContext):
            raise ValueError("Validated reasoning context is required.")
        for label, values in (
            ("Related objectives", self.related_objectives),
            ("Explicit constraints", self.explicit_constraints),
            ("Required information", self.required_information),
            ("Capability assessments", self.capability_assessments),
            ("Capability selections", self.capability_selections),
            ("Subgoals", self.subgoals),
            ("Proposed actions", self.proposed_actions),
        ):
            if not isinstance(values, tuple) or len(values) > _MAX_ITEMS:
                raise ValueError(f"{label} must be a bounded tuple.")
        if any(not isinstance(item, UserObjective) for item in self.related_objectives):
            raise ValueError("Related objectives must be validated objective records.")
        if any(not isinstance(item, ExplicitConstraint) for item in self.explicit_constraints):
            raise ValueError("Constraints must be validated constraint records.")
        if any(not isinstance(item, RequiredInformation) for item in self.required_information):
            raise ValueError("Required information must be validated records.")
        if any(not isinstance(item, CapabilityAssessment) for item in self.capability_assessments):
            raise ValueError("Capability assessments must be validated records.")
        if any(
            not isinstance(item, SubgoalCapabilitySelection)
            for item in self.capability_selections
        ):
            raise ValueError("Capability selections must be validated records.")
        if any(not isinstance(item, Subgoal) for item in self.subgoals):
            raise ValueError("Subgoals must be validated records.")
        if any(not isinstance(item, ProposedAction) for item in self.proposed_actions):
            raise ValueError("Proposed actions must be validated records.")
        _validate_tuple_strings(self.missing_capabilities, "Missing capability")
        _validate_tuple_strings(self.assumptions, "Assumption")
        _validate_tuple_strings(self.uncertainty, "Uncertainty")
        _validate_tuple_strings(self.clarification_questions, "Clarification question")
        _validate_tuple_strings(self.unsupported_actions, "Unsupported action")
        if self.analysis_method not in {
            "deterministic",
            "ai_assisted",
            "deterministic_fallback",
        }:
            raise ValueError("Analysis method is invalid.")
        _validate_text(self.explanation, "Decision explanation", allow_empty=True)

        subgoal_ids = [subgoal.subgoal_id for subgoal in self.subgoals]
        action_ids = [action.action_id for action in self.proposed_actions]
        if len(set(subgoal_ids)) != len(subgoal_ids):
            raise ValueError("Subgoal IDs must be unique.")
        selection_ids = [
            selection.subgoal_id for selection in self.capability_selections
        ]
        if (
            len(set(selection_ids)) != len(selection_ids)
            or any(selection_id not in subgoal_ids for selection_id in selection_ids)
        ):
            raise ValueError("Capability selections must reference unique known subgoals.")
        if len(set(action_ids)) != len(action_ids):
            raise ValueError("Proposed action IDs must be unique.")
        action_signatures = []
        for action in self.proposed_actions:
            action_signatures.append(
                (
                    action.tool_name,
                    action.capability_id,
                    action.parameters
                    if action.tool_name is not None
                    else action.description.casefold(),
                )
            )
        if len(set(action_signatures)) != len(action_signatures):
            raise ValueError("Duplicate proposed actions are not allowed.")
        self.validate_dependency_graph()
        if len(
            json.dumps(self.to_dict(), ensure_ascii=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ) > 50_000:
            raise ValueError("Reasoning decision exceeds the structured output limit.")

    @property
    def available_capabilities(self) -> tuple[CapabilityAssessment, ...]:
        return tuple(
            assessment
            for assessment in self.capability_assessments
            if assessment.available
        )

    def validate_dependency_graph(self, max_depth: int = 20) -> int:
        if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
            raise ValueError("Maximum dependency depth is invalid.")
        subgoal_ids = {subgoal.subgoal_id for subgoal in self.subgoals}
        graph = {subgoal.subgoal_id: subgoal.depends_on for subgoal in self.subgoals}
        for dependencies in graph.values():
            if any(dependency not in subgoal_ids for dependency in dependencies):
                raise ValueError("A subgoal depends on an unknown subgoal.")

        visiting: set[str] = set()
        depths: dict[str, int] = {}

        def depth_for(subgoal_id: str) -> int:
            if subgoal_id in visiting:
                raise ValueError("Subgoal dependencies contain a cycle.")
            if subgoal_id in depths:
                return depths[subgoal_id]
            visiting.add(subgoal_id)
            depth = 1 + max(
                (depth_for(dependency) for dependency in graph[subgoal_id]),
                default=0,
            )
            visiting.remove(subgoal_id)
            depths[subgoal_id] = depth
            if depth > max_depth:
                raise ValueError("Subgoal dependency depth exceeds the configured maximum.")
            return depth

        maximum = max((depth_for(subgoal_id) for subgoal_id in graph), default=0)
        if any(
            dependency not in subgoal_ids
            for action in self.proposed_actions
            for dependency in action.depends_on
        ):
            raise ValueError("A proposed action depends on an unknown subgoal.")
        return maximum

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "status": self.status.value,
            "objective": {
                "objective_id": self.objective.objective_id,
                "statement": self.objective.statement,
            },
            "context": {
                "conversation_id": self.context.conversation_id,
                "current_topic": self.context.current_topic,
                "available_source_count": self.context.available_source_count,
                "managed_browser_session_count": self.context.managed_browser_session_count,
                "managed_browser_page_count": self.context.managed_browser_page_count,
            },
            "related_objectives": [
                {"objective_id": item.objective_id, "statement": item.statement}
                for item in self.related_objectives
            ],
            "explicit_constraints": [
                {
                    "constraint_id": item.constraint_id,
                    "statement": item.statement,
                    "kind": item.kind,
                }
                for item in self.explicit_constraints
            ],
            "required_information": [
                {
                    "information_id": item.information_id,
                    "question": item.question,
                    "provided": item.provided,
                    "requires_clarification": item.requires_clarification,
                }
                for item in self.required_information
            ],
            "capability_assessments": [
                {
                    "capability_id": item.capability_id,
                    "tool_names": list(item.tool_names),
                    "availability": item.availability.value,
                    "permission_level": item.permission_level,
                    "confirmation_required": item.confirmation_required,
                    "alternatives": list(item.alternatives),
                    "explanation": item.explanation,
                }
                for item in self.capability_assessments
            ],
            "capability_selections": [
                {
                    "subgoal_id": item.subgoal_id,
                    "status": item.status.value,
                    "selected_capabilities": list(item.selected_capabilities),
                    "candidates": [
                        {
                            "capability_id": candidate.capability_id,
                            "eligibility": candidate.eligibility.value,
                            "selected": candidate.selected,
                            "reasons": list(candidate.reasons),
                            "missing_requirements": list(candidate.missing_requirements),
                            "permission_level": candidate.permission_level,
                            "authorization_required": candidate.authorization_required,
                            "processing_location": candidate.processing_location,
                            "network_required": candidate.network_required,
                            "provider_state": candidate.provider_state.value,
                            "provider_name": candidate.provider_name,
                            "input_types": list(candidate.input_types),
                            "output_types": list(candidate.output_types),
                            "alternatives": list(candidate.alternatives),
                            "limitations": list(candidate.limitations),
                        }
                        for candidate in item.candidates
                    ],
                    "missing_prerequisites": list(item.missing_prerequisites),
                    "dependencies_satisfied": item.dependencies_satisfied,
                }
                for item in self.capability_selections
            ],
            "missing_capabilities": list(self.missing_capabilities),
            "subgoals": [
                {
                    "subgoal_id": item.subgoal_id,
                    "description": item.description,
                    "required_capabilities": list(item.required_capabilities),
                    "depends_on": list(item.depends_on),
                    "expected_outcome": item.expected_outcome,
                }
                for item in self.subgoals
            ],
            "proposed_actions": [
                {
                    "action_id": item.action_id,
                    "capability_id": item.capability_id,
                    "tool_name": item.tool_name,
                    "description": item.description,
                    "expected_outcome": item.expected_outcome,
                    "depends_on": list(item.depends_on),
                    "parameters": [list(parameter) for parameter in item.parameters],
                    "permission_level": item.permission_level,
                    "confirmation_required": item.confirmation_required,
                }
                for item in self.proposed_actions
            ],
            "assumptions": list(self.assumptions),
            "uncertainty": list(self.uncertainty),
            "clarification_questions": list(self.clarification_questions),
            "unsupported_actions": list(self.unsupported_actions),
            "analysis_method": self.analysis_method,
            "explanation": self.explanation,
        }

    @classmethod
    def from_json(cls, payload: str) -> "ReasoningDecision":
        if not isinstance(payload, str) or len(payload) > 50_000:
            raise ValueError("Reasoning output must be a bounded JSON string.")
        try:
            raw = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError("Reasoning output is not valid JSON.") from exc
        expected = {
            "decision_id",
            "status",
            "objective",
            "context",
            "related_objectives",
            "explicit_constraints",
            "required_information",
            "capability_assessments",
            "missing_capabilities",
            "subgoals",
            "proposed_actions",
            "assumptions",
            "uncertainty",
            "clarification_questions",
            "unsupported_actions",
            "analysis_method",
            "explanation",
        }
        if not isinstance(raw, dict) or frozenset(raw) not in {
            frozenset(expected),
            frozenset(expected | {"capability_selections"}),
        }:
            raise ValueError("Reasoning output has an invalid structured schema.")
        try:
            objective = UserObjective(**raw["objective"])
            context = RelevantContext(**raw["context"])
            related = tuple(UserObjective(**item) for item in raw["related_objectives"])
            constraints = tuple(ExplicitConstraint(**item) for item in raw["explicit_constraints"])
            required = tuple(
                RequiredInformation(**item)
                for item in raw["required_information"]
            )
            capabilities = tuple(
                CapabilityAssessment(
                    capability_id=item["capability_id"],
                    tool_names=tuple(item["tool_names"]),
                    availability=CapabilityAvailability(item["availability"]),
                    permission_level=item["permission_level"],
                    confirmation_required=item["confirmation_required"],
                    alternatives=tuple(item["alternatives"]),
                    explanation=item["explanation"],
                )
                for item in raw["capability_assessments"]
            )
            selections = tuple(
                SubgoalCapabilitySelection(
                    subgoal_id=item["subgoal_id"],
                    status=CapabilitySelectionStatus(item["status"]),
                    selected_capabilities=tuple(item["selected_capabilities"]),
                    candidates=tuple(
                        CapabilityCandidateAssessment(
                            capability_id=candidate["capability_id"],
                            eligibility=CandidateEligibility(candidate["eligibility"]),
                            selected=candidate["selected"],
                            reasons=tuple(candidate["reasons"]),
                            missing_requirements=tuple(candidate["missing_requirements"]),
                            permission_level=candidate["permission_level"],
                            authorization_required=candidate["authorization_required"],
                            processing_location=candidate["processing_location"],
                            network_required=candidate["network_required"],
                            provider_state=ProviderState(candidate["provider_state"]),
                            provider_name=candidate["provider_name"],
                            input_types=tuple(candidate["input_types"]),
                            output_types=tuple(candidate["output_types"]),
                            alternatives=tuple(candidate["alternatives"]),
                            limitations=tuple(candidate["limitations"]),
                        )
                        for candidate in item["candidates"]
                    ),
                    missing_prerequisites=tuple(item["missing_prerequisites"]),
                    dependencies_satisfied=item["dependencies_satisfied"],
                )
                for item in raw.get("capability_selections", [])
            )
            subgoals = tuple(
                Subgoal(
                    subgoal_id=item["subgoal_id"],
                    description=item["description"],
                    required_capabilities=tuple(item["required_capabilities"]),
                    depends_on=tuple(item["depends_on"]),
                    expected_outcome=item["expected_outcome"],
                )
                for item in raw["subgoals"]
            )
            actions = tuple(
                ProposedAction(
                    action_id=item["action_id"],
                    capability_id=item["capability_id"],
                    tool_name=item["tool_name"],
                    description=item["description"],
                    expected_outcome=item["expected_outcome"],
                    depends_on=tuple(item["depends_on"]),
                    parameters=tuple(tuple(value) for value in item["parameters"]),
                    permission_level=item["permission_level"],
                    confirmation_required=item["confirmation_required"],
                )
                for item in raw["proposed_actions"]
            )
            return cls(
                decision_id=raw["decision_id"],
                status=ReasoningDecisionStatus(raw["status"]),
                objective=objective,
                context=context,
                related_objectives=related,
                explicit_constraints=constraints,
                required_information=required,
                capability_assessments=capabilities,
                capability_selections=selections,
                missing_capabilities=tuple(raw["missing_capabilities"]),
                subgoals=subgoals,
                proposed_actions=actions,
                assumptions=tuple(raw["assumptions"]),
                uncertainty=tuple(raw["uncertainty"]),
                clarification_questions=tuple(raw["clarification_questions"]),
                unsupported_actions=tuple(raw["unsupported_actions"]),
                analysis_method=raw["analysis_method"],
                explanation=raw["explanation"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Reasoning output failed structured validation.") from exc
