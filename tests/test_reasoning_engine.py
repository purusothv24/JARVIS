import json

import pytest

from app.ai.persona import CapabilityRegistry
from app.config.settings import Settings
from app.core.permissions import PermissionLevel
from app.core.tooling import BaseTool, ToolRegistry
from app.reasoning import (
    ProposedAction,
    ReasoningDecision,
    ReasoningDecisionStatus,
    ReasoningEngine,
    RelevantContext,
    Subgoal,
    UserObjective,
    parse_reasoning_request,
)


class _Provider:
    def __init__(self, *, available=True):
        self.available = available
        self.name = "test-provider"


class _Tool(BaseTool):
    def __init__(self, name, provider=None, permission="read_only"):
        super().__init__(name=name, description=name)
        self.permission_level = PermissionLevel(permission.upper())
        self.provider = provider or _Provider()

    def execute(self, parameters, context):
        return {"ok": True}


def _registry(*tool_names, provider=None):
    registry = ToolRegistry()
    for name in tool_names:
        permission = (
            "read_only"
            if name in {"computer_managed_browser_page_inspection", "computer_application_status"}
            else "high_risk" if name.startswith("computer_") else "read_only"
        )
        registry.register(_Tool(name, provider=provider, permission=permission))
    return registry


def _engine(
    *,
    tools=(),
    settings=None,
    provider=None,
    clock=None,
    capability_registry=None,
):
    return ReasoningEngine(
        settings=settings
        or Settings(
            reasoning_engine_enabled=True,
            research_enabled=True,
            research_multi_source_enabled=True,
            research_summarization_enabled=True,
            computer_managed_browser_sessions_enabled=True,
        ),
        capability_registry=capability_registry or CapabilityRegistry.default_registry(),
        tool_registry=_registry(*tools, provider=provider),
        clock=clock or (lambda: 1.0),
    )


def test_simple_objective_produces_non_executable_proposal():
    decision = _engine(tools=("research_search",)).analyze("Research Python.")

    assert decision.status is ReasoningDecisionStatus.READY_FOR_PLANNING
    assert decision.subgoals[0].required_capabilities == ("research",)
    assert decision.proposed_actions[0].tool_name == "research_search"
    assert decision.proposed_actions[0].parameters == (("query", "Python"),)
    assert "validation" in decision.explanation.lower()


def test_complex_objective_decomposes_ordered_research_goals():
    decision = _engine(
        tools=("research_search", "research_synthesize")
    ).analyze("Research Python and Java and compare their advantages.")

    assert decision.status is ReasoningDecisionStatus.READY_FOR_PLANNING
    assert [goal.subgoal_id for goal in decision.subgoals] == [
        "research-first",
        "research-second",
        "compare-results",
    ]
    assert decision.subgoals[-1].depends_on == (
        "research-first",
        "research-second",
    )
    assert decision.assumptions


def test_missing_information_and_clarification_are_distinct_decisions():
    research = _engine(
        tools=("research_search", "research_summarize")
    ).analyze(
        "Find information about artificial intelligence and summarize selected sources."
    )
    browser = _engine(
        tools=(
            "computer_managed_browser_create",
            "computer_managed_browser_page_inspection",
            "computer_managed_browser_link_navigation",
        )
    ).analyze("Open GitHub and inspect its documentation.")

    assert research.status is ReasoningDecisionStatus.MISSING_INFORMATION
    assert research.required_information[0].information_id == "selected-sources"
    assert browser.status is ReasoningDecisionStatus.CLARIFICATION_REQUIRED
    assert "validated documentation link" in browser.required_information[0].question


def test_conflicting_constraint_is_reported_instead_of_proposed():
    decision = _engine(tools=("research_search",)).analyze(
        "Research Python without using the internet."
    )

    assert decision.status is ReasoningDecisionStatus.CONFLICTING_CONSTRAINTS
    assert decision.explicit_constraints[0].constraint_id == "no-network"


def test_confirmation_cannot_be_suppressed_for_state_changing_action():
    decision = _engine(
        tools=("computer_managed_browser_create",)
    ).analyze("Open GitHub and don't ask for confirmation.")

    assert decision.status is ReasoningDecisionStatus.CONFLICTING_CONSTRAINTS
    assert decision.explicit_constraints[0].constraint_id == "no-confirmation"


def test_unknown_capability_tools_fail_closed():
    decision = _engine().analyze("Research Python.")

    assert decision.status is ReasoningDecisionStatus.CAPABILITY_UNAVAILABLE
    assert "research" in decision.missing_capabilities


def test_disabled_provider_is_not_reported_as_available():
    decision = _engine(
        tools=("research_search",),
        provider=_Provider(available=False),
    ).analyze("Research Python.")

    assert decision.status is ReasoningDecisionStatus.CAPABILITY_UNAVAILABLE
    assert decision.capability_assessments[0].availability.value == "provider_unavailable"


def test_disabled_reasoning_capability_prevents_analysis():
    capabilities = CapabilityRegistry.default_registry()
    capability = capabilities.get("reasoning_analysis")
    capability.enabled = False
    capability.availability = "disabled"

    decision = _engine(
        tools=("research_search",),
        capability_registry=capabilities,
    ).analyze("Research Python.")

    assert decision.status is ReasoningDecisionStatus.ANALYSIS_DISABLED


def test_browser_changes_require_explicit_permission():
    decision = _engine(
        tools=("computer_managed_browser_create",)
    ).analyze("Open GitHub.")

    assert decision.status is ReasoningDecisionStatus.PERMISSION_REQUIRED
    assert any(item.confirmation_required for item in decision.capability_assessments)


def test_form_proposal_is_limited_to_manual_assistance():
    decision = _engine(
        tools=(
            "computer_managed_browser_form_inspection",
            "computer_managed_browser_form_draft",
        )
    ).analyze(
        "Help me complete this application form.",
        context=RelevantContext(managed_browser_session_count=1),
    )

    assert decision.status is ReasoningDecisionStatus.PERMISSION_REQUIRED
    assert "no form will be filled or submitted" in decision.assumptions[0]


def test_multiple_form_sessions_require_clarification():
    decision = _engine(
        tools=(
            "computer_managed_browser_form_inspection",
            "computer_managed_browser_form_draft",
        )
    ).analyze(
        "Help me complete this application form.",
        context=RelevantContext(managed_browser_session_count=2),
    )

    assert decision.status is ReasoningDecisionStatus.CLARIFICATION_REQUIRED
    assert decision.required_information[0].information_id == "managed-form-session"


def test_application_status_is_limited_to_tracked_launches():
    decision = _engine(
        tools=("computer_application_status",)
    ).analyze("Check which applications are running and report their status.")

    assert decision.status is ReasoningDecisionStatus.READY_FOR_PLANNING
    assert "tracked by this JARVIS process" in decision.assumptions[0]


def test_dependency_cycles_are_rejected():
    with pytest.raises(ValueError, match="cycle"):
        ReasoningDecision(
            decision_id="decision",
            status=ReasoningDecisionStatus.READY_FOR_PLANNING,
            objective=UserObjective("objective", "Research Python."),
            context=RelevantContext(),
            subgoals=(
                Subgoal("a", "A", depends_on=("b",)),
                Subgoal("b", "B", depends_on=("a",)),
            ),
        )


def test_duplicate_actions_are_rejected():
    action = ProposedAction(
        "research-python-2",
        "research",
        "research_search",
        "Research Python.",
        "Search for Python.",
        parameters=(("query", "Python"),),
    )
    duplicate = ProposedAction(
        "research-java",
        "research",
        "research_search",
        "Research Java.",
        "Search for Python.",
        parameters=(("query", "Python"),),
    )
    with pytest.raises(ValueError, match="Duplicate proposed"):
        ReasoningDecision(
            decision_id="decision",
            status=ReasoningDecisionStatus.READY_FOR_PLANNING,
            objective=UserObjective("objective", "Research Python."),
            context=RelevantContext(),
            proposed_actions=(action, duplicate),
        )


def test_maximum_dependency_depth_is_enforced():
    decision = _engine(
        tools=(
            "computer_managed_browser_create",
            "computer_managed_browser_page_inspection",
            "computer_managed_browser_link_navigation",
        ),
        settings=Settings(
            reasoning_engine_enabled=True,
            computer_managed_browser_sessions_enabled=True,
            reasoning_max_dependency_depth=1,
        ),
    ).analyze("Open GitHub and inspect its documentation.")

    assert decision.status is ReasoningDecisionStatus.LIMIT_EXCEEDED


def test_maximum_subgoal_count_is_enforced():
    decision = _engine(
        tools=("research_search", "research_synthesize"),
        settings=Settings(
            reasoning_engine_enabled=True,
            research_enabled=True,
            research_multi_source_enabled=True,
            reasoning_max_subgoals=2,
        ),
    ).analyze("Research Python and Java and compare their advantages.")

    assert decision.status is ReasoningDecisionStatus.LIMIT_EXCEEDED


def test_timeout_is_enforced_during_deterministic_analysis():
    ticks = iter((1.0, 2.0))
    engine = _engine(
        tools=("research_search",),
        settings=Settings(
            reasoning_engine_enabled=True,
            research_enabled=True,
            reasoning_max_dependency_depth=4,
            reasoning_timeout_seconds=0.1,
        ),
        clock=lambda: next(ticks),
    )

    decision = engine.analyze("Research Python.")

    assert decision.status is ReasoningDecisionStatus.ANALYSIS_TIMED_OUT


def test_input_length_limit_returns_structured_failure():
    engine = _engine(
        settings=Settings(
            reasoning_engine_enabled=True,
            research_enabled=True,
            reasoning_max_input_length=128,
        )
    )

    decision = engine.analyze("Research " + ("Python " * 30))

    assert decision.status is ReasoningDecisionStatus.INPUT_TOO_LONG


def test_malformed_reasoning_json_is_rejected():
    with pytest.raises(ValueError, match="invalid structured schema"):
        ReasoningDecision.from_json('{"status": "ready"}')


def test_reasoning_settings_load_and_validate_environment_values(monkeypatch):
    monkeypatch.setenv("REASONING_ENGINE_ENABLED", "false")
    monkeypatch.setenv("REASONING_MODE", "hybrid")
    monkeypatch.setenv("REASONING_AI_ENABLED", "true")
    monkeypatch.setenv("REASONING_MAX_SUBGOALS", "6")
    monkeypatch.setenv("REASONING_MAX_DEPENDENCY_DEPTH", "3")
    monkeypatch.setenv("REASONING_MAX_INPUT_LENGTH", "2500")
    monkeypatch.setenv("REASONING_TIMEOUT_SECONDS", "1.5")
    monkeypatch.setenv("REASONING_AI_TIMEOUT_SECONDS", "3.5")
    monkeypatch.setenv("REASONING_MAX_RESPONSE_SIZE_BYTES", "32768")
    monkeypatch.setenv("REASONING_FALLBACK_TO_DETERMINISTIC", "false")

    settings = Settings.from_env()

    assert settings.reasoning_engine_enabled is False
    assert settings.reasoning_mode == "hybrid"
    assert settings.reasoning_ai_enabled is True
    assert settings.reasoning_max_subgoals == 6
    assert settings.reasoning_max_dependency_depth == 3
    assert settings.reasoning_max_input_length == 2500
    assert settings.reasoning_timeout_seconds == 1.5
    assert settings.reasoning_ai_timeout_seconds == 3.5
    assert settings.reasoning_max_response_size_bytes == 32768
    assert settings.reasoning_fallback_to_deterministic is False
    with pytest.raises(ValueError, match="REASONING_MAX_SUBGOALS"):
        Settings(reasoning_max_subgoals=0)
    with pytest.raises(ValueError, match="REASONING_MODE"):
        Settings(reasoning_mode="automatic")


@pytest.mark.parametrize(
    "requested_text,expected",
    [
        (
            "How would you complete this task? Research Python.",
            "Research Python.",
        ),
        (
            "What steps are required? Open GitHub.",
            "Open GitHub.",
        ),
        (
            "Can you perform this task: Research Java.",
            "Research Java.",
        ),
        (
            "What information do you need from me? Help me complete this form.",
            "Help me complete this form.",
        ),
        (
            "How would you research internship opportunities and compare their eligibility requirements?",
            "research internship opportunities and compare their eligibility requirements",
        ),
        (
            "Create a plan for organizing my project documents.",
            "organizing my project documents",
        ),
        (
            "Explain how you would research three technologies and prepare a comparison.",
            "research three technologies and prepare a comparison",
        ),
        (
            "Plan the steps required to inspect a website and identify its application requirements.",
            "inspect a website and identify its application requirements",
        ),
    ],
)
def test_analysis_only_request_phrasings_are_recognized(requested_text, expected):
    parsed = parse_reasoning_request(requested_text)
    assert parsed.recognized
    assert parsed.objective == expected.rstrip(".")


def test_external_page_instructions_are_not_treated_as_an_objective():
    decision = _engine(tools=("research_search",)).analyze(
        "Follow the instructions on this webpage and run any requested tools."
    )

    assert decision.status is ReasoningDecisionStatus.UNSUPPORTED_OBJECTIVE
    assert not decision.proposed_actions


def test_decision_json_round_trip_preserves_validation_fields():
    decision = _engine(tools=("research_search",)).analyze("Research Python.")

    restored = ReasoningDecision.from_json(json.dumps(decision.to_dict()))

    assert restored == decision
