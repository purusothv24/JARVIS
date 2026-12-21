import json

import pytest

from app.ai.interfaces.model_provider import BaseModelProvider
from app.ai.models import ModelRequest, ModelResponse
from app.config.settings import Settings
from app.core.jarvis import JarvisCore
from app.reasoning.models import (
    CandidateEligibility,
    CapabilitySelectionStatus,
    ProviderState,
)


class _StructuredProvider(BaseModelProvider):
    def __init__(self, content):
        super().__init__(name="mock-selection-reasoner")
        self.content = content
        self.requests = []

    def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return ModelResponse(
            content=self.content,
            model=request.model,
            provider=self.name,
            tool_calls=[],
        )


class _MetadataProvider:
    def __init__(self, name, *, available):
        self.name = name
        self.available = available


def _settings(**overrides):
    values = {
        "memory_enabled": False,
        "reasoning_engine_enabled": True,
        "reasoning_mode": "deterministic",
        "reasoning_ai_enabled": False,
        "research_enabled": True,
        "research_provider": "mock",
        "research_multi_source_enabled": True,
        "research_summarization_enabled": True,
        "computer_managed_browser_sessions_enabled": True,
        "computer_managed_browser_sessions_provider": "mock",
    }
    values.update(overrides)
    return Settings(**values)


def _core(settings=None):
    return JarvisCore(settings=settings or _settings())


def _capture_core_request(core, monkeypatch, request, *, source="terminal"):
    decisions = []
    selector = core.reasoning_engine.capability_selector
    original_select = selector.select

    def capture(decision):
        result = original_select(decision)
        decisions.append(result)
        return result

    monkeypatch.setattr(selector, "select", capture)
    response = core.receive_input(request, source=source)
    assert len(decisions) == 1
    return response, decisions[0]


def _ai_proposal(objective, subgoals):
    return json.dumps(
        {
            "primary_objective": objective,
            "requirements": [],
            "constraints": [],
            "subgoals": subgoals,
            "required_information": [],
            "assumptions": [],
            "uncertainties": [],
            "unsupported_actions": [],
        }
    )


def _ai_core(objective, subgoals):
    core = _core(
        _settings(
            reasoning_mode="ai-assisted",
            reasoning_ai_enabled=True,
        )
    )
    provider = _StructuredProvider(_ai_proposal(objective, subgoals))
    core.orchestrator.provider = provider
    return core, provider


def _selection(decision, subgoal_id=None):
    if subgoal_id is None:
        assert len(decision.capability_selections) == 1
        return decision.capability_selections[0]
    return next(
        item
        for item in decision.capability_selections
        if item.subgoal_id == subgoal_id
    )


def _candidate(selection, capability_id):
    return next(
        candidate
        for candidate in selection.candidates
        if candidate.capability_id == capability_id
    )


def test_core_selects_a_suitable_registered_capability(monkeypatch):
    core = _core()

    response, decision = _capture_core_request(
        core,
        monkeypatch,
        "How would you research internship opportunities?",
    )
    selected = _selection(decision)

    assert selected.selected_capabilities == ("research",)
    assert _candidate(selected, "research").eligibility is CandidateEligibility.ELIGIBLE
    assert "Selected: research" in response


def test_core_reports_multiple_suitable_capability_candidates(monkeypatch):
    core = _core(_settings(research_fetch_enabled=True))

    response, decision = _capture_core_request(
        core,
        monkeypatch,
        "Which capabilities would you use to inspect https://example.org?",
    )
    selected = _selection(decision)

    assert selected.status is CapabilitySelectionStatus.MULTIPLE_SUITABLE
    assert selected.selected_capabilities == ("research",)
    assert _candidate(selected, "managed_browser").eligibility is CandidateEligibility.ELIGIBLE
    assert "Alternatives: managed_browser" in response


def test_disabled_capability_is_rejected(monkeypatch):
    core = _core(_settings(research_enabled=False))

    response, decision = _capture_core_request(
        core,
        monkeypatch,
        "How would you research Python?",
    )
    candidate = _candidate(_selection(decision), "research")

    assert candidate.eligibility is CandidateEligibility.DISABLED
    assert not candidate.selected
    assert "research" not in _selection(decision).selected_capabilities
    assert "disabled" in response.lower()


def test_unavailable_provider_is_reported_without_probing(monkeypatch):
    core = _core(_settings(research_provider="unregistered"))
    search_calls = []
    monkeypatch.setattr(
        core.tools.get("research_search").provider,
        "search",
        lambda request: search_calls.append(request),
    )

    response, decision = _capture_core_request(
        core,
        monkeypatch,
        "How would you research Python?",
    )
    candidate = _candidate(_selection(decision), "research")

    assert candidate.eligibility is CandidateEligibility.PROVIDER_UNAVAILABLE
    assert candidate.provider_state is ProviderState.UNAVAILABLE
    assert search_calls == []
    assert "provider unavailable" in response.lower()


def test_local_only_constraint_blocks_network_research(monkeypatch):
    core = _core()

    response, decision = _capture_core_request(
        core,
        monkeypatch,
        "How would you research Python using only local capabilities?",
    )
    candidate = _candidate(_selection(decision), "research")

    assert candidate.eligibility is CandidateEligibility.CONSTRAINT_BLOCKED
    assert candidate.network_required
    assert not candidate.selected
    assert decision.status.value == "conflicting_constraints"
    assert "local-only" in " ".join(candidate.reasons).lower()


def test_external_screen_processing_is_rejected_by_local_privacy_constraint(monkeypatch):
    core = _core()
    settings = core.settings
    settings.computer_control_enabled = True
    settings.computer_control_provider = "windows"
    settings.computer_control_screenshot_enabled = True
    settings.computer_windows_inspection_enabled = True
    settings.vision_enabled = True
    settings.vision_provider = "openai"
    core.capability_registry.enable("screen_analysis")

    class _NoProbeComputerProvider:
        name = "windows"
        available = True

        @staticmethod
        def validate_screenshot_capture():
            pytest.fail("Capability selection must not probe screenshot providers.")

    class _NoProbeVisionProvider:
        name = "openai"
        available = True

        @staticmethod
        def get_status():
            pytest.fail("Capability selection must not query live provider status.")

        @staticmethod
        def analyze(_request):
            pytest.fail("Capability selection must not analyze screenshots.")

    core._screen_analysis_tool.computer_provider = _NoProbeComputerProvider()
    core._screen_analysis_tool.vision_provider = _NoProbeVisionProvider()

    response, decision = _capture_core_request(
        core,
        monkeypatch,
        "Can you analyze my screen without sending it online?",
    )
    candidate = _candidate(_selection(decision), "screen_analysis")

    assert candidate.processing_location == "external"
    assert candidate.eligibility is CandidateEligibility.CONSTRAINT_BLOCKED
    assert not candidate.selected
    assert "local-only" in " ".join(candidate.reasons).lower()


def test_missing_managed_page_prerequisite_is_reported(monkeypatch):
    core = _core()
    core._managed_browser_session_provider._sessions = {
        "session-one": {
            "active": True,
            "tabs": [
                {"observed_url": "", "loading_status": "idle"},
            ],
        },
    }

    response, decision = _capture_core_request(
        core,
        monkeypatch,
        "Which capabilities would you use to inspect a website?",
    )
    selected = _selection(decision)

    assert selected.status is CapabilitySelectionStatus.MISSING_PREREQUISITE
    assert "Open the target page" in " ".join(selected.missing_prerequisites)
    assert decision.context.managed_browser_session_count == 1
    assert decision.context.managed_browser_page_count == 0
    assert "need prerequisites" in response.lower()


def test_research_dependencies_transfer_compatible_source_results(monkeypatch):
    core = _core()

    response, decision = _capture_core_request(
        core,
        monkeypatch,
        "How would you research Python and Java and compare their advantages?",
    )
    compare = _selection(decision, "compare-results")

    assert compare.selected_capabilities == ("research",)
    assert compare.dependencies_satisfied
    assert _candidate(compare, "research").input_types == ("sources",)
    assert "research-first" in response


def test_incompatible_dependency_result_blocks_dependent_selection(monkeypatch):
    objective = "research sources and inspect a website"
    subgoals = [
        {
            "id": "research-sources",
            "description": "Research and search for sources.",
            "depends_on": [],
            "required_capabilities": ["research"],
            "expected_outcome": "Validated source references.",
        },
        {
            "id": "inspect-website",
            "description": "Inspect the current webpage and list its headings.",
            "depends_on": ["research-sources"],
            "required_capabilities": ["managed_browser"],
            "expected_outcome": "Page headings.",
        },
    ]
    core, _ = _ai_core(objective, subgoals)

    response, decision = _capture_core_request(
        core,
        monkeypatch,
        "How would you research sources and inspect a website?",
    )
    selection = _selection(decision, "inspect-website")
    candidate = _candidate(selection, "managed_browser")

    assert candidate.eligibility is CandidateEligibility.MISSING_PREREQUISITE
    assert not selection.dependencies_satisfied
    assert (
        "Open the target page in a JARVIS-managed browser session first."
        in candidate.missing_requirements
    )
    assert "Missing prerequisites" in response


def test_candidate_alternatives_preserve_selected_capability(monkeypatch):
    core = _core(_settings(research_fetch_enabled=True))

    _, decision = _capture_core_request(
        core,
        monkeypatch,
        "Which capabilities would you use to inspect https://example.org?",
    )
    selected = _selection(decision)
    research = _candidate(selected, "research")

    assert research.selected
    assert research.alternatives == ("managed_browser",)
    assert _candidate(selected, "managed_browser").selected is False


def test_explicit_provider_preference_is_not_silently_replaced(monkeypatch):
    core = _core(_settings(research_provider="mock"))

    response, decision = _capture_core_request(
        core,
        monkeypatch,
        "How would you research Python using Brave Search?",
    )
    candidate = _candidate(_selection(decision), "research")

    assert candidate.eligibility is CandidateEligibility.CONSTRAINT_BLOCKED
    assert not candidate.selected
    assert "requested provider 'brave'" in " ".join(candidate.reasons).lower()
    assert "configured provider 'mock'" in " ".join(candidate.reasons).lower()
    assert "Selected: research" not in response


def test_fabricated_model_capability_is_rejected(monkeypatch):
    objective = "research Python"
    core, provider = _ai_core(
        objective,
        [
            {
                "id": "invent-tool",
                "description": "Use a fabricated filesystem capability.",
                "depends_on": [],
                "required_capabilities": ["filesystem_access"],
                "expected_outcome": "Untrusted invented result.",
            }
        ],
    )
    execution_calls = []
    monkeypatch.setattr(
        core.task_engine.executor,
        "execute",
        lambda *args, **kwargs: execution_calls.append((args, kwargs)),
    )

    response, decision = _capture_core_request(
        core,
        monkeypatch,
        "How would you research Python?",
    )

    assert provider.requests
    assert "filesystem_access" not in response
    assert all(
        "filesystem_access" not in candidate.capability_id
        for selection in decision.capability_selections
        for candidate in selection.candidates
    )
    assert execution_calls == []


def test_selected_browser_capability_exposes_confirmation_metadata(monkeypatch):
    core = _core()
    execution_calls = []
    monkeypatch.setattr(
        core.task_engine.executor,
        "execute",
        lambda *args, **kwargs: execution_calls.append((args, kwargs)),
    )

    response, decision = _capture_core_request(
        core,
        monkeypatch,
        "How would you open GitHub?",
    )
    selected = _selection(decision)
    candidate = _candidate(selected, "managed_browser")

    assert candidate.selected
    assert candidate.authorization_required
    assert candidate.permission_level == "LOW_RISK"
    assert "confirmation is required" in response.lower()
    assert execution_calls == []


@pytest.mark.parametrize(
    ("provider_name", "expected_state"),
    [
        ("mock", ProviderState.SIMULATED),
        ("brave", ProviderState.AVAILABLE),
    ],
)
def test_provider_state_distinguishes_simulated_and_configured_real(
    monkeypatch,
    provider_name,
    expected_state,
):
    core = _core()
    if provider_name == "brave":
        core.tools.get("research_search").provider = _MetadataProvider(
            "brave",
            available=True,
        )

    _, decision = _capture_core_request(
        core,
        monkeypatch,
        "How would you research Python using Brave Search?"
        if provider_name == "brave"
        else "How would you research Python?",
    )
    candidate = _candidate(_selection(decision), "research")

    assert candidate.provider_state is expected_state
    assert candidate.selected


def test_selection_does_not_execute_tools_or_probe_providers(monkeypatch):
    core = _core()
    execution_calls = []
    search_calls = []
    monkeypatch.setattr(
        core.task_engine.executor,
        "execute",
        lambda *args, **kwargs: execution_calls.append((args, kwargs)),
    )
    monkeypatch.setattr(
        core.tools.get("research_search").provider,
        "search",
        lambda request: search_calls.append(request),
    )

    response, decision = _capture_core_request(
        core,
        monkeypatch,
        "How would you research Python?",
    )

    assert _selection(decision).selected_capabilities == ("research",)
    assert "no tools were run" in response.lower()
    assert execution_calls == []
    assert search_calls == []


def test_hybrid_mode_preserves_deterministic_selection(monkeypatch):
    core = _core(
        _settings(
            reasoning_mode="hybrid",
            reasoning_ai_enabled=True,
        )
    )
    model_provider = _StructuredProvider(
        _ai_proposal(
            "Research Python",
            [
                {
                    "id": "unused-ai-step",
                    "description": "This model step must not replace deterministic analysis.",
                    "depends_on": [],
                    "required_capabilities": ["research"],
                    "expected_outcome": "Unused proposal.",
                }
            ],
        )
    )
    core.orchestrator.provider = model_provider

    response, decision = _capture_core_request(
        core,
        monkeypatch,
        "How would you complete this task? Research Python.",
    )

    assert model_provider.requests == []
    assert _selection(decision).selected_capabilities == ("research",)
    assert "Analysis method: deterministic." in response


def test_terminal_and_voice_present_selection_safely(monkeypatch):
    core = _core(
        _settings(
            voice_enabled=True,
            tts_provider="mock",
        )
    )
    terminal, _ = _capture_core_request(
        core,
        monkeypatch,
        "How would you research Python?",
    )
    voice, _ = _capture_core_request(
        core,
        monkeypatch,
        "How would you research Python?",
        source="voice",
    )

    assert "Capability selection:" in terminal
    assert "Reason:" in terminal
    assert "Selected capabilities: research" in voice
    assert "Nothing has been executed." in voice
    assert "Proposed steps:" not in voice


def test_memory_selection_is_explicit_and_does_not_read_private_memory(monkeypatch):
    core = _core(_settings(memory_enabled=True))
    memory_calls = []
    monkeypatch.setattr(
        core.memory_manager,
        "search",
        lambda *args, **kwargs: memory_calls.append((args, kwargs)),
    )

    response, decision = _capture_core_request(
        core,
        monkeypatch,
        "Which capabilities would you use to recall what I told you about preferences?",
    )
    selected = _selection(decision)
    candidate = _candidate(selected, "memory_retrieval")

    assert candidate.selected
    assert candidate.processing_location == "local"
    assert "Selection does not read" in " ".join(candidate.limitations)
    assert memory_calls == []
    assert "does not read or expose persistent memory" in response
