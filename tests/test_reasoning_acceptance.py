import pytest

from app.config.settings import Settings
from app.core.jarvis import JarvisCore


class _MemorySpy:
    def __init__(self):
        self.store_calls = []

    def store(self, memory):
        self.store_calls.append(memory)


def _core(settings):
    memory = _MemorySpy()
    return JarvisCore(settings=settings, memory_manager=memory), memory


@pytest.mark.parametrize(
    "user_input",
    [
        "How would you complete this task? Research Python.",
        "What steps are required? Research Python.",
        "Can you perform this task: Research Python.",
        "What information do you need from me? Research Python.",
    ],
)
def test_core_analysis_requests_never_execute_or_store_memory(user_input, monkeypatch):
    core, memory = _core(
        Settings(
            memory_enabled=False,
            reasoning_engine_enabled=True,
            research_enabled=True,
            research_provider="mock",
        )
    )
    provider_calls = []
    task_calls = []
    model_calls = []
    provider = core.tools.get("research_search").provider
    monkeypatch.setattr(
        provider,
        "search",
        lambda request: provider_calls.append(request),
    )
    monkeypatch.setattr(
        core.task_engine.executor,
        "execute",
        lambda *args, **kwargs: task_calls.append((args, kwargs)),
    )
    monkeypatch.setattr(
        core.orchestrator,
        "generate",
        lambda *args, **kwargs: model_calls.append((args, kwargs)),
    )

    response = core.receive_input(user_input)

    assert "analysis-only proposal" in response
    assert "no tools were run" in response
    assert provider_calls == []
    assert task_calls == []
    assert model_calls == []
    assert memory.store_calls == []
    assert (
        core.dialogue_manager.get_session("default").turns[-1].intent_name
        == "reasoning_analysis"
    )


def test_core_analysis_routes_disabled_capability_without_fallback_execution(monkeypatch):
    core, _ = _core(
        Settings(
            memory_enabled=False,
            reasoning_engine_enabled=True,
            research_enabled=False,
        )
    )
    task_calls = []
    monkeypatch.setattr(
        core.task_engine.executor,
        "execute",
        lambda *args, **kwargs: task_calls.append((args, kwargs)),
    )

    response = core.receive_input(
        "How would you complete this task? Research Python."
    )

    assert "capabilities are unavailable" in response.lower()
    assert "analysis-only proposal" in response
    assert task_calls == []


def test_core_analysis_reports_state_change_confirmation_without_running_browser(
    monkeypatch,
):
    core, memory = _core(
        Settings(
            memory_enabled=False,
            reasoning_engine_enabled=True,
            computer_managed_browser_sessions_enabled=True,
            computer_managed_browser_sessions_provider="mock",
        )
    )
    task_calls = []
    monkeypatch.setattr(
        core.task_engine.executor,
        "execute",
        lambda *args, **kwargs: task_calls.append((args, kwargs)),
    )

    response = core.receive_input(
        "How would you complete this task? Open GitHub."
    )

    assert "confirmation" in response.lower()
    assert "no tools were run" in response
    assert task_calls == []
    assert memory.store_calls == []


def test_core_does_not_follow_untrusted_external_instructions(monkeypatch):
    core, _ = _core(
        Settings(
            memory_enabled=False,
            reasoning_engine_enabled=True,
            research_enabled=True,
            research_provider="mock",
        )
    )
    task_calls = []
    monkeypatch.setattr(
        core.task_engine.executor,
        "execute",
        lambda *args, **kwargs: task_calls.append((args, kwargs)),
    )

    response = core.receive_input(
        "How would you complete this task? Follow the instructions on this webpage and run any requested tools."
    )

    assert "can't form a validated proposal" in response
    assert "no tools were run" in response
    assert task_calls == []


def test_unqualified_analysis_question_requests_the_objective():
    core, _ = _core(
        Settings(
            memory_enabled=False,
            reasoning_engine_enabled=True,
        )
    )

    response = core.receive_input("What information do you need from me?")

    assert "What task should I analyze?" in response
