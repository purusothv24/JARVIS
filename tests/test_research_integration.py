from __future__ import annotations

from typing import Sequence

import pytest

from app.ai.persona import CapabilityRegistry
from app.config.settings import Settings
from app.core.jarvis import JarvisCore
from app.core.event import EventType
from app.core.permissions import PermissionLevel
from app.core.tooling import ToolRegistry
from app.intent import IntentCategory, IntentParser
from app.research import (
    MockResearchProvider,
    ResearchRequest,
    ResearchResponse,
    ResearchSearchResult,
)
from app.research.planning import parse_research_search_request
from app.research.presentation import present_research_response
from app.research.tools import ResearchSearchTool
from app.tasks import (
    DeterministicTaskPlanner,
    ExecutionContext,
    PlanValidator,
    TaskEngine,
    TaskExecutor,
    TaskStatus,
)


class CountingMockProvider(MockResearchProvider):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.search_calls = 0

    def _search(self, request: ResearchRequest) -> Sequence[ResearchSearchResult]:
        self.search_calls += 1
        return super()._search(request)


@pytest.mark.parametrize(
    ("text", "expected_query", "expected_count"),
    [
        ("Search the web for Python tutorials.", "Python tutorials", None),
        (
            "Find information about artificial intelligence.",
            "artificial intelligence",
            None,
        ),
        ("Look up the latest technology news.", "the latest technology news", None),
        ("Find five sources about climate change.", "climate change", 5),
        ("Search for information about machine learning.", "machine learning", None),
    ],
)
def test_search_requests_are_parsed_deterministically(
    text: str,
    expected_query: str,
    expected_count: int | None,
) -> None:
    request = parse_research_search_request(text)
    intent = IntentParser(settings=Settings()).parse(text)

    assert request.query == expected_query
    assert request.max_results == expected_count
    assert intent.intent_name == "search_web"
    assert intent.requested_action == "search_web"
    assert intent.parameters["research_query"] == expected_query
    assert intent.parameters.get("max_results") == expected_count
    assert intent.requires_task_execution is True


def test_missing_and_invalid_search_queries_require_clarification() -> None:
    parser = IntentParser(settings=Settings())
    missing = parser.parse("Search the web for")
    invalid = parser.parse("Search for " + ("x" * 2100))

    assert missing.intent_category == IntentCategory.CLARIFICATION_REQUIRED
    assert "search for" in missing.parameters["clarification"].lower()
    assert invalid.intent_category == IntentCategory.CLARIFICATION_REQUIRED
    assert "invalid" in invalid.parameters["clarification"].lower()

    core = JarvisCore(settings=Settings(memory_enabled=False))
    assert core.receive_input("Search the web for") == "What would you like me to search for?"


def test_planning_and_dry_run_do_not_execute_the_provider() -> None:
    provider = CountingMockProvider()
    tool = ResearchSearchTool(
        provider,
        settings=Settings(research_enabled=True),
    )
    registry = ToolRegistry()
    registry.register(tool)
    planner = DeterministicTaskPlanner(settings=Settings(research_enabled=True))

    plan = planner.plan("Find five sources about climate change.")
    assert plan.steps[0].tool_name == "research_search"
    assert plan.steps[0].parameters == {
        "query": "climate change",
        "max_results": 5,
        "timeout_seconds": 16.0,
    }
    assert PlanValidator().validate(plan.specification) == []
    assert provider.search_calls == 0

    engine = TaskEngine(
        planner=planner,
        executor=TaskExecutor(tool_registry=registry),
        capability_registry=CapabilityRegistry.default_registry(),
    )
    result = engine.submit(
        "Find five sources about climate change.",
        ExecutionContext(dry_run=True),
    )

    assert result.success is True
    assert result.metadata["dry_run"] is True
    assert provider.search_calls == 0


def test_research_plan_validator_rejects_malformed_tool_parameters() -> None:
    plan = DeterministicTaskPlanner(settings=Settings()).plan(
        "Search the web for Python tutorials."
    )
    plan.steps[0].parameters["max_results"] = 0

    issues = PlanValidator().validate(plan.specification)

    assert any("research parameters" in issue.lower() for issue in issues)


def test_jarvis_registers_and_executes_research_through_shared_registry(
    tmp_path,
) -> None:
    settings = Settings(
        research_enabled=True,
        memory_enabled=False,
        log_dir=str(tmp_path / "logs"),
    )
    core = JarvisCore(settings=settings)
    tool = core.tools.get("research_search")

    assert isinstance(tool, ResearchSearchTool)
    assert core.task_engine.executor.tool_registry is core.tools
    assert tool.permission_level == PermissionLevel.READ_ONLY
    assert core.intent_resolver.ai_orchestrator is None
    assert not hasattr(core.orchestrator, "research_provider")
    assert not hasattr(core.orchestrator, "research_registry")

    response = core.receive_input("Search the web for Python tutorials.")

    assert "Search results from mock" in response
    assert "Mock search result 1" in response
    assert "Domain: example.com" in response
    assert "Snippet: Deterministic sample result" in response
    assert "URL: https://example.com/mock/1" in response
    assert "Publication date: Not provided" in response
    assert "not independently verified" in response
    assert "Task completed." not in response


def test_research_events_do_not_include_raw_terminal_query(tmp_path) -> None:
    core = JarvisCore(
        settings=Settings(
            research_enabled=True,
            memory_enabled=False,
            log_dir=str(tmp_path / "logs"),
        )
    )
    query = "Search the web for confidential project phrase 73420"
    captured = []
    for event_type in (
        EventType.USER_TEXT,
        EventType.TASK_STARTED,
        EventType.TASK_COMPLETED,
        EventType.TASK_FAILED,
    ):
        core.router.register(event_type, captured.append)

    core.receive_input(query)

    assert captured
    assert all(query not in str(event.payload) for event in captured)
    assert all("confidential project phrase" not in str(event.payload) for event in captured)


def test_disabled_and_unsupported_research_fail_even_on_direct_tool_call() -> None:
    injected_provider = CountingMockProvider()
    disabled = ResearchSearchTool(
        injected_provider,
        settings=Settings(research_enabled=False),
    )
    disabled_result = disabled.execute(query="Python tutorials")
    disabled_response = disabled_result.data["research_response"]

    unsupported = ResearchSearchTool(
        settings=Settings(research_enabled=True, research_provider="future")
    )
    unsupported_result = unsupported.execute(query="Python tutorials")
    unsupported_response = unsupported_result.data["research_response"]

    assert disabled_result.success is False
    assert disabled_response["status"] == "unavailable"
    assert disabled_response["error"]["code"] == "research_disabled"
    assert injected_provider.search_calls == 0
    assert unsupported_result.success is False
    assert unsupported_response["status"] == "unavailable"
    assert unsupported_response["error"]["code"] == "unsupported_provider"


def test_direct_tool_call_cannot_exceed_configured_provider_limits() -> None:
    provider = CountingMockProvider()
    tool = ResearchSearchTool(
        provider,
        settings=Settings(
            research_enabled=True,
            research_max_search_results=1,
            research_timeout_seconds=2.0,
        ),
    )

    result = tool.execute(
        query="Python tutorials",
        max_results=2,
        provider_timeout_seconds=3.0,
    )

    assert result.success is False
    assert result.data["research_response"]["error"]["code"] == "invalid_request"
    assert provider.search_calls == 0


def test_tool_rejects_malformed_and_oversized_provider_responses() -> None:
    class MalformedMockProvider(MockResearchProvider):
        def search(self, request: ResearchRequest) -> ResearchResponse:
            response = super().search(request)
            return ResearchResponse(
                provider="mock",
                success=True,
                available=True,
                status="completed",
                results=response.results + response.results,
            )

    class OversizedMockProvider(MockResearchProvider):
        def search(self, request: ResearchRequest) -> ResearchResponse:
            result = ResearchSearchResult(
                title="Large result",
                url="https://example.com/large",
                source_domain="example.com",
                retrieved_at=super().search(request).results[0].retrieved_at,
                snippet="x" * 500,
            )
            return ResearchResponse(
                provider="mock",
                success=True,
                available=True,
                status="completed",
                results=(result,),
            )

    settings = Settings(
        research_enabled=True,
        research_max_search_results=1,
        research_max_response_size_bytes=128,
    )
    malformed = ResearchSearchTool(MalformedMockProvider(), settings=settings)
    oversized = ResearchSearchTool(OversizedMockProvider(), settings=settings)

    malformed_response = malformed.execute(
        query="Python tutorials"
    ).data["research_response"]
    oversized_response = oversized.execute(
        query="Python tutorials"
    ).data["research_response"]

    assert malformed_response["success"] is False
    assert malformed_response["error"]["code"] == "invalid_response"
    assert oversized_response["success"] is False
    assert oversized_response["error"]["code"] == "response_too_large"


def test_executor_rechecks_research_permission_before_provider_invocation() -> None:
    provider = CountingMockProvider()
    core = JarvisCore(
        settings=Settings(research_enabled=True, memory_enabled=False)
    )
    tool = core.tools.get("research_search")
    tool.provider = provider
    tool.permission_level = PermissionLevel.BLOCKED

    result = core.task_engine.submit("Search for Python tutorials.")

    assert result.success is False
    assert result.status == TaskStatus.FAILED
    assert result.error == "PERMISSION_DENIED"
    assert provider.search_calls == 0


def test_disabled_task_execution_capability_blocks_research() -> None:
    core = JarvisCore(
        settings=Settings(research_enabled=True, memory_enabled=False)
    )
    tool = core.tools.get("research_search")
    provider = CountingMockProvider()
    tool.provider = provider
    core.capability_registry.get("task_execution").enabled = False

    result = core.task_engine.submit("Search for Python tutorials.")

    assert result.success is False
    assert result.status == TaskStatus.BLOCKED
    assert result.error == "CAPABILITY_DISABLED"
    assert provider.search_calls == 0


def test_voice_input_uses_shared_pipeline_and_concise_result_presentation(
    tmp_path,
) -> None:
    core = JarvisCore(
        settings=Settings(
            research_enabled=True,
            voice_enabled=True,
            memory_enabled=False,
            log_dir=str(tmp_path / "logs"),
        )
    )

    response = core.voice_controller.process_transcript(
        "Search the web for Python tutorials."
    )

    assert "mock provider" in response.lower()
    assert "sample result" in response.lower()
    assert "not verified facts" in response.lower()
    assert "https://" not in response


def test_research_presenter_bounds_output_and_marks_missing_metadata() -> None:
    response = {
        "provider": "mock",
        "success": True,
        "results": [
            {
                "title": "Title\x1b[31m",
                "source_domain": "example.com",
                "snippet": None,
                "url": "https://example.com/1",
                "publication_date": None,
            },
            {
                "title": "Second result",
                "source_domain": "example.com",
                "snippet": "Second snippet",
                "url": "https://example.com/2",
                "publication_date": "2025-01-01",
            },
        ],
    }

    presented = present_research_response(response, max_results=1)

    assert "Title" in presented
    assert "\x1b" not in presented
    assert "Snippet: Not provided" in presented
    assert "Publication date: Not provided" in presented
    assert "Second result" not in presented
