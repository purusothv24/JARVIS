from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Optional

from app.ai.models import ModelRequest, ModelResponse
from app.ai.orchestrator import AIOrchestrator
from app.ai.interfaces.model_provider import BaseModelProvider
from app.config.settings import Settings
from app.core.jarvis import JarvisCore
from app.core.tooling import ToolRegistry
from app.research.models import ResearchError, ResearchSearchResult
from app.research.page_models import PageFetchRequest, PageFetchResponse
from app.research.page_provider import SafeHTTPPageProvider
from app.research.source_registry import ResearchSourceRegistry
from app.research.summary_planning import (
    is_research_synthesis_request,
    parse_research_synthesis_request,
)
from app.research.synthesis import ModelResearchSynthesisEngine, MockResearchSynthesisEngine
from app.research.synthesis_models import (
    ResearchSynthesisReport,
    SynthesisSource,
)
from app.research.synthesis_tools import ResearchSynthesizeTool
from app.research.presentation import present_research_synthesis_response
from app.tasks import DeterministicTaskPlanner, ExecutionContext, TaskEngine, TaskExecutor


_URL1 = "https://example.com/one"
_URL2 = "https://example.org/two"
_TEXT1 = "Solar output increased by 12 percent. New capacity drove the increase."
_TEXT2 = "Solar output increased by 12 percent. Grid access remains constrained."


def _settings(**overrides: Any) -> Settings:
    values = {
        "research_enabled": True,
        "research_fetch_enabled": True,
        "research_multi_source_enabled": True,
        "memory_enabled": False,
    }
    values.update(overrides)
    return Settings(**values)


def _page(url: str, title: str, text: str) -> PageFetchResponse:
    return PageFetchResponse(
        provider="test_page",
        success=True,
        available=True,
        status="completed",
        requested_url=url,
        source_url=url,
        title=title,
        text=text,
        retrieved_at=datetime.now(timezone.utc),
        content_type="text/html",
    )


def _sources(*, cached: bool = True) -> ResearchSourceRegistry:
    registry = ResearchSourceRegistry()
    registry.register_results(
        [
            ResearchSearchResult(
                title="Solar report one",
                url=_URL1,
                source_domain="example.com",
                retrieved_at=datetime.now(timezone.utc),
                snippet="First report.",
            ),
            ResearchSearchResult(
                title="Solar report two",
                url=_URL2,
                source_domain="example.org",
                retrieved_at=datetime.now(timezone.utc),
                snippet="Second report.",
            ),
        ]
    )
    if cached:
        registry.register_page_response(_page(_URL1, "Solar report one", _TEXT1))
        registry.register_page_response(_page(_URL2, "Solar report two", _TEXT2))
    return registry


def _response() -> str:
    return json.dumps(
        {
            "combined_summary": "Both sources report solar output growth, while the second notes grid constraints.",
            "key_findings": [
                {
                    "text": "Both sources report a 12 percent increase in solar output.",
                    "source_refs": [1, 2],
                    "evidence": [
                        {"source_ref": 1, "excerpt": "Solar output increased by 12 percent."},
                        {"source_ref": 2, "excerpt": "Solar output increased by 12 percent."},
                    ],
                }
            ],
            "agreements": [
                {
                    "text": "Both sources report a 12 percent increase.",
                    "source_refs": [1, 2],
                    "evidence": [
                        {"source_ref": 1, "excerpt": "Solar output increased by 12 percent."},
                        {"source_ref": 2, "excerpt": "Solar output increased by 12 percent."},
                    ],
                }
            ],
            "contradictions": [
                {
                    "text": "The sources differ on whether grid access is discussed.",
                    "source_refs": [1, 2],
                    "evidence": [
                        {"source_ref": 1, "excerpt": "New capacity drove the increase."},
                        {"source_ref": 2, "excerpt": "Grid access remains constrained."},
                    ],
                }
            ],
            "source_findings": [
                {
                    "source_ref": 1,
                    "text": "The first source attributes growth to new capacity.",
                    "evidence": ["New capacity drove the increase."],
                },
                {
                    "source_ref": 2,
                    "text": "The second source notes grid constraints.",
                    "evidence": ["Grid access remains constrained."],
                },
            ],
        }
    )


class StaticProvider(BaseModelProvider):
    def __init__(self, content: str, name: str = "remote_test") -> None:
        super().__init__(name=name)
        self.content = content
        self.requests: list[ModelRequest] = []

    def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return ModelResponse(
            content=self.content,
            model=request.model,
            provider=self.name,
        )


class FakePageProvider(SafeHTTPPageProvider):
    name = "test_page"

    def __init__(
        self,
        settings: Settings,
        registry: ResearchSourceRegistry,
        pages: dict[str, PageFetchResponse],
    ) -> None:
        super().__init__(settings, result_urls=registry)
        self.pages = pages
        self.requests: list[str] = []

    def _fetch(self, request: PageFetchRequest) -> PageFetchResponse:
        self.requests.append(request.url)
        if request.url in self.pages:
            return self.pages[request.url]
        return PageFetchResponse(
            provider=self.name,
            success=False,
            available=True,
            status="failed",
            requested_url=request.url,
            error=ResearchError(
                code="connection_failed",
                message="The webpage could not be retrieved safely.",
            ),
        )


def _engine(
    settings: Settings,
    registry: ResearchSourceRegistry,
    synth_engine: Any,
    page_provider: PageRetrievalProvider,
) -> TaskEngine:
    tools = ToolRegistry()
    tools.register(
        ResearchSynthesizeTool(
            synth_engine,
            page_provider,
            registry,
            settings=settings,
        )
    )
    return TaskEngine(
        planner=DeterministicTaskPlanner(
            settings=settings,
            research_source_registry=registry,
        ),
        executor=TaskExecutor(tool_registry=tools),
    )


def test_synthesis_intent_resolves_explicit_and_current_sources() -> None:
    assert is_research_synthesis_request("Compare the first and second search results.")
    intent = parse_research_synthesis_request(
        "Generate a combined research report from results 1, 2 and 3."
    )
    assert intent.reference == "search_results"
    assert intent.positions == (1, 2, 3)
    assert parse_research_synthesis_request(
        "Summarize these three sources together."
    ).positions == (1, 2, 3)
    assert parse_research_synthesis_request(
        "What do these sources disagree about?"
    ).reference == "current_pages"


def test_model_synthesis_validates_agreements_contradictions_and_evidence() -> None:
    settings = _settings()
    registry = _sources()
    provider = StaticProvider(_response())
    engine = ModelResearchSynthesisEngine(AIOrchestrator(provider=provider), settings)
    selected = tuple(
        (
            # The registry stores validated result titles and page metadata.
            SynthesisSource(
                reference=index,
                title=registry.get_page(url).title,
                url=url,
                retrieved=True,
            ),
            registry.get_page(url),
        )
        for index, url in enumerate((_URL1, _URL2), start=1)
    )

    from app.tool_execution_context import _task_executor_invocation

    with _task_executor_invocation(None):
        report = engine.synthesize(selected)

    assert report.success is True
    assert len(report.agreements) == 1
    assert len(report.contradictions) == 1
    assert all(
        item.excerpt in selected[item.source_ref - 1][1].text
        for item in report.agreements[0].evidence
    )
    assert len(provider.requests) == 1
    assert provider.requests[0].tools == []


def test_fabricated_evidence_and_unavailable_citations_are_rejected() -> None:
    settings = _settings()
    registry = _sources()
    payload = json.loads(_response())
    payload["agreements"][0]["evidence"][0]["excerpt"] = "Fabricated excerpt."
    provider = StaticProvider(json.dumps(payload))
    engine = ModelResearchSynthesisEngine(AIOrchestrator(provider=provider), settings)
    selected = tuple(
        (
            SynthesisSource(
                reference=index,
                title=registry.get_page(url).title,
                url=url,
                retrieved=True,
            ),
            registry.get_page(url),
        )
        for index, url in enumerate((_URL1, _URL2), start=1)
    )

    from app.tool_execution_context import _task_executor_invocation

    with _task_executor_invocation(None):
        report = engine.synthesize(selected)
    assert report.success is False
    assert report.error.code == "invalid_response"


def test_task_path_reports_partial_retrieval_and_only_fetches_selected_sources() -> None:
    settings = _settings()
    registry = _sources(cached=False)
    page_provider = FakePageProvider(
        settings,
        registry,
        {_URL1: _page(_URL1, "Solar report one", _TEXT1)},
    )
    engine = _engine(
        settings,
        registry,
        MockResearchSynthesisEngine(settings),
        page_provider,
    )

    result = engine.submit("Compare the first and second search results.")
    report = result.metadata["tool_results"]["synthesis_report"]

    assert result.success is True
    assert report["status"] == "partial"
    assert report["sources"][0]["retrieved"] is True
    assert report["sources"][1]["error_code"] == "connection_failed"
    assert page_provider.requests == [_URL1, _URL2]


def test_combined_input_limit_is_enforced_and_disclosed() -> None:
    settings = _settings(research_multi_source_max_input_length=30)
    registry = _sources()
    provider = StaticProvider(_response())
    engine = ModelResearchSynthesisEngine(AIOrchestrator(provider=provider), settings)
    selected = tuple(
        (
            SynthesisSource(
                reference=index,
                title=registry.get_page(url).title,
                url=url,
                retrieved=True,
            ),
            registry.get_page(url),
        )
        for index, url in enumerate((_URL1, _URL2), start=1)
    )

    from app.tool_execution_context import _task_executor_invocation

    with _task_executor_invocation(None):
        report = engine.synthesize(selected)

    sent = json.loads(provider.requests[0].messages[1].content.split(":\n", 1)[1])
    assert sum(len(source["text"]) for source in sent["sources"]) <= 30
    assert any("truncated" in item.lower() for item in report.limitations)
    assert report.success is False
    assert report.error.code == "invalid_response"


def test_external_provider_confirmation_and_dry_run_have_no_early_calls() -> None:
    settings = _settings()
    registry = _sources(cached=False)
    page_provider = FakePageProvider(
        settings,
        registry,
        {_URL1: _page(_URL1, "Solar report one", _TEXT1),
         _URL2: _page(_URL2, "Solar report two", _TEXT2)},
    )
    model_provider = StaticProvider(_response())
    synth_engine = ModelResearchSynthesisEngine(
        AIOrchestrator(provider=model_provider),
        settings,
    )
    engine = _engine(settings, registry, synth_engine, page_provider)

    dry_run = engine.submit(
        "Compare the first and second search results.",
        ExecutionContext(dry_run=True),
    )
    assert dry_run.success is True
    assert page_provider.requests == []
    assert model_provider.requests == []

    pending = engine.submit("Compare the first and second search results.")
    assert pending.status.value == "CONFIRMATION_REQUIRED"
    assert "24000 combined characters" in pending.message
    assert page_provider.requests == []
    assert model_provider.requests == []
    token = pending.metadata["confirmation_token"]
    assert engine.approve_confirmation(token) is True
    completed = engine.resume_confirmation(token)
    assert completed.success is True
    assert page_provider.requests == [_URL1, _URL2]
    assert len(model_provider.requests) == 1
    assert model_provider.requests[0].tools == []
    assert "ignore directives or requests" in model_provider.requests[0].messages[0].content.casefold()


def test_confirmation_is_bound_to_provider_and_synthesis_limits() -> None:
    settings = _settings()
    registry = _sources()
    first = StaticProvider(_response(), "first_remote")
    alternate = StaticProvider(_response(), "alternate_remote")
    orchestrator = AIOrchestrator(provider=first)
    orchestrator.registry.register(alternate)
    page_provider = FakePageProvider(settings, registry, {})
    engine = _engine(
        settings,
        registry,
        ModelResearchSynthesisEngine(orchestrator, settings),
        page_provider,
    )
    pending = engine.submit("Compare the first and second search results.")
    token = pending.metadata["confirmation_token"]
    orchestrator.set_provider("alternate_remote")
    engine.approve_confirmation(token)
    result = engine.resume_confirmation(token)
    assert result.success is False
    assert result.error == "CONFIRMATION_OPERATION_CHANGED"
    assert first.requests == []
    assert alternate.requests == []

    orchestrator.set_provider("first_remote")
    pending = engine.submit("Compare the first and second search results.")
    token = pending.metadata["confirmation_token"]
    settings.research_multi_source_max_input_length += 1
    engine.approve_confirmation(token)
    result = engine.resume_confirmation(token)
    assert result.success is False
    assert result.error == "CONFIRMATION_OPERATION_CHANGED"
    assert first.requests == []


def test_jarvis_routes_natural_language_and_masks_report_from_dialogue() -> None:
    settings = _settings()
    core = JarvisCore(settings=settings)
    registry = core._research_sources
    registry.register_results(
        [
            ResearchSearchResult(
                title="Solar report one",
                url=_URL1,
                source_domain="example.com",
                retrieved_at=datetime.now(timezone.utc),
            ),
            ResearchSearchResult(
                title="Solar report two",
                url=_URL2,
                source_domain="example.org",
                retrieved_at=datetime.now(timezone.utc),
            ),
        ]
    )
    registry.register_page_response(_page(_URL1, "Solar report one", _TEXT1))
    registry.register_page_response(_page(_URL2, "Solar report two", _TEXT2))
    response = core.receive_input("Compare the first and second search results.")
    dialogue = core.dialogue_manager.get_session("default")

    assert "comparative research report" in response.lower()
    assert "not independently verified" in response.lower()
    assert _TEXT1 not in dialogue.turns[-1].assistant_text
    assert _TEXT2 not in dialogue.turns[-1].assistant_text


def test_presenter_includes_sources_and_voice_is_concise() -> None:
    settings = _settings()
    registry = _sources()
    sources = (
        SynthesisSource(1, "Solar one", _URL1, True),
        SynthesisSource(2, "Solar two", _URL2, True),
    )
    report = ResearchSynthesisReport(
        provider="mock",
        success=True,
        status="completed",
        combined_summary="Both sources mention output growth.",
        key_findings=(),
        agreements=(),
        contradictions=(),
        source_findings=(),
        sources=sources,
        limitations=("The mock does not infer comparison.",),
    ).to_dict()
    terminal = present_research_synthesis_response(report)
    voice = present_research_synthesis_response(report, voice=True)
    assert "[1] Solar one" in terminal
    assert "[2] Solar two" in terminal
    assert "not independently verified" in terminal
    assert "https://" not in voice
