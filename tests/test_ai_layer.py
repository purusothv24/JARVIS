from __future__ import annotations

import pytest

from app.ai.exceptions import (
    AIError,
    InvalidRequestError,
    ModelNotFoundError,
    ProviderError,
    ProviderUnavailableError,
    TimeoutError as AITimeoutError,
)
from app.ai.models import MessageRole, ModelMessage, ModelRequest, ModelResponse, ToolCall
from app.ai.orchestrator import AIOrchestrator
from app.ai.providers.mock_provider import MockModelProvider
from app.ai.registry import ProviderRegistry


def test_model_message_creation() -> None:
    message = ModelMessage(MessageRole.USER, "hello")
    assert message.role == MessageRole.USER
    assert message.content == "hello"


def test_model_request_validation() -> None:
    request = ModelRequest(messages=[ModelMessage(MessageRole.USER, "hello")], model="mock-model")
    assert request.model == "mock-model"
    assert len(request.messages) == 1


def test_model_response_parsing() -> None:
    response = ModelResponse(content="ok", model="mock-model", provider="mock")
    assert response.content == "ok"
    assert response.provider == "mock"


def test_message_role_validation() -> None:
    assert MessageRole.USER.value == "USER"
    assert MessageRole.SYSTEM.value == "SYSTEM"


def test_provider_registration_and_retrieval() -> None:
    registry = ProviderRegistry()
    provider = MockModelProvider(name="mock")
    registry.register(provider)
    assert registry.get("mock") is provider
    assert "mock" in registry.list_providers()


def test_unknown_provider_handling() -> None:
    registry = ProviderRegistry()
    with pytest.raises(ModelNotFoundError):
        registry.get("missing")


def test_mock_provider_behavior() -> None:
    provider = MockModelProvider(name="mock")
    request = ModelRequest(messages=[ModelMessage(MessageRole.USER, "Hello Jarvis")], model="mock-model")
    response = provider.generate(request)
    assert "JARVIS mock response" in response.content


def test_orchestrator_provider_interaction() -> None:
    orchestrator = AIOrchestrator(provider=MockModelProvider(name="mock"), default_model="mock-model")
    request = ModelRequest(messages=[ModelMessage(MessageRole.USER, "Hello Jarvis")], model="mock-model")
    response = orchestrator.generate(request)
    assert response.provider == "mock"
    assert "JARVIS mock response" in response.content


def test_timeout_handling() -> None:
    import time

    class SlowProvider(MockModelProvider):
        def generate(self, request: ModelRequest):
            time.sleep(0.3)
            return ModelResponse(content="late", model=request.model, provider=self.name)

    orchestrator = AIOrchestrator(provider=SlowProvider(name="slow"), default_model="mock-model")
    with pytest.raises(AITimeoutError):
        orchestrator.generate(ModelRequest(messages=[ModelMessage(MessageRole.USER, "hi")], model="mock-model", timeout=0.05))


def test_provider_errors_are_normalized() -> None:
    class FailingProvider(MockModelProvider):
        def generate(self, request: ModelRequest):
            raise RuntimeError("duck")

    orchestrator = AIOrchestrator(provider=FailingProvider(name="fail"), default_model="mock-model")
    with pytest.raises(ProviderError):
        orchestrator.generate(ModelRequest(messages=[ModelMessage(MessageRole.USER, "hi")], model="mock-model"))


def test_retry_behavior() -> None:
    attempts = {"count": 0}

    class FlakyProvider(MockModelProvider):
        def generate(self, request: ModelRequest):
            attempts["count"] += 1
            if attempts["count"] < 2:
                raise ProviderUnavailableError("temporary")
            return ModelResponse(content="Recovered", model=request.model, provider=self.name)

    orchestrator = AIOrchestrator(
        provider=FlakyProvider(name="flaky"),
        default_model="mock-model",
        retry_policy={"max_retries": 3, "retryable_exceptions": (ProviderUnavailableError,)},
    )
    response = orchestrator.generate(ModelRequest(messages=[ModelMessage(MessageRole.USER, "hello")], model="mock-model"))
    assert response.content == "Recovered"
    assert attempts["count"] == 2


def test_non_retryable_errors() -> None:
    class InvalidProvider(MockModelProvider):
        def generate(self, request: ModelRequest):
            raise InvalidRequestError("bad request")

    orchestrator = AIOrchestrator(provider=InvalidProvider(name="bad"), default_model="mock-model")
    with pytest.raises(InvalidRequestError):
        orchestrator.generate(ModelRequest(messages=[ModelMessage(MessageRole.USER, "hi")], model="mock-model"))


def test_configuration_loading() -> None:
    from app.config.settings import Settings

    settings = Settings(
        ai_provider="mock",
        ai_model="mock-model",
        ai_temperature=0.3,
        ai_max_tokens=256,
        ai_timeout=4.0,
    )
    assert settings.ai_provider == "mock"
    assert settings.ai_model == "mock-model"
    assert settings.ai_timeout == 4.0


def test_tool_call_representation() -> None:
    call = ToolCall(name="search_web", arguments={"query": "weather"}, call_id="tool-1")
    assert call.name == "search_web"
    assert call.arguments["query"] == "weather"


def test_async_provider_behavior() -> None:
    import asyncio

    loops = []
    pending_tasks = []

    class TrackingProvider(MockModelProvider):
        async def generate_async(self, request: ModelRequest) -> ModelResponse:
            loop = asyncio.get_running_loop()
            loops.append(loop)
            response = await super().generate_async(request)
            pending_tasks.append(
                [
                    task
                    for task in asyncio.all_tasks(loop)
                    if task is not asyncio.current_task() and not task.done()
                ]
            )
            return response

    orchestrator = AIOrchestrator(
        provider=TrackingProvider(name="mock"),
        default_model="mock-model",
    )
    request = ModelRequest(messages=[ModelMessage(MessageRole.USER, "hello")], model="mock-model")

    async def run() -> str:
        response = await orchestrator.generate_async(request)
        return response.content

    assert "JARVIS mock response" in asyncio.run(run())
    assert len(loops) == 1
    assert loops[0].is_closed()
    assert pending_tasks == [[]]


def test_async_provider_cancellation_cleans_up_pending_task() -> None:
    import asyncio

    loops = []
    cleanup_events = []

    class CancellableProvider(MockModelProvider):
        def __init__(self, started: asyncio.Event) -> None:
            super().__init__(name="cancellable")
            self.started = started

        async def generate_async(self, _request: ModelRequest) -> ModelResponse:
            self.validate_request(_request)
            loop = asyncio.get_running_loop()
            loops.append(loop)
            cleaned_up = asyncio.Event()
            cleanup_events.append(cleaned_up)

            async def wait_for_release() -> ModelResponse:
                self.started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cleaned_up.set()
                raise AssertionError("Cancelled provider task unexpectedly resumed.")

            pending_provider_task = asyncio.create_task(wait_for_release())
            return await pending_provider_task

    request = ModelRequest(
        messages=[ModelMessage(MessageRole.USER, "hello")],
        model="mock-model",
    )

    async def run() -> None:
        started = asyncio.Event()
        orchestrator = AIOrchestrator(
            provider=CancellableProvider(started),
            default_model="mock-model",
        )
        caller = asyncio.create_task(orchestrator.generate_async(request))
        await started.wait()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert cleanup_events[0].is_set()
        assert not [
            task
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and not task.done()
        ]

    asyncio.run(run())
    assert len(loops) == 1
    assert loops[0].is_closed()
