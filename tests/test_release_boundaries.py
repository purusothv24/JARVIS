"""Independent offline checks for areas omitted from the review export."""
import json
from types import SimpleNamespace

import pytest

from app.ai.models import ModelMessage, ModelRequest, MessageRole
from app.ai.orchestrator import AIOrchestrator, ProviderUnavailableError
from app.ai.providers.factory import create_provider
from app.ai.privacy import is_private_request
from app.computer.browser_navigation import validate_browser_url
from app.research.brave import BraveSearchProvider, ResearchProviderError
from app.research.planning import parse_research_fetch_page_request, parse_research_search_request
from app.voice.core import AudioStreamManager, AudioStreamState


def request(text, **metadata):
    return ModelRequest([ModelMessage(MessageRole.USER, text)], model="mock", metadata=metadata)


def test_provider_factory_round_trip():
    provider = create_provider("mock")
    result = provider.generate(request("Hello"))
    assert result.provider == "mock" and result.content.strip()


@pytest.mark.parametrize("text", ["keep this offline", "private document", "test@example.invalid"])
def test_private_messages_stay_local(text):
    assert is_private_request(request(text))


def test_hybrid_blocks_explicit_cloud_for_private_request():
    router = SimpleNamespace(settings=SimpleNamespace(
        ai_operating_mode="hybrid", ai_private_requests_local_only=True),
        _offline_provider_name="ollama")
    with pytest.raises(ProviderUnavailableError):
        AIOrchestrator._route_provider(router, request("Hello", local_only=True),
                                       SimpleNamespace(name="gemini"))


@pytest.mark.parametrize("objective, expected", [("explain gravity", False), ("my bank account", True)])
def test_reasoning_scans_the_objective(objective, expected):
    payload = json.dumps(dict(objective=objective, allowed_capabilities=["screenshot"]))
    assert is_private_request(request(payload, purpose="analysis_only_reasoning")) is expected


@pytest.mark.parametrize("url", ["http://example.org", "https://127.0.0.1/",
                                 "https://[::1]/", "https://example.org/%0a"])
def test_navigation_rejects_unsafe_destinations(url):
    with pytest.raises(ValueError):
        validate_browser_url(url)


@pytest.mark.parametrize("item", [None, {}, {"title": "x", "url": "missing-host"}])
def test_malformed_brave_results(item):
    with pytest.raises(ResearchProviderError):
        BraveSearchProvider._parse_result(item)


def test_research_result_count():
    assert parse_research_search_request("find three sources about stars").max_results == 3


def test_page_fetch_strips_sentence_punctuation():
    result = parse_research_fetch_page_request("read page https://example.org/stars.")
    assert result.url == "https://example.org/stars"


def test_stream_clears_audio_even_on_device_failure():
    def fail():
        raise OSError("simulated failure")
    stream = AudioStreamManager(SimpleNamespace(start=lambda: None, stop=fail,
                                                read_chunk=lambda timeout: b"sample"))
    stream.start_stream()
    assert stream.read_chunk() == stream.get_buffer() == b"sample"
    with pytest.raises(OSError):
        stream.stop_stream()
    assert stream.get_buffer() == b""
    assert stream.stream_state == AudioStreamState.STOPPED
