from __future__ import annotations

import binascii
import socket
import struct
import zlib

import pytest

from app.config.settings import Settings
from app.vision import (
    ImageAnalysisRequest,
    ImageAnalysisResponse,
    MockVisionProvider,
    UnavailableVisionProvider,
    VisionProvider,
    VisionProviderRegistry,
    create_vision_provider,
    create_vision_provider_registry,
)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    payload = chunk_type + data
    return (
        struct.pack(">I", len(data))
        + payload
        + struct.pack(">I", binascii.crc32(payload) & 0xFFFFFFFF)
    )


def make_png(width: int = 1, height: int = 1) -> bytes:
    scanline = b"\x00" + bytes(width * 4)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 6, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(scanline * height))
        + _png_chunk(b"IEND", b"")
    )


def request(
    image: bytes | None = None,
    *,
    mime_type: str = "image/png",
    instruction: str = "Describe this image.",
) -> ImageAnalysisRequest:
    return ImageAnalysisRequest(
        image_data=make_png() if image is None else image,
        mime_type=mime_type,
        instruction=instruction,
    )


class RecordingVisionProvider(VisionProvider):
    name = "recording"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.invocations = 0

    def _analyze(self, _request: ImageAnalysisRequest) -> ImageAnalysisResponse:
        self.invocations += 1
        return ImageAnalysisResponse(
            provider=self.name,
            success=True,
            available=True,
            status="completed",
        )


def test_vision_provider_interface_and_mock_analysis_are_structured() -> None:
    provider = MockVisionProvider()

    result = provider.analyze(request())

    assert isinstance(provider, VisionProvider)
    assert isinstance(result, ImageAnalysisResponse)
    assert result.success is True
    assert result.available is True
    assert result.status == "completed"
    assert result.provider == "mock"
    assert result.objects == []
    assert result.visible_text is None
    assert "No visual recognition" in result.description
    assert "does not describe image contents" in result.observations[0]
    assert "image_data" not in result.to_dict()
    assert not any(isinstance(value, ImageAnalysisRequest) for value in vars(provider).values())


@pytest.mark.parametrize(
    ("image_data", "mime_type"),
    [
        (b"\xff\xd8\xff" + b"\x00" * 8, "image/jpeg"),
        (b"RIFF" + b"\x04\x00\x00\x00" + b"WEBP", "image/webp"),
    ],
)
def test_mock_accepts_supported_mime_signatures(
    image_data: bytes,
    mime_type: str,
) -> None:
    result = MockVisionProvider().analyze(request(image_data, mime_type=mime_type))

    assert result.success is True
    assert result.status == "completed"


@pytest.mark.parametrize(
    ("image_data", "mime_type", "expected_error"),
    [
        (b"", "image/png", "invalid_image"),
        (b"not an image", "image/png", "invalid_image"),
        (make_png(), "image/gif", "unsupported_mime_type"),
        (make_png(), "image/jpeg", "invalid_image"),
    ],
)
def test_invalid_image_and_mime_are_rejected_before_provider_invocation(
    image_data: bytes,
    mime_type: str,
    expected_error: str,
) -> None:
    provider = RecordingVisionProvider()

    result = provider.analyze(request(image_data, mime_type=mime_type))

    assert result.success is False
    assert result.available is True
    assert result.status == "invalid_request"
    assert result.error is not None
    assert result.error.code == expected_error
    assert provider.invocations == 0


def test_image_size_limit_is_enforced_before_provider_invocation() -> None:
    provider = RecordingVisionProvider(max_image_size_bytes=32)

    result = provider.analyze(request())

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "image_too_large"
    assert provider.invocations == 0


def test_instruction_length_and_context_are_validated_before_invocation() -> None:
    provider = RecordingVisionProvider(max_instruction_length=8)

    too_long = provider.analyze(request(instruction="instruction too long"))
    context_provider = RecordingVisionProvider()
    invalid_context_request = request()
    invalid_context_request.context = ["not", "a", "mapping"]
    invalid_context = context_provider.analyze(invalid_context_request)

    assert too_long.error is not None
    assert too_long.error.code == "instruction_too_long"
    assert invalid_context.error is not None
    assert invalid_context.error.code == "invalid_context"
    assert provider.invocations == 0
    assert context_provider.invocations == 0


def test_mock_provider_can_simulate_unavailable_and_invalid_image_responses() -> None:
    unavailable = MockVisionProvider(simulate_unavailable=True).analyze(request())
    invalid_image = MockVisionProvider(simulate_invalid_image=True).analyze(request())

    assert unavailable.success is False
    assert unavailable.available is False
    assert unavailable.status == "unavailable"
    assert unavailable.error is not None
    assert unavailable.error.code == "provider_unavailable"
    assert invalid_image.success is False
    assert invalid_image.available is True
    assert invalid_image.status == "invalid_image"
    assert invalid_image.error is not None
    assert invalid_image.error.code == "invalid_image"


def test_unavailable_provider_returns_structured_error() -> None:
    provider = UnavailableVisionProvider("remote", "provider_not_installed")

    result = provider.analyze(request())

    assert result.success is False
    assert result.available is False
    assert result.status == "unavailable"
    assert result.error is not None
    assert result.error.code == "provider_not_installed"


def test_vision_registry_rejects_duplicate_and_reports_unknown_provider() -> None:
    provider = MockVisionProvider()
    registry = VisionProviderRegistry([provider])
    assert registry.get("mock") is provider
    assert registry.list_providers() == ["mock"]

    with pytest.raises(ValueError, match="already registered"):
        registry.register(MockVisionProvider())

    unknown = registry.get("not-configured")
    result = unknown.analyze(request())
    assert isinstance(unknown, UnavailableVisionProvider)
    assert result.available is False
    assert result.error is not None
    assert result.error.code == "unsupported_provider"


def test_factory_respects_disabled_setting_and_does_not_fallback() -> None:
    disabled = create_vision_provider(Settings())
    unsupported = create_vision_provider(
        Settings(vision_enabled=True, vision_provider="remote")
    )

    assert isinstance(disabled, UnavailableVisionProvider)
    assert disabled.reason == "vision_disabled"
    assert isinstance(unsupported, UnavailableVisionProvider)
    assert unsupported.reason == "unsupported_provider"
    assert unsupported.analyze(request()).error.code == "unsupported_provider"


def test_factory_selects_configured_mock_and_uses_configured_limits() -> None:
    settings = Settings(
        vision_enabled=True,
        vision_provider="mock",
        vision_max_image_size_bytes=4096,
        vision_max_instruction_length=300,
    )
    registry = create_vision_provider_registry(settings)

    provider = create_vision_provider(settings, registry=registry)

    assert isinstance(provider, MockVisionProvider)
    assert provider.max_image_size_bytes == 4096
    assert provider.max_instruction_length == 300


def test_mock_provider_uses_no_network_and_persists_no_image(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    def forbidden_network(*_args, **_kwargs):
        raise AssertionError("Mock vision must not make network requests.")

    monkeypatch.setattr(socket, "create_connection", forbidden_network)
    provider = MockVisionProvider()
    image_bytes = make_png()

    result = provider.analyze(request(image_bytes))

    assert result.success is True
    assert list(tmp_path.iterdir()) == []
    assert image_bytes not in repr(provider).encode()
    assert not any(image_bytes == value for value in vars(provider).values())
