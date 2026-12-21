from __future__ import annotations

from array import array
from pathlib import Path
from typing import Any

from app.config.settings import Settings
from app.core.jarvis import JarvisCore
from app.voice import (
    AudioDeviceManager,
    MockSpeechRecognizer,
    MockTextToSpeechEngine,
    SpeechRecognitionResult,
    SpeechRecognizer,
    SpeechRecognizerRegistry,
    SpeechProviderError,
    TextToSpeechEngine,
    TextToSpeechRegistry,
    VoiceController,
    VoiceState,
)
from app.voice.local_providers import FasterWhisperRecognizer, Pyttsx3SpeechEngine


class FakeWhisperModel:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    def transcribe(self, audio: Any, **kwargs: Any):
        self.calls.append((audio, kwargs))
        return iter([type("Segment", (), {"text": " recognized speech ", "avg_logprob": -0.1})()]), object()


def _create_cached_model_directory(path: Path) -> Path:
    path.mkdir()
    for filename in ("config.json", "model.bin", "tokenizer.json"):
        (path / filename).write_bytes(b"synthetic model fixture")
    return path


class FakeTtsEngine:
    def __init__(self) -> None:
        self.properties: dict[str, Any] = {}
        self.queued: list[str] = []
        self.stopped = False

    def setProperty(self, name: str, value: Any) -> None:
        self.properties[name] = value

    def getProperty(self, name: str) -> Any:
        if name == "voices":
            return [type("Voice", (), {"id": "en-test", "name": "English Test"})()]
        return self.properties.get(name)

    def say(self, text: str) -> None:
        self.queued.append(text)

    def runAndWait(self) -> None:
        return None

    def stop(self) -> None:
        self.stopped = True



def test_faster_whisper_adapter_satisfies_stt_interface_and_loads_lazily(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    _create_cached_model_directory(model_path)
    model = FakeWhisperModel()
    loaded: list[str] = []

    def factory(path: str) -> FakeWhisperModel:
        loaded.append(path)
        return model

    provider = FasterWhisperRecognizer(model_path=str(model_path), language="en", model_factory=factory)

    assert isinstance(provider, SpeechRecognizer)
    assert loaded == []
    result = provider.recognize_audio(array("h", [1200, -1200, 600]).tobytes())

    assert isinstance(result, SpeechRecognitionResult)
    assert result.is_final is True
    assert result.transcript == "recognized speech"
    assert result.provider == "faster-whisper"
    assert loaded == [str(model_path.resolve())]
    assert model.calls[0][1]["language"] == "en"


def test_faster_whisper_returns_structured_error_for_missing_local_model() -> None:
    provider = FasterWhisperRecognizer(model_path="missing-local-model", model_factory=lambda path: FakeWhisperModel())

    result = provider.recognize_audio(b"\x01\x00")

    assert result.error is not None
    assert isinstance(result.error, SpeechProviderError)
    assert result.error.code == "model_unavailable"
    assert result.error.provider == "faster-whisper"


def test_faster_whisper_status_reports_dependency_model_and_audio(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    _create_cached_model_directory(model_path)
    provider = FasterWhisperRecognizer(
        model_path=str(model_path),
        package_available=True,
        audio_device_check=lambda: True,
    )

    status = provider.get_status()

    assert status["provider"] == "faster-whisper"
    assert status["installed"] is True
    assert status["available"] is True
    assert status["model_available"] is True
    assert status["audio_device_available"] is True
    assert status["configuration_valid"] is True


def test_pyttsx3_adapter_satisfies_tts_interface_and_is_lazy() -> None:
    engine = FakeTtsEngine()
    initialized: list[bool] = []

    def factory() -> FakeTtsEngine:
        initialized.append(True)
        return engine

    provider = Pyttsx3SpeechEngine(
        voice="en-test",
        rate=1.2,
        volume=0.7,
        engine_factory=factory,
        package_available=True,
        audio_device_check=lambda: True,
    )

    assert isinstance(provider, TextToSpeechEngine)
    assert initialized == []
    output = provider.speak("Hello locally")

    assert output.error is None
    assert output.provider == "pyttsx3"
    assert output.text == "Hello locally"
    assert engine.queued == ["Hello locally"]
    assert engine.properties["rate"] == 240
    assert engine.properties["volume"] == 0.7
    assert initialized == [True]


def test_pyttsx3_returns_structured_error_when_package_is_missing() -> None:
    provider = Pyttsx3SpeechEngine(package_available=False)

    output = provider.speak("Hello")

    assert output.error is not None
    assert output.error.code == "dependency_unavailable"
    assert output.error.provider == "pyttsx3"
    assert provider.get_state() == "ERROR"


def test_pyttsx3_status_reports_voice_and_device_configuration() -> None:
    provider = Pyttsx3SpeechEngine(
        voice="en-test",
        package_available=True,
        audio_device_check=lambda: False,
    )

    status = provider.get_status()

    assert status["provider"] == "pyttsx3"
    assert status["installed"] is True
    assert status["available"] is False
    assert status["audio_device_available"] is False
    assert status["configuration_valid"] is True
    assert "pitch_supported" in status["details"]


def test_provider_registries_report_selected_offline_adapters(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("app.voice.local_providers.platform.system", lambda: "Windows")
    model_path = tmp_path / "model"
    _create_cached_model_directory(model_path)
    stt = FasterWhisperRecognizer(model_path=str(model_path), package_available=True, audio_device_check=lambda: True)
    tts = Pyttsx3SpeechEngine(package_available=True, audio_device_check=lambda: True)
    stt_registry = SpeechRecognizerRegistry([stt])
    tts_registry = TextToSpeechRegistry([tts])
    controller = VoiceController(
        JarvisCore(),
        settings=Settings(stt_provider="faster-whisper", tts_provider="pyttsx3", stt_model=str(model_path)),
        recognizer_registry=stt_registry,
        tts_registry=tts_registry,
        audio_manager=AudioDeviceManager(),
    )

    status = controller.get_provider_status()

    assert controller.recognizer is stt
    assert controller.tts is tts
    assert status["stt"]["available"] is True
    assert status["tts"]["available"] is True


def test_controller_keeps_mock_provider_defaults() -> None:
    controller = VoiceController(
        JarvisCore(),
        settings=Settings(),
        recognizer_registry=SpeechRecognizerRegistry([MockSpeechRecognizer(name="mock")]),
        tts_registry=TextToSpeechRegistry([MockTextToSpeechEngine(name="mock")]),
    )

    assert controller.recognizer.name == "mock"
    assert controller.tts.name == "mock"


def test_missing_configured_providers_do_not_prevent_controller_startup() -> None:
    controller = VoiceController(
        JarvisCore(),
        settings=Settings(stt_provider="unknown-stt", tts_provider="unknown-tts"),
    )

    status = controller.get_provider_status()

    assert status["stt"]["available"] is False
    assert status["tts"]["available"] is False
    assert status["stt"]["configuration_valid"] is False
    assert status["tts"]["configuration_valid"] is False


def test_unavailable_configured_output_device_does_not_crash_controller() -> None:
    controller = VoiceController(
        JarvisCore(),
        settings=Settings(output_device="missing-device"),
    )

    status = controller.get_provider_status()

    assert status["device_configuration_valid"] is False
    assert status["device_configuration_error"]


def test_structured_stt_error_reaches_session_and_event() -> None:
    from app.core.event import EventType

    core = JarvisCore()
    events = []
    core.router.register(EventType.RECOGNITION_ERROR, events.append)
    stt = FasterWhisperRecognizer(model_path="missing-model", package_available=True)
    controller = VoiceController(
        core,
        recognizer=stt,
        tts=MockTextToSpeechEngine(),
        settings=Settings(voice_enabled=True),
    )
    session = controller.start_session()

    response = controller.process_audio(array("h", [12000, -12000]).tobytes(), session=session)

    assert "unavailable" in response.lower()
    assert session.current_state == VoiceState.ERROR
    assert events[0].payload["provider_error"]["code"] == "model_unavailable"


def test_structured_tts_error_does_not_leave_session_speaking() -> None:
    from app.core.event import EventType

    events = []
    core = JarvisCore()
    core.process_voice_input = lambda transcript: "response"
    core.router.register(EventType.TTS_ERROR, events.append)
    tts = Pyttsx3SpeechEngine(package_available=False)
    controller = VoiceController(
        core,
        recognizer=MockSpeechRecognizer(),
        tts=tts,
        settings=Settings(voice_enabled=True),
    )
    session = controller.start_session()

    response = controller.process_transcript("hello", session=session)

    assert response == "response"
    assert session.current_state == VoiceState.ERROR
    assert session.speaking_state == "error"
    assert events[0].payload["provider_error"]["code"] == "dependency_unavailable"


def test_core_exposes_selected_provider_status() -> None:
    core = JarvisCore()

    status = core.get_voice_provider_status()

    assert status["configured_stt_provider"] == core.settings.stt_provider
    assert status["configured_tts_provider"] == core.settings.tts_provider
    assert "installed" in status["stt"]
    assert "audio_device_available" in status["tts"]
