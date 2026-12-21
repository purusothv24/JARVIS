from __future__ import annotations

import threading
import sys
import time
from types import ModuleType, SimpleNamespace

import pytest

from app.config.settings import Settings
from app.core.event import EventType
from app.core.jarvis import JarvisCore
from app.voice import (
    AudioStreamManager,
    MockAudioInput,
    MockWakeWordDetector,
    OpenWakeWordDetector,
    VoiceController,
    VoiceState,
    WakeWordRegistry,
    WakeWordState,
)
from app.voice.core import SpeechRecognitionResult, VoiceSession
from app.voice.providers import MockSpeechRecognizer, MockTextToSpeechEngine
from app.voice.wake_word_providers import resample_pcm16


def make_controller(
    *,
    detector: MockWakeWordDetector | None = None,
    settings: Settings | None = None,
) -> VoiceController:
    return VoiceController(
        JarvisCore(),
        enabled=True,
        wake_word_detector=detector or MockWakeWordDetector(),
        settings=settings or Settings(voice_enabled=True, wake_word_enabled=True),
        audio_stream=AudioStreamManager(MockAudioInput()),
    )


def test_wake_word_interface_has_lifecycle_and_status() -> None:
    detector = MockWakeWordDetector("Hey JARVIS")

    assert detector.get_status()["available"] is True
    detector.start()
    assert detector.is_listening is True
    detector.stop()
    assert detector.is_listening is False


def test_wake_configuration_loads_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICE_ENABLED", "true")
    monkeypatch.setenv("WAKE_WORD_ENABLED", "true")
    monkeypatch.setenv("WAKE_WORD", "Hello JARVIS")
    monkeypatch.setenv("WAKE_WORD_PROVIDER", "openwakeword")
    monkeypatch.setenv("WAKE_WORD_MODEL", "models/hello.onnx")
    monkeypatch.setenv("WAKE_WORD_ASSET_DIR", "models/openwakeword-assets")
    monkeypatch.setenv("WAKE_WORD_THRESHOLD", "0.72")
    monkeypatch.setenv("WAKE_WORD_TIMEOUT", "90")
    monkeypatch.setenv("WAKE_WORD_COOLDOWN", "2.5")

    settings = Settings.from_env()

    assert settings.wake_word_enabled is True
    assert settings.wake_word == "Hello JARVIS"
    assert settings.wake_word_provider == "openwakeword"
    assert settings.wake_word_model == "models/hello.onnx"
    assert settings.wake_word_asset_dir == "models/openwakeword-assets"
    assert settings.wake_word_threshold == 0.72
    assert settings.wake_word_timeout == 90.0
    assert settings.wake_word_cooldown == 2.5


def test_mock_detector_normalizes_phrase_case_punctuation_and_whitespace() -> None:
    detector = MockWakeWordDetector("Hey JARVIS")

    assert detector.detect_transcript("  hey,   jarvis!!! open the lights ") is True
    assert detector.detect_transcript("HEY JARVIS") is True
    assert detector.detect_transcript("Hey there, JARVIS") is False
    assert detector.detect_transcript("Hey JARVISINE") is False


def test_mock_detector_respects_sensitivity_threshold() -> None:
    detector = MockWakeWordDetector("Jarvis", scores=[0.4, 0.9], threshold=0.75)
    detector.start()

    assert detector.detect_audio(b"first") is False
    assert detector.detect_audio(b"second") is True


def test_wake_word_disabled_does_not_open_microphone() -> None:
    microphone = MockAudioInput()
    controller = VoiceController(
        JarvisCore(),
        enabled=True,
        wake_word_detector=MockWakeWordDetector(),
        settings=Settings(voice_enabled=True, wake_word_enabled=False),
        audio_stream=AudioStreamManager(microphone),
    )

    state = controller.start_wake_word()

    assert state == WakeWordState.STOPPED
    assert microphone.started is False
    assert controller.get_wake_word_status()["enabled"] is False


def test_wake_listening_requires_voice_capture_opt_in() -> None:
    microphone = MockAudioInput()
    controller = VoiceController(
        JarvisCore(),
        enabled=False,
        wake_word_detector=MockWakeWordDetector(),
        settings=Settings(voice_enabled=False, wake_word_enabled=True),
        audio_stream=AudioStreamManager(microphone),
    )

    state = controller.start_wake_word()

    assert state == WakeWordState.STOPPED
    assert microphone.started is False


def test_explicit_controller_override_cannot_bypass_voice_opt_in() -> None:
    microphone = MockAudioInput()
    controller = VoiceController(
        JarvisCore(),
        enabled=True,
        wake_word_detector=MockWakeWordDetector(),
        settings=Settings(voice_enabled=False, wake_word_enabled=True),
        audio_stream=AudioStreamManager(microphone),
    )

    assert controller.start_wake_word() == WakeWordState.STOPPED
    assert microphone.started is False


def test_invalid_wake_settings_report_error_without_opening_microphone() -> None:
    microphone = MockAudioInput()
    controller = VoiceController(
        JarvisCore(),
        enabled=True,
        wake_word_detector=MockWakeWordDetector(threshold=1.5),
        settings=Settings(voice_enabled=True, wake_word_enabled=True, wake_word_threshold=1.5),
        audio_stream=AudioStreamManager(microphone),
    )

    state = controller.start_wake_word()

    assert state == WakeWordState.ERROR
    assert controller.get_wake_word_status()["error"]["code"] == "invalid_configuration"
    assert microphone.started is False


def test_wake_word_provider_registry_selects_configured_detector() -> None:
    detector = MockWakeWordDetector("Hey JARVIS")
    registry = WakeWordRegistry([detector])
    controller = VoiceController(
        JarvisCore(),
        settings=Settings(voice_enabled=True, wake_word_enabled=True, wake_word_provider="mock"),
        wake_word_registry=registry,
        audio_stream=AudioStreamManager(MockAudioInput()),
    )

    assert controller.wake_word_detector is detector


def test_wake_registry_selects_configured_openwakeword_provider(tmp_path) -> None:
    detector = OpenWakeWordDetector(model_path=str(tmp_path / "hey_jarvis.onnx"), package_available=True)
    registry = WakeWordRegistry([detector])
    controller = VoiceController(
        JarvisCore(),
        settings=Settings(
            voice_enabled=True,
            wake_word_enabled=True,
            wake_word_provider="openwakeword",
            wake_word_model=str(tmp_path / "hey_jarvis.onnx"),
        ),
        wake_word_registry=registry,
        audio_stream=AudioStreamManager(MockAudioInput()),
    )

    assert controller.wake_word_detector is detector
    assert controller.get_wake_word_status()["selected_provider"] == "openwakeword"


def test_controller_wake_status_contains_provider_device_and_lifecycle() -> None:
    controller = make_controller()

    status = controller.get_wake_word_status()

    controller.audio_stream.input.push_audio(b"wake-frame")
    assert status["provider"] == "mock"
    assert status["enabled"] is True
    assert status["state"] == "IDLE"
    assert "package_available" in status
    assert "model_available" in status
    assert "microphone_available" in status
    assert "configuration_valid" in status


def test_openwakeword_detector_requires_local_model_without_downloading(tmp_path) -> None:
    detector = OpenWakeWordDetector(model_path=str(tmp_path / "missing.onnx"), package_available=True)

    result = detector.detect_audio_result(b"\x00\x00")
    status = detector.get_status()

    assert result.detected is False
    assert result.error is not None
    assert result.error.code == "model_unavailable"
    assert status["model_available"] is False
    assert detector.model is None


def test_unavailable_openwakeword_package_is_structured_error() -> None:
    detector = OpenWakeWordDetector(model_path="model.onnx", package_available=False)

    result = detector.detect_audio_result(b"\x00\x00")

    assert result.error is not None
    assert result.error.code == "dependency_unavailable"


def test_openwakeword_adapter_uses_fake_model_and_threshold(tmp_path) -> None:
    model_path = tmp_path / "hey_jarvis.onnx"
    model_path.write_bytes(b"fake model")

    class FakeModel:
        def __init__(self) -> None:
            self.predictions = [{"hey_jarvis": 0.91}]

        def predict(self, pcm):
            return self.predictions.pop(0)

        def reset(self) -> None:
            return None

    model = FakeModel()
    detector = OpenWakeWordDetector(
        wake_phrase="Hey JARVIS",
        model_path=str(model_path),
        threshold=0.8,
        package_available=True,
        model_factory=lambda path: model,
    )
    detector.start()
    result = detector.detect_audio_result(b"\x01\x00" * 1280)

    assert result.detected is True
    assert result.confidence == pytest.approx(0.91)
    assert result.provider == "openwakeword"


def test_openwakeword_buffers_mic_chunks_to_engine_frame_size(tmp_path) -> None:
    model_path = tmp_path / "hey_jarvis.onnx"
    model_path.write_bytes(b"fake model")

    class FakeModel:
        def __init__(self) -> None:
            self.frame_lengths = []

        def predict(self, pcm):
            self.frame_lengths.append(len(pcm))
            return {"wake": 0.9}

    model = FakeModel()
    detector = OpenWakeWordDetector(
        model_path=str(model_path),
        package_available=True,
        model_factory=lambda path: model,
    )
    first = detector.detect_audio_result(b"\x01\x00" * 512)
    second = detector.detect_audio_result(b"\x01\x00" * 768)

    assert first.detected is False
    assert second.detected is True
    assert model.frame_lengths == [1280]


def test_native_rate_wake_audio_is_resampled_to_openwakeword_format() -> None:
    import numpy

    source = numpy.full(1440, 12000, dtype=numpy.int16).tobytes()
    resampled = resample_pcm16(source, 48000, 16000)

    samples = numpy.frombuffer(resampled, dtype=numpy.int16)
    assert samples.size == 480
    assert numpy.all(samples == 12000)


def test_wake_capture_resamples_native_microphone_chunks_before_detection() -> None:
    class CaptureDetector(MockWakeWordDetector):
        def __init__(self) -> None:
            super().__init__(detections=[True])
            self.received_audio = []

        def detect_audio_result(self, audio: bytes):
            self.received_audio.append(audio)
            return super().detect_audio_result(audio)

    microphone = MockAudioInput()
    microphone.capture_sample_rate = 48000
    microphone.push_audio(b"\x10\x00" * 1440)
    detector = CaptureDetector()
    detector.name = "openwakeword"
    controller = make_controller(
        detector=detector,
        settings=Settings(
            voice_enabled=True,
            wake_word_enabled=True,
            wake_word_timeout=0.1,
            wake_word_cooldown=0.0,
        ),
    )
    controller.audio_stream = AudioStreamManager(microphone)

    def finish_conversation(**_kwargs):
        controller.stop_wake_word()
        return VoiceSession(session_id="wake-resampled")

    controller.run_conversation = finish_conversation

    assert controller.start_wake_word() == WakeWordState.STOPPED
    assert detector.received_audio
    assert len(detector.received_audio[0]) == 480 * 2
    assert microphone.closed is True


def test_audio_input_counts_overflowed_microphone_chunks() -> None:
    microphone = MockAudioInput()
    microphone.start()

    for index in range(33):
        microphone.push_audio(str(index).encode())

    assert microphone.dropped_chunks == 1
    microphone.stop()


@pytest.mark.parametrize("drop", [False, True])
def test_wake_check_uses_mock_audio_and_reports_five_attempts(monkeypatch, drop) -> None:
    import numpy

    from app.config.settings import Settings
    from app.voice.core import AudioDeviceInfo, WakeWordDetectionResult
    from app.voice.diagnostics import run_wake_check

    class Clock:
        value = 0.0

        def now(self) -> float:
            self.value += 0.01
            return self.value

        def sleep(self, seconds: float) -> None:
            self.value += seconds

    resets = []

    class FakeInput(MockAudioInput):
        def __init__(self, **kwargs) -> None:
            super().__init__(**kwargs)
            self.capture_sample_rate = 48000

        def read_chunk(self, timeout: float = 0.0) -> bytes:
            if drop and not self.dropped_chunks:
                self.dropped_chunks += 1
            return numpy.full(1440, 2000, dtype=numpy.int16).tobytes()

    class FakeDetector:
        name = "openwakeword"
        threshold = 0.5

        def __init__(self, **kwargs) -> None:
            self.threshold = kwargs["threshold"]

        def get_status(self):
            return {"available": True}

        def start(self):
            return None

        def reset_state(self):
            resets.append(True)

        def detect_audio_result(self, _audio):
            return WakeWordDetectionResult(
                True, confidence=0.7, provider="openwakeword"
            )

        def stop(self):
            return None

    class FakeDeviceManager:
        def list_input_devices(self):
            return [
                AudioDeviceInfo(
                    device_id="default",
                    name="Mock Microphone",
                    kind="input",
                    is_default=True,
                )
            ]

    from app.voice import diagnostics

    monkeypatch.setattr(diagnostics, "SoundDeviceAudioDeviceManager", FakeDeviceManager)
    output = []
    clock = Clock()
    settings = Settings(
        voice_enabled=True,
        wake_word_enabled=True,
        wake_word_provider="openwakeword",
        wake_word_model="hey_jarvis",
    )

    result = run_wake_check(
        settings,
        output=output.append,
        sleep=clock.sleep,
        monotonic=clock.now,
        input_factory=FakeInput,
        detector_factory=FakeDetector,
        background_seconds=0.05,
        attempt_seconds=0.05,
    )

    assert result == 0
    assert len(resets) == 6 + int(drop)
    if drop:
        assert any("Repeat the check" in line for line in output)
    assert sum(line.startswith("Attempt ") for line in output) == 10
    assert sum("| detected |" in line for line in output) == 5
    assert any("Dropped microphone chunks:" in line for line in output)
    assert any("in memory only" in line for line in output)


def test_openwakeword_status_requires_local_feature_assets(tmp_path) -> None:
    model_path = tmp_path / "hey_jarvis.onnx"
    model_path.write_bytes(b"fake model")
    detector = OpenWakeWordDetector(
        model_path=str(model_path),
        package_available=True,
        audio_device_check=lambda: True,
    )

    status = detector.get_status()

    assert status["available"] is False
    assert status["model_available"] is False
    assert status["details"]["feature_assets_available"] is False


def test_packaged_hey_jarvis_model_uses_local_onnx_assets_without_downloading(
    tmp_path, monkeypatch
) -> None:
    package_dir = tmp_path / "openwakeword"
    model_dir = package_dir / "resources" / "models"
    model_dir.mkdir(parents=True)
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    (model_dir / "hey_jarvis_v0.1.onnx").write_bytes(b"model")
    (model_dir / "melspectrogram.onnx").write_bytes(b"mel")
    (model_dir / "embedding_model.onnx").write_bytes(b"embedding")
    monkeypatch.setattr(
        "importlib.util.find_spec",
        lambda name: SimpleNamespace(origin=str(package_dir / "__init__.py"))
        if name == "openwakeword"
        else None,
    )
    arguments = {}
    model_module = ModuleType("openwakeword.model")

    def fake_model(**kwargs):
        arguments.update(kwargs)
        return object()

    model_module.Model = fake_model
    monkeypatch.setitem(sys.modules, "openwakeword.model", model_module)

    detector = OpenWakeWordDetector(
        model_path="hey_jarvis",
        package_available=True,
        audio_device_check=lambda: True,
    )
    detector.start()

    assert arguments["wakeword_models"] == ["hey_jarvis"]
    assert arguments["inference_framework"] == "onnx"
    assert arguments["melspec_model_path"] == str(model_dir / "melspectrogram.onnx")
    assert arguments["embedding_model_path"] == str(model_dir / "embedding_model.onnx")
    assert detector.get_status()["available"] is True


def test_duplicate_wake_activation_is_blocked_by_cooldown() -> None:
    detector = MockWakeWordDetector("Jarvis", detections=[True, True])
    controller = make_controller(detector=detector, settings=Settings(voice_enabled=True, wake_word_enabled=True, wake_word_cooldown=10.0))
    controller._wake_state = WakeWordState.WAKE_LISTENING
    detector.start()

    first = controller.handle_wake_word(b"event-one")
    second = controller.handle_wake_word(b"event-one")

    assert first is not None
    assert second is None


def test_wake_detector_timeout_returns_stopped_and_releases_microphone() -> None:
    microphone = MockAudioInput()
    controller = make_controller(
        detector=MockWakeWordDetector(detections=[]),
        settings=Settings(voice_enabled=True, wake_word_enabled=True, wake_word_timeout=0.03),
    )
    controller.audio_stream = AudioStreamManager(microphone)

    state = controller.start_wake_word()

    assert state == WakeWordState.STOPPED
    assert microphone.closed is True
    assert controller.get_wake_word_status()["state"] == "STOPPED"


def test_wake_loop_can_be_cancelled_and_stops_detector() -> None:
    detector = MockWakeWordDetector(detections=[])
    microphone = MockAudioInput()
    controller = make_controller(
        detector=detector,
        settings=Settings(voice_enabled=True, wake_word_enabled=True, wake_word_timeout=30.0),
    )
    controller.audio_stream = AudioStreamManager(microphone)
    completed = threading.Event()

    worker = threading.Thread(target=lambda: (controller.start_wake_word(), completed.set()))
    worker.start()
    assert controller.wait_until_wake_listening(timeout=1.0)
    assert controller.stop_wake_word() is True
    worker.join(timeout=1.0)

    assert completed.is_set()
    assert detector.is_listening is False
    assert microphone.closed is True
    assert controller.get_wake_word_status()["state"] == "STOPPED"


def test_wake_detection_enters_existing_voice_conversation_and_returns_to_wake_loop() -> None:
    detector = MockWakeWordDetector(detections=[True, False])
    controller = make_controller(
        detector=detector,
        settings=Settings(voice_enabled=True, wake_word_enabled=True, wake_word_timeout=0.1, wake_word_cooldown=0.02),
    )
    controller.audio_stream.input.push_audio(b"wake-frame")
    conversation_options = []

    def run_conversation(**kwargs):
        conversation_options.append(kwargs)
        return type("Session", (), {"current_state": VoiceState.IDLE, "session_id": "voice-1", "termination_reason": "conversation_timeout"})()

    controller.run_conversation = run_conversation

    state = controller.start_wake_word()

    assert state == WakeWordState.STOPPED
    assert conversation_options == [
        {"initial_greeting": "Yes, sir?", "require_wake_word": False}
    ]
    assert controller.get_wake_word_status()["last_voice_session_id"] == "voice-1"
    assert controller.get_wake_word_status()["activation_count"] == 1
    assert controller.get_wake_word_status()["last_activation_latency_seconds"] is not None


def test_acknowledgement_is_played_before_microphone_capture_reopens() -> None:
    microphone = MockAudioInput()
    observed_capture_states = []

    class CaptureCheckingTts(MockTextToSpeechEngine):
        def speak(self, text):
            observed_capture_states.append(microphone.started)
            return super().speak(text)

    controller = make_controller(
        settings=Settings(
            voice_enabled=True,
            wake_word_enabled=True,
            voice_mode="wake-word",
            voice_conversation_timeout=0.02,
            vad_neural_enabled=False,
        )
    )
    controller.audio_stream = AudioStreamManager(microphone)
    controller.tts = CaptureCheckingTts()

    session = controller.run_conversation(
        initial_greeting="Yes, sir?",
        require_wake_word=False,
    )

    assert observed_capture_states == [False]
    assert session.termination_reason == "conversation_timeout"
    assert microphone.closed is True


def test_wake_conversation_reuses_stream_but_mutes_capture_during_acknowledgement() -> None:
    microphone = MockAudioInput()
    microphone.push_audio(b"wake-frame")
    detector = MockWakeWordDetector(detections=[True])
    controller = make_controller(
        detector=detector,
        settings=Settings(
            voice_enabled=True,
            wake_word_enabled=True,
            voice_mode="wake-word",
            wake_word_timeout=0.05,
            voice_conversation_timeout=0.01,
            vad_neural_enabled=False,
        ),
    )
    controller.audio_stream = AudioStreamManager(microphone)
    observed_capture_states = []

    class CaptureCheckingTts(MockTextToSpeechEngine):
        def speak(self, text):
            observed_capture_states.append(
                (microphone.started, microphone.capture_enabled)
            )
            return super().speak(text)

    controller.tts = CaptureCheckingTts()

    assert controller.start_wake_word() == WakeWordState.STOPPED

    assert observed_capture_states == [(True, False)]
    assert microphone.closed is True


def test_identical_audio_can_activate_a_later_wake_cycle_after_cooldown() -> None:
    class CountingInput(MockAudioInput):
        def __init__(self) -> None:
            super().__init__()
            self.open_count = 0

        def start(self, audio_input=None, callback=None):
            if audio_input is not None:
                self.open_count += 1
            super().start(audio_input, callback)

    microphone = CountingInput()
    microphone.push_audio(b"same-wake-frame")
    detector = MockWakeWordDetector(detections=[True, True])
    controller = make_controller(
        detector=detector,
        settings=Settings(
            voice_enabled=True,
            wake_word_enabled=True,
            wake_word_timeout=0.0,
            wake_word_cooldown=0.0,
        ),
    )
    controller.audio_stream = AudioStreamManager(microphone)
    conversation_count = []
    second_attempt_thread = []

    def run_conversation(**_kwargs):
        conversation_count.append(True)
        if len(conversation_count) == 1:
            def push_after_standby_is_ready():
                assert controller.wait_until_wake_listening(timeout=1.0)
                microphone.push_audio(b"same-wake-frame")

            second_attempt_thread.append(
                threading.Thread(target=push_after_standby_is_ready)
            )
            second_attempt_thread[0].start()
        if len(conversation_count) == 2:
            controller.stop_wake_word()
        return type(
            "Session",
            (),
            {
                "current_state": VoiceState.IDLE,
                "session_id": f"voice-{len(conversation_count)}",
                "termination_reason": "conversation_timeout",
            },
        )()

    controller.run_conversation = run_conversation

    assert controller.start_wake_word() == WakeWordState.STOPPED
    second_attempt_thread[0].join(timeout=1.0)
    assert len(conversation_count) == 2
    assert controller.get_wake_word_status()["activation_count"] == 2
    assert microphone.open_count == 1


def test_standby_does_not_transcribe_or_call_conversation_ai() -> None:
    microphone = MockAudioInput()
    detector = MockWakeWordDetector(detections=[])
    controller = make_controller(
        detector=detector,
        settings=Settings(
            voice_enabled=True,
            wake_word_enabled=True,
            wake_word_timeout=0.0,
        ),
    )
    recognition_calls = []
    ai_calls = []
    controller.recognizer.recognize_audio = lambda *args, **kwargs: recognition_calls.append(args)
    controller.core.process_voice_input = lambda *args, **kwargs: ai_calls.append(args)
    controller.audio_stream = AudioStreamManager(microphone)
    worker = threading.Thread(target=controller.start_wake_word)
    worker.start()
    assert controller.wait_until_wake_listening(timeout=1.0)
    assert controller.stop_wake_word() is True
    worker.join(timeout=1.0)

    assert worker.is_alive() is False
    assert recognition_calls == []
    assert ai_calls == []
    assert microphone.closed is True


def test_pause_and_resume_in_wake_standby_disables_then_reopens_microphone() -> None:
    microphone = MockAudioInput()
    controller = make_controller(
        detector=MockWakeWordDetector(detections=[]),
        settings=Settings(voice_enabled=True, wake_word_enabled=True),
    )
    controller.audio_stream = AudioStreamManager(microphone)
    worker = threading.Thread(target=controller.start_wake_word)
    worker.start()
    assert controller.wait_until_wake_listening(timeout=1.0)
    assert controller.pause_listening() is True
    assert controller._paused_event.wait(timeout=1.0)
    assert controller.get_wake_word_status()["state"] == "PAUSED"
    assert microphone.closed is True

    assert controller.resume_listening() is True
    assert controller.wait_until_wake_listening(timeout=1.0)
    assert microphone.started is True
    assert controller.stop_wake_word() is True
    worker.join(timeout=1.0)
    assert worker.is_alive() is False


def test_wake_conversation_accepts_follow_up_turns_without_another_wake_phrase() -> None:
    class SequenceRecognizer(MockSpeechRecognizer):
        def __init__(self) -> None:
            super().__init__()
            self.transcripts = ["first question", "follow-up question"]
            self.calls = 0

        def recognize_audio(self, audio, *, timeout=None):
            self.calls += 1
            return self.recognize_once(self.transcripts.pop(0), timeout=timeout)

    class SequenceVad:
        silence_timeout = 0.01

        def __init__(self) -> None:
            self.frames = iter(("start", "end", "start", "end"))
            self.current = b""
            self.last_activity_monotonic = time.monotonic()

        def process_audio_frame(self, audio, *, sample_rate):
            self.current = audio
            self.last_activity_monotonic = time.monotonic()
            return next(self.frames)

        def take_pre_roll(self):
            return [self.current]

        def reset(self):
            return None

    class RecordingTts(MockTextToSpeechEngine):
        def __init__(self) -> None:
            super().__init__()
            self.outputs = []

        def speak(self, text):
            self.outputs.append(text)
            return super().speak(text)

    microphone = MockAudioInput()
    for frame in (b"\x01\x00" * 32, b"\x00\x00" * 32):
        microphone.push_audio(frame)
    detector = MockWakeWordDetector(detections=[True])
    controller = make_controller(
        detector=detector,
        settings=Settings(
            voice_enabled=True,
            wake_word_enabled=True,
            voice_mode="wake-word",
            voice_conversation_timeout=0.5,
            voice_max_session_duration=2.0,
        ),
    )
    controller.audio_stream = AudioStreamManager(microphone)
    controller.recognizer = SequenceRecognizer()
    controller.tts = RecordingTts()
    controller.activity_detector = SequenceVad()
    requests = []
    first_turn_processed = threading.Event()

    def process_voice_input(text):
        requests.append(text)
        first_turn_processed.set()
        return "Answer."

    controller.core.process_voice_input = process_voice_input

    def deliver_follow_up() -> None:
        assert first_turn_processed.wait(timeout=1.0)
        assert controller.wait_until_listening(timeout=1.0)
        microphone.push_audio(b"\x01\x00" * 32)
        microphone.push_audio(b"\x00\x00" * 32)

    follow_up_thread = threading.Thread(target=deliver_follow_up)
    follow_up_thread.start()

    session = controller.run_conversation(
        initial_greeting="Yes, sir?",
        require_wake_word=False,
    )
    follow_up_thread.join(timeout=1.0)

    assert requests == ["first question", "follow-up question"]
    assert controller.recognizer.calls == 2
    assert detector.detections == [True]
    assert controller.tts.outputs[0] == "Yes, sir?"
    assert controller.tts.outputs.count("Answer.") == 2
    assert session.termination_reason == "conversation_timeout"


@pytest.mark.parametrize(
    "command",
    [
        "That's all",
        "That’s all.",
        "That is all!",
        "That's it",
        "That is it.",
        "Go to sleep",
        "You can sleep now.",
        "Stand by",
        "Stop listening!",
        "Goodbye Jarvis.",
        "Bye JARVIS",
        "Nothing else.",
    ],
)
def test_wake_voice_session_sleep_commands_return_to_standby(command: str) -> None:
    controller = make_controller(
        settings=Settings(
            voice_enabled=True,
            wake_word_enabled=True,
            voice_mode="wake-word",
        )
    )
    session = VoiceSession(session_id="wake-command")

    assert controller._handle_voice_control(command, session) == "Standing by."
    assert session.termination_reason == "return_to_standby"


def test_standalone_termination_transcript_never_reaches_ai() -> None:
    controller = make_controller(
        settings=Settings(
            voice_enabled=True,
            wake_word_enabled=True,
            voice_mode="wake-word",
        )
    )
    core_requests: list[str] = []
    controller.core.process_voice_input = lambda transcript: (
        core_requests.append(transcript) or "The previous topic answer."
    )
    controller._cancel_event = threading.Event()
    session = VoiceSession(session_id="standby-command")

    response = controller._process_recognition_result_once(
        SpeechRecognitionResult(
            "That’s all!",
            is_final=True,
            confidence=0.95,
            provider="faster-whisper",
        ),
        session,
    )

    assert response == "Standing by."
    assert core_requests == []
    assert session.termination_reason == "return_to_standby"
    assert controller._cancel_event.is_set()


def test_termination_phrases_match_only_as_standalone_commands() -> None:
    controller = make_controller(
        settings=Settings(
            voice_enabled=True,
            wake_word_enabled=True,
            voice_mode="wake-word",
        )
    )

    assert controller._handle_voice_control(
        "I think that's all for this topic.", VoiceSession()
    ) is None


def test_wake_provider_unavailable_never_opens_microphone() -> None:
    detector = OpenWakeWordDetector(model_path="missing.onnx", package_available=False)
    microphone = MockAudioInput()
    controller = make_controller(detector=detector)
    controller.audio_stream = AudioStreamManager(microphone)

    state = controller.start_wake_word()

    assert state == WakeWordState.ERROR
    assert microphone.started is False
    assert controller.get_wake_word_status()["error"]["code"] == "dependency_unavailable"


def test_missing_wake_feature_assets_block_microphone_start(tmp_path) -> None:
    model_path = tmp_path / "hey_jarvis.onnx"
    model_path.write_bytes(b"fake model")
    detector = OpenWakeWordDetector(model_path=str(model_path), package_available=True)
    microphone = MockAudioInput()
    controller = make_controller(detector=detector)
    controller.audio_stream = AudioStreamManager(microphone)

    state = controller.start_wake_word()

    assert state == WakeWordState.ERROR
    assert controller.get_wake_word_status()["error"]["code"] == "model_unavailable"
    assert microphone.started is False


def test_microphone_failure_moves_wake_lifecycle_to_error() -> None:
    microphone = MockAudioInput(microphone_available=False)
    controller = make_controller()
    controller.audio_stream = AudioStreamManager(microphone)

    state = controller.start_wake_word()

    assert state == WakeWordState.ERROR
    assert controller.get_wake_word_status()["error"]["code"] == "microphone_unavailable"


def test_wake_lifecycle_emits_safe_event_metadata_only() -> None:
    controller = make_controller(detector=MockWakeWordDetector(detections=[True]))
    events = []
    controller.router.register(EventType.WAKE_WORD_DETECTED, events.append)
    controller._wake_state = WakeWordState.WAKE_LISTENING
    controller.wake_word_detector.start()

    event = controller.handle_wake_word(b"private raw microphone payload")

    assert event is not None
    assert "private raw microphone payload" not in str(event.payload)
    assert "provider" in event.payload
    assert "timestamp" in event.payload


def test_wake_audio_is_not_written_to_routine_logs_or_events(caplog: pytest.LogCaptureFixture) -> None:
    controller = make_controller(detector=MockWakeWordDetector(detections=[True]))
    controller.wake_word_detector.start()
    raw_audio = b"private wake audio bytes"

    event = controller.handle_wake_word(raw_audio)

    assert event is not None
    assert raw_audio.decode() not in caplog.text
    assert raw_audio.decode() not in str(event.payload)


def test_core_wake_status_and_lifecycle_delegate_to_controller() -> None:
    core = JarvisCore()
    core.settings = Settings(voice_enabled=True, wake_word_enabled=True, wake_word_timeout=0.02)
    core.voice_controller = make_controller(settings=core.settings)

    status = core.get_wake_word_status()
    state = core.start_wake_word()

    assert status["provider"] == "mock"
    assert state == WakeWordState.STOPPED


def test_core_start_voice_uses_wake_loop_in_wake_word_mode() -> None:
    core = JarvisCore()
    core.settings = Settings(voice_enabled=True, voice_mode="wake-word", wake_word_enabled=True)
    controller = make_controller(settings=core.settings)
    core.voice_controller = controller
    controller.start_wake_word = lambda: WakeWordState.WAKE_LISTENING

    assert core.start_voice() == WakeWordState.WAKE_LISTENING


def test_wake_lifecycle_rejects_invalid_transition() -> None:
    controller = make_controller()

    with pytest.raises(ValueError, match="Invalid wake-word transition"):
        controller._transition_wake_state(WakeWordState.VOICE_CONVERSATION)


def test_core_shutdown_cleans_up_wake_listener() -> None:
    controller = make_controller(settings=Settings(voice_enabled=True, wake_word_enabled=True))
    core = controller.core
    core.voice_controller = controller
    done = threading.Event()
    worker = threading.Thread(target=lambda: (controller.start_wake_word(), done.set()))
    worker.start()
    assert controller.wait_until_wake_listening(timeout=1.0)

    core.shutdown()
    worker.join(timeout=1.0)

    assert done.is_set()
    assert controller.get_wake_word_status()["state"] == "STOPPED"


def test_wake_word_enabled_does_not_change_core_action_policy() -> None:
    core = JarvisCore()
    result = core.receive_input("delete everything", source="voice")

    assert core.task_engine is not None
    assert isinstance(result, str)
    assert "confirm" in result.lower() or "unable" in result.lower() or "response" in result.lower()
