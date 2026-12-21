from __future__ import annotations

from array import array
import threading
import time

import pytest

from app.config.settings import Settings
from app.core.event import EventType
from app.core.jarvis import JarvisCore
from app.voice import (
    AudioBuffer,
    AudioDeviceInfo,
    AudioDeviceManager,
    AudioInput,
    AudioStreamManager,
    ErrorSpeechRecognizer,
    MockAudioDeviceManager,
    MockAudioInput,
    MockSpeechRecognizer,
    MockTextToSpeechEngine,
    MockWakeWordDetector,
    SpeechOutput,
    SpeechRecognitionResult,
    SpeechRecognizer,
    TextToSpeechEngine,
    VoiceActivityDetector,
    VoiceController,
    VoiceMode,
    VoiceSession,
    VoiceState,
    WakeWordDetector,
)


def test_audio_buffer_tracks_chunks() -> None:
    buffer = AudioBuffer(max_chunks=3)
    buffer.append(b"a")
    buffer.append(b"b")
    assert buffer.size() == 2
    assert buffer.read_all() == b"ab"
    assert buffer.size() == 0


def test_voice_activity_detector_detects_speech_and_silence() -> None:
    detector = VoiceActivityDetector(silence_timeout=0.1)
    assert detector.process_frame(0.8) is True
    assert detector.process_frame(0.05) is True
    assert detector.speech_detected is True


def test_adaptive_vad_rejects_steady_noise_and_keeps_natural_pause() -> None:
    detector = VoiceActivityDetector(
        silence_timeout=0.4,
        threshold=0.02,
        pre_roll_ms=90,
        neural_enabled=False,
    )
    background = array("h", [500] * 480).tobytes()
    speech = array("h", [1000] * 480).tobytes()
    silence = array("h", [0] * 480).tobytes()

    states = [
        detector.process_audio_frame(background, sample_rate=16000, now=0.0),
        detector.process_audio_frame(background, sample_rate=16000, now=0.03),
        detector.process_audio_frame(background, sample_rate=16000, now=0.06),
    ]
    assert states == ["silence", "silence", "silence"]

    assert detector.process_audio_frame(speech, sample_rate=16000, now=0.09) == "start"
    pre_roll = detector.take_pre_roll()
    assert speech in pre_roll
    assert detector.process_audio_frame(silence, sample_rate=16000, now=0.20) == "pause"
    assert detector.process_audio_frame(speech, sample_rate=16000, now=0.28) == "active"
    assert detector.process_audio_frame(silence, sample_rate=16000, now=0.60) == "pause"
    assert detector.process_audio_frame(silence, sample_rate=16000, now=0.69) == "end"


def test_silero_vad_adapter_uses_local_scores_and_tracks_short_speech() -> None:
    class FakeNeuralVad:
        def __init__(self) -> None:
            self.scores = iter((0.1, 0.9, 0.2, 0.2))
            self.frame_sizes = []

        def predict(self, samples, *, frame_size):
            self.frame_sizes.append((len(samples), frame_size))
            return next(self.scores)

        def reset_states(self):
            return None

    neural_vad = FakeNeuralVad()
    detector = VoiceActivityDetector(
        silence_timeout=0.6,
        pre_roll_ms=400,
        neural_enabled=True,
        neural_threshold=0.5,
        neural_vad_factory=lambda: neural_vad,
    )
    background = array("h", [200] * 480).tobytes()
    speech = array("h", [2000] * 480).tobytes()

    assert detector.process_audio_frame(
        background, sample_rate=16000, now=0.0
    ) == "silence"
    assert detector.process_audio_frame(
        speech, sample_rate=16000, now=0.03
    ) == "start"
    assert detector.process_audio_frame(
        background, sample_rate=16000, now=0.30
    ) == "pause"
    assert detector.process_audio_frame(
        background, sample_rate=16000, now=0.70
    ) == "end"
    assert detector.last_speech_duration_seconds == pytest.approx(0.03)
    assert neural_vad.frame_sizes == [(480, 480)] * 4


def test_adaptive_vad_detects_moderately_quiet_speech_after_background_noise() -> None:
    detector = VoiceActivityDetector(
        threshold=0.008,
        pre_roll_ms=400,
        neural_enabled=False,
    )
    background = array("h", [200] * 480).tobytes()
    quiet_speech = array("h", [350] * 480).tobytes()

    states = [
        detector.process_audio_frame(
            background, sample_rate=16000, now=frame_index * 0.03
        )
        for frame_index in range(10)
    ]

    assert set(states) == {"silence"}
    assert detector.process_audio_frame(
        quiet_speech, sample_rate=16000, now=0.30
    ) == "start"


def test_vad_confirmed_quiet_utterance_is_not_rejected_by_audio_rms_gate() -> None:
    class QuietRecognizer(MockSpeechRecognizer):
        provider = "faster-whisper"

        def __init__(self) -> None:
            super().__init__()
            self.audio: list[bytes] = []

        def recognize_audio(self, audio: bytes, *, timeout=None):
            self.audio.append(audio)
            return SpeechRecognitionResult(
                "quiet question",
                is_final=True,
                confidence=0.9,
                provider=self.provider,
            )

    recognizer = QuietRecognizer()
    core = JarvisCore()
    core.process_voice_input = lambda _text, on_response_chunk=None: ""
    controller = VoiceController(
        core,
        recognizer=recognizer,
        tts=MockTextToSpeechEngine(),
        settings=Settings(
            voice_enabled=True,
            vad_threshold=0.02,
            vad_min_speech_duration=0.25,
        ),
    )
    session = VoiceSession()
    quiet_audio = array("h", [300] * 4800).tobytes()

    assert controller.activity_detector.audio_level(quiet_audio) < 0.02
    assert controller.process_audio(
        quiet_audio,
        session=session,
        vad_confirmed=True,
    ) == ""
    assert recognizer.audio == [quiet_audio]


def test_vad_pre_roll_retains_about_four_hundred_ms_of_audio() -> None:
    detector = VoiceActivityDetector(
        threshold=0.05,
        pre_roll_ms=400,
        neural_enabled=False,
    )
    background = array("h", [0] * 480).tobytes()
    speech = array("h", [5000] * 480).tobytes()
    for frame_index in range(20):
        detector.process_audio_frame(
            background, sample_rate=16000, now=frame_index * 0.03
        )

    assert detector.process_audio_frame(
        speech, sample_rate=16000, now=0.60
    ) == "start"
    pre_roll = detector.take_pre_roll()

    assert len(pre_roll) == 13
    assert pre_roll[-1] == speech


def test_audio_input_capture_gate_discards_frames_and_queue_is_bounded() -> None:
    microphone = MockAudioInput()
    stream = AudioStreamManager(microphone)
    stream.start_stream()

    for index in range(40):
        microphone.push_audio(str(index).encode())
    assert microphone._chunks.qsize() == 32
    assert stream.read_chunk() == b"8"

    microphone.set_capture_enabled(False)
    microphone.push_audio(b"discarded")
    assert microphone._chunks.empty()
    assert microphone.started is True
    stream.stop_stream()


def test_audio_input_restart_discards_stale_frames_before_microphone_handoff() -> None:
    microphone = MockAudioInput()
    stream = AudioStreamManager(microphone)
    stream.start_stream()
    microphone.push_audio(b"wake-word-frame")
    assert stream.read_chunk() == b"wake-word-frame"
    microphone.push_audio(b"queued-stale-audio")
    stream.stop_stream()

    stream.start_stream()

    assert stream.read_chunk(timeout=0.01) == b""
    stream.release()


def test_empty_transcript_returns_to_idle_without_core_request() -> None:
    class EmptyRecognizer(MockSpeechRecognizer):
        def recognize_audio(self, audio: bytes, *, timeout=None) -> SpeechRecognitionResult:
            return SpeechRecognitionResult("", is_final=True, provider=self.provider)

    requests: list[str] = []

    class TrackingCore(JarvisCore):
        def process_voice_input(self, transcript: str, *, on_response_chunk=None) -> str:
            requests.append(transcript)
            return ""

    core = TrackingCore()
    controller = VoiceController(
        core,
        recognizer=EmptyRecognizer(),
        tts=MockTextToSpeechEngine(),
        settings=Settings(voice_enabled=True),
    )
    session = controller.start_session()

    assert controller.process_audio(b"\x01\x00", session=session) == ""
    assert session.current_state == VoiceState.IDLE
    assert requests == []


def test_speech_recognition_result_has_metadata() -> None:
    result = SpeechRecognitionResult(
        transcript="hello jarvis",
        is_final=True,
        confidence=0.92,
        partial=False,
    )
    assert result.transcript == "hello jarvis"
    assert result.confidence == 0.92
    assert result.is_final is True


def test_mock_speech_recognizer_tracks_transcript() -> None:
    recognizer = MockSpeechRecognizer()
    result = recognizer.recognize_once("hello jarvis")
    assert result.transcript == "hello jarvis"
    assert result.is_final is True


def test_mock_tts_speaks_and_finishes() -> None:
    engine = MockTextToSpeechEngine()
    speech = engine.speak("Hello")
    assert speech.text == "Hello"
    assert engine.get_state() == "SPEAKING"
    engine.finish()
    assert engine.get_state() == "IDLE"


def test_audio_device_manager_lists_and_selects_devices() -> None:
    manager = MockAudioDeviceManager()
    devices = manager.list_input_devices()
    devices_out = manager.list_output_devices()
    assert devices
    assert devices_out
    manager.select_input_device(devices[0].device_id)
    manager.select_output_device(devices_out[0].device_id)
    assert manager.get_default_input_device().device_id == devices[0].device_id


def test_voice_session_valid_transition() -> None:
    session = VoiceSession(session_id="s-1")
    session.set_state(VoiceState.LISTENING)
    session.set_state(VoiceState.PROCESSING)
    assert session.current_state == VoiceState.PROCESSING


def test_voice_session_invalid_transition_raises() -> None:
    session = VoiceSession(session_id="s-2")
    session.set_state(VoiceState.LISTENING)
    with pytest.raises(ValueError):
        session.set_state(VoiceState.SPEAKING)


def test_voice_controller_processes_transcript_through_existing_core() -> None:
    core = JarvisCore()
    core.start()
    controller = VoiceController(core, recognizer=MockSpeechRecognizer(), tts=MockTextToSpeechEngine(), wake_word_detector=MockWakeWordDetector(), settings=Settings(voice_enabled=True))

    response = controller.process_transcript("What is the capital of France?")
    assert response is not None
    assert "Paris" in response or "JARVIS mock response" in response

    core.shutdown()


def test_voice_controller_handles_wake_word() -> None:
    core = JarvisCore()
    controller = VoiceController(core, recognizer=MockSpeechRecognizer(), tts=MockTextToSpeechEngine(), wake_word_detector=MockWakeWordDetector(), settings=Settings(voice_enabled=True, wake_word_enabled=True))
    event = controller.handle_wake_word()
    assert event is not None
    assert event.type == EventType.WAKE_WORD_DETECTED


def test_voice_mode_configuration_is_supported() -> None:
    assert VoiceMode.PUSH_TO_TALK.value == "push-to-talk"
    assert VoiceMode.CONTINUOUS_LISTENING.value == "continuous-listening"
    assert VoiceMode.WAKE_WORD.value == "wake-word"


def test_voice_settings_load_from_env() -> None:
    settings = Settings(
        voice_enabled=True,
        voice_mode="continuous-listening",
        stt_provider="mock",
        tts_provider="mock",
        wake_word_enabled=True,
        wake_word="Jarvis",
        vad_enabled=True,
        vad_silence_timeout=1.5,
        stt_timeout=8.0,
        tts_rate=1.0,
        tts_pitch=1.0,
        tts_volume=0.8,
        input_device="default",
        output_device="default",
        voice_conversation_timeout=30.0,
        voice_max_session_duration=300.0,
    )
    assert settings.voice_enabled is True
    assert settings.voice_mode == "continuous-listening"
    assert settings.wake_word == "Jarvis"
    assert settings.voice_conversation_timeout == 30.0
    assert settings.voice_max_session_duration == 300.0


def test_voice_loop_settings_load_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICE_ENABLED", "true")
    monkeypatch.setenv("VOICE_CONVERSATION_TIMEOUT", "12.5")
    monkeypatch.setenv("VOICE_MAX_SESSION_DURATION", "240")

    settings = Settings.from_env()

    assert settings.voice_enabled is True
    assert settings.voice_conversation_timeout == 12.5
    assert settings.voice_max_session_duration == 240.0


def test_microphone_unavailable_is_reported() -> None:
    manager = MockAudioDeviceManager(available=False)
    assert manager.list_input_devices() == []
    assert manager.is_available() is False


def test_voice_controller_starts_and_stops_session() -> None:
    core = JarvisCore()
    controller = VoiceController(core, recognizer=MockSpeechRecognizer(), tts=MockTextToSpeechEngine(), wake_word_detector=MockWakeWordDetector(), settings=Settings(voice_enabled=True))
    session = controller.start_session()
    assert session.session_id
    controller.stop_session(session.session_id)
    assert session.terminated is True


def test_voice_state_transition_validation() -> None:
    session = VoiceSession(session_id="v-1")
    session.set_state(VoiceState.IDLE)
    session.set_state(VoiceState.LISTENING)
    session.set_state(VoiceState.PROCESSING)
    with pytest.raises(ValueError):
        session.set_state(VoiceState.INTERRUPTED)
    session.set_state(VoiceState.IDLE)


def test_voice_controller_cancel_on_speech_interrupt() -> None:
    core = JarvisCore()
    controller = VoiceController(core, recognizer=MockSpeechRecognizer(), tts=MockTextToSpeechEngine(), wake_word_detector=MockWakeWordDetector())
    session = controller.start_session()
    controller.handle_interrupt(session)
    assert session.interrupted is True
    assert session.cancellation is True


def test_voice_controller_rejects_disabled_voice() -> None:
    core = JarvisCore()
    controller = VoiceController(core, recognizer=MockSpeechRecognizer(), tts=MockTextToSpeechEngine(), wake_word_detector=MockWakeWordDetector(), enabled=False)
    assert controller.process_transcript("hello") == ""


def test_speech_output_and_TTS_interface_are_present() -> None:
    output = SpeechOutput(text="spoken text", provider="mock", voice="default")
    assert output.text == "spoken text"
    assert output.provider == "mock"


def test_registry_supports_provider_registration() -> None:
    recognizer = MockSpeechRecognizer(name="mock-stt")
    registry = SpeechRecognizer.registry()
    registry.register(recognizer)
    assert registry.get("mock-stt") is recognizer


def test_controller_selects_configured_providers() -> None:
    from app.voice import SpeechRecognizerRegistry, TextToSpeechRegistry

    settings = Settings(stt_provider="selected-stt", tts_provider="selected-tts")
    recognizer = MockSpeechRecognizer(name="selected-stt")
    tts = MockTextToSpeechEngine(name="selected-tts")
    stt_registry = SpeechRecognizerRegistry([recognizer])
    tts_registry = TextToSpeechRegistry([tts])
    controller = VoiceController(
        JarvisCore(), settings=settings, recognizer_registry=stt_registry, tts_registry=tts_registry
    )

    assert controller.recognizer is recognizer
    assert controller.tts is tts


def test_transcript_runs_complete_voice_session_lifecycle() -> None:
    core = JarvisCore()
    tts = MockTextToSpeechEngine()
    controller = VoiceController(core, recognizer=MockSpeechRecognizer(), tts=tts, settings=Settings(voice_enabled=True))
    session = controller.start_session()

    response = controller.process_transcript("What is the capital of France?", session=session)

    assert response
    assert session.current_state == VoiceState.IDLE
    assert session.final_transcript == "What is the capital of France?"
    assert session.response_text == response
    assert tts.get_state() == "IDLE"


def test_microphone_stream_releases_resources_on_stop() -> None:
    audio_input = MockAudioInput()
    stream = AudioStreamManager(audio_input)
    stream.start_stream()

    stream.stop_stream()

    assert stream.stream_state.value == "stopped"
    assert audio_input.started is False
    assert audio_input.closed is True


def test_microphone_access_failure_moves_session_to_error() -> None:
    from app.voice import AudioStreamManager

    microphone = MockAudioInput(microphone_available=False)
    controller = VoiceController(
        JarvisCore(),
        recognizer=MockSpeechRecognizer(),
        tts=MockTextToSpeechEngine(),
        audio_stream=AudioStreamManager(microphone),
        settings=Settings(voice_enabled=True),
    )
    session = controller.start_session()

    with pytest.raises(RuntimeError, match="Unable to start voice capture"):
        controller.start_listening(session)

    assert session.current_state == VoiceState.ERROR
    assert session.errors


def test_speech_recognition_failure_is_reported_and_releases_session() -> None:
    controller = VoiceController(JarvisCore(), recognizer=ErrorSpeechRecognizer(), tts=MockTextToSpeechEngine(), settings=Settings(voice_enabled=True))
    session = controller.start_session()

    response = controller.process_transcript("hello", session=session)

    assert "unavailable" in response.lower()
    assert session.current_state == VoiceState.ERROR
    assert session.recognition_state == "error"


def test_tts_failure_is_reported_in_session_state() -> None:
    class BrokenTTS(MockTextToSpeechEngine):
        def speak(self, text: str) -> SpeechOutput:
            raise RuntimeError("output device disconnected")

    controller = VoiceController(JarvisCore(), recognizer=MockSpeechRecognizer(), tts=BrokenTTS(), settings=Settings(voice_enabled=True))
    session = controller.start_session()

    response = controller.process_transcript("What is the capital of France?", session=session)

    assert response
    assert session.current_state == VoiceState.ERROR
    assert session.speaking_state == "error"
    assert any("Local speech playback failed" in error for error in session.errors)


def test_disabled_wake_word_does_not_emit_event() -> None:
    controller = VoiceController(
        JarvisCore(),
        recognizer=MockSpeechRecognizer(),
        tts=MockTextToSpeechEngine(),
        wake_word_detector=MockWakeWordDetector(),
        settings=Settings(voice_enabled=True, wake_word_enabled=False),
    )

    assert controller.handle_wake_word() is None


def test_captured_audio_flows_through_recognizer_core_and_tts() -> None:
    core = JarvisCore()
    tts = MockTextToSpeechEngine()
    controller = VoiceController(core, recognizer=MockSpeechRecognizer(), tts=tts, settings=Settings(voice_enabled=True))
    session = controller.start_session()

    response = controller.process_audio(b"What is the capital of France?", session=session)

    assert response
    assert session.final_transcript == "What is the capital of France?"
    assert session.response_text == response
    assert tts.last_output is not None
    assert tts.last_output.text == response


def test_listen_once_reads_mock_microphone_stream_end_to_end() -> None:
    microphone = MockAudioInput()
    microphone.push_audio(b"What is the capital of France?")
    tts = MockTextToSpeechEngine()
    controller = VoiceController(
        JarvisCore(),
        recognizer=MockSpeechRecognizer(),
        tts=tts,
        audio_stream=AudioStreamManager(microphone),
        settings=Settings(voice_enabled=True),
    )

    response = controller.listen_once(timeout=0.01)

    assert response
    assert tts.last_output is not None
    assert microphone.started is False
    assert microphone.closed is True


def test_conversation_preserves_pre_roll_pause_and_final_audio_frames() -> None:
    class SequenceVad:
        silence_timeout = 0.01
        last_activity_monotonic = time.monotonic()
        last_speech_duration_seconds = 0.3

        def __init__(self) -> None:
            self.states = iter(("start", "active", "pause", "end"))
            self.current = b""

        def process_audio_frame(self, audio, *, sample_rate):
            self.current = audio
            self.last_activity_monotonic = time.monotonic()
            return next(self.states)

        def take_pre_roll(self):
            return [b"preroll", self.current]

        def finish_active_speech(self):
            return self.last_speech_duration_seconds

        def reset(self):
            return None

    class RecordingRecognizer(MockSpeechRecognizer):
        def __init__(self) -> None:
            super().__init__()
            self.audio = []

        def recognize_audio(self, audio, *, timeout=None):
            self.audio.append(audio)
            return SpeechRecognitionResult(
                transcript="recognized",
                is_final=True,
                confidence=0.9,
                provider=self.provider,
            )

    frames = [b"first", b"voiced", b"natural-pause", b"final-tail"]
    microphone = MockAudioInput()
    for frame in frames:
        microphone.push_audio(frame)
    recognizer = RecordingRecognizer()
    core = JarvisCore()
    core.process_voice_input = lambda _transcript: "Answer."
    controller = VoiceController(
        core,
        recognizer=recognizer,
        tts=MockTextToSpeechEngine(),
        audio_stream=AudioStreamManager(microphone),
        activity_detector=SequenceVad(),
        settings=Settings(
            voice_enabled=True,
            voice_conversation_timeout=0.03,
            voice_max_session_duration=1.0,
        ),
    )

    session = controller.run_conversation()

    assert session.final_transcript == "recognized"
    assert recognizer.audio == [
        b"prerollfirstvoicednatural-pause"
    ]


def test_short_detected_noise_is_rejected_before_faster_whisper_invocation() -> None:
    class CountingRecognizer(MockSpeechRecognizer):
        provider = "faster-whisper"

        def __init__(self) -> None:
            super().__init__()
            self.provider = "faster-whisper"
            self.calls = 0

        def recognize_audio(self, audio, *, timeout=None):
            self.calls += 1
            return super().recognize_audio(audio, timeout=timeout)

    recognizer = CountingRecognizer()
    controller = VoiceController(
        JarvisCore(),
        recognizer=recognizer,
        tts=MockTextToSpeechEngine(),
        settings=Settings(
            voice_enabled=True,
            vad_min_speech_duration=0.25,
            vad_neural_enabled=False,
        ),
    )
    controller.activity_detector.last_speech_duration_seconds = 0.1
    session = VoiceSession()

    controller._finish_utterance(
        [array("h", [1000] * 480).tobytes()],
        session,
        wake_word_checked=True,
    )

    assert recognizer.calls == 0


def test_voice_settings_disable_capture_by_default() -> None:
    from app.config.settings import Settings

    assert Settings().voice_enabled is False


def test_controller_respects_configured_voice_opt_in() -> None:
    controller = VoiceController(JarvisCore(), settings=Settings(voice_enabled=False))

    assert controller.enabled is False
    with pytest.raises(RuntimeError, match="disabled"):
        controller.start_listening()


def test_default_tts_provider_receives_voice_preferences() -> None:
    settings = Settings(
        voice_enabled=True,
        tts_voice="en-US-voice",
        tts_rate=1.2,
        tts_pitch=0.9,
        tts_volume=0.6,
        output_device="default",
    )
    controller = VoiceController(JarvisCore(), settings=settings)

    output = controller.tts.speak("configured output")

    assert output.voice == "en-US-voice"
    assert output.rate == 1.2
    assert output.pitch == 0.9
    assert output.volume == 0.6
    assert output.output_device == "default"


def test_core_voice_input_does_not_log_raw_transcript(caplog: pytest.LogCaptureFixture) -> None:
    core = JarvisCore()
    sensitive_transcript = "my private phrase 73915"

    core.process_voice_input(sensitive_transcript)

    assert sensitive_transcript not in caplog.text


def test_voice_task_lifecycle_events_do_not_include_transcript() -> None:
    core = JarvisCore()
    captured = []
    private_request = "create a folder named confidential_voice_folder"
    core.router.register(EventType.TASK_STARTED, captured.append)
    core.router.register(EventType.TASK_FAILED, captured.append)
    core.router.register(EventType.TASK_COMPLETED, captured.append)

    core.receive_input(private_request, source="voice")

    assert captured
    assert all(private_request not in str(event.payload) for event in captured)


def test_core_runs_voice_loop_through_existing_controller() -> None:
    core = JarvisCore()
    settings = Settings(voice_enabled=True, voice_conversation_timeout=0.02, voice_max_session_duration=0.2)
    core.settings = settings
    core.voice_controller = VoiceController(
        core,
        recognizer=MockSpeechRecognizer(),
        tts=MockTextToSpeechEngine(),
        audio_stream=AudioStreamManager(MockAudioInput()),
        settings=settings,
    )

    session = core.run_voice_conversation()

    assert session.termination_reason == "conversation_timeout"
    assert session.terminated is True


def test_conversation_loop_times_out_and_releases_audio() -> None:
    microphone = MockAudioInput()
    controller = VoiceController(
        JarvisCore(),
        recognizer=MockSpeechRecognizer(),
        tts=MockTextToSpeechEngine(),
        audio_stream=AudioStreamManager(microphone),
        settings=Settings(voice_enabled=True, voice_conversation_timeout=0.03, voice_max_session_duration=1.0),
    )

    session = controller.run_conversation()

    assert session.terminated is True
    assert session.termination_reason == "conversation_timeout"
    assert session.current_state == VoiceState.STOPPED
    assert microphone.closed is True


def test_conversation_loop_terminates_at_maximum_duration() -> None:
    controller = VoiceController(
        JarvisCore(),
        recognizer=MockSpeechRecognizer(),
        tts=MockTextToSpeechEngine(),
        audio_stream=AudioStreamManager(MockAudioInput()),
        settings=Settings(voice_enabled=True, voice_conversation_timeout=30.0, voice_max_session_duration=0.03),
    )

    session = controller.run_conversation()

    assert session.termination_reason == "max_session_duration"
    assert session.terminated is True


def test_explicit_interactive_session_ignores_idle_and_duration_limits() -> None:
    microphone = MockAudioInput()
    statuses: list[str] = []
    controller = VoiceController(
        JarvisCore(),
        recognizer=MockSpeechRecognizer(),
        tts=MockTextToSpeechEngine(),
        audio_stream=AudioStreamManager(microphone),
        settings=Settings(
            voice_enabled=True,
            voice_conversation_timeout=0.02,
            voice_max_session_duration=0.03,
        ),
    )
    controller.status_callback = statuses.append
    completed = threading.Event()
    sessions = []

    def run_loop() -> None:
        sessions.append(controller.run_conversation(interactive=True))
        completed.set()

    worker = threading.Thread(target=run_loop)
    worker.start()
    assert controller.wait_until_listening(timeout=1.0)
    assert not completed.wait(0.1)
    assert controller.cancel_active_session() is True
    worker.join(timeout=1.0)

    assert completed.is_set()
    assert sessions[0].termination_reason == "cancelled"
    assert microphone.closed is True
    assert "READY | Microphone ready" in statuses
    assert "LISTENING — SPEAK NOW" in statuses


def test_stt_failure_in_loop_terminates_without_leaving_capture_open() -> None:
    microphone = MockAudioInput()
    microphone.push_audio(b"voice input")
    controller = VoiceController(
        JarvisCore(),
        recognizer=ErrorSpeechRecognizer(),
        tts=MockTextToSpeechEngine(),
        audio_stream=AudioStreamManager(microphone),
        settings=Settings(
            voice_enabled=True,
            voice_conversation_timeout=2.0,
            voice_max_session_duration=0.2,
            vad_silence_timeout=0.01,
            vad_neural_enabled=False,
        ),
    )

    session = controller.run_conversation()

    assert session.termination_reason == "error"
    assert session.current_state == VoiceState.STOPPED
    assert microphone.closed is True


def test_conversation_loop_processes_speech_then_returns_to_listening() -> None:
    microphone = MockAudioInput()
    microphone.push_audio(b"What is the capital of France?")
    microphone.push_audio(b"\x00\x00" * 32)
    tts = MockTextToSpeechEngine()
    controller = VoiceController(
        JarvisCore(),
        recognizer=MockSpeechRecognizer(),
        tts=tts,
        audio_stream=AudioStreamManager(microphone),
        settings=Settings(
            voice_enabled=True,
            voice_conversation_timeout=0.08,
            voice_max_session_duration=1.0,
            vad_silence_timeout=0.01,
            vad_neural_enabled=False,
        ),
    )

    session = controller.run_conversation()

    assert session.final_transcript.rstrip("\x00") == "What is the capital of France?"
    assert session.response_text
    assert tts.last_output is not None
    assert session.termination_reason == "conversation_timeout"
    assert session.current_state == VoiceState.STOPPED


def test_voice_conversation_can_be_cancelled_while_listening() -> None:
    import threading

    microphone = MockAudioInput()
    controller = VoiceController(
        JarvisCore(),
        recognizer=MockSpeechRecognizer(),
        tts=MockTextToSpeechEngine(),
        audio_stream=AudioStreamManager(microphone),
        settings=Settings(voice_enabled=True, voice_conversation_timeout=30.0, voice_max_session_duration=60.0),
    )
    completed = threading.Event()
    sessions = []

    def run_loop() -> None:
        sessions.append(controller.run_conversation())
        completed.set()

    worker = threading.Thread(target=run_loop)
    worker.start()
    assert controller.wait_until_listening(timeout=1.0)
    assert controller.cancel_active_session() is True
    worker.join(timeout=1.0)

    assert completed.is_set()
    assert sessions[0].termination_reason == "cancelled"
    assert microphone.closed is True


def test_duplicate_transcript_is_not_processed_twice_in_one_session() -> None:
    class CountingCore:
        def __init__(self) -> None:
            self.calls = 0

        def process_voice_input(self, transcript: str) -> str:
            self.calls += 1
            return "response"

    core = CountingCore()
    controller = VoiceController(
        core,
        recognizer=MockSpeechRecognizer(),
        tts=MockTextToSpeechEngine(),
        settings=Settings(voice_enabled=True),
    )
    session = controller.start_session()

    first = controller.process_transcript("same request", session=session)
    second = controller.process_transcript("same request", session=session)

    assert first == "response"
    assert second == ""
    assert core.calls == 1


def test_overlapping_conversation_loops_are_rejected() -> None:
    import threading

    controller = VoiceController(
        JarvisCore(),
        recognizer=MockSpeechRecognizer(),
        tts=MockTextToSpeechEngine(),
        audio_stream=AudioStreamManager(MockAudioInput()),
        settings=Settings(voice_enabled=True, voice_conversation_timeout=30.0, voice_max_session_duration=60.0),
    )
    worker = threading.Thread(target=controller.run_conversation)
    worker.start()
    assert controller.wait_until_listening(timeout=1.0)

    with pytest.raises(RuntimeError, match="already active"):
        controller.run_conversation()

    controller.cancel_active_session()
    worker.join(timeout=1.0)
