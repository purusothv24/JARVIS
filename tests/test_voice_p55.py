from __future__ import annotations

import threading
import time
import subprocess
import sys
from array import array
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy
import pytest

import app.config.settings as settings_module
import app.voice.diagnostics as voice_diagnostics
import main as jarvis_main
from app.config.cli import VOICE_DEFAULTS, WAKE_WORD_DEFAULTS, main as config_main
from app.config.settings import Settings
from app.config.user_config import UserConfigStore
from app.core.jarvis import JarvisCore
from app.ai.exceptions import ProviderUnavailableError
from app.ai.interfaces.model_provider import BaseModelProvider
from app.ai.models import ModelResponse
from app.tasks import TaskResult, TaskStatus
from app.voice import (
    AudioInput,
    AudioStreamManager,
    KokoroOnnxSpeechEngine,
    MockAudioInput,
    MockSpeechRecognizer,
    MockTextToSpeechEngine,
    SpeechOutput,
    SpeechProviderError,
    SpeechRecognitionResult,
    TextToSpeechEngine,
    TextToSpeechRegistry,
    VoiceController,
    VoiceActivityDetector,
    resolve_cached_whisper_model,
    sanitize_speech_text,
    split_speech_chunks,
)
from app.voice.local_providers import (
    FasterWhisperRecognizer,
    default_whisper_download_root,
    pcm16_to_float32,
    resample_float32,
)
from app.voice.core import SoundDeviceCaptureBackend, _mono_pcm16_bytes
from app.voice.core import VoiceSession


class FakeKokoro:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []

    def create(self, text: str, **kwargs: object) -> tuple[numpy.ndarray, int]:
        self.calls.append((text, kwargs))
        return numpy.zeros(160, dtype=numpy.float32), 24000


def _kokoro_files(tmp_path: Path) -> tuple[Path, Path]:
    model_path = tmp_path / "kokoro.onnx"
    voices_path = tmp_path / "voices.bin"
    model_path.write_bytes(b"test model placeholder")
    voices_path.write_bytes(b"test voices placeholder")
    return model_path, voices_path


def test_kokoro_loads_once_uses_heart_voice_and_plays_local_audio(
    tmp_path: Path,
) -> None:
    model_path, voices_path = _kokoro_files(tmp_path)
    model = FakeKokoro()
    initializations: list[tuple[str, str]] = []
    played: list[tuple[numpy.ndarray, int, str]] = []

    def create_model(path: str, voices: str) -> FakeKokoro:
        initializations.append((path, voices))
        return model

    provider = KokoroOnnxSpeechEngine(
        model_path=str(model_path),
        voices_path=str(voices_path),
        model_factory=create_model,
        playback_factory=lambda samples, rate, device: played.append(
            (samples, rate, device)
        ),
    )

    first = provider.speak("Hello **there**.")
    second = provider.speak("How are you?")

    assert first.error is None
    assert second.error is None
    assert initializations == [(str(model_path), str(voices_path))]
    assert len(played) == 2
    assert model.calls[0][1] == {
        "voice": "af_heart",
        "speed": 1.0,
        "lang": "en-us",
    }


def test_kokoro_warmup_runs_once_for_a_reused_voice_session(
    tmp_path: Path,
) -> None:
    model_path, voices_path = _kokoro_files(tmp_path)
    model = FakeKokoro()
    initializations = []
    provider = KokoroOnnxSpeechEngine(
        model_path=str(model_path),
        voices_path=str(voices_path),
        model_factory=lambda path, voices: initializations.append((path, voices))
        or model,
    )

    provider.warm_up()
    provider.warm_up()

    assert initializations == [(str(model_path), str(voices_path))]
    assert [text for text, _kwargs in model.calls] == ["Ready."]


def test_kokoro_chunks_long_speech_and_markdown_keeps_meaningful_text() -> None:
    text = "# Heading\n\n- **First sentence.** [More](https://example.invalid)."

    chunks = split_speech_chunks(text, max_characters=18)

    assert "Heading" in " ".join(chunks)
    assert "First sentence." in " ".join(chunks)
    assert "More." in " ".join(chunks)
    assert all(len(chunk) <= 18 for chunk in chunks)
    assert "https://" not in sanitize_speech_text(
        "Open https://example.invalid/path for details."
    )


def test_kokoro_missing_models_returns_structured_error(tmp_path: Path) -> None:
    provider = KokoroOnnxSpeechEngine(
        model_path=str(tmp_path / "missing.onnx"),
        voices_path=str(tmp_path / "missing.bin"),
        package_available=True,
        audio_device_check=lambda: True,
    )

    output = provider.speak("Hello")

    assert output.error is not None
    assert output.error.code == "model_unavailable"


def test_local_speech_sanitizer_redacts_credentials_and_private_drafts() -> None:
    protected = sanitize_speech_text(
        "The password is synthetic-value and the API key is sk-"
        "abcdefghijklmnopqrs."
    )

    assert "synthetic-value" not in protected
    assert "abcdefghijklmnopqrs" not in protected
    assert "private draft contents" in sanitize_speech_text(
        "The private form draft values are confidential."
    )


def test_kokoro_never_receives_password_or_token_values(tmp_path: Path) -> None:
    model_path, voices_path = _kokoro_files(tmp_path)
    model = FakeKokoro()
    provider = KokoroOnnxSpeechEngine(
        model_path=str(model_path),
        voices_path=str(voices_path),
        model_factory=lambda _model, _voices: model,
        playback_factory=lambda *_args: None,
    )

    result = provider.speak(
        "The password is synthetic-password and Bearer synthetic-token-value."
    )

    assert result.error is None
    synthesized = " ".join(text for text, _kwargs in model.calls)
    assert "synthetic-password" not in synthesized
    assert "synthetic-token-value" not in synthesized


def test_faster_whisper_resolves_cached_download_root_without_download(
    tmp_path: Path,
) -> None:
    root = tmp_path / "base"
    snapshot = (
        root
        / "models--Systran--faster-whisper-base"
        / "snapshots"
        / "snapshot-id"
    )
    snapshot.mkdir(parents=True)
    for filename in ("config.json", "model.bin", "tokenizer.json"):
        (snapshot / filename).write_bytes(b"cached")

    assert resolve_cached_whisper_model(root) == snapshot.resolve()


def test_pcm16_capture_normalizes_and_downmixes_without_reordering_frames() -> None:
    stereo = numpy.array(
        [[32767, 32767], [16384, -16384], [-32768, -32768]],
        dtype=numpy.int16,
    )
    mono_bytes = _mono_pcm16_bytes(stereo)
    normalized = pcm16_to_float32(mono_bytes)

    assert numpy.frombuffer(mono_bytes, dtype="<i2").tolist() == [
        32767,
        0,
        -32768,
    ]
    assert normalized.dtype == numpy.float32
    assert normalized.tolist() == pytest.approx(
        [32767 / 32768, 0.0, -1.0]
    )


def test_float32_resampler_preserves_audio_order_and_target_duration() -> None:
    source = numpy.array([0.0, 0.5, 1.0, 0.5, 0.0], dtype=numpy.float32)

    converted = resample_float32(source, 48000, 16000)

    assert converted.dtype == numpy.float32
    assert converted.size == 2
    assert converted[0] == pytest.approx(0.0)
    assert converted[-1] == pytest.approx(0.0)


@pytest.mark.parametrize("beam_size", [1, 3])
def test_faster_whisper_uses_explicit_beam_and_does_not_apply_second_vad(
    tmp_path: Path, beam_size: int
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for filename in ("config.json", "model.bin", "tokenizer.json"):
        (snapshot / filename).write_bytes(b"cached")

    class Model:
        options = None

        def transcribe(self, audio, **kwargs):
            self.options = kwargs
            return iter([SimpleNamespace(text=" speech ", avg_logprob=-0.1)]), object()

    model = Model()
    recognizer = FasterWhisperRecognizer(
        model_path=str(snapshot),
        model_factory=lambda _path: model,
        beam_size=beam_size,
        language="en",
    )

    result = recognizer.recognize_audio(array("h", [1000] * 480).tobytes())

    assert result.transcript == "speech"
    assert model.options["language"] == "en"
    assert model.options["beam_size"] == beam_size
    assert model.options["vad_filter"] is False


@pytest.mark.parametrize("model_name", ["base", "base.en", "small.en"])
def test_faster_whisper_resolves_only_the_selected_cached_model(
    tmp_path: Path, model_name: str
) -> None:
    root = tmp_path / model_name
    snapshot = (
        root
        / f"models--Systran--faster-whisper-{model_name}"
        / "snapshots"
        / "snapshot-id"
    )
    snapshot.mkdir(parents=True)
    for filename in ("config.json", "model.bin", "tokenizer.json"):
        (snapshot / filename).write_bytes(b"cached")

    assert resolve_cached_whisper_model(root) == snapshot.resolve()
    assert resolve_cached_whisper_model(tmp_path / "missing-model") is None


def test_faster_whisper_does_not_guess_base_for_an_unknown_cache_root(
    tmp_path: Path,
) -> None:
    unknown_root = tmp_path / "custom-model"
    base_snapshot = (
        unknown_root
        / "models--Systran--faster-whisper-base"
        / "snapshots"
        / "revision"
    )
    base_snapshot.mkdir(parents=True)
    for filename in ("config.json", "model.bin", "tokenizer.json"):
        (base_snapshot / filename).write_bytes(b"cached")

    assert resolve_cached_whisper_model(unknown_root) is None


def test_test_network_guard_blocks_external_connections_in_subprocess() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import socket; socket.create_connection(('example.com', 443), timeout=0.1)",
        ],
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode != 0
    assert "External network access is disabled during tests." in result.stderr


def test_faster_whisper_reuses_cached_model_and_sends_optional_vocabulary_hint(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for filename in ("config.json", "model.bin", "tokenizer.json"):
        (snapshot / filename).write_bytes(b"cached")

    class Model:
        def __init__(self) -> None:
            self.options: list[dict[str, object]] = []

        def transcribe(self, audio: numpy.ndarray, **kwargs: object):
            self.options.append(kwargs)
            return iter(
                [SimpleNamespace(text=" hello ", avg_logprob=-0.1)]
            ), object()

    model = Model()
    initialized: list[str] = []
    recognizer = FasterWhisperRecognizer(
        model_path=str(snapshot),
        model_factory=lambda path: (initialized.append(path) or model),
        vocabulary_hint="JARVIS, Example",
        beam_size=4,
    )
    audio = array("h", [1200, -1200, 800, -800]).tobytes()

    first = recognizer.recognize_audio(audio)
    second = recognizer.recognize_audio(audio)

    assert first.transcript == second.transcript == "hello"
    assert initialized == [str(snapshot.resolve())]
    assert model.options[0]["initial_prompt"] == "JARVIS, Example"
    assert model.options[0]["beam_size"] == 4
    assert model.options[0]["condition_on_previous_text"] is False
    assert model.options[0]["temperature"] == 0.0


def test_voice_diagnostics_reset_empty_attempts_and_redact_sensitive_transcripts() -> None:
    class DiagnosticCore:
        def __init__(self) -> None:
            self.calls = 0

        def process_voice_input(self, _transcript: str) -> str:
            self.calls += 1
            return "A safe answer."

        def get_request_diagnostics(self) -> dict[str, str]:
            return {
                "intent": "answer_question",
                "selected_provider": "ollama",
                "fallback_reason": "",
                "response_source": "ai",
            }

    class SequenceRecognizer(MockSpeechRecognizer):
        def __init__(self) -> None:
            super().__init__()
            self.results = [
                SpeechRecognitionResult("", is_final=True, provider="mock"),
                SpeechRecognitionResult(
                    "What is artificial intelligence?",
                    is_final=True,
                    confidence=0.9,
                    provider="mock",
                ),
            ]

        def recognize_audio(self, _audio: bytes, *, timeout: float | None = None):
            return self.results.pop(0)

    core = DiagnosticCore()
    messages: list[str] = []
    controller = VoiceController(
        core,
        recognizer=SequenceRecognizer(),
        tts=MockTextToSpeechEngine(),
        settings=Settings(voice_enabled=True),
        enabled=True,
    )
    controller.voice_debug = True
    controller.status_callback = messages.append
    session = VoiceSession(
        performance={
            "ai_generation_ms": 9876.0,
            "first_playback_start_ms": 8765.0,
        }
    )

    assert controller.process_audio(b"\x01\x00" * 800, session=session) == ""
    assert session.performance["turn_status"] == "empty_recognition"
    assert "ai_generation_ms" not in session.performance
    assert controller.process_audio(b"\x01\x00" * 800, session=session) == "A safe answer."
    assert core.calls == 1
    assert any("response_source=ai" in message for message in messages)
    assert any("provider=ollama" in message for message in messages)

    controller._emit_voice_debug(
        session,
        SpeechRecognitionResult(
            "My password is synthetic-password and email me at user@example.com.",
            is_final=True,
            confidence=0.8,
            provider="faster-whisper",
        ),
    )
    final_debug = messages[-1]
    assert "model=unavailable" in final_debug
    assert "beam_size=unavailable" in final_debug
    assert "vad=silero_lazy" in final_debug
    assert "vad_energy_threshold=0.0080" in final_debug
    assert "vad_neural_threshold=0.35" in final_debug
    assert "application=none" in final_debug
    assert "authorization_result=not_applicable" in final_debug
    assert "execution_result=not_applicable" in final_debug
    assert "synthetic-password" not in final_debug
    assert "user@example.com" not in final_debug
    assert "[email redacted]" in final_debug

    low_confidence = SpeechRecognitionResult(
        "What is artificial intelligence?",
        is_final=True,
        confidence=0.1,
        provider="faster-whisper",
    )
    assert controller._process_recognition_result_once(
        low_confidence, session
    ) == ""
    assert core.calls == 1
    assert "confidence below configured threshold" in messages[-1]


def test_faster_whisper_resamples_native_capture_to_16khz(tmp_path: Path) -> None:
    model_path, _ = _kokoro_files(tmp_path)

    class Model:
        received_sample_count = 0

        def transcribe(self, audio: numpy.ndarray, **_kwargs: object):
            self.received_sample_count = len(audio)
            return iter([SimpleNamespace(text="sample rate test", avg_logprob=0.0)]), object()

    model = Model()
    recognizer = FasterWhisperRecognizer(
        model_path=str(tmp_path),
        model_factory=lambda _path: model,
        sample_rate=48000,
    )

    result = recognizer.recognize_audio(array("h", [1000] * 480).tobytes())

    assert result.transcript == "sample rate test"
    assert model.received_sample_count == 160


def test_microphone_falls_back_to_device_native_sample_rate(monkeypatch) -> None:
    opened_rates: list[int] = []

    class FakeStream:
        def __init__(self, *, samplerate: int, **_kwargs: object) -> None:
            opened_rates.append(samplerate)
            if samplerate == 16000:
                raise RuntimeError("unsupported rate")

        def start(self) -> None:
            return None

        def stop(self) -> None:
            return None

        def close(self) -> None:
            return None

    monkeypatch.setitem(
        __import__("sys").modules,
        "sounddevice",
        SimpleNamespace(
            InputStream=FakeStream,
            query_devices=lambda *_args: {"default_samplerate": 48000},
        ),
    )
    audio_input = AudioInput(backend=SoundDeviceCaptureBackend())

    audio_input.start()

    assert opened_rates == [16000, 48000]
    assert audio_input.capture_sample_rate == 48000
    audio_input.stop()


def test_vad_detects_end_after_configured_silence_interval() -> None:
    detector = VoiceActivityDetector(silence_timeout=0.1, threshold=0.02)
    detector.process_frame(0.1)
    detector.last_activity = datetime.now(timezone.utc) - timedelta(seconds=0.2)

    assert detector.detect_speech_end(0.0) is True
    assert detector.speech_detected is False


def test_voice_preferences_persist_and_environment_overrides_user_config(
    tmp_path: Path, monkeypatch
) -> None:
    config = UserConfigStore(tmp_path / "user.json")
    for key in (
        "VOICE_ENABLED",
        "STT_PROVIDER",
        "TTS_PROVIDER",
        "TTS_VOICE",
        "TTS_FALLBACK_ENABLED",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(settings_module, "ENV_PATH", tmp_path / "missing.env")

    assert config_main(
        ["voice", "setup"],
        config_store=config,
        output=lambda _text: None,
    ) == 0
    loaded = Settings.from_env(user_config_store=UserConfigStore(config.path))

    assert loaded.voice_enabled is True
    assert loaded.stt_provider == "faster-whisper"
    assert loaded.tts_provider == "kokoro"
    assert loaded.tts_voice == "af_heart"
    assert set(VOICE_DEFAULTS).issubset(config.load())

    monkeypatch.setenv("TTS_PROVIDER", "mock")
    overridden = Settings.from_env(user_config_store=config)
    assert overridden.tts_provider == "mock"


def test_wake_setup_persists_small_en_and_wake_preferences_without_overwriting_ai(
    tmp_path: Path, monkeypatch
) -> None:
    config = UserConfigStore(tmp_path / "user.json")
    config.update({"ai_provider": "ollama"})
    monkeypatch.setattr(settings_module, "ENV_PATH", tmp_path / "missing.env")
    for key in (
        "VOICE_ENABLED",
        "VOICE_MODE",
        "STT_PROVIDER",
        "STT_MODEL",
        "STT_BEAM_SIZE",
        "WAKE_WORD",
        "WAKE_WORD_ENABLED",
        "WAKE_WORD_PROVIDER",
        "WAKE_WORD_MODEL",
        "WAKE_WORD_ASSET_DIR",
        "WAKE_WORD_THRESHOLD",
        "WAKE_WORD_TIMEOUT",
        "WAKE_WORD_COOLDOWN",
    ):
        monkeypatch.delenv(key, raising=False)

    assert config_main(
        ["wake", "setup"],
        config_store=config,
        output=lambda _text: None,
    ) == 0
    settings = Settings.from_env(user_config_store=UserConfigStore(config.path))
    values = config.load()

    assert settings.voice_mode == "wake-word"
    assert settings.wake_word_enabled is True
    assert settings.wake_word_provider == "openwakeword"
    assert settings.wake_word_model == "hey_jarvis"
    assert settings.wake_word_threshold == 0.5
    assert settings.stt_provider == "faster-whisper"
    assert settings.stt_model == str(default_whisper_download_root("small.en"))
    assert settings.stt_beam_size == 5
    assert settings.vad_silence_timeout == 0.7
    assert settings.vad_threshold == 0.008
    assert settings.vad_pre_roll_ms == 400
    assert settings.vad_min_speech_duration == 0.25
    assert settings.vad_neural_enabled is True
    assert settings.vad_neural_threshold == 0.35
    assert settings.tts_voice == "af_heart"
    assert settings.wake_word == "Hey JARVIS"
    assert values["ai_provider"] == "ollama"
    assert set(WAKE_WORD_DEFAULTS).issubset(values)


def test_wake_setup_persists_custom_sensitivity_without_overwriting_other_settings(
    tmp_path: Path, monkeypatch
) -> None:
    config = UserConfigStore(tmp_path / "user.json")
    config.update({"ai_provider": "ollama", "wake_word_threshold": 0.5})
    monkeypatch.setattr(settings_module, "ENV_PATH", tmp_path / "missing.env")
    monkeypatch.delenv("WAKE_WORD_THRESHOLD", raising=False)

    assert config_main(
        ["wake", "setup", "--threshold", "0.4"],
        config_store=config,
        output=lambda _text: None,
    ) == 0

    loaded = Settings.from_env(user_config_store=UserConfigStore(config.path))
    assert loaded.wake_word_threshold == 0.4
    assert config.load()["ai_provider"] == "ollama"


def test_wake_check_cli_uses_diagnostic_path_without_constructing_core(monkeypatch) -> None:
    settings_calls = []
    check_calls = []

    def fake_settings(cls, **kwargs):
        settings_calls.append(kwargs)
        return Settings(
            ai_operating_mode="offline",
            ai_offline_provider="ollama",
            voice_enabled=True,
            wake_word_enabled=True,
        )

    monkeypatch.setattr(
        jarvis_main.Settings, "from_env", classmethod(fake_settings)
    )
    monkeypatch.setattr(
        jarvis_main,
        "JarvisCore",
        lambda **_kwargs: pytest.fail("Wake check must not construct JARVIS Core."),
    )
    monkeypatch.setattr(
        voice_diagnostics,
        "run_wake_check",
        lambda settings: check_calls.append(settings.wake_word_enabled) or 0,
    )
    monkeypatch.setattr(jarvis_main.sys, "argv", ["main.py", "--wake-check"])

    with pytest.raises(SystemExit) as exit_info:
        jarvis_main.main()

    assert exit_info.value.code == 0
    assert settings_calls == [
        {
            "cli_overrides": {
                "voice_enabled": True,
                "wake_word_enabled": True,
            },
            "voice_diagnostics": True,
        }
    ]
    assert check_calls == [True]


def test_settings_resolve_default_model_paths_from_localappdata(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    monkeypatch.setattr(settings_module, "ENV_PATH", tmp_path / "missing.env")
    for key in ("STT_MODEL", "KOKORO_MODEL_PATH", "KOKORO_VOICES_PATH"):
        monkeypatch.delenv(key, raising=False)

    settings = Settings.from_env(user_config_store=UserConfigStore(tmp_path / "none.json"))

    assert settings.stt_model == str(
        tmp_path / "Local" / "JARVIS" / "models" / "whisper" / "small.en"
    )
    assert str(Path(settings.kokoro_model_path)).replace("/", "\\").endswith(
        r"JARVIS\models\kokoro\kokoro-v1.0.int8.onnx"
    )
    assert str(Path(settings.kokoro_voices_path)).replace("/", "\\").endswith(
        r"JARVIS\models\kokoro\voices-v1.0.bin"
    )


def test_faster_whisper_default_path_resolves_cached_localappdata_model(
    tmp_path: Path, monkeypatch
) -> None:
    local_app_data = tmp_path / "Local"
    snapshot = (
        local_app_data
        / "JARVIS"
        / "models"
        / "whisper"
        / "small.en"
        / "models--Systran--faster-whisper-small.en"
        / "snapshots"
        / "local-revision"
    )
    snapshot.mkdir(parents=True)
    for filename in ("config.json", "model.bin", "tokenizer.json"):
        (snapshot / filename).write_bytes(b"synthetic cached model")
    monkeypatch.setenv("LOCALAPPDATA", str(local_app_data))

    recognizer = FasterWhisperRecognizer()

    assert recognizer._resolved_model_path() == snapshot.resolve()


def test_tts_fallback_uses_pyttsx3_after_kokoro_failure() -> None:
    class FailedKokoro(TextToSpeechEngine):
        def __init__(self) -> None:
            super().__init__(name="kokoro", voice="af_heart")

        def speak(self, text: str) -> SpeechOutput:
            return SpeechOutput(
                text=text,
                provider=self.name,
                error=SpeechProviderError(
                    self.name, "model_unavailable", "model unavailable"
                ),
            )

        def interrupt(self) -> None:
            self.cancel()

        def cancel(self) -> None:
            self.state = "STOPPED"

        def finish(self) -> None:
            self.state = "IDLE"

    fallback = MockTextToSpeechEngine(name="pyttsx3")
    controller = VoiceController(
        JarvisCore(),
        settings=Settings(
            tts_provider="kokoro",
            tts_fallback_enabled=True,
            tts_fallback_provider="pyttsx3",
        ),
        tts_registry=TextToSpeechRegistry([FailedKokoro(), fallback]),
    )

    output = controller._speak_text("A safe response.")

    assert output.error is None
    assert output.provider == "pyttsx3"
    assert fallback.last_output is not None


def test_playback_cancellation_stops_inflight_local_playback(
    tmp_path: Path,
) -> None:
    model_path, voices_path = _kokoro_files(tmp_path)
    playback_started = threading.Event()
    playback_stopped = threading.Event()

    def play(_samples: object, _sample_rate: int, _device: str) -> None:
        playback_started.set()
        playback_stopped.wait(1.0)

    provider = KokoroOnnxSpeechEngine(
        model_path=str(model_path),
        voices_path=str(voices_path),
        model_factory=lambda _model, _voices: FakeKokoro(),
        playback_factory=play,
        playback_stop=playback_stopped.set,
    )
    outputs: list[SpeechOutput] = []
    worker = threading.Thread(target=lambda: outputs.append(provider.speak("Hello.")))
    worker.start()

    assert playback_started.wait(1.0)
    provider.cancel()
    worker.join(timeout=1.0)

    assert not worker.is_alive()
    assert outputs[0].metadata["cancelled"] is True


def test_voice_requests_use_core_context_and_local_voice_commands() -> None:
    core = JarvisCore()
    controller = VoiceController(
        core,
        recognizer=MockSpeechRecognizer(),
        tts=MockTextToSpeechEngine(),
        settings=Settings(voice_enabled=True),
    )
    core.voice_controller = controller
    core.start()
    session = controller.start_session()
    conversation_id = controller.dialogue_conversation_id

    controller.process_transcript("What is your name?", session=session)
    controller.process_transcript("Do you remember the last question?", session=session)

    assert core.get_conversation_status(conversation_id)["turn_count"] >= 2
    processed_count = len(session.processed_transcripts)
    response = controller.process_transcript("exit voice mode", session=session)

    assert response == "Goodbye."
    assert len(session.processed_transcripts) == processed_count + 1
    assert session.termination_reason == "user_exit"
    core.shutdown()


def test_voice_core_uses_hybrid_gemini_and_local_ollama_routes() -> None:
    class RecordingProvider(BaseModelProvider):
        def __init__(self, name: str, *, fail_once: bool = False) -> None:
            super().__init__(name=name)
            self.calls = 0
            self.fail_once = fail_once

        def generate(self, request):
            self.calls += 1
            if self.fail_once:
                self.fail_once = False
                raise ProviderUnavailableError("synthetic offline failure")
            return ModelResponse(
                content="Voice response.",
                model=request.model or f"{self.name}-model",
                provider=self.name,
            )

    core = JarvisCore(settings=Settings(voice_enabled=True))
    hybrid_settings = Settings(
        ai_operating_mode="hybrid",
        ai_provider="gemini",
        ai_online_provider="gemini",
        ai_offline_provider="ollama",
        ai_local_fallback_enabled=True,
        ai_private_requests_local_only=True,
    )
    online = RecordingProvider("gemini", fail_once=True)
    local = RecordingProvider("ollama")
    core.orchestrator = __import__(
        "app.ai.orchestrator", fromlist=["AIOrchestrator"]
    ).AIOrchestrator(
        provider=online,
        settings=hybrid_settings,
        retry_policy={"max_retries": 0},
    )
    core.orchestrator._offline_provider = local
    core.conversation_engine.orchestrator = core.orchestrator
    controller = VoiceController(
        core,
        recognizer=MockSpeechRecognizer(),
        tts=MockTextToSpeechEngine(),
        settings=Settings(voice_enabled=True),
    )
    core.voice_controller = controller
    core.start()
    session = controller.start_session()

    controller.process_transcript("Tell me a public fact.", session=session)
    assert online.calls == 1
    assert local.calls == 1

    controller.process_transcript("Tell me another public fact.", session=session)
    assert online.calls == 2
    controller.process_transcript("Keep this private: my local note.", session=session)
    assert local.calls == 2
    assert online.calls == 2
    core.shutdown()


def test_voice_task_still_requires_existing_confirmation_boundary() -> None:
    core = JarvisCore(settings=Settings(voice_enabled=True))
    controller = VoiceController(
        core,
        recognizer=MockSpeechRecognizer(),
        tts=MockTextToSpeechEngine(),
        settings=Settings(voice_enabled=True),
    )
    core.voice_controller = controller
    core.start()
    session = controller.start_session()
    core.task_engine.submit = lambda *_args, **_kwargs: TaskResult(
        plan_id="synthetic-plan",
        status=TaskStatus.CONFIRMATION_REQUIRED,
        message="Please confirm this operation.",
        metadata={"confirmation_token": "synthetic-confirmation-token"},
    )

    response = controller.process_transcript(
        "Create a folder called test.", session=session
    )

    assert "confirm" in response.casefold()
    assert core.get_conversation_status(
        controller.dialogue_conversation_id
    )["pending_confirmation"] is True
    assert "synthetic-confirmation-token" not in response
    core.shutdown()

def test_pause_requires_real_paused_microphone_then_resumes_and_cleans_up() -> None:
    microphone = MockAudioInput()
    controller = VoiceController(
        JarvisCore(),
        recognizer=MockSpeechRecognizer(),
        tts=MockTextToSpeechEngine(),
        audio_stream=AudioStreamManager(microphone),
        settings=Settings(
            voice_enabled=True,
            voice_conversation_timeout=30.0,
            voice_max_session_duration=60.0,
        ),
    )
    completed = threading.Event()
    sessions = []
    worker = threading.Thread(
        target=lambda: (sessions.append(controller.run_conversation()), completed.set())
    )
    worker.start()
    assert controller.wait_until_listening(timeout=1.0)

    assert controller.resume_listening() is False
    assert controller.pause_listening() is True
    deadline = time.monotonic() + 1.0
    while not controller._paused_event.is_set() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert controller._paused_event.is_set()
    assert microphone.started is False
    assert controller.resume_listening() is True

    deadline = time.monotonic() + 1.0
    while not microphone.started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert microphone.started is True
    assert controller.cancel_active_session() is True
    worker.join(timeout=1.0)

    assert completed.is_set()
    assert sessions[0].termination_reason == "cancelled"
    assert microphone.closed is True


def test_speech_output_mutes_microphone_and_does_not_log_private_transcript(
    caplog,
) -> None:
    microphone = MockAudioInput()

    class CheckingTTS(MockTextToSpeechEngine):
        def speak(self, text: str) -> SpeechOutput:
            assert microphone.started is True
            assert microphone.capture_enabled is False
            return super().speak(text)

    controller = VoiceController(
        JarvisCore(),
        recognizer=MockSpeechRecognizer(),
        tts=CheckingTTS(),
        audio_stream=AudioStreamManager(microphone),
        settings=Settings(voice_enabled=True),
    )
    session = controller.start_session()
    controller.start_listening(session)
    private_transcript = "my private phrase synthetic-value"

    controller.process_transcript(private_transcript, session=session)

    assert private_transcript not in caplog.text
    assert microphone.started is True
    assert microphone.capture_enabled is True
    controller.stop_session(session.session_id)
    assert microphone.closed is True


def test_voice_cli_uses_explicit_voice_override_without_text_startup(
    monkeypatch,
) -> None:
    calls: list[object] = []

    class FakeController:
        status_callback = None
        voice_debug = False
        performance_diagnostics = False

        def __init__(self) -> None:
            self.pause_listening = lambda: None
            self.resume_listening = lambda: None
            self.stop_playback = lambda: None
            self.cancel_active_session = lambda: None

    class FakeCore:
        def __init__(self, *, settings: Settings) -> None:
            calls.append(settings)
            self.voice_controller = FakeController()
            calls.append(self.voice_controller)

        def start(self) -> None:
            calls.append("start")

        def run_voice_conversation(self, *, interactive: bool = False) -> None:
            calls.append(("voice", interactive))

        def shutdown(self) -> None:
            calls.append("shutdown")

    monkeypatch.setattr(jarvis_main, "JarvisCore", FakeCore)
    monkeypatch.setattr(
        jarvis_main.Settings,
        "from_env",
        classmethod(
            lambda _cls, **kwargs: (
                calls.append(kwargs) or Settings(voice_enabled=True)
            )
        ),
    )
    monkeypatch.setattr(
        jarvis_main.sys,
        "argv",
        ["main.py", "--voice", "--voice-debug"],
    )
    monkeypatch.setattr(jarvis_main.sys.stdin, "isatty", lambda: False)

    jarvis_main.main()

    overrides = calls[0]["cli_overrides"]
    assert overrides["voice_enabled"] is True
    assert overrides["voice_mode"] == "continuous-listening"
    assert calls[2].voice_debug is True
    assert ("voice", True) in calls
    assert "shutdown" in calls


def test_windows_keyboard_controls_pause_resume_stop_and_exit(monkeypatch) -> None:
    calls: list[str] = []
    keys = ["p", "r", "s", "q"]
    fake_msvcrt = SimpleNamespace(
        kbhit=lambda: bool(keys),
        getwch=lambda: keys.pop(0),
    )
    monkeypatch.setattr(jarvis_main.os, "name", "nt")
    monkeypatch.setattr(
        jarvis_main.sys,
        "stdin",
        SimpleNamespace(isatty=lambda: True),
    )
    monkeypatch.setitem(__import__("sys").modules, "msvcrt", fake_msvcrt)
    controller = SimpleNamespace(
        pause_listening=lambda: calls.append("pause"),
        resume_listening=lambda: calls.append("resume"),
        stop_playback=lambda: calls.append("stop"),
        cancel_active_session=lambda: calls.append("exit"),
    )

    worker = jarvis_main._start_voice_keyboard_controls(
        controller, threading.Event()
    )

    assert worker is not None
    worker.join(timeout=1.0)
    assert calls == ["pause", "resume", "stop", "exit"]


def test_wake_keyboard_exit_stops_the_wake_loop(monkeypatch) -> None:
    calls = []
    keys = ["p", "r", "s", "q"]
    fake_msvcrt = SimpleNamespace(
        kbhit=lambda: bool(keys),
        getwch=lambda: keys.pop(0),
    )
    monkeypatch.setattr(jarvis_main.os, "name", "nt")
    monkeypatch.setattr(
        jarvis_main.sys,
        "stdin",
        SimpleNamespace(isatty=lambda: True),
    )
    monkeypatch.setitem(__import__("sys").modules, "msvcrt", fake_msvcrt)
    controller = SimpleNamespace(
        pause_listening=lambda: calls.append("pause"),
        resume_listening=lambda: calls.append("resume"),
        stop_playback=lambda: calls.append("stop"),
        stop_wake_word=lambda: calls.append("wake-stop"),
        cancel_active_session=lambda: calls.append("cancel"),
    )

    worker = jarvis_main._start_voice_keyboard_controls(
        controller, threading.Event(), wake_word=True
    )

    assert worker is not None
    worker.join(timeout=1.0)
    assert calls == ["pause", "resume", "stop", "wake-stop"]


def test_text_mode_never_starts_voice_even_if_voice_is_configured(
    monkeypatch,
) -> None:
    calls: list[str] = []

    class FakeController:
        status_callback = None

    class FakeCore:
        def __init__(self, *, settings: Settings) -> None:
            assert settings.voice_enabled is True
            self.running = True
            self.voice_controller = FakeController()

        def start(self) -> None:
            calls.append("start")

        def receive_input(self, _text: str) -> str:
            calls.append("text")
            return "text response"

        def run_voice_conversation(self) -> None:
            calls.append("voice")

        def shutdown(self) -> None:
            calls.append("shutdown")

    monkeypatch.setattr(jarvis_main, "JarvisCore", FakeCore)
    monkeypatch.setattr(
        jarvis_main.Settings,
        "from_env",
        classmethod(lambda _cls, **_kwargs: Settings(voice_enabled=True)),
    )
    monkeypatch.setattr(jarvis_main.sys, "argv", ["main.py"])
    monkeypatch.setattr("builtins.input", lambda _prompt: "exit")

    jarvis_main.main()

    assert calls == ["start", "shutdown"]


def test_voice_launcher_uses_project_relative_entry_and_user_venv() -> None:
    launcher = (
        Path(__file__).resolve().parents[1] / "start-jarvis-voice.cmd"
    ).read_text(encoding="utf-8")

    assert "%LOCALAPPDATA%\\JARVIS\\venvs\\prototype\\Scripts\\python.exe" in launcher
    assert '"main.py" --voice' in launcher
    assert "purus" not in launcher.casefold()


def test_wake_launcher_uses_project_relative_entry_and_user_venv() -> None:
    launcher = (
        Path(__file__).resolve().parents[1] / "start-jarvis-wake.cmd"
    ).read_text(encoding="utf-8")

    assert "%LOCALAPPDATA%\\JARVIS\\venvs\\prototype\\Scripts\\python.exe" in launcher
    assert '"main.py" --wake-word' in launcher
    assert "purus" not in launcher.casefold()


def test_wake_word_cli_enables_only_the_explicit_wake_mode(monkeypatch) -> None:
    calls = []
    overrides = {}

    class FakeController:
        performance_diagnostics = False
        voice_debug = False
        status_callback = None

    class FakeCore:
        def __init__(self, *, settings) -> None:
            assert settings.wake_word_provider == "openwakeword"
            self.voice_controller = FakeController()

        def start(self) -> None:
            calls.append("start")

        def start_wake_word(self):
            calls.append("wake")
            return SimpleNamespace(value="STOPPED")

        def shutdown(self) -> None:
            calls.append("shutdown")

    settings = Settings(
        voice_enabled=True,
        wake_word_enabled=True,
        wake_word_provider="openwakeword",
        voice_mode="wake-word",
    )

    def fake_from_env(cls, **kwargs):
        overrides.update(kwargs["cli_overrides"])
        return settings

    monkeypatch.setattr(jarvis_main.Settings, "from_env", classmethod(fake_from_env))
    monkeypatch.setattr(jarvis_main, "JarvisCore", FakeCore)
    monkeypatch.setattr(
        jarvis_main,
        "_start_voice_keyboard_controls",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(jarvis_main.sys, "argv", ["main.py", "--wake-word"])

    jarvis_main.main()

    assert overrides["voice_enabled"] is True
    assert overrides["voice_mode"] == "wake-word"
    assert overrides["wake_word_enabled"] is True
    assert calls == ["start", "wake", "shutdown"]


def test_voice_check_runs_offline_without_constructing_core(monkeypatch) -> None:
    settings_calls = []
    check_calls = []

    def fake_settings(cls, **kwargs):
        settings_calls.append(kwargs)
        return Settings(
            ai_operating_mode="offline",
            ai_offline_provider="ollama",
            voice_enabled=True,
        )

    monkeypatch.setattr(
        jarvis_main.Settings, "from_env", classmethod(fake_settings)
    )
    monkeypatch.setattr(
        jarvis_main,
        "JarvisCore",
        lambda **_kwargs: pytest.fail("Voice check must not construct JARVIS Core."),
    )
    monkeypatch.setattr(
        "app.voice.diagnostics.run_voice_check",
        lambda settings, *, playback=False: check_calls.append(
            (settings.ai_operating_mode, settings.ai_offline_provider, playback)
        )
        or 0,
    )
    monkeypatch.setattr(
        jarvis_main.sys,
        "argv",
        ["main.py", "--voice-check", "--voice-check-playback"],
    )

    with pytest.raises(SystemExit) as exit_info:
        jarvis_main.main()

    assert exit_info.value.code == 0
    assert settings_calls == [
        {
            "cli_overrides": {"voice_enabled": True},
            "voice_diagnostics": True,
        }
    ]
    assert check_calls == [("offline", "ollama", True)]


def test_voice_check_cli_runs_diagnostic_with_mock_audio_and_isolated_ai(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    model_root = tmp_path / "small.en"
    snapshot = (
        model_root
        / "models--Systran--faster-whisper-small.en"
        / "snapshots"
        / "test-revision"
    )
    snapshot.mkdir(parents=True)
    for filename in ("config.json", "model.bin", "tokenizer.json"):
        (snapshot / filename).write_bytes(b"cached")
    monkeypatch.setattr(settings_module, "ENV_PATH", tmp_path / "missing.env")
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(tmp_path / "private-config.json"))
    monkeypatch.setenv("AI_OFFLINE_PROVIDER", "ollama")
    monkeypatch.setenv("AI_OPERATING_MODE", "hybrid")
    monkeypatch.setenv("AI_ONLINE_PROVIDER", "gemini")
    monkeypatch.setenv("AI_PRIVATE_REQUESTS_LOCAL_ONLY", "invalid")
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-diagnostic-key")
    monkeypatch.setenv("STT_PROVIDER", "faster-whisper")
    monkeypatch.setenv("STT_MODEL", str(model_root))
    monkeypatch.setattr(
        jarvis_main.sys,
        "argv",
        ["main.py", "--voice-check", "--voice-check-playback"],
    )
    monkeypatch.setattr(
        jarvis_main,
        "JarvisCore",
        lambda **_kwargs: pytest.fail("Voice check must not construct JARVIS Core."),
    )
    monkeypatch.setattr(
        settings_module,
        "WindowsCredentialStore",
        lambda: pytest.fail("Voice check must not access the credential store."),
    )

    audio = array("h", [1000] * 480).tobytes()
    transcribed: list[bytes] = []
    played: list[tuple[int, bool]] = []
    class FakeRecognizer:
        sample_rate = 16000
        channels = 1

        def __init__(self, **_kwargs) -> None:
            pass

        def _model_identifier(self) -> str:
            return "small.en"

        def warm_up(self) -> float:
            return 0.0

        def recognize_audio(self, captured: bytes, *, timeout=None):
            transcribed.append(captured)
            return SpeechRecognitionResult(
                "offline diagnostic transcript",
                is_final=True,
                confidence=0.9,
                provider="faster-whisper",
            )

    class FakeStream:
        def __init__(self, _microphone) -> None:
            self.frames = iter((audio, audio, audio))

        def start_stream(self) -> None:
            pass

        def read_chunk(self, *, timeout: float) -> bytes:
            return next(self.frames, b"")

        def release(self) -> None:
            pass

    class FakeVad:
        silence_timeout = 0.7
        last_speech_duration_seconds = 0.3
        neural_vad_error = None
        _neural_vad_loaded = True

        def __init__(self, **_kwargs) -> None:
            self.states = iter(("start", "active", "end"))

        def process_audio_frame(self, _chunk: bytes, *, sample_rate: int) -> str:
            return next(self.states)

        def take_pre_roll(self) -> list[bytes]:
            return [audio]

    class FakeController:
        def __init__(self, _core, *, recognizer, **_kwargs) -> None:
            self.recognizer = recognizer

        def _recognize_audio(self, captured: bytes):
            return self.recognizer.recognize_audio(captured)

    monkeypatch.setattr(
        voice_diagnostics,
        "FasterWhisperRecognizer",
        FakeRecognizer,
    )
    monkeypatch.setattr(
        voice_diagnostics,
        "SoundDeviceAudioDeviceManager",
        lambda: SimpleNamespace(list_input_devices=lambda: []),
    )
    monkeypatch.setattr(
        voice_diagnostics,
        "AudioInput",
        lambda **_kwargs: SimpleNamespace(
            capture_sample_rate=16000,
            capture_channels=1,
        ),
    )
    monkeypatch.setattr(voice_diagnostics, "AudioStreamManager", FakeStream)
    monkeypatch.setattr(voice_diagnostics, "VoiceActivityDetector", FakeVad)
    monkeypatch.setattr(voice_diagnostics, "VoiceController", FakeController)
    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(
            play=lambda _samples, *, samplerate, blocking: played.append(
                (samplerate, blocking)
            )
        ),
    )
    with pytest.raises(SystemExit) as exit_info:
        jarvis_main.main()

    output = capsys.readouterr().out
    assert exit_info.value.code == 0
    assert transcribed == [audio * 3, audio * 3, audio * 3]
    assert played == [(16000, True)]
    assert output.count("offline diagnostic transcript") == 3


def test_voice_check_compares_identical_in_memory_audio_without_ai_or_hardware(
    tmp_path: Path, monkeypatch
) -> None:
    model_root = tmp_path / "small.en"
    snapshot = (
        model_root
        / "models--Systran--faster-whisper-small.en"
        / "snapshots"
        / "test-revision"
    )
    snapshot.mkdir(parents=True)
    for filename in ("config.json", "model.bin", "tokenizer.json"):
        (snapshot / filename).write_bytes(b"cached")
    audio = array("h", [1000] * 480).tobytes()
    received_audio = []
    output = []

    class FakeRecognizer:
        def __init__(self, **_kwargs) -> None:
            self.sample_rate = 16000
            self.channels = 1

        def _model_identifier(self):
            return "small.en"

        def warm_up(self):
            return 0.0

        def recognize_audio(self, captured, *, timeout=None):
            received_audio.append(captured)
            return SpeechRecognitionResult(
                "local test transcript",
                is_final=True,
                confidence=0.9,
                provider="faster-whisper",
            )

    class FakeStream:
        def __init__(self, _microphone):
            self.frames = iter((audio, audio, audio))

        def start_stream(self):
            return None

        def read_chunk(self, *, timeout):
            return next(self.frames, b"")

        def release(self):
            return None

    class FakeVad:
        silence_timeout = 0.7
        last_speech_duration_seconds = 0.3
        neural_vad_error = None
        _neural_vad_loaded = True

        def __init__(self, **_kwargs) -> None:
            self.states = iter(("start", "active", "end"))

        def process_audio_frame(self, _chunk, *, sample_rate):
            return next(self.states)

        def take_pre_roll(self):
            return [audio]

    class FakeController:
        def __init__(self, _core, *, recognizer, **_kwargs):
            self.recognizer = recognizer

        def _recognize_audio(self, captured):
            received_audio.append(captured)
            return SpeechRecognitionResult(
                "local test transcript",
                is_final=True,
                confidence=0.9,
                provider="faster-whisper",
            )

    monkeypatch.setattr(voice_diagnostics, "FasterWhisperRecognizer", FakeRecognizer)
    monkeypatch.setattr(
        voice_diagnostics,
        "SoundDeviceAudioDeviceManager",
        lambda: SimpleNamespace(
            list_input_devices=lambda: [
                SimpleNamespace(device_id="0", name="Mock microphone", is_default=True)
            ]
        ),
    )
    monkeypatch.setattr(
        voice_diagnostics,
        "AudioInput",
        lambda **_kwargs: SimpleNamespace(
            capture_sample_rate=16000, capture_channels=1
        ),
    )
    monkeypatch.setattr(voice_diagnostics, "AudioStreamManager", FakeStream)
    monkeypatch.setattr(voice_diagnostics, "VoiceActivityDetector", FakeVad)
    monkeypatch.setattr(voice_diagnostics, "VoiceController", FakeController)

    result = voice_diagnostics.run_voice_check(
        Settings(
            stt_provider="faster-whisper",
            stt_model=str(model_root),
            stt_language="en",
            stt_beam_size=1,
            vad_min_speech_duration=0.25,
        ),
        output=output.append,
        sleep=lambda _seconds: None,
    )

    assert result == 0
    assert received_audio == [audio * 3, audio * 3, audio * 3]
    assert sum("local test transcript" in line for line in output) == 3
    assert any("No AI provider or action executor was called." in line for line in output)


def test_voice_package_imports_first_in_a_fresh_interpreter() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from app.voice.local_providers import FasterWhisperRecognizer; "
            "from app.core import JarvisCore; "
            "print(FasterWhisperRecognizer.__name__, JarvisCore.__name__)",
        ],
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "FasterWhisperRecognizer JarvisCore"


def test_audio_silence_is_ignored_before_whisper_invocation() -> None:
    class CountingWhisper(FasterWhisperRecognizer):
        def __init__(self) -> None:
            super().__init__(model_path="unused")
            self.calls = 0

        def recognize_audio(self, audio: bytes, *, timeout: float | None = None):
            self.calls += 1
            return SpeechRecognitionResult(
                transcript="should not happen",
                is_final=True,
                provider=self.provider,
            )

    recognizer = CountingWhisper()
    controller = VoiceController(
        JarvisCore(),
        recognizer=recognizer,
        tts=MockTextToSpeechEngine(),
        settings=Settings(voice_enabled=True, stt_provider="faster-whisper"),
    )

    assert controller.process_audio(b"\x00\x00" * 800) == ""
    assert recognizer.calls == 0
