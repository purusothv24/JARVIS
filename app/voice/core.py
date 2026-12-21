from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha256
from inspect import signature
from math import sqrt
import re
from queue import Empty, Full, Queue
from threading import Event as ThreadEvent, Lock, Thread
from time import monotonic
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from uuid import uuid4

from app.core.event import Event, EventRouter, EventType


class VoiceState(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    PROCESSING = "PROCESSING"
    SPEAKING = "SPEAKING"
    PAUSED = "PAUSED"
    INTERRUPTED = "INTERRUPTED"
    ERROR = "ERROR"
    STOPPED = "STOPPED"


class VoiceMode(str, Enum):
    PUSH_TO_TALK = "push-to-talk"
    CONTINUOUS_LISTENING = "continuous-listening"
    WAKE_WORD = "wake-word"


class AudioStreamState(str, Enum):
    STOPPED = "stopped"
    ACTIVE = "active"
    ERROR = "error"


class WakeWordState(str, Enum):
    IDLE = "IDLE"
    WAKE_LISTENING = "WAKE_LISTENING"
    PAUSED = "PAUSED"
    WAKE_DETECTED = "WAKE_DETECTED"
    VOICE_CONVERSATION = "VOICE_CONVERSATION"
    RETURN_TO_WAKE_LISTENING = "RETURN_TO_WAKE_LISTENING"
    ERROR = "ERROR"
    STOPPED = "STOPPED"


@dataclass(slots=True)
class WakeWordError:
    provider: str
    code: str
    message: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"provider": self.provider, "code": self.code, "message": self.message, "details": dict(self.details)}


@dataclass(slots=True)
class WakeWordDetectionResult:
    detected: bool
    confidence: float = 0.0
    provider: str = "mock"
    error: Optional[WakeWordError] = None

    def __post_init__(self) -> None:
        self.confidence = max(0.0, min(1.0, float(self.confidence)))


@dataclass(slots=True)
class SpeechProviderError:
    provider: str
    code: str
    message: str
    retryable: bool = False
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "details": dict(self.details),
        }


@dataclass(slots=True)
class AudioDeviceInfo:
    device_id: str
    name: str
    kind: str = "input"
    is_default: bool = False
    available: bool = True


def _mono_pcm16_bytes(indata: Any) -> bytes:
    import numpy

    samples = numpy.asarray(indata)
    if samples.dtype != numpy.int16:
        samples = samples.astype(numpy.int16)
    if samples.ndim > 1 and samples.shape[1] > 1:
        mono = numpy.rint(
            samples.astype(numpy.int32).mean(axis=1)
        ).clip(-32768, 32767).astype(numpy.int16)
        return mono.tobytes()
    return samples.reshape(-1).tobytes()


@dataclass(slots=True)
class AudioBuffer:
    max_chunks: int = 128
    _chunks: List[bytes] = field(default_factory=list, init=False)

    def append(self, chunk: bytes) -> None:
        if chunk:
            self._chunks.append(chunk)
            if len(self._chunks) > self.max_chunks:
                self._chunks = self._chunks[-self.max_chunks :]

    def read_all(self) -> bytes:
        payload = b"".join(self._chunks)
        self._chunks.clear()
        return payload

    def size(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._chunks.clear()


class SoundDeviceCaptureBackend:
    """Optional real microphone backend; sounddevice is imported only when capture starts."""

    def __init__(self) -> None:
        self._stream: Any = None

    def start(self, audio_input: "AudioInput", callback: Callable[[bytes], None]) -> None:
        try:
            import sounddevice
        except ImportError as exc:
            raise RuntimeError("Microphone capture requires the optional 'sounddevice' package.") from exc

        def receive(indata: Any, frames: int, timing: Any, status: Any) -> None:
            if status:
                audio_input.last_error = str(status)
            callback(_mono_pcm16_bytes(indata))

        configured_rate = audio_input.sample_rate
        try:
            device_id: Any = audio_input.device_id
            if isinstance(device_id, str) and device_id.isdigit():
                device_id = int(device_id)
            selected_device = device_id if device_id != "default" else None
            stream: Any = None
            try:
                stream = sounddevice.InputStream(
                    device=selected_device,
                    samplerate=configured_rate,
                    channels=audio_input.channels,
                    blocksize=audio_input.chunk_size,
                    dtype="int16",
                    callback=receive,
                )
                stream.start()
                audio_input.capture_sample_rate = configured_rate
                audio_input.capture_channels = 1
                self._stream = stream
            except Exception:
                try:
                    if stream is not None:
                        stream.close()
                except Exception:
                    pass
                device_info = sounddevice.query_devices(selected_device, "input")
                native_rate = int(round(float(device_info.get("default_samplerate", 0))))
                if native_rate <= 0 or native_rate == configured_rate:
                    raise
                stream = sounddevice.InputStream(
                    device=selected_device,
                    samplerate=native_rate,
                    channels=audio_input.channels,
                    blocksize=max(1, int(round(audio_input.chunk_size * native_rate / configured_rate))),
                    dtype="int16",
                    callback=receive,
                )
                stream.start()
                audio_input.capture_sample_rate = native_rate
                audio_input.capture_channels = 1
                self._stream = stream
        except Exception as exc:
            raise RuntimeError("Unable to open the configured microphone at a supported sample rate.") from exc

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()


class AudioInput:
    def __init__(
        self,
        device_id: str = "default",
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_size: int = 1024,
        enabled: bool = True,
        microphone_available: bool = True,
        *,
        backend: Optional[Any] = None,
    ) -> None:
        if sample_rate <= 0 or channels <= 0 or chunk_size <= 0:
            raise ValueError("Audio sample rate, channels, and chunk size must be positive.")
        self.device_id = device_id
        self.sample_rate = sample_rate
        self.capture_sample_rate = sample_rate
        self.channels = channels
        self.capture_channels = 1
        self.chunk_size = chunk_size
        self.enabled = enabled
        self.microphone_available = microphone_available
        self.backend = backend or SoundDeviceCaptureBackend()
        self.started = False
        self.closed = True
        self.capture_enabled = False
        self.last_error: Optional[str] = None
        self._chunks: Queue[bytes] = Queue(maxsize=32)
        self.dropped_chunks = 0

    def start(self) -> None:
        if not self.enabled:
            raise RuntimeError("Microphone input is disabled.")
        if not self.microphone_available:
            raise RuntimeError("Microphone is unavailable or permission was denied.")
        if self.started:
            self.set_capture_enabled(True)
            return
        self._chunks = Queue(maxsize=32)
        self.dropped_chunks = 0
        self.capture_enabled = True
        try:
            self.backend.start(self, self._queue_capture_chunk)
        except Exception:
            self.started = False
            self.closed = True
            self.capture_enabled = False
            raise
        self.started = True
        self.closed = False

    def stop(self) -> None:
        self.capture_enabled = False
        if self.started:
            try:
                self.backend.stop()
            finally:
                self.started = False
                self.closed = True

    close = stop

    def read_chunk(self, timeout: float = 0.0) -> bytes:
        if not self.started:
            return b""
        try:
            return self._chunks.get(timeout=max(0.0, timeout))
        except Empty:
            return b""

    def set_capture_enabled(self, enabled: bool) -> None:
        self.capture_enabled = bool(enabled and self.started)
        if self.capture_enabled:
            return
        self._discard_queued_audio()

    def _queue_capture_chunk(self, chunk: bytes) -> None:
        if not self.capture_enabled or not chunk:
            return
        try:
            self._chunks.put_nowait(chunk)
        except Full:
            self.dropped_chunks += 1
            try:
                self._chunks.get_nowait()
            except Empty:
                pass
            try:
                self._chunks.put_nowait(chunk)
            except Full:
                pass

    def _discard_queued_audio(self) -> None:
        while True:
            try:
                self._chunks.get_nowait()
            except Empty:
                return


@dataclass(slots=True)
class SpeechOutput:
    text: str
    provider: str = "mock"
    voice: str = "default"
    rate: float = 1.0
    pitch: float = 1.0
    volume: float = 0.8
    output_device: str = "default"
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[SpeechProviderError] = None


@dataclass(slots=True)
class SpeechRecognitionResult:
    transcript: str
    is_final: bool = False
    confidence: float = 0.0
    partial: bool = False
    provider: str = "mock"
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[SpeechProviderError] = None

    def __post_init__(self) -> None:
        self.confidence = max(0.0, min(1.0, float(self.confidence)))


@dataclass(slots=True)
class VoiceSession:
    session_id: str = field(default_factory=lambda: uuid4().hex)
    start_time: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    current_state: VoiceState = VoiceState.IDLE
    microphone_state: str = "ready"
    recognition_state: str = "idle"
    current_transcript: str = ""
    final_transcript: str = ""
    response_text: str = ""
    speaking_state: str = "idle"
    interruption_state: str = "none"
    errors: List[str] = field(default_factory=list)
    cancellation: bool = False
    termination_reason: Optional[str] = None
    interrupted: bool = False
    terminated: bool = False
    processed_transcripts: set[str] = field(default_factory=set)
    performance: Dict[str, float | str] = field(default_factory=dict)
    processing_guard: Lock = field(default_factory=Lock, repr=False)

    def set_state(self, new_state: VoiceState) -> VoiceState:
        if new_state == self.current_state:
            return self.current_state

        allowed = {
            VoiceState.IDLE: {VoiceState.LISTENING, VoiceState.PAUSED, VoiceState.STOPPED, VoiceState.IDLE, VoiceState.INTERRUPTED, VoiceState.ERROR},
            VoiceState.LISTENING: {VoiceState.IDLE, VoiceState.PROCESSING, VoiceState.PAUSED, VoiceState.STOPPED, VoiceState.ERROR, VoiceState.INTERRUPTED},
            VoiceState.PROCESSING: {VoiceState.LISTENING, VoiceState.SPEAKING, VoiceState.IDLE, VoiceState.PAUSED, VoiceState.STOPPED, VoiceState.ERROR},
            VoiceState.SPEAKING: {VoiceState.INTERRUPTED, VoiceState.IDLE, VoiceState.PAUSED, VoiceState.ERROR, VoiceState.STOPPED},
            VoiceState.PAUSED: {VoiceState.LISTENING, VoiceState.STOPPED, VoiceState.ERROR},
            VoiceState.INTERRUPTED: {VoiceState.LISTENING, VoiceState.IDLE, VoiceState.STOPPED},
            VoiceState.ERROR: {VoiceState.IDLE, VoiceState.STOPPED},
            VoiceState.STOPPED: {VoiceState.IDLE, VoiceState.STOPPED},
        }
        if new_state not in allowed.get(self.current_state, set()):
            raise ValueError(f"Invalid transition from {self.current_state} to {new_state}.")
        self.current_state = new_state
        if new_state == VoiceState.STOPPED:
            self.terminated = True
            self.termination_reason = self.termination_reason or "stopped"
        return self.current_state


class AudioStreamManager:
    def __init__(self, input_device: Optional[AudioInput] = None) -> None:
        self.input = input_device or AudioInput()
        self.buffer = AudioBuffer()
        self.stream_state = AudioStreamState.STOPPED

    def start_stream(self) -> None:
        self.input.start()
        self.stream_state = AudioStreamState.ACTIVE

    def stop_stream(self) -> None:
        try:
            self.input.stop()
        finally:
            self.buffer.clear()
            self.stream_state = AudioStreamState.STOPPED

    close = stop_stream
    release = stop_stream

    def read_chunk(self, timeout: float = 0.0) -> bytes:
        chunk = self.input.read_chunk(timeout=timeout)
        if chunk:
            self.buffer.append(chunk)
        return chunk

    def get_buffer(self) -> bytes:
        return self.buffer.read_all()


class VoiceActivityDetector:
    def __init__(
        self,
        silence_timeout: float = 0.4,
        threshold: float = 0.02,
        *,
        pre_roll_ms: int = 400,
        neural_enabled: bool = True,
        neural_threshold: float = 0.5,
        neural_vad_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        if (
            silence_timeout <= 0
            or not 0 < threshold <= 1
            or pre_roll_ms < 0
            or not 0 < neural_threshold <= 1
        ):
            raise ValueError("VAD silence, threshold, and pre-roll settings are invalid.")
        self.silence_timeout = silence_timeout
        self.threshold = threshold
        self.pre_roll_ms = pre_roll_ms
        self.neural_enabled = neural_enabled
        self.neural_threshold = neural_threshold
        self._neural_vad_factory = neural_vad_factory
        self._neural_vad: Any = None
        self._neural_vad_loaded = False
        self.neural_vad_error: Optional[str] = None
        self.speech_detected = False
        self.last_activity = datetime.now(timezone.utc)
        self.last_activity_monotonic = monotonic()
        self.noise_floor = min(threshold / 3.0, 0.01)
        self._pre_roll: deque[bytes] = deque(maxlen=14)
        self._speech_active_duration_seconds = 0.0
        self.last_speech_duration_seconds = 0.0

    def process_frame(self, amplitude: float) -> bool:
        amplitude = float(amplitude)
        speech = amplitude >= self.threshold
        if speech:
            self.speech_detected = True
            self.last_activity = datetime.now(timezone.utc)
            self.last_activity_monotonic = monotonic()
            return True
        return self.speech_detected

    def process_audio_frame(
        self, audio: bytes, *, sample_rate: int, now: Optional[float] = None
    ) -> str:
        """Return silence, start, active, pause, or end for a single PCM16 frame."""
        if not audio or sample_rate <= 0 or len(audio) < 2:
            return "silence"
        timestamp = monotonic() if now is None else now
        self._size_pre_roll(audio, sample_rate)
        level = self.audio_level(audio)

        if not self.speech_detected:
            self._pre_roll.append(audio)
            speech_active = self._is_speech(audio, sample_rate, level)
            if speech_active:
                self.speech_detected = True
                self.last_activity_monotonic = timestamp
                self.last_activity = datetime.now(timezone.utc)
                self._speech_active_duration_seconds = len(audio) / (
                    2 * sample_rate
                )
                return "start"
            self.noise_floor = min(
                max(0.001, self.noise_floor * 0.96 + level * 0.04),
                max(self.threshold, 0.04),
            )
            return "silence"

        if self._is_speech(audio, sample_rate, level, continuing=True):
            self.last_activity_monotonic = timestamp
            self.last_activity = datetime.now(timezone.utc)
            self._speech_active_duration_seconds += len(audio) / (
                2 * sample_rate
            )
            return "active"
        if timestamp - self.last_activity_monotonic >= self.silence_timeout:
            self.speech_detected = False
            self.last_speech_duration_seconds = (
                self._speech_active_duration_seconds
            )
            self._speech_active_duration_seconds = 0.0
            self._pre_roll.clear()
            return "end"
        return "pause"

    def _is_speech(
        self,
        audio: bytes,
        sample_rate: int,
        level: float,
        *,
        continuing: bool = False,
    ) -> bool:
        if self.neural_enabled:
            try:
                score = self._predict_neural_vad(audio, sample_rate)
            except Exception as exc:
                self.neural_vad_error = type(exc).__name__
                self.neural_enabled = False
            else:
                threshold = self.neural_threshold * (0.8 if continuing else 1.0)
                return score >= threshold
        energy_threshold = (
            max(self.threshold * 0.55, self.noise_floor * 1.5)
            if continuing
            else max(self.threshold, self.noise_floor * 1.5)
        )
        return level >= energy_threshold

    def _predict_neural_vad(self, audio: bytes, sample_rate: int) -> float:
        if not self._neural_vad_loaded:
            if self._neural_vad_factory is not None:
                self._neural_vad = self._neural_vad_factory()
            else:
                import importlib.util
                from pathlib import Path

                package = importlib.util.find_spec("openwakeword")
                if package is None or package.origin is None:
                    raise ImportError("OpenWakeWord Silero VAD is unavailable.")
                model_path = (
                    Path(package.origin).parent
                    / "resources"
                    / "models"
                    / "silero_vad.onnx"
                )
                if not model_path.is_file():
                    raise FileNotFoundError("The local Silero VAD model is unavailable.")
                from openwakeword.vad import VAD

                self._neural_vad = VAD(model_path=str(model_path), n_threads=1)
            self._neural_vad_loaded = True

        import numpy

        samples = numpy.frombuffer(
            audio[: len(audio) - (len(audio) % 2)], dtype=numpy.int16
        )
        if samples.size == 0:
            return 0.0
        if sample_rate != 16000:
            output_length = max(
                1, int(round(samples.size * 16000 / sample_rate))
            )
            samples = numpy.interp(
                numpy.linspace(0, max(0, samples.size - 1), output_length),
                numpy.arange(samples.size),
                samples.astype(numpy.float32),
            ).astype(numpy.int16)
        frame_size = 480
        remainder = samples.size % frame_size
        if remainder:
            samples = samples[: samples.size - remainder]
        if samples.size == 0:
            return 0.0
        return float(self._neural_vad.predict(samples, frame_size=frame_size))

    def take_pre_roll(self) -> List[bytes]:
        frames = list(self._pre_roll)
        self._pre_roll.clear()
        return frames

    def finish_active_speech(self) -> float:
        self.last_speech_duration_seconds = self._speech_active_duration_seconds
        return self.last_speech_duration_seconds

    def _size_pre_roll(self, audio: bytes, sample_rate: int) -> None:
        frame_samples = max(1, len(audio) // 2)
        frame_duration = frame_samples / sample_rate
        max_frames = max(1, int(round(self.pre_roll_ms / 1000 / frame_duration)))
        if self._pre_roll.maxlen != max_frames:
            self._pre_roll = deque(self._pre_roll, maxlen=max_frames)

    def detect_speech_start(self, amplitude: float) -> bool:
        return self.process_frame(amplitude)

    def detect_speech_end(self, amplitude: float) -> bool:
        if float(amplitude) >= self.threshold:
            self.process_frame(amplitude)
            return False
        if self.speech_detected and self.silence_detected((datetime.now(timezone.utc) - self.last_activity).total_seconds()):
            self.speech_detected = False
            return True
        return False

    def silence_detected(self, elapsed_seconds: float) -> bool:
        return elapsed_seconds >= self.silence_timeout

    def reset(self) -> None:
        self.speech_detected = False
        self.last_activity = datetime.now(timezone.utc)
        self.last_activity_monotonic = monotonic()
        self._pre_roll.clear()
        self._speech_active_duration_seconds = 0.0
        self.last_speech_duration_seconds = 0.0
        if self._neural_vad is not None:
            self._neural_vad.reset_states()

    @staticmethod
    def audio_level(audio: bytes) -> float:
        sample_count = len(audio) // 2
        if sample_count == 0:
            return 0.0
        samples = memoryview(audio[: sample_count * 2]).cast("h")
        energy = sum(sample * sample for sample in samples) / sample_count
        return sqrt(energy) / 32768.0


class _VoiceSpeechPipeline:
    _END = object()
    _WORKER_TIMEOUT_SECONDS = 120.0

    def __init__(self, controller: "VoiceController", session: VoiceSession) -> None:
        self.controller = controller
        self.session = session
        self._phrases: Queue[object] = Queue(maxsize=3)
        self._audio: Queue[object] = Queue(maxsize=3)
        self._cancelled = ThreadEvent()
        self._sentence_buffer = ""
        self._failed = False
        self._started = False
        self._tts_started = False
        self._threads: list[Thread] = []
        self.error: Optional[SpeechProviderError] = None
        self._speech_ended_at = session.performance.get("speech_ended_at")

    @property
    def has_output(self) -> bool:
        return self._started

    def __call__(self, delta: str) -> None:
        if self._cancelled.is_set() or not delta:
            return
        now = monotonic()
        if "ai_first_token_ms" not in self.session.performance:
            self._record_from_speech_end("ai_first_token_ms", now)
        self._sentence_buffer += delta
        while True:
            import re

            match = re.search(r"(?:[.!?][\"')\]]*\s+|\n+)", self._sentence_buffer)
            if match is None:
                break
            phrase = self._sentence_buffer[: match.end()].strip()
            self._sentence_buffer = self._sentence_buffer[match.end() :]
            self._enqueue_phrase(phrase)

    def on_stream_error(self) -> None:
        self._failed = True

    def finish(self) -> bool:
        if not self._failed:
            self._enqueue_phrase(self._sentence_buffer.strip())
        self._sentence_buffer = ""
        if not self._started:
            return False
        self._put(self._phrases, self._END)
        deadline = monotonic() + self._WORKER_TIMEOUT_SECONDS
        for thread in self._threads:
            thread.join(max(0.0, deadline - monotonic()))
        if any(thread.is_alive() for thread in self._threads):
            self.cancel()
            for thread in self._threads:
                thread.join(timeout=1.0)
            self.error = SpeechProviderError(
                self.controller.tts.name,
                "playback_timeout",
                "Local speech output exceeded its time limit.",
                retryable=True,
            )
        self.controller.tts.finish()
        if self._tts_started:
            self.controller.router.dispatch(
                Event(
                    EventType.TTS_FINISHED,
                    {"session_id": self.session.session_id},
                    source="voice_controller",
                )
            )
        self.session.performance["response_complete_ms"] = (
            self._elapsed_from_speech_end(monotonic())
        )
        self.session.performance["playback_finished_at"] = monotonic()
        return True

    def cancel(self) -> None:
        self._cancelled.set()
        try:
            self.controller.tts.cancel()
        except Exception:
            self.error = SpeechProviderError(
                self.controller.tts.name,
                "playback_cancel_failed",
                "Local speech playback could not be stopped cleanly.",
                retryable=True,
            )
            self.controller._notify_status(
                "ERROR | Playback could not be stopped cleanly"
            )
        finally:
            for target in (self._phrases, self._audio):
                self._discard(target)
                try:
                    target.put_nowait(self._END)
                except Full:
                    pass

    def _enqueue_phrase(self, phrase: str) -> None:
        from app.voice.local_providers import sanitize_speech_text

        safe_phrase = sanitize_speech_text(phrase)
        if not safe_phrase or self._cancelled.is_set():
            return
        if not self._started:
            self._started = True
            self._threads = [
                Thread(
                    target=self._synthesize_phrases,
                    name="jarvis-voice-synthesis",
                    daemon=True,
                ),
                Thread(
                    target=self._play_audio,
                    name="jarvis-voice-playback",
                    daemon=True,
                ),
            ]
            for thread in self._threads:
                thread.start()
        if "ai_first_phrase_ms" not in self.session.performance:
            self._record_from_speech_end("ai_first_phrase_ms", monotonic())
        self._put(self._phrases, safe_phrase)

    def _synthesize_phrases(self) -> None:
        from app.voice.local_providers import split_speech_chunks

        engine = self.controller.tts
        if hasattr(engine, "begin_streaming"):
            engine.begin_streaming()
        while not self._cancelled.is_set():
            item = self._get(self._phrases)
            if item is self._END or item is None:
                self._put(self._audio, self._END)
                return
            if not isinstance(item, str):
                continue
            max_chars = int(getattr(engine, "max_chunk_characters", 360))
            for text_chunk in split_speech_chunks(item, max_characters=max_chars):
                if self._cancelled.is_set():
                    break
                try:
                    if hasattr(engine, "synthesize_audio"):
                        started = monotonic()
                        samples, rate = engine.synthesize_audio(text_chunk)
                        if "tts_first_audio_ms" not in self.session.performance:
                            self._record_from_speech_end(
                                "tts_first_audio_ms", monotonic()
                            )
                            self.session.performance["first_tts_synthesis_ms"] = max(
                                0.0, (monotonic() - started) * 1000
                            )
                        self._put(
                            self._audio,
                            (text_chunk, samples, rate, None),
                        )
                    else:
                        self._put(self._audio, (text_chunk, None, 0, None))
                except Exception:
                    self._put(self._audio, (text_chunk, None, 0, "synthesis"))
        self._put(self._audio, self._END)

    def _play_audio(self) -> None:
        while not self._cancelled.is_set():
            item = self._get(self._audio)
            if item is self._END or item is None:
                return
            if not isinstance(item, tuple) or len(item) != 4:
                continue
            text, samples, rate, error = item
            if not isinstance(text, str):
                continue
            try:
                if self.session.current_state == VoiceState.PROCESSING:
                    self.session.set_state(VoiceState.SPEAKING)
                    self.session.speaking_state = "speaking"
                    self.controller._notify_status("SPEAKING | Microphone muted")
                if error is not None:
                    output = self._fallback_speak(text)
                elif samples is None:
                    self._mark_playback_started()
                    output = self.controller.tts.speak(text)
                    if output.error is not None:
                        self._mark_playback_started()
                        output = self._fallback_speak(text)
                else:
                    self._mark_playback_started()
                    self.controller.tts.play_audio(samples, int(rate))
                    output = SpeechOutput(text=text, provider=self.controller.tts.name)
                if output.error is not None:
                    self.error = output.error
            except Exception:
                self.error = SpeechProviderError(
                    self.controller.tts.name,
                    "playback_failed",
                    "Local speech playback failed.",
                    retryable=True,
                )
                self._cancelled.set()
                self.controller.tts.cancel()
                return

    def _mark_playback_started(self) -> None:
        if "first_playback_start_ms" not in self.session.performance:
            self._record_from_speech_end("first_playback_start_ms", monotonic())
        if not self._tts_started:
            self._tts_started = True
            self.controller.router.dispatch(
                Event(
                    EventType.TTS_STARTED,
                    {
                        "session_id": self.session.session_id,
                        "provider": self.controller.tts.name,
                    },
                    source="voice_controller",
                )
            )

    def _fallback_speak(self, text: str) -> SpeechOutput:
        fallback = self.controller.tts_fallback
        if fallback is None:
            return SpeechOutput(
                text=text,
                provider=self.controller.tts.name,
                error=SpeechProviderError(
                    self.controller.tts.name,
                    "synthesis_failed",
                    "Local speech synthesis failed and no fallback is available.",
                ),
            )
        output = fallback.speak(text)
        if output.error is None:
            fallback.finish()
        return output

    def _get(self, target: Queue[object]) -> object:
        while not self._cancelled.is_set():
            try:
                return target.get(timeout=0.1)
            except Empty:
                continue
        return self._END

    def _put(self, target: Queue[object], value: object) -> None:
        while not self._cancelled.is_set():
            try:
                target.put(value, timeout=0.1)
                return
            except Full:
                continue

    @staticmethod
    def _discard(target: Queue[object]) -> None:
        while True:
            try:
                target.get_nowait()
            except Empty:
                return

    def _record_from_speech_end(self, key: str, timestamp: float) -> None:
        self.session.performance[key] = self._elapsed_from_speech_end(timestamp)

    def _elapsed_from_speech_end(self, timestamp: float) -> float:
        if isinstance(self._speech_ended_at, float):
            return max(0.0, (timestamp - self._speech_ended_at) * 1000)
        return 0.0


class AudioDeviceManager:
    def __init__(self, input_devices: Optional[Sequence[AudioDeviceInfo]] = None, output_devices: Optional[Sequence[AudioDeviceInfo]] = None, *, available: bool = True) -> None:
        self.available = available
        self._input_devices = list(input_devices or [AudioDeviceInfo(device_id="default", name="Default Input", kind="input", is_default=True)])
        self._output_devices = list(output_devices or [AudioDeviceInfo(device_id="default", name="Default Output", kind="output", is_default=True)])
        self._selected_input = self._input_devices[0].device_id
        self._selected_output = self._output_devices[0].device_id

    def list_input_devices(self) -> List[AudioDeviceInfo]:
        return list(self._input_devices) if self.available else []

    def list_output_devices(self) -> List[AudioDeviceInfo]:
        return list(self._output_devices) if self.available else []

    def select_input_device(self, device_id: str) -> AudioDeviceInfo:
        for device in self._input_devices:
            if device.device_id == device_id:
                self._selected_input = device_id
                return device
        raise ValueError(f"Unknown input device: {device_id}")

    def select_output_device(self, device_id: str) -> AudioDeviceInfo:
        for device in self._output_devices:
            if device.device_id == device_id:
                self._selected_output = device_id
                return device
        raise ValueError(f"Unknown output device: {device_id}")

    def get_default_input_device(self) -> AudioDeviceInfo:
        for device in self._input_devices:
            if device.is_default:
                return device
        return self._input_devices[0]

    def get_default_output_device(self) -> AudioDeviceInfo:
        for device in self._output_devices:
            if device.is_default:
                return device
        return self._output_devices[0]

    def detect_default_devices(self) -> Tuple[AudioDeviceInfo, AudioDeviceInfo]:
        return self.get_default_input_device(), self.get_default_output_device()

    def is_available(self) -> bool:
        return self.available

    def handle_device_change(self, *, input_changed: bool = False, output_changed: bool = False) -> None:
        if input_changed or output_changed:
            return None


class SoundDeviceAudioDeviceManager(AudioDeviceManager):
    """Enumerates devices through the optional sounddevice/PortAudio backend."""

    def _query(self, kind: str) -> List[AudioDeviceInfo]:
        try:
            import sounddevice
        except ImportError as exc:
            raise RuntimeError("Audio device discovery requires the optional 'sounddevice' package.") from exc
        try:
            devices = sounddevice.query_devices()
            defaults = sounddevice.default.device
            default_index = defaults[0 if kind == "input" else 1]
            result = []
            for index, device in enumerate(devices):
                channel_key = "max_input_channels" if kind == "input" else "max_output_channels"
                if int(device.get(channel_key, 0)) > 0:
                    result.append(AudioDeviceInfo(device_id=str(index), name=str(device.get("name", f"{kind} device {index}")), kind=kind, is_default=index == default_index))
            return result
        except Exception as exc:
            raise RuntimeError(f"Unable to discover {kind} audio devices: {exc}") from exc

    def list_input_devices(self) -> List[AudioDeviceInfo]:
        return self._query("input")

    def list_output_devices(self) -> List[AudioDeviceInfo]:
        return self._query("output")

    def select_input_device(self, device_id: str) -> AudioDeviceInfo:
        device = next((item for item in self.list_input_devices() if item.device_id == device_id), None)
        if device is None:
            raise ValueError(f"Unknown input device: {device_id}")
        self._selected_input = device_id
        return device

    def select_output_device(self, device_id: str) -> AudioDeviceInfo:
        device = next((item for item in self.list_output_devices() if item.device_id == device_id), None)
        if device is None:
            raise ValueError(f"Unknown output device: {device_id}")
        self._selected_output = device_id
        return device


class TextToSpeechEngine:
    def __init__(self, name: str = "tts-engine", *, voice: str = "default", rate: float = 1.0, pitch: float = 1.0, volume: float = 0.8, output_device: str = "default") -> None:
        self.name = name
        self.voice = voice
        self.rate = rate
        self.pitch = pitch
        self.volume = volume
        self.output_device = output_device
        self.state = "IDLE"

    def speak(self, text: str) -> SpeechOutput:
        raise NotImplementedError

    def interrupt(self) -> None:
        raise NotImplementedError

    def cancel(self) -> None:
        raise NotImplementedError

    def finish(self) -> None:
        raise NotImplementedError

    def get_state(self) -> str:
        return self.state

    def get_status(self) -> Dict[str, Any]:
        return {
            "provider": self.name,
            "installed": True,
            "available": False,
            "model_available": None,
            "audio_device_available": None,
            "configuration_valid": True,
            "details": {"implementation": "abstract"},
        }


class SpeechRecognizer:
    _registry: Optional["SpeechRecognizerRegistry"] = None

    def __init__(self, name: str = "speech-recognizer", *, provider: str = "mock") -> None:
        self.name = name
        self.provider = provider

    def recognize_once(self, transcript: str, *, timeout: Optional[float] = None) -> SpeechRecognitionResult:
        raise NotImplementedError

    def recognize_audio(self, audio: bytes, *, timeout: Optional[float] = None) -> SpeechRecognitionResult:
        raise NotImplementedError

    def start_listening(self) -> None:
        raise NotImplementedError

    def stop_listening(self) -> None:
        raise NotImplementedError

    def cancel(self) -> None:
        raise NotImplementedError

    def get_status(self) -> Dict[str, Any]:
        return {
            "provider": self.name,
            "installed": True,
            "available": False,
            "model_available": None,
            "audio_device_available": None,
            "configuration_valid": True,
            "details": {"implementation": "abstract"},
        }

    @classmethod
    def registry(cls) -> "SpeechRecognizerRegistry":
        if cls._registry is None:
            cls._registry = SpeechRecognizerRegistry()
        return cls._registry

    @classmethod
    def register_provider(cls, provider: "SpeechRecognizer") -> "SpeechRecognizer":
        return cls.registry().register(provider)


class SpeechRecognizerRegistry:
    def __init__(self, providers: Optional[Sequence[SpeechRecognizer]] = None) -> None:
        self._providers: Dict[str, SpeechRecognizer] = {}
        for provider in providers or ():
            self.register(provider)

    def register(self, recognizer: SpeechRecognizer) -> SpeechRecognizer:
        self._providers[recognizer.name] = recognizer
        return recognizer

    def get(self, name: str) -> SpeechRecognizer:
        if name not in self._providers:
            raise KeyError(f"Unknown speech provider: {name}")
        return self._providers[name]

    def list_providers(self) -> List[str]:
        return sorted(self._providers)

    def get_status(self) -> Dict[str, Dict[str, Any]]:
        return {name: provider.get_status() for name, provider in sorted(self._providers.items())}


class TextToSpeechRegistry:
    def __init__(self, providers: Optional[Sequence[TextToSpeechEngine]] = None) -> None:
        self._providers: Dict[str, TextToSpeechEngine] = {}
        for provider in providers or ():
            self.register(provider)

    def register(self, provider: TextToSpeechEngine) -> TextToSpeechEngine:
        self._providers[provider.name] = provider
        return provider

    def get(self, name: str) -> TextToSpeechEngine:
        try:
            return self._providers[name]
        except KeyError as exc:
            raise KeyError(f"Unknown text-to-speech provider: {name}") from exc

    def list_providers(self) -> List[str]:
        return sorted(self._providers)

    def get_status(self) -> Dict[str, Dict[str, Any]]:
        return {name: provider.get_status() for name, provider in sorted(self._providers.items())}


class WakeWordDetector:
    def __init__(self, wake_phrase: str = "Hey JARVIS", *, threshold: float = 0.5, name: str = "wake-word") -> None:
        self.wake_phrase = wake_phrase
        self.name = name
        self.threshold = float(threshold)
        self.enabled = True
        self.is_listening = False
        self.last_error: Optional[WakeWordError] = None

    def start(self) -> None:
        self.is_listening = True
        self.last_error = None

    def stop(self) -> None:
        self.is_listening = False

    def cancel(self) -> None:
        self.stop()

    def is_available(self) -> bool:
        return True

    def detect(self, transcript: str) -> bool:
        raise NotImplementedError

    def detect_transcript(self, transcript: str) -> bool:
        raise NotImplementedError

    def detect_audio(self, audio: bytes) -> bool:
        raise NotImplementedError

    def detect_audio_result(self, audio: bytes) -> WakeWordDetectionResult:
        try:
            detected = self.detect_audio(audio)
            return WakeWordDetectionResult(detected, 1.0 if detected else 0.0, self.name)
        except Exception as exc:
            error = WakeWordError(self.name, "detection_failed", str(exc))
            self.last_error = error
            return WakeWordDetectionResult(False, provider=self.name, error=error)

    def get_status(self) -> Dict[str, Any]:
        return {
            "provider": self.name,
            "installed": True,
            "available": self.is_available(),
            "package_available": True,
            "model_available": True,
            "microphone_available": None,
            "configuration_valid": bool(self.wake_phrase) and 0.0 <= self.threshold <= 1.0,
            "enabled": self.enabled,
            "state": "WAKE_LISTENING" if self.is_listening else "IDLE",
        }

    def is_enabled(self) -> bool:
        return self.enabled


class WakeWordRegistry:
    def __init__(self, providers: Optional[Sequence[WakeWordDetector]] = None) -> None:
        self._providers: Dict[str, WakeWordDetector] = {}
        for provider in providers or ():
            self.register(provider)

    def register(self, provider: WakeWordDetector) -> WakeWordDetector:
        self._providers[provider.name] = provider
        return provider

    def get(self, name: str) -> WakeWordDetector:
        try:
            return self._providers[name]
        except KeyError as exc:
            raise KeyError(f"Unknown wake-word provider: {name}") from exc

    def list_providers(self) -> List[str]:
        return sorted(self._providers)

    def get_status(self) -> Dict[str, Dict[str, Any]]:
        return {name: provider.get_status() for name, provider in sorted(self._providers.items())}


class VoiceController:
    def __init__(
        self,
        core: Any,
        *,
        recognizer: Optional[SpeechRecognizer] = None,
        tts: Optional[TextToSpeechEngine] = None,
        wake_word_detector: Optional[WakeWordDetector] = None,
        enabled: Optional[bool] = None,
        voice_mode: VoiceMode | str | None = None,
        audio_manager: Optional[AudioDeviceManager] = None,
        router: Optional[EventRouter] = None,
        settings: Optional[Any] = None,
        recognizer_registry: Optional[SpeechRecognizerRegistry] = None,
        tts_registry: Optional[TextToSpeechRegistry] = None,
        wake_word_registry: Optional[WakeWordRegistry] = None,
        audio_stream: Optional[AudioStreamManager] = None,
        activity_detector: Optional[VoiceActivityDetector] = None,
    ) -> None:
        from app.config.settings import get_settings
        from app.voice.local_providers import (
            FasterWhisperRecognizer,
            KokoroOnnxSpeechEngine,
            Pyttsx3SpeechEngine,
            UnavailableSpeechRecognizer,
            UnavailableTextToSpeechEngine,
            default_whisper_download_root,
        )
        from app.voice.wake_word_providers import OpenWakeWordDetector, UnavailableWakeWordDetector
        from app.voice.providers import MockSpeechRecognizer, MockTextToSpeechEngine, MockWakeWordDetector

        self.core = core
        self.settings = settings or get_settings()
        self.enabled = bool(self.settings.voice_enabled) if enabled is None else enabled
        selected_mode = voice_mode if voice_mode is not None else getattr(self.settings, "voice_mode", VoiceMode.CONTINUOUS_LISTENING)
        self.voice_mode = VoiceMode(selected_mode) if isinstance(selected_mode, str) else selected_mode
        stt_name = getattr(self.settings, "stt_provider", "mock")
        tts_name = getattr(self.settings, "tts_provider", "mock")
        self.recognizer_registry = recognizer_registry or SpeechRecognizerRegistry(
            [
                MockSpeechRecognizer(name="mock"),
                FasterWhisperRecognizer(
                    model_path=(
                        getattr(self.settings, "stt_model", "")
                        or str(default_whisper_download_root())
                    ),
                    language=getattr(self.settings, "stt_language", "en"),
                    vocabulary_hint=getattr(
                        self.settings, "stt_vocabulary_hint", ""
                    ),
                    beam_size=getattr(self.settings, "stt_beam_size", 3),
                    no_speech_threshold=getattr(
                        self.settings, "stt_no_speech_threshold", 0.6
                    ),
                ),
            ]
        )
        self.tts_registry = tts_registry or TextToSpeechRegistry(
            [
                MockTextToSpeechEngine(
                    name="mock",
                    voice=getattr(self.settings, "tts_voice", "default"),
                    rate=getattr(self.settings, "tts_rate", 1.0),
                    pitch=getattr(self.settings, "tts_pitch", 1.0),
                    volume=getattr(self.settings, "tts_volume", 0.8),
                    output_device=getattr(self.settings, "output_device", "default"),
                ),
                Pyttsx3SpeechEngine(
                    voice=(
                        getattr(self.settings, "tts_fallback_voice", "default")
                        if tts_name != "pyttsx3"
                        or getattr(self.settings, "tts_voice", "default") == "af_heart"
                        else getattr(self.settings, "tts_voice", "default")
                    ),
                    rate=getattr(self.settings, "tts_rate", 1.0),
                    pitch=getattr(self.settings, "tts_pitch", 1.0),
                    volume=getattr(self.settings, "tts_volume", 0.8),
                    output_device=getattr(self.settings, "output_device", "default"),
                ),
                KokoroOnnxSpeechEngine(
                    model_path=getattr(self.settings, "kokoro_model_path", ""),
                    voices_path=getattr(self.settings, "kokoro_voices_path", ""),
                    voice=getattr(self.settings, "tts_voice", "af_heart"),
                    rate=getattr(self.settings, "tts_rate", 1.0),
                    language=getattr(self.settings, "tts_language", "en-us"),
                    output_device=getattr(self.settings, "output_device", "default"),
                ),
            ]
        )
        try:
            self.recognizer = recognizer or self.recognizer_registry.get(stt_name)
        except KeyError:
            self.recognizer = recognizer or UnavailableSpeechRecognizer(stt_name, f"STT provider '{stt_name}' is not registered.")
        try:
            self.tts = tts or self.tts_registry.get(tts_name)
        except KeyError:
            self.tts = tts or UnavailableTextToSpeechEngine(tts_name, f"TTS provider '{tts_name}' is not registered.")
        self.tts_fallback: Optional[TextToSpeechEngine] = None
        if (
            tts is None
            and getattr(self.settings, "tts_fallback_enabled", False)
            and tts_name != "mock"
            and getattr(self.settings, "tts_fallback_provider", "") != tts_name
        ):
            try:
                self.tts_fallback = self.tts_registry.get(
                    getattr(self.settings, "tts_fallback_provider", "pyttsx3")
                )
            except KeyError:
                self.tts_fallback = None
        wake_phrase = getattr(self.settings, "wake_word", "Jarvis")
        self.wake_word_detector = wake_word_detector or MockWakeWordDetector(wake_phrase=wake_phrase)
        self.wake_word_registry = wake_word_registry or WakeWordRegistry(
            [
                MockWakeWordDetector(
                    wake_phrase=wake_phrase,
                    threshold=getattr(self.settings, "wake_word_threshold", 0.5),
                ),
                OpenWakeWordDetector(
                    wake_phrase=wake_phrase,
                    model_path=getattr(self.settings, "wake_word_model", ""),
                    asset_dir=getattr(self.settings, "wake_word_asset_dir", ""),
                    threshold=getattr(self.settings, "wake_word_threshold", 0.5),
                ),
            ]
        )
        if wake_word_detector is None:
            try:
                self.wake_word_detector = self.wake_word_registry.get(
                    getattr(self.settings, "wake_word_provider", "mock")
                )
            except KeyError:
                provider_name = getattr(self.settings, "wake_word_provider", "unknown")
                self.wake_word_detector = UnavailableWakeWordDetector(
                    provider_name, f"Wake-word provider '{provider_name}' is not registered."
                )
        self.wake_word_detector.wake_phrase = wake_phrase
        self.wake_word_detector.threshold = getattr(self.settings, "wake_word_threshold", self.wake_word_detector.threshold)
        self.wake_word_detector.enabled = bool(getattr(self.settings, "wake_word_enabled", False))
        self.audio_manager = audio_manager or SoundDeviceAudioDeviceManager()
        self.router = router or getattr(core, "router", EventRouter())
        self.audio_stream = audio_stream or AudioStreamManager(
            AudioInput(
                device_id=getattr(self.settings, "input_device", "default"),
                sample_rate=getattr(self.settings, "voice_sample_rate", 16000),
                channels=getattr(self.settings, "voice_channels", 1),
                chunk_size=getattr(self.settings, "voice_chunk_size", 480),
            )
        )
        self.device_configuration_error: Optional[str] = None
        if getattr(self.settings, "output_device", "default") != "default":
            try:
                self.audio_manager.select_output_device(getattr(self.settings, "output_device"))
            except Exception as exc:
                self.device_configuration_error = str(exc)
        self.activity_detector = activity_detector or VoiceActivityDetector(
            silence_timeout=getattr(self.settings, "vad_silence_timeout", 0.7),
            threshold=getattr(self.settings, "vad_threshold", 0.02),
            pre_roll_ms=getattr(self.settings, "vad_pre_roll_ms", 400),
            neural_enabled=getattr(self.settings, "vad_neural_enabled", True),
            neural_threshold=getattr(
                self.settings, "vad_neural_threshold", 0.5
            ),
        )
        self.status_callback: Optional[Callable[[str], None]] = None
        self.performance_diagnostics = False
        self.voice_debug = False
        self._last_status: Optional[str] = None
        self.sessions: Dict[str, VoiceSession] = {}
        self._active_session: Optional[VoiceSession] = None
        self._conversation_guard = Lock()
        self._session_guard = Lock()
        self._cancel_event: Optional[ThreadEvent] = None
        self._listening_event = ThreadEvent()
        self._pause_requested = ThreadEvent()
        self._paused_event = ThreadEvent()
        self._wake_state = WakeWordState.IDLE
        self._wake_guard = Lock()
        self._wake_cancel_event: Optional[ThreadEvent] = None
        self._wake_listening_event = ThreadEvent()
        self._wake_error: Optional[WakeWordError] = None
        self._keep_audio_stream_for_wake_session = False
        self._last_wake_activation_at = float("-inf")
        self._last_wake_audio_digest: Optional[str] = None
        self._seen_wake_event_digests: set[str] = set()
        self._wake_digest_order: deque[str] = deque(maxlen=256)
        self._last_wake_detected_at: Optional[str] = None
        self._wake_activation_count = 0
        self._last_voice_session_id: Optional[str] = None
        self._last_activation_latency: Optional[float] = None
        self.dialogue_conversation_id: Optional[str] = None
        self._active_speech_pipeline: Optional[_VoiceSpeechPipeline] = None
        self._voice_turn_count = 0
        self._vad_warning_notified = False

    def start_session(self) -> VoiceSession:
        with self._session_guard:
            if self._active_session is not None and not self._active_session.terminated:
                raise RuntimeError("A voice session is already active.")
            session = VoiceSession(session_id=uuid4().hex)
            self.sessions[session.session_id] = session
            self._active_session = session
            if self.dialogue_conversation_id is None and hasattr(self.core, "begin_voice_session"):
                self.dialogue_conversation_id = self.core.begin_voice_session(session.session_id)
        self.router.dispatch(Event(EventType.VOICE_SESSION_STARTED, {"session_id": session.session_id, "state": session.current_state.value}, source="voice_controller"))
        return session

    def stop_session(self, session_id: str, reason: str = "completed") -> VoiceSession:
        session = self.sessions.get(session_id)
        if session is None:
            raise KeyError(f"Unknown session: {session_id}")
        session.termination_reason = reason
        self._release_resources(session)
        if session.current_state != VoiceState.STOPPED:
            session.set_state(VoiceState.STOPPED)
        with self._session_guard:
            if self._active_session is session:
                self._active_session = None
        if (
            self._wake_cancel_event is None
            and self.dialogue_conversation_id == f"voice:{session.session_id}"
            and hasattr(self.core, "end_voice_session")
        ):
            self.core.end_voice_session(session.session_id)
            self.dialogue_conversation_id = None
        self.router.dispatch(Event(EventType.VOICE_SESSION_FINISHED, {"session_id": session_id, "reason": reason}, source="voice_controller"))
        if self._active_session is None:
            self._notify_status(f"STOPPED | {reason}")
        return session

    def start_listening(self, session: Optional[VoiceSession] = None) -> VoiceSession:
        if not self.enabled:
            raise RuntimeError("Voice capture is disabled.")
        session = session or self.start_session()
        try:
            self.audio_stream.start_stream()
            self.audio_stream.input.set_capture_enabled(True)
            self.recognizer.start_listening()
            session.microphone_state = "listening"
            session.recognition_state = "listening"
            session.set_state(VoiceState.LISTENING)
            self._listening_event.set()
            self._notify_status("READY | Microphone ready")
            self.router.dispatch(Event(EventType.MICROPHONE_CONNECTED, {"session_id": session.session_id}, source="voice_controller"))
        except Exception as exc:
            self._fail_session(session, "microphone", exc)
            raise RuntimeError(f"Unable to start voice capture: {exc}") from exc
        return session

    def stop_listening(self, session: VoiceSession) -> None:
        try:
            self.recognizer.stop_listening()
        finally:
            if self._keep_audio_stream_for_wake_session:
                self.audio_stream.input.set_capture_enabled(False)
            else:
                self.audio_stream.stop_stream()
            self._listening_event.clear()
            session.microphone_state = "stopped"
            session.recognition_state = "idle"
            if session.current_state == VoiceState.LISTENING:
                session.set_state(VoiceState.IDLE)

    def listen_once(self, *, timeout: float = 1.0, session: Optional[VoiceSession] = None) -> str:
        session = self.start_listening(session)
        try:
            chunk = self.audio_stream.read_chunk(timeout=timeout)
            if not chunk:
                return ""
            self.router.dispatch(Event(EventType.SPEECH_STARTED, {"session_id": session.session_id}, source="voice_controller"))
            response = self.process_audio(chunk, session=session)
            self.router.dispatch(Event(EventType.SPEECH_STOPPED, {"session_id": session.session_id}, source="voice_controller"))
            return response
        finally:
            self.stop_listening(session)

    def _recognize_audio(self, audio: bytes) -> SpeechRecognitionResult:
        if getattr(self.recognizer, "provider", "") == "faster-whisper":
            self.recognizer.sample_rate = self.audio_stream.input.capture_sample_rate
            self.recognizer.channels = self.audio_stream.input.capture_channels
        return self.recognizer.recognize_audio(
            audio, timeout=getattr(self.settings, "stt_timeout", None)
        )

    def wait_until_listening(self, timeout: Optional[float] = None) -> bool:
        return self._listening_event.wait(timeout)

    def _notify_status(self, message: str) -> None:
        if message == self._last_status:
            return
        callback = self.status_callback
        self._last_status = message
        if callback is not None:
            callback(message)

    def pause_listening(self) -> bool:
        session = self._active_session
        if session is None or session.terminated:
            if (
                self._wake_cancel_event is None
                or self._wake_state != WakeWordState.WAKE_LISTENING
            ):
                return False
        self._pause_requested.set()
        return True

    def resume_listening(self) -> bool:
        if not self._paused_event.is_set():
            return False
        self._pause_requested.clear()
        self._paused_event.clear()
        return True

    def stop_playback(self) -> bool:
        if self._active_speech_pipeline is not None:
            self._active_speech_pipeline.cancel()
            return True
        if self.tts.get_state() != "SPEAKING":
            return False
        self.tts.cancel()
        return True

    def _speak_text(self, text: str, session: Optional[VoiceSession] = None) -> SpeechOutput:
        from app.voice.local_providers import sanitize_speech_text

        spoken_text = sanitize_speech_text(text)
        if not spoken_text:
            return SpeechOutput(text="", provider=self.tts.name)
        microphone_was_active = self.audio_stream.input.capture_enabled
        if microphone_was_active:
            self.recognizer.stop_listening()
            self.audio_stream.input.set_capture_enabled(False)
            self._listening_event.clear()
            if session is not None:
                session.microphone_state = "paused_for_playback"
            self._notify_status("SPEAKING | Microphone muted")
        try:
            speech = self.tts.speak(spoken_text)
            if (
                speech.error is not None
                and speech.error.code != "cancelled"
                and self.tts_fallback is not None
            ):
                speech = self.tts_fallback.speak(spoken_text)
            if speech.error is None:
                self.tts.finish()
                if speech.provider != self.tts.name and self.tts_fallback is not None:
                    self.tts_fallback.finish()
            if session is not None:
                session.performance["playback_finished_at"] = monotonic()
            return speech
        finally:
            if (
                microphone_was_active
                and not self._pause_requested.is_set()
                and (self._cancel_event is None or not self._cancel_event.is_set())
            ):
                self.audio_stream.input.set_capture_enabled(True)
                self.recognizer.start_listening()
                self._listening_event.set()
                if session is not None:
                    session.microphone_state = "listening"
                self._notify_status("LISTENING — SPEAK NOW")
                self._debug_voice(
                    "microphone_ready_after_playback",
                    provider=self._vad_provider_name(),
                )

    def get_provider_status(self) -> Dict[str, Any]:
        input_devices = None
        output_devices = None
        try:
            input_devices = bool(self.audio_manager.list_input_devices())
            output_devices = bool(self.audio_manager.list_output_devices())
        except Exception:
            input_devices = False
            output_devices = False
        return {
            "stt": self.recognizer.get_status(),
            "tts": self.tts.get_status(),
            "tts_fallback": (
                self.tts_fallback.get_status()
                if self.tts_fallback is not None
                else None
            ),
            "configured_stt_provider": getattr(self.settings, "stt_provider", self.recognizer.name),
            "configured_tts_provider": getattr(self.settings, "tts_provider", self.tts.name),
            "registered_stt_providers": self.recognizer_registry.list_providers(),
            "registered_tts_providers": self.tts_registry.list_providers(),
            "input_audio_device_available": input_devices,
            "output_audio_device_available": output_devices,
            "device_configuration_valid": self.device_configuration_error is None,
            "device_configuration_error": self.device_configuration_error,
        }

    def _transition_wake_state(self, new_state: WakeWordState) -> None:
        if new_state == self._wake_state:
            return
        transitions = {
            WakeWordState.IDLE: {WakeWordState.WAKE_LISTENING, WakeWordState.ERROR, WakeWordState.STOPPED},
            WakeWordState.WAKE_LISTENING: {WakeWordState.PAUSED, WakeWordState.WAKE_DETECTED, WakeWordState.ERROR, WakeWordState.STOPPED},
            WakeWordState.PAUSED: {WakeWordState.WAKE_LISTENING, WakeWordState.ERROR, WakeWordState.STOPPED},
            WakeWordState.WAKE_DETECTED: {WakeWordState.VOICE_CONVERSATION, WakeWordState.ERROR, WakeWordState.STOPPED},
            WakeWordState.VOICE_CONVERSATION: {WakeWordState.RETURN_TO_WAKE_LISTENING, WakeWordState.ERROR, WakeWordState.STOPPED},
            WakeWordState.RETURN_TO_WAKE_LISTENING: {WakeWordState.WAKE_LISTENING, WakeWordState.ERROR, WakeWordState.STOPPED},
            WakeWordState.ERROR: {WakeWordState.IDLE, WakeWordState.STOPPED},
            WakeWordState.STOPPED: {WakeWordState.IDLE, WakeWordState.WAKE_LISTENING, WakeWordState.STOPPED},
        }
        if new_state not in transitions[self._wake_state]:
            raise ValueError(f"Invalid wake-word transition from {self._wake_state} to {new_state}.")
        self._wake_state = new_state

    def _microphone_available_for_wake(self) -> bool:
        audio_input = self.audio_stream.input
        if not audio_input.microphone_available:
            return False
        if isinstance(audio_input.backend, SoundDeviceCaptureBackend):
            try:
                return bool(self.audio_manager.list_input_devices())
            except Exception:
                return False
        return True

    def get_wake_word_status(self) -> Dict[str, Any]:
        provider_status = self.wake_word_detector.get_status()
        microphone_available = self._microphone_available_for_wake()
        configured_enabled = bool(getattr(self.settings, "wake_word_enabled", False))
        wake_timeout = float(getattr(self.settings, "wake_word_timeout", 0.0))
        cooldown = float(getattr(self.settings, "wake_word_cooldown", 1.0))
        input_format_valid = (
            self.wake_word_detector.name != "openwakeword"
            or (
                self.audio_stream.input.sample_rate > 0
                and self.audio_stream.input.channels == 1
            )
        )
        configuration_valid = bool(
            provider_status.get("configuration_valid", False)
            and 0.0 <= self.wake_word_detector.threshold <= 1.0
            and wake_timeout >= 0.0
            and cooldown >= 0.0
            and input_format_valid
        )
        return {
            **provider_status,
            "provider": self.wake_word_detector.name,
            "selected_provider": getattr(self.settings, "wake_word_provider", self.wake_word_detector.name),
            "registered_providers": self.wake_word_registry.list_providers(),
            "enabled": configured_enabled and bool(getattr(self.settings, "voice_enabled", False)) and self.enabled,
            "microphone_available": microphone_available,
            "configuration_valid": configuration_valid,
            "input_format_valid": input_format_valid,
            "capture_sample_rate": self.audio_stream.input.capture_sample_rate,
            "wake_model_sample_rate": 16000,
            "state": self._wake_state.value,
            "active": self._wake_state == WakeWordState.WAKE_LISTENING,
            "wake_phrase": self.wake_word_detector.wake_phrase,
            "threshold": self.wake_word_detector.threshold,
            "timeout": wake_timeout,
            "cooldown": cooldown,
            "activation_count": self._wake_activation_count,
            "last_voice_session_id": self._last_voice_session_id,
            "last_wake_timestamp": self._last_wake_detected_at,
            "last_activation_latency_seconds": self._last_activation_latency,
            "error": self._wake_error.to_dict() if self._wake_error else None,
        }

    def _record_wake_error(self, error: WakeWordError) -> None:
        self._wake_error = error
        self.router.dispatch(
            Event(
                EventType.WAKE_WORD_ERROR,
                {"provider": error.provider, "code": error.code, "message": error.message},
                source="voice_controller",
            )
        )

    def wait_until_wake_listening(self, timeout: Optional[float] = None) -> bool:
        return self._wake_listening_event.wait(timeout)

    def start_wake_word(self) -> WakeWordState:
        if not self.enabled or not getattr(self.settings, "voice_enabled", False) or not getattr(self.settings, "wake_word_enabled", False):
            self._transition_wake_state(WakeWordState.STOPPED)
            return self._wake_state
        if self._wake_state == WakeWordState.ERROR:
            self._transition_wake_state(WakeWordState.IDLE)
        if not self._wake_guard.acquire(blocking=False):
            return self._wake_state

        cancel_event = ThreadEvent()
        self._wake_cancel_event = cancel_event
        self._pause_requested.clear()
        self._paused_event.clear()
        self._last_wake_activation_at = float("-inf")
        self._last_wake_audio_digest = None
        self._seen_wake_event_digests.clear()
        self._wake_digest_order.clear()
        if self.dialogue_conversation_id is None and hasattr(self.core, "begin_voice_session"):
            self.dialogue_conversation_id = self.core.begin_voice_session(f"wake-{uuid4().hex}")
        wake_timeout = max(0.0, float(getattr(self.settings, "wake_word_timeout", 0.0)))
        wake_listening_started_at = monotonic()
        self._wake_error = None
        try:
            self._notify_status("INITIALIZING")
            status = self.wake_word_detector.get_status()
            controller_status = self.get_wake_word_status()
            if not controller_status["configuration_valid"]:
                self._record_wake_error(
                    WakeWordError(
                        self.wake_word_detector.name,
                        "invalid_configuration",
                        "Wake-word settings or microphone format are invalid.",
                        {"input_format_valid": controller_status["input_format_valid"]},
                    )
                )
                self._transition_wake_state(WakeWordState.ERROR)
                return self._wake_state
            if not status.get("available", False):
                provider_error = self.wake_word_detector.last_error
                if provider_error is None:
                    error_code = "dependency_unavailable" if not status.get("package_available", True) else "model_unavailable"
                    provider_error = WakeWordError(
                        self.wake_word_detector.name,
                        error_code,
                        "Configured wake-word provider or local model is unavailable.",
                    )
                self._record_wake_error(provider_error)
                self._transition_wake_state(WakeWordState.ERROR)
                return self._wake_state
            if not self._microphone_available_for_wake():
                self._record_wake_error(WakeWordError(
                    self.wake_word_detector.name,
                    "microphone_unavailable",
                    "No available microphone device is configured for wake listening.",
                ))
                self._transition_wake_state(WakeWordState.ERROR)
                return self._wake_state

            self._warm_voice_models(None)
            while not cancel_event.is_set():
                if self._pause_requested.is_set():
                    self.wake_word_detector.stop()
                    self.audio_stream.stop_stream()
                    self._wake_listening_event.clear()
                    if self._wake_state != WakeWordState.PAUSED:
                        self._transition_wake_state(WakeWordState.PAUSED)
                    self._paused_event.set()
                    self._notify_status(
                        "PAUSED | Microphone off; press R to resume standby"
                    )
                    while self._pause_requested.is_set() and not cancel_event.wait(0.1):
                        pass
                    if cancel_event.is_set():
                        break
                    self._paused_event.clear()
                    wake_listening_started_at = monotonic()

                try:
                    self.wake_word_detector.start()
                    self.audio_stream.start_stream()
                except Exception as exc:
                    self._record_wake_error(self.wake_word_detector.last_error or WakeWordError(
                        self.wake_word_detector.name,
                        "microphone_unavailable",
                        str(exc),
                    ))
                    self._transition_wake_state(WakeWordState.ERROR)
                    break
                self._transition_wake_state(WakeWordState.WAKE_LISTENING)
                self._wake_listening_event.set()
                self._notify_status(
                    "STANDBY — Say Hey JARVIS | Microphone active; local detection only"
                )

                activated = False
                timed_out = False
                observed_dropped_chunks = self.audio_stream.input.dropped_chunks
                while not cancel_event.is_set():
                    if self._pause_requested.is_set():
                        break
                    if wake_timeout and monotonic() - wake_listening_started_at >= wake_timeout:
                        timed_out = True
                        break
                    chunk = self.audio_stream.read_chunk(timeout=0.1)
                    if not chunk:
                        continue
                    dropped_chunks = self.audio_stream.input.dropped_chunks
                    if dropped_chunks > observed_dropped_chunks:
                        reset_detector = getattr(
                            self.wake_word_detector, "reset_state", None
                        )
                        if callable(reset_detector):
                            reset_detector()
                        self._debug_voice(
                            "wake_capture_chunks_dropped",
                            count=dropped_chunks - observed_dropped_chunks,
                            total=dropped_chunks,
                        )
                    observed_dropped_chunks = dropped_chunks
                    event = self.handle_wake_word(chunk)
                    if event is None:
                        if self.wake_word_detector.last_error is not None:
                            self._record_wake_error(self.wake_word_detector.last_error)
                            self._transition_wake_state(WakeWordState.ERROR)
                            break
                        continue

                    activated = True
                    self._notify_status("WAKE WORD DETECTED")
                    self._transition_wake_state(WakeWordState.WAKE_DETECTED)
                    self.wake_word_detector.stop()
                    self.audio_stream.input.set_capture_enabled(False)
                    self._wake_listening_event.clear()
                    self._transition_wake_state(WakeWordState.VOICE_CONVERSATION)
                    self.router.dispatch(Event(EventType.SYSTEM_EVENT, {"name": "wake_conversation_started", "provider": self.wake_word_detector.name, "activation_id": event.payload["activation_id"]}, source="voice_controller"))
                    conversation_started_at = monotonic()
                    self._keep_audio_stream_for_wake_session = True
                    try:
                        voice_session = self.run_conversation(
                            initial_greeting="Yes, sir?",
                            require_wake_word=False,
                        )
                    finally:
                        self._keep_audio_stream_for_wake_session = False
                    self._last_voice_session_id = voice_session.session_id
                    self._last_activation_latency = monotonic() - conversation_started_at
                    self.router.dispatch(
                        Event(
                            EventType.SYSTEM_EVENT,
                            {
                                "name": "wake_conversation_finished",
                                "provider": self.wake_word_detector.name,
                                "session_id": voice_session.session_id,
                                "success": voice_session.termination_reason != "error",
                                "latency_seconds": self._last_activation_latency,
                            },
                            source="voice_controller",
                        )
                    )
                    if cancel_event.is_set():
                        break
                    self._transition_wake_state(WakeWordState.RETURN_TO_WAKE_LISTENING)
                    self._notify_status("RETURNING TO STANDBY")
                    self._debug_voice(
                        "return_to_standby",
                        state=self._wake_state.value,
                    )
                    cooldown = max(0.0, float(getattr(self.settings, "wake_word_cooldown", 1.0)))
                    if cooldown:
                        cancel_event.wait(cooldown)
                    wake_listening_started_at = monotonic()
                    self._last_wake_audio_digest = None
                    self._seen_wake_event_digests.clear()
                    self._wake_digest_order.clear()
                    break

                self._wake_listening_event.clear()
                self.wake_word_detector.stop()
                keep_stream_for_next_cycle = (
                    activated
                    and not cancel_event.is_set()
                    and not self._pause_requested.is_set()
                    and self.audio_stream.input.started
                )
                if not keep_stream_for_next_cycle:
                    self.audio_stream.stop_stream()
                if self._wake_state == WakeWordState.ERROR or cancel_event.is_set():
                    break
                if self._pause_requested.is_set():
                    continue
                if timed_out or (
                    wake_timeout
                    and monotonic() - wake_listening_started_at >= wake_timeout
                ):
                    break
                if activated:
                    continue

            if self._wake_state not in {WakeWordState.ERROR, WakeWordState.STOPPED}:
                self._transition_wake_state(WakeWordState.STOPPED)
            return self._wake_state
        except Exception as exc:
            self._record_wake_error(WakeWordError(self.wake_word_detector.name, "wake_loop_failed", str(exc)))
            if self._wake_state != WakeWordState.ERROR:
                self._transition_wake_state(WakeWordState.ERROR)
            return self._wake_state
        finally:
            self._wake_listening_event.clear()
            try:
                try:
                    self.wake_word_detector.stop()
                except Exception as exc:
                    self._record_wake_error(WakeWordError(self.wake_word_detector.name, "provider_cleanup_failed", str(exc)))
            finally:
                try:
                    try:
                        self.audio_stream.release()
                    except Exception as exc:
                        self._record_wake_error(WakeWordError(self.wake_word_detector.name, "audio_cleanup_failed", str(exc)))
                finally:
                    self._wake_cancel_event = None
                    if self.dialogue_conversation_id is not None and hasattr(self.core, "end_voice_session"):
                        self.core.end_voice_session(self.dialogue_conversation_id.removeprefix("voice:"))
                    self.dialogue_conversation_id = None
                    self._wake_guard.release()

    def stop_wake_word(self) -> bool:
        cancel_event = self._wake_cancel_event
        if cancel_event is None:
            if self._wake_state != WakeWordState.STOPPED:
                self._transition_wake_state(WakeWordState.STOPPED)
            self.wake_word_detector.stop()
            return False
        cancel_event.set()
        try:
            self.wake_word_detector.cancel()
        except Exception as exc:
            self._record_wake_error(WakeWordError(self.wake_word_detector.name, "cancellation_failed", str(exc)))
        if self._cancel_event is not None:
            self.cancel_active_session()
        self.audio_stream.release()
        self._wake_listening_event.clear()
        return True

    def cancel_active_session(self) -> bool:
        session = self._active_session
        cancel_event = self._cancel_event
        if session is None or cancel_event is None or session.terminated:
            return False
        session.cancellation = True
        session.termination_reason = "cancelled"
        cancel_event.set()
        self._listening_event.clear()
        self._pause_requested.clear()
        for cancel_operation in (self.recognizer.cancel, self.tts.cancel, self.audio_stream.release):
            try:
                cancel_operation()
            except Exception as exc:
                session.errors.append(f"cancellation cleanup: {exc}")
        return True

    def run_conversation(
        self,
        *,
        interactive: bool = False,
        initial_greeting: Optional[str] = None,
        require_wake_word: Optional[bool] = None,
    ) -> VoiceSession:
        if not self.enabled:
            raise RuntimeError("Voice capture is disabled.")
        if not self._conversation_guard.acquire(blocking=False):
            raise RuntimeError("A voice conversation is already active.")

        session: Optional[VoiceSession] = None
        cancel_event = ThreadEvent()
        self._cancel_event = cancel_event
        self._pause_requested.clear()
        self._paused_event.clear()
        started_at = monotonic()
        conversation_timeout = max(0.01, float(getattr(self.settings, "voice_conversation_timeout", 30.0)))
        max_duration = max(0.01, float(getattr(self.settings, "voice_max_session_duration", 300.0)))
        idle_deadline = started_at + conversation_timeout
        speech_active = False
        wait_for_wake_word = (
            self.voice_mode == VoiceMode.WAKE_WORD
            if require_wake_word is None
            else require_wake_word
        )
        wake_word_armed = not wait_for_wake_word
        last_speech_at = started_at
        utterance: List[bytes] = []
        utterance_bytes = 0

        try:
            self._notify_status("INITIALIZING")
            session = self.start_session()
            if self.dialogue_conversation_id is None and hasattr(self.core, "begin_voice_session"):
                self.dialogue_conversation_id = self.core.begin_voice_session(session.session_id)
            self._warm_voice_models(session)
            greeting_text = (
                initial_greeting
                if initial_greeting is not None
                else "Hello, I’m JARVIS. I’m listening."
            )
            self._notify_status(
                "ACKNOWLEDGING"
                if initial_greeting is not None
                else "SPEAKING | Microphone muted"
            )
            greeting = self._speak_text(greeting_text, session)
            if greeting.error is not None:
                self._notify_status("ERROR | Greeting audio unavailable")
            microphone_start = monotonic()
            self.start_listening(session)
            session.performance["microphone_ready_ms"] = max(
                0.0, (monotonic() - microphone_start) * 1000
            )
            self._notify_status("LISTENING — SPEAK NOW")
            self._debug_voice(
                "microphone_ready",
                provider=self._vad_provider_name(),
            )
            self._debug_voice(
                "microphone_ready",
                provider=self._vad_provider_name(),
            )
            idle_deadline = monotonic() + conversation_timeout
            while not cancel_event.is_set():
                if self._pause_requested.is_set():
                    if self.audio_stream.input.started:
                        self.stop_listening(session)
                    if session.current_state in {VoiceState.IDLE, VoiceState.LISTENING}:
                        session.set_state(VoiceState.PAUSED)
                    session.microphone_state = "paused"
                    self._paused_event.set()
                    self._notify_status("PAUSED | Microphone off; press R to resume")
                    while self._pause_requested.is_set() and not cancel_event.wait(0.1):
                        pass
                    if cancel_event.is_set():
                        break
                    self._paused_event.clear()
                    if self.voice_mode == VoiceMode.WAKE_WORD:
                        session.termination_reason = "return_to_standby"
                        cancel_event.set()
                        break
                    self.audio_stream.start_stream()
                    self.audio_stream.input.set_capture_enabled(True)
                    self.recognizer.start_listening()
                    self._listening_event.set()
                    session.microphone_state = "listening"
                    if session.current_state == VoiceState.PAUSED:
                        session.set_state(VoiceState.LISTENING)
                    idle_deadline = monotonic() + conversation_timeout
                    self._notify_status("LISTENING — SPEAK NOW")
                now = monotonic()
                if not interactive and now - started_at >= max_duration:
                    if speech_active:
                        self.activity_detector.finish_active_speech()
                        self._finish_utterance(
                            utterance, session, wake_word_armed,
                            speech_ended_at=last_speech_at, decision_at=now,
                        )
                    session.termination_reason = "error" if session.current_state == VoiceState.ERROR else "max_session_duration"
                    break
                if not interactive and not speech_active and now >= idle_deadline:
                    session.termination_reason = "conversation_timeout"
                    break

                if session.current_state == VoiceState.IDLE:
                    session.set_state(VoiceState.LISTENING)
                remaining = (
                    0.1
                    if interactive
                    else min(max_duration - (now - started_at), 0.1)
                )
                chunk = self.audio_stream.read_chunk(timeout=max(0.01, remaining))
                if not chunk:
                    now = monotonic()
                    if speech_active and now - last_speech_at >= self.activity_detector.silence_timeout:
                        self.activity_detector.finish_active_speech()
                        self._finish_utterance(
                            utterance, session, wake_word_armed,
                            speech_ended_at=last_speech_at, decision_at=now,
                        )
                        self.router.dispatch(Event(EventType.SPEECH_STOPPED, {"session_id": session.session_id}, source="voice_controller"))
                        if session.current_state == VoiceState.ERROR:
                            session.termination_reason = "error"
                            break
                        speech_active = False
                        utterance.clear()
                        utterance_bytes = 0
                        self.activity_detector.reset()
                        idle_deadline = monotonic() + conversation_timeout
                        wake_word_armed = not wait_for_wake_word
                    continue

                if not wake_word_armed:
                    if self.handle_wake_word(chunk) is None:
                        continue
                    wake_word_armed = True
                    continue

                if getattr(self.settings, "vad_enabled", True):
                    frame_state = self.activity_detector.process_audio_frame(
                        chunk,
                        sample_rate=self.audio_stream.input.capture_sample_rate,
                    )
                    if (
                        getattr(self.activity_detector, "neural_vad_error", None)
                        and not self._vad_warning_notified
                    ):
                        self._vad_warning_notified = True
                        self._notify_status(
                            "WARNING | Local Silero VAD unavailable; using adaptive energy detection"
                        )
                else:
                    frame_state = "active" if speech_active else "start"
                if frame_state == "start":
                    speech_active = True
                    session.performance.clear()
                    session.performance["speech_started_at"] = monotonic()
                    utterance = self.activity_detector.take_pre_roll()
                    utterance_bytes = sum(len(frame) for frame in utterance)
                    last_speech_at = self.activity_detector.last_activity_monotonic
                    self.router.dispatch(Event(EventType.SPEECH_STARTED, {"session_id": session.session_id}, source="voice_controller"))
                    self._notify_status("SPEECH DETECTED")
                    self._debug_voice(
                        "speech_start_detected",
                        provider=self._vad_provider_name(),
                    )
                elif frame_state == "active" and speech_active:
                    utterance.append(chunk)
                    utterance_bytes += len(chunk)
                    last_speech_at = self.activity_detector.last_activity_monotonic
                elif speech_active and frame_state == "pause":
                    utterance.append(chunk)
                    utterance_bytes += len(chunk)

                if speech_active and frame_state in {"start", "active"}:
                    max_utterance_bytes = int(
                        max(1.0, float(getattr(self.settings, "voice_max_utterance_seconds", 20.0)))
                        * max(1, self.audio_stream.input.capture_sample_rate)
                        * self.audio_stream.input.capture_channels
                        * 2
                    )
                    if utterance_bytes >= max_utterance_bytes:
                        decision_at = monotonic()
                        self.activity_detector.finish_active_speech()
                        self._finish_utterance(
                            utterance, session, wake_word_armed,
                            speech_ended_at=last_speech_at, decision_at=decision_at,
                        )
                        self.router.dispatch(Event(EventType.SPEECH_STOPPED, {"session_id": session.session_id}, source="voice_controller"))
                        if session.current_state == VoiceState.ERROR:
                            session.termination_reason = "error"
                            break
                        speech_active = False
                        utterance.clear()
                        utterance_bytes = 0
                        self.activity_detector.reset()
                        idle_deadline = monotonic() + conversation_timeout
                        wake_word_armed = not wait_for_wake_word
                    continue

                if speech_active and frame_state == "end":
                    decision_at = monotonic()
                    self._debug_voice(
                        "speech_end_detected",
                        provider=self._vad_provider_name(),
                        audio_duration_seconds=utterance_bytes
                        / (
                            2
                            * max(
                                1,
                                self.audio_stream.input.capture_sample_rate,
                            )
                            * max(
                                1,
                                self.audio_stream.input.capture_channels,
                            )
                        ),
                    )
                    self._finish_utterance(
                        utterance, session, wake_word_armed,
                        speech_ended_at=last_speech_at, decision_at=decision_at,
                    )
                    self.router.dispatch(Event(EventType.SPEECH_STOPPED, {"session_id": session.session_id}, source="voice_controller"))
                    if session.current_state == VoiceState.ERROR:
                        session.termination_reason = "error"
                        break
                    speech_active = False
                    utterance.clear()
                    utterance_bytes = 0
                    self.activity_detector.reset()
                    idle_deadline = monotonic() + conversation_timeout
                    wake_word_armed = not wait_for_wake_word

            if cancel_event.is_set():
                session.cancellation = True
                session.termination_reason = session.termination_reason or "cancelled"
            elif session.termination_reason is None:
                session.termination_reason = "stopped"
            return session
        except Exception as exc:
            if session is None:
                session = VoiceSession()
                self.sessions[session.session_id] = session
                self._active_session = session
            self._fail_session(session, "microphone", exc)
            session.termination_reason = session.termination_reason or "error"
            return session
        finally:
            self._listening_event.clear()
            self._paused_event.clear()
            self._pause_requested.clear()
            if session is not None and not session.terminated:
                try:
                    self.stop_session(session.session_id, session.termination_reason or "stopped")
                except Exception as exc:
                    session.errors.append(f"cleanup: {exc}")
                    if session.current_state != VoiceState.STOPPED:
                        session.current_state = VoiceState.STOPPED
                    session.terminated = True
            self._cancel_event = None
            if self._wake_cancel_event is None and self.dialogue_conversation_id is not None and hasattr(self.core, "end_voice_session"):
                self.core.end_voice_session(self.dialogue_conversation_id.removeprefix("voice:"))
                self.dialogue_conversation_id = None
            self._conversation_guard.release()

    def _warm_voice_models(self, session: Optional[VoiceSession]) -> None:
        for component, metric in (
            (self.recognizer, "stt_model_load_ms"),
            (self.tts, "tts_model_warmup_ms"),
        ):
            warm_up = getattr(component, "warm_up", None)
            if not callable(warm_up):
                continue
            started = monotonic()
            try:
                reported = warm_up()
                duration = (
                    float(reported)
                    if isinstance(reported, (int, float))
                    else (monotonic() - started) * 1000
                )
                if session is not None:
                    session.performance[metric] = max(0.0, duration)
            except Exception as exc:
                logger = getattr(self.core, "logger", None)
                if logger is not None:
                    logger.warning(
                        "Optional voice model warm-up failed component=%s error_type=%s",
                        getattr(component, "name", type(component).__name__),
                        type(exc).__name__,
                    )

    def _finish_utterance(
        self,
        chunks: Sequence[bytes],
        session: VoiceSession,
        wake_word_checked: bool,
        *,
        speech_ended_at: Optional[float] = None,
        decision_at: Optional[float] = None,
    ) -> None:
        audio = b"".join(chunks)
        if audio:
            if (
                getattr(self.recognizer, "provider", "") == "faster-whisper"
                and getattr(self.settings, "vad_enabled", True)
            ):
                minimum_duration = float(
                    getattr(self.settings, "vad_min_speech_duration", 0.25)
                )
                if (
                    self.activity_detector.last_speech_duration_seconds
                    < minimum_duration
                ):
                    self._debug_voice(
                        "speech_rejected",
                        reason="minimum_speech_duration",
                        active_duration_seconds=self.activity_detector.last_speech_duration_seconds,
                        minimum_duration_seconds=minimum_duration,
                        provider=self._vad_provider_name(),
                    )
                    if self.audio_stream.input.capture_enabled:
                        self._notify_status("LISTENING — SPEAK NOW")
                    return
            if speech_ended_at is not None and decision_at is not None:
                session.performance["speech_end_decision_delay_ms"] = max(
                    0.0, (decision_at - speech_ended_at) * 1000
                )
                session.performance["speech_ended_at"] = speech_ended_at
            self.process_audio(
                audio,
                session=session,
                wake_word_checked=wake_word_checked,
                speech_ended_at=speech_ended_at,
                vad_confirmed=getattr(self.settings, "vad_enabled", True),
            )

    def release(self) -> None:
        if self._wake_cancel_event is not None:
            self.stop_wake_word()
        if self._cancel_event is not None:
            self.cancel_active_session()
            return
        for session in list(self.sessions.values()):
            if not session.terminated:
                self.stop_session(session.session_id, "released")
        self.audio_stream.release()

    def process_audio(
        self,
        audio: bytes,
        *,
        session: Optional[VoiceSession] = None,
        wake_word_checked: bool = False,
        speech_ended_at: Optional[float] = None,
        vad_confirmed: bool = False,
    ) -> str:
        if not self.enabled:
            return ""
        if not audio or len(audio) < 2:
            return ""
        speech_started_at = session.performance.get("speech_started_at") if session else None
        decision_delay = (
            session.performance.get("speech_end_decision_delay_ms")
            if session
            else None
        )
        if self.voice_mode == VoiceMode.WAKE_WORD and not wake_word_checked and self.wake_word_detector.is_enabled():
            if self.handle_wake_word(audio) is None:
                return ""
        if (
            getattr(self.recognizer, "provider", "") == "faster-whisper"
            and not vad_confirmed
        ):
            audio_level = self.activity_detector.audio_level(audio)
            if audio_level < self.activity_detector.threshold:
                self._debug_voice(
                    "speech_rejected",
                    reason="below_unsegmented_audio_level_threshold",
                    audio_rms=audio_level,
                    energy_threshold=self.activity_detector.threshold,
                    provider=self._vad_provider_name(),
                )
                return ""
        session = session or self._active_session or self.start_session()
        if speech_started_at is None:
            speech_started_at = session.performance.get("speech_started_at")
            decision_delay = session.performance.get(
                "speech_end_decision_delay_ms"
            )
        session.performance.clear()
        if isinstance(speech_started_at, (int, float)):
            session.performance["speech_started_at"] = float(speech_started_at)
        if speech_ended_at is not None:
            session.performance["speech_ended_at"] = speech_ended_at
            if isinstance(decision_delay, (int, float)):
                session.performance["speech_end_decision_delay_ms"] = float(
                    decision_delay
                )
            if isinstance(speech_started_at, (int, float)):
                session.performance["speech_duration_ms"] = max(
                    0.0, (speech_ended_at - speech_started_at) * 1000
                )
        capture_was_enabled = self.audio_stream.input.capture_enabled
        if capture_was_enabled:
            self.audio_stream.input.set_capture_enabled(False)
            self._listening_event.clear()
            session.microphone_state = "muted_for_processing"
        try:
            if session.current_state == VoiceState.IDLE:
                session.set_state(VoiceState.LISTENING)
            self.router.dispatch(Event(EventType.RECOGNITION_STARTED, {"session_id": session.session_id}, source="voice_controller"))
            self._notify_status("RECOGNIZING")
            recognition_started = monotonic()
            if speech_ended_at is not None:
                session.performance["recognition_started_after_speech_ms"] = max(
                    0.0, (recognition_started - speech_ended_at) * 1000
                )
            result = self._recognize_audio(audio)
            self._record_timing("recognition", recognition_started)
            session.performance["transcription_ms"] = max(
                0.0, (monotonic() - recognition_started) * 1000
            )
            model_load_ms = result.metadata.get("model_load_ms")
            if isinstance(model_load_ms, (int, float)):
                session.performance["stt_model_load_ms"] = float(model_load_ms)
            if result.error is not None:
                session.performance["turn_status"] = "recognition_error"
                if self.voice_debug:
                    self._emit_voice_debug(
                        session,
                        result,
                        rejection_reason=result.error.code,
                    )
                self._fail_session(session, "recognition", RuntimeError(result.error.message), provider_error=result.error)
                return "Speech recognition is unavailable right now."
            self.router.dispatch(Event(EventType.RECOGNITION_FINISHED, {"session_id": session.session_id, "confidence": result.confidence}, source="voice_controller"))
            if not result.is_final:
                session.current_transcript = result.transcript
                self.router.dispatch(Event(EventType.PARTIAL_TRANSCRIPT, {"session_id": session.session_id}, source="voice_controller"))
                return ""
            return self._process_recognition_result(result, session)
        except Exception as exc:
            self._fail_session(session, "recognition", exc)
            return "Speech recognition is unavailable right now."
        finally:
            if (
                capture_was_enabled
                and not self._pause_requested.is_set()
                and session.current_state != VoiceState.ERROR
            ):
                self.audio_stream.input.set_capture_enabled(True)
                self.recognizer.start_listening()
                self._listening_event.set()
                session.microphone_state = "listening"
                self._notify_status("LISTENING — SPEAK NOW")
                self._debug_voice(
                    "microphone_ready",
                    provider=self._vad_provider_name(),
                )
                playback_finished = session.performance.pop(
                    "playback_finished_at", None
                )
                if isinstance(playback_finished, (int, float)):
                    session.performance["microphone_ready_after_playback_ms"] = max(
                        0.0, (monotonic() - playback_finished) * 1000
                    )
                    self._debug_voice(
                        "microphone_ready_after_playback",
                        readiness_ms=session.performance[
                            "microphone_ready_after_playback_ms"
                        ],
                        provider=self._vad_provider_name(),
                    )
            self._emit_performance(session)

    def _emit_wake_detection(self, confidence: float, audio: bytes = b"") -> Optional[Event]:
        now = monotonic()
        cooldown = max(0.0, float(getattr(self.settings, "wake_word_cooldown", 1.0)))
        digest = sha256(audio).hexdigest() if audio else None
        if digest is not None and digest == self._last_wake_audio_digest:
            return None
        if digest is not None and digest in self._seen_wake_event_digests:
            return None
        if now - self._last_wake_activation_at < cooldown:
            return None
        self._last_wake_activation_at = now
        self._last_wake_audio_digest = digest
        if digest is not None:
            if len(self._wake_digest_order) == self._wake_digest_order.maxlen:
                self._seen_wake_event_digests.discard(self._wake_digest_order[0])
            self._wake_digest_order.append(digest)
            self._seen_wake_event_digests.add(digest)
        detected_at = datetime.now(timezone.utc)
        self._last_wake_detected_at = detected_at.isoformat()
        self._wake_activation_count += 1
        event = Event(
            EventType.WAKE_WORD_DETECTED,
            {
                "provider": self.wake_word_detector.name,
                "timestamp": detected_at.isoformat(),
                "activation_id": uuid4().hex,
                "confidence": max(0.0, min(1.0, float(confidence))),
            },
            source="voice_controller",
            timestamp=detected_at,
        )
        self.router.dispatch(event)
        return event

    def handle_wake_word(self, audio: Optional[bytes] = None) -> Optional[Event]:
        if not self.enabled or not getattr(self.settings, "voice_enabled", False) or not getattr(self.settings, "wake_word_enabled", False):
            return None
        if self.wake_word_detector is None or not self.wake_word_detector.is_enabled():
            return None
        audio = audio or b""
        if self.wake_word_detector.name == "openwakeword":
            from app.voice.wake_word_providers import resample_pcm16

            audio = resample_pcm16(
                audio,
                self.audio_stream.input.capture_sample_rate,
                16000,
            )
        detection = self.wake_word_detector.detect_audio_result(audio or b"")
        if detection.error is not None:
            self._record_wake_error(detection.error)
            return None
        if not detection.detected:
            return None
        return self._emit_wake_detection(detection.confidence, audio or b"")

    def handle_wake_transcript(self, transcript: str) -> Optional[Event]:
        if not self.enabled or not getattr(self.settings, "voice_enabled", False) or not getattr(self.settings, "wake_word_enabled", False):
            return None
        if not self.wake_word_detector.is_enabled() or not self.wake_word_detector.detect_transcript(transcript):
            return None
        normalized = " ".join(transcript.casefold().split())
        return self._emit_wake_detection(1.0, normalized.encode("utf-8"))

    def handle_interrupt(self, session: VoiceSession) -> None:
        if session is None:
            return None
        session.interrupted = True
        session.interruption_state = "user_interrupt"
        session.cancellation = True
        if self.tts is not None:
            self.tts.interrupt()
        if session.current_state == VoiceState.IDLE:
            session.set_state(VoiceState.LISTENING)
        session.set_state(VoiceState.INTERRUPTED)
        self.recognizer.cancel()
        self.router.dispatch(Event(EventType.TTS_INTERRUPTED, {"session_id": session.session_id}, source="voice_controller"))

    def process_transcript(self, transcript: str, *, session: Optional[VoiceSession] = None) -> str:
        if not self.enabled or not transcript or not transcript.strip():
            return ""
        session = session or self._active_session or self.start_session()
        capture_was_enabled = self.audio_stream.input.capture_enabled
        if capture_was_enabled:
            self.recognizer.stop_listening()
            self.audio_stream.input.set_capture_enabled(False)
            self._listening_event.clear()
            session.microphone_state = "muted_for_processing"
        try:
            self.router.dispatch(Event(EventType.RECOGNITION_STARTED, {"session_id": session.session_id}, source="voice_controller"))
            self._notify_status("RECOGNIZING")
            recognition_started = monotonic()
            result = self.recognizer.recognize_once(transcript, timeout=getattr(self.settings, "stt_timeout", None))
            self._record_timing("recognition", recognition_started)
            if result.error is not None:
                self._fail_session(session, "recognition", RuntimeError(result.error.message), provider_error=result.error)
                return "Speech recognition is unavailable right now."
            if not result.is_final:
                session.current_transcript = result.transcript
                self.router.dispatch(Event(EventType.PARTIAL_TRANSCRIPT, {"session_id": session.session_id}, source="voice_controller"))
                return ""
            self.router.dispatch(Event(EventType.RECOGNITION_FINISHED, {"session_id": session.session_id, "confidence": result.confidence}, source="voice_controller"))
            return self._process_recognition_result(result, session)
        except Exception as exc:
            self._fail_session(session, "recognition", exc)
            return "Speech recognition is unavailable right now."
        finally:
            if (
                capture_was_enabled
                and not self._pause_requested.is_set()
                and session.current_state != VoiceState.ERROR
            ):
                self.audio_stream.input.set_capture_enabled(True)
                self.recognizer.start_listening()
                self._listening_event.set()
                session.microphone_state = "listening"

    def _process_recognition_result(self, result: SpeechRecognitionResult, session: VoiceSession) -> str:
        if not session.processing_guard.acquire(blocking=False):
            return ""
        try:
            return self._process_recognition_result_once(result, session)
        finally:
            session.processing_guard.release()

    def _process_recognition_result_once(self, result: SpeechRecognitionResult, session: VoiceSession) -> str:
        transcript = result.transcript.strip()
        session.performance["measurement_session"] = (
            "cold" if self._voice_turn_count == 0 else "warm"
        )
        rejection_reason = self._recognition_rejection_reason(result)
        if rejection_reason is not None:
            session.performance["turn_status"] = "empty_recognition" if not transcript else "rejected_recognition"
            session.performance["recognition_rejection_reason"] = rejection_reason
            session.set_state(VoiceState.IDLE)
            if self.voice_debug:
                self._emit_voice_debug(
                    session, result, rejection_reason=rejection_reason
                )
            return ""
        self._voice_turn_count += 1
        deduplication_key = " ".join(transcript.casefold().split())
        if deduplication_key in session.processed_transcripts:
            if session.current_state == VoiceState.IDLE:
                session.set_state(VoiceState.LISTENING)
            session.performance["turn_status"] = "duplicate_transcript"
            return ""
        session.processed_transcripts.add(deduplication_key)
        session.current_transcript = transcript
        session.final_transcript = transcript
        session.recognition_state = "finished"
        if session.current_state == VoiceState.INTERRUPTED:
            session.set_state(VoiceState.LISTENING)
        if session.current_state == VoiceState.IDLE:
            session.set_state(VoiceState.LISTENING)
        self.router.dispatch(Event(EventType.FINAL_TRANSCRIPT, {"session_id": session.session_id, "confidence": result.confidence}, source="voice_controller"))
        session.set_state(VoiceState.PROCESSING)
        self._notify_status("THINKING")
        if session.cancellation:
            return ""
        control_response = self._handle_voice_control(transcript, session)
        speech_pipeline: Optional[_VoiceSpeechPipeline] = None
        if control_response is not None:
            response = control_response
            session.performance["intent"] = "voice_control"
            session.performance["response_source"] = "voice_control"
            if (
                session.termination_reason == "return_to_standby"
                and self._cancel_event is not None
            ):
                self._cancel_event.set()
        else:
            try:
                ai_started = monotonic()
                process_voice_input = self.core.process_voice_input
                if "on_response_chunk" in signature(
                    process_voice_input
                ).parameters:
                    speech_pipeline = _VoiceSpeechPipeline(self, session)
                    self._active_speech_pipeline = speech_pipeline
                    response = process_voice_input(
                        transcript, on_response_chunk=speech_pipeline
                    )
                else:
                    response = process_voice_input(transcript)
                session.performance["ai_generation_ms"] = max(
                    0.0, (monotonic() - ai_started) * 1000
                )
                self._record_timing("ai", ai_started)
            except Exception:
                if speech_pipeline is not None:
                    speech_pipeline.cancel()
                self._fail_session(session, "runtime", RuntimeError("The voice request could not be processed."))
                return "JARVIS could not process that voice request."
            finally:
                if speech_pipeline is not None:
                    try:
                        streamed = speech_pipeline.finish()
                    finally:
                        self._active_speech_pipeline = None
                else:
                    streamed = False
        session.response_text = response
        session.performance["turn_status"] = "completed"
        if self.voice_debug:
            self._emit_voice_debug(session, result)
        if session.cancellation:
            return response
        if not response:
            session.set_state(VoiceState.IDLE)
            return response
        if speech_pipeline is not None and streamed:
            if speech_pipeline.error is not None:
                self._fail_session(
                    session,
                    "tts",
                    RuntimeError(speech_pipeline.error.message),
                    provider_error=speech_pipeline.error,
                )
                return response
            session.speaking_state = "finished"
            if session.current_state == VoiceState.SPEAKING:
                session.set_state(VoiceState.IDLE)
            if session.termination_reason in {"user_stop", "user_exit", "return_to_standby"} and self._cancel_event is not None:
                self._cancel_event.set()
            return response
        try:
            session.speaking_state = "speaking"
            session.set_state(VoiceState.SPEAKING)
            self._notify_status("SPEAKING | Microphone muted")
            speech_started = monotonic()
            speech = self._speak_text(response, session)
            self._record_timing("speech", speech_started)
            if isinstance(session.performance.get("speech_ended_at"), float):
                session.performance["response_complete_ms"] = max(
                    0.0,
                    (monotonic() - session.performance["speech_ended_at"]) * 1000,
                )
            if speech.error is not None:
                self._fail_session(session, "tts", RuntimeError(speech.error.message), provider_error=speech.error)
                return response
            self.router.dispatch(Event(EventType.TTS_STARTED, {"session_id": session.session_id, "provider": speech.provider}, source="voice_controller"))
            self.router.dispatch(Event(EventType.TTS_FINISHED, {"session_id": session.session_id}, source="voice_controller"))
            session.speaking_state = "finished"
            if session.current_state == VoiceState.SPEAKING:
                session.set_state(VoiceState.IDLE)
            if session.termination_reason in {"user_stop", "user_exit", "return_to_standby"} and self._cancel_event is not None:
                self._cancel_event.set()
            return response
        except Exception:
            self._fail_session(session, "tts", RuntimeError("Local speech playback failed."))
            return response

    def _emit_performance(self, session: VoiceSession) -> None:
        if not self.performance_diagnostics or not session.performance:
            return
        measurements = " ".join(
            f"{key}={value:.0f}ms"
            for key, value in session.performance.items()
            if key.endswith("_ms") and isinstance(value, (int, float))
        )
        warmth = session.performance.get("measurement_session", "unknown")
        if measurements:
            status = session.performance.get("turn_status", "completed_turn")
            self._notify_status(
                f"VOICE PERFORMANCE | {status} | {warmth} | {measurements}"
            )

    def _recognition_rejection_reason(
        self, result: SpeechRecognitionResult
    ) -> Optional[str]:
        transcript = result.transcript.strip()
        if not transcript:
            return "empty transcript"
        if result.provider != "faster-whisper":
            return None
        if not re.search(r"[A-Za-z0-9]", transcript):
            return "transcript contains no words or numbers"
        minimum_confidence = float(
            getattr(self.settings, "stt_min_confidence", 0.15)
        )
        if result.confidence < minimum_confidence:
            return "confidence below configured threshold"
        no_speech_probability = result.metadata.get("no_speech_probability")
        if (
            isinstance(no_speech_probability, (int, float))
            and no_speech_probability
            >= float(getattr(self.settings, "stt_no_speech_threshold", 0.6))
        ):
            return "recognizer marked the audio as likely non-speech"
        return None

    def _emit_voice_debug(
        self,
        session: VoiceSession,
        result: SpeechRecognitionResult,
        *,
        rejection_reason: Optional[str] = None,
    ) -> None:
        if not self.voice_debug:
            return
        from app.voice.local_providers import sanitize_speech_text

        transcript = sanitize_speech_text(result.transcript)
        if re.search(
            r"(?i)\b(?:private|confidential|medical|bank|credit card|social security)\b",
            result.transcript,
        ):
            transcript = "[sensitive transcript withheld]"
        else:
            transcript = re.sub(
                r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
                "[email redacted]",
                transcript,
                flags=re.IGNORECASE,
            )
            transcript = re.sub(
                r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)",
                "[number redacted]",
                transcript,
            )
        duration = session.performance.get("speech_duration_ms")
        duration_text = (
            f"{float(duration):.0f}ms"
            if isinstance(duration, (int, float))
            else "unavailable"
        )
        recognition = session.performance.get("transcription_ms")
        recognition_text = (
            f"{float(recognition):.0f}ms"
            if isinstance(recognition, (int, float))
            else "unavailable"
        )
        confidence_text = (
            f"{result.confidence:.2f}"
            if result.confidence > 0
            else "unavailable"
        )
        core_diagnostics = getattr(self.core, "get_request_diagnostics", None)
        details = (
            core_diagnostics()
            if rejection_reason is None and callable(core_diagnostics)
            else {}
        )
        details["intent"] = session.performance.get(
            "intent", details.get("intent", "unavailable")
        )
        details["response_source"] = session.performance.get(
            "response_source",
            details.get("response_source", "not_processed"),
        )
        self._notify_status(
            "VOICE DEBUG | "
            f"transcript={transcript or '[empty]'} | "
            f"recognition={recognition_text} | speech={duration_text} | "
            f"model={self._effective_stt_model()} | "
            f"beam_size={getattr(self.recognizer, 'beam_size', 'unavailable')} | "
            f"vad={self._vad_provider_name()} | "
            f"vad_energy_threshold={self.activity_detector.threshold:.4f} | "
            f"vad_neural_threshold={self.activity_detector.neural_threshold:.2f} | "
            f"confidence={confidence_text} | "
            f"no_speech={result.metadata.get('no_speech_probability', 'unavailable')} | "
            f"rejection={rejection_reason or 'none'} | "
            f"intent={details.get('intent', 'unavailable')} | "
            f"application={details.get('recognized_application') or 'none'} | "
            f"resolved_intent={details.get('resolved_intent', 'unavailable')} | "
            f"authorization_result={details.get('authorization_result', 'not_applicable')} | "
            f"execution_result={details.get('execution_result', 'not_applicable')} | "
            f"failure_reason={details.get('failure_reason') or 'none'} | "
            f"provider={details.get('selected_provider', 'unavailable')} | "
            f"fallback={details.get('fallback_reason') or 'none'} | "
            f"response_source={details.get('response_source', 'unavailable')}"
        )

    def _effective_stt_model(self) -> str:
        identifier = getattr(self.recognizer, "_model_identifier", None)
        if callable(identifier):
            return str(identifier())
        return str(getattr(self.recognizer, "model_path", "unavailable"))

    def _vad_provider_name(self) -> str:
        if getattr(self.activity_detector, "neural_vad_error", None):
            return "adaptive_energy_fallback"
        if getattr(self.activity_detector, "_neural_vad_loaded", False):
            return "silero"
        if getattr(self.activity_detector, "neural_enabled", False):
            return "silero_lazy"
        return "adaptive_energy"

    def _debug_voice(self, event: str, **details: Any) -> None:
        if not self.voice_debug:
            return
        safe_details = " ".join(
            f"{key}={value:.3f}"
            if isinstance(value, float)
            else f"{key}={value}"
            for key, value in details.items()
        )
        self._notify_status(
            f"VOICE DEBUG | {event}"
            + (f" | {safe_details}" if safe_details else "")
        )

    def _record_timing(self, stage: str, started_at: float) -> None:
        duration = round(max(0.0, monotonic() - started_at), 3)
        logger = getattr(self.core, "logger", None)
        if logger is not None:
            logger.info("Voice %s completed in %.3f seconds", stage, duration)

    def _handle_voice_control(
        self, transcript: str, session: VoiceSession
    ) -> Optional[str]:
        import re

        normalized = transcript.casefold().replace("’", "").replace("'", "")
        command = " ".join(re.sub(r"[^\w\s]", " ", normalized).split())
        if self.voice_mode == VoiceMode.WAKE_WORD and command in {
            "go to sleep",
            "you can sleep now",
            "stand by",
            "thats all",
            "that is all",
            "thats it",
            "that is it",
            "stop listening",
            "goodbye jarvis",
            "bye jarvis",
            "nothing else",
            "exit voice mode",
        }:
            session.termination_reason = "return_to_standby"
            self._debug_voice(
                "conversation_termination_detected",
                command=command,
            )
            return "Standing by."
        if command == "pause listening":
            self.pause_listening()
            return "Listening paused. Press R on the keyboard to resume."
        if command == "resume listening":
            if self.resume_listening():
                return "Listening resumed."
            return "Listening is not paused."
        if command == "stop playback":
            self.stop_playback()
            return "Playback stopped."
        if command == "stop listening":
            session.termination_reason = "user_stop"
            return "Listening stopped."
        if command in {"exit voice mode", "goodbye jarvis"}:
            session.termination_reason = "user_exit"
            return "Goodbye."
        return None

    def _fail_session(self, session: VoiceSession, component: str, error: Exception, *, provider_error: Optional[SpeechProviderError] = None) -> None:
        message = f"{component}: {error}"
        session.errors.append(message)
        session.recognition_state = "error" if component == "recognition" else session.recognition_state
        session.speaking_state = "error" if component == "tts" else session.speaking_state
        if session.current_state not in {VoiceState.ERROR, VoiceState.STOPPED}:
            session.set_state(VoiceState.ERROR)
        self._notify_status("ERROR | Voice provider or device unavailable")
        if component == "tts":
            event_type = EventType.TTS_ERROR
        elif component == "microphone":
            event_type = EventType.MICROPHONE_DISCONNECTED
        else:
            event_type = EventType.RECOGNITION_ERROR
        payload: Dict[str, Any] = {"session_id": session.session_id, "component": component, "error": str(error)}
        if provider_error is not None:
            payload["provider_error"] = provider_error.to_dict()
        self.router.dispatch(Event(event_type, payload, source="voice_controller"))
        self._release_resources(session)

    def _release_resources(self, session: VoiceSession) -> None:
        try:
            self.recognizer.cancel()
        finally:
            try:
                if self._keep_audio_stream_for_wake_session:
                    self.audio_stream.input.set_capture_enabled(False)
                else:
                    self.audio_stream.release()
            finally:
                if self.tts.get_state() == "SPEAKING":
                    self.tts.cancel()
                session.microphone_state = "stopped"
