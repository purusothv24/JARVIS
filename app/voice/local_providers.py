from __future__ import annotations

import importlib.util
import math
import os
import platform
import re
import shutil
import time
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from pathlib import Path
from threading import Event, Lock
from typing import Any, Callable, Dict, Optional

from .core import (
    SpeechOutput,
    SpeechProviderError,
    SpeechRecognitionResult,
    SpeechRecognizer,
    TextToSpeechEngine,
)


def _audio_device_available(kind: str) -> bool:
    try:
        import sounddevice

        devices = sounddevice.query_devices()
        channel_key = "max_input_channels" if kind == "input" else "max_output_channels"
        return any(int(device.get(channel_key, 0)) > 0 for device in devices)
    except (ImportError, RuntimeError, OSError):
        return False
    except Exception:
        return False


def _installed(package_name: str) -> bool:
    try:
        return importlib.util.find_spec(package_name) is not None
    except (ImportError, ValueError):
        return False


def default_whisper_download_root(model_name: str = "small.en") -> Path:
    if model_name not in {"base", "base.en", "small.en"}:
        raise ValueError(f"Unsupported cached Faster-Whisper model: {model_name}")
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        return Path(local_app_data) / "JARVIS" / "models" / "whisper" / model_name
    return (
        Path.home()
        / ".local"
        / "share"
        / "JARVIS"
        / "models"
        / "whisper"
        / model_name
    )


def resolve_cached_whisper_model(model_path: str | Path) -> Path | None:
    """Resolve a model directory or the Hugging Face cache created by download_root."""
    root = Path(model_path).expanduser()
    supported_models = ("base", "base.en", "small.en")
    if (
        not root.is_absolute()
        and not root.exists()
        and root.name.casefold() in supported_models
    ):
        root = default_whisper_download_root().parent / root.name
    if root.is_dir() and all(
        (root / name).is_file()
        for name in ("config.json", "model.bin", "tokenizer.json")
    ):
        return root.resolve()

    cache_roots = [root]
    model_name = root.name.casefold()
    if model_name.startswith("models--systran--faster-whisper-"):
        model_name = model_name.removeprefix("models--systran--faster-whisper-")
    if model_name not in supported_models:
        return None
    nested = root / f"models--Systran--faster-whisper-{model_name}"
    if nested.is_dir():
        cache_roots.insert(0, nested)
    for cache_root in cache_roots:
        if not cache_root.is_dir():
            continue
        snapshots = cache_root / "snapshots"
        if not snapshots.is_dir():
            continue
        ref_main = cache_root / "refs" / "main"
        preferred = None
        if ref_main.is_file():
            try:
                preferred = (snapshots / ref_main.read_text(encoding="utf-8").strip()).resolve()
            except (OSError, RuntimeError):
                preferred = None
        candidates = ([preferred] if preferred is not None else []) + sorted(
            (path for path in snapshots.iterdir() if path.is_dir()),
            key=lambda path: path.name,
            reverse=True,
        )
        for candidate in candidates:
            if candidate is not None and all(
                (candidate / name).is_file()
                for name in ("config.json", "model.bin", "tokenizer.json")
            ):
                return candidate.resolve()
    return None


def pcm16_to_float32(audio: bytes, *, channels: int = 1) -> Any:
    """Convert interleaved little-endian PCM16 to normalized mono float32."""
    import numpy

    if channels < 1:
        raise ValueError("PCM channel count must be positive.")
    if len(audio) % (2 * channels):
        raise ValueError("PCM16 audio length is not aligned to complete channel frames.")
    samples = numpy.frombuffer(audio, dtype="<i2").astype(numpy.float32)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return (samples / 32768.0).astype(numpy.float32, copy=False)


def resample_float32(samples: Any, source_rate: int, target_rate: int) -> Any:
    """Linearly resample normalized mono audio while preserving both endpoints."""
    import numpy

    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("Audio sample rates must be positive.")
    if samples.size == 0 or source_rate == target_rate:
        return numpy.asarray(samples, dtype=numpy.float32)
    output_length = max(
        1, int(round(samples.size * target_rate / source_rate))
    )
    return numpy.interp(
        numpy.linspace(0, max(0, samples.size - 1), output_length),
        numpy.arange(samples.size),
        samples,
    ).astype(numpy.float32)


class FasterWhisperRecognizer(SpeechRecognizer):
    """Lazy, CPU/offline Faster-Whisper adapter requiring a preinstalled local model directory."""

    def __init__(
        self,
        *,
        model_path: str = "",
        language: str = "en",
        compute_type: str = "int8",
        vocabulary_hint: str = "",
        beam_size: int = 3,
        no_speech_threshold: float = 0.6,
        sample_rate: int = 16000,
        channels: int = 1,
        model_factory: Optional[Callable[[str], Any]] = None,
        package_available: Optional[bool] = None,
        audio_device_check: Optional[Callable[[], bool]] = None,
    ) -> None:
        super().__init__(name="faster-whisper", provider="faster-whisper")
        self.model_path = model_path
        self.language = language
        self.compute_type = compute_type
        self.vocabulary_hint = vocabulary_hint.strip()
        self.beam_size = max(1, min(10, int(beam_size)))
        self.no_speech_threshold = max(0.0, min(1.0, float(no_speech_threshold)))
        self.sample_rate = sample_rate
        self.channels = channels
        self.target_sample_rate = 16000
        self._model_factory = model_factory
        self._package_available_override = package_available
        self._audio_device_check = audio_device_check or (lambda: _audio_device_available("input"))
        self._model: Any = None
        self._listening = False
        self._cancelled = Event()
        self._executor: Optional[ThreadPoolExecutor] = None
        self._transcription_future: Optional[Future[Any]] = None
        self._future_lock = Lock()
        self._model_lock = Lock()
        self._model_load_ms = 0.0
        self._model_load_pending = False

    def _is_installed(self) -> bool:
        if self._package_available_override is not None:
            return self._package_available_override
        return _installed("faster_whisper")

    def _resolved_model_path(self) -> Path | None:
        configured_path = Path(
            self.model_path or default_whisper_download_root()
        ).expanduser()
        if self._model_factory is not None and configured_path.is_dir():
            return configured_path.resolve()
        return resolve_cached_whisper_model(configured_path)

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is not None:
                return self._model
            resolved_path = self._resolved_model_path()
            if resolved_path is None:
                raise RuntimeError("The configured local Faster-Whisper model cache is unavailable.")
            started = time.monotonic()
            if self._model_factory is not None:
                self._model = self._model_factory(str(resolved_path))
                self._model_load_ms = max(0.0, (time.monotonic() - started) * 1000)
                self._model_load_pending = True
                return self._model
            if not self._is_installed():
                raise ImportError("The 'faster-whisper' package is not installed.")
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                str(resolved_path),
                device="cpu",
                compute_type=self.compute_type,
                cpu_threads=4,
                num_workers=1,
            )
            self._model_load_ms = max(0.0, (time.monotonic() - started) * 1000)
            self._model_load_pending = True
            return self._model

    def warm_up(self) -> float:
        self._load_model()
        return self._model_load_ms

    def _transcribe(self, audio: bytes) -> tuple[list[str], list[float], list[float]]:
        model = self._load_model()
        samples = pcm16_to_float32(audio, channels=self.channels)
        if samples.size == 0:
            return [], [], []
        if self.sample_rate != self.target_sample_rate:
            samples = resample_float32(
                samples, self.sample_rate, self.target_sample_rate
            )
        options: dict[str, Any] = {
            "language": self.language,
            "vad_filter": False,
            "beam_size": self.beam_size,
            "condition_on_previous_text": False,
            "temperature": 0.0,
            "no_speech_threshold": self.no_speech_threshold,
        }
        if self.vocabulary_hint:
            options["initial_prompt"] = self.vocabulary_hint
        segments, _ = model.transcribe(samples, **options)
        recognized: list[str] = []
        log_probabilities: list[float] = []
        no_speech_probabilities: list[float] = []
        for segment in segments:
            text = str(getattr(segment, "text", "")).strip()
            if text:
                recognized.append(text)
                log_probabilities.append(float(getattr(segment, "avg_logprob", 0.0)))
                probability = getattr(segment, "no_speech_prob", None)
                if isinstance(probability, (int, float)):
                    no_speech_probabilities.append(float(probability))
        return recognized, log_probabilities, no_speech_probabilities

    def _wait_for_transcription(
        self,
        future: Future[tuple[list[str], list[float], list[float]]],
        timeout: float,
    ) -> tuple[list[str], list[float], list[float]] | None:
        deadline = time.monotonic() + max(0.01, timeout)
        while True:
            if self._cancelled.is_set():
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise FutureTimeoutError()
            try:
                return future.result(timeout=min(0.1, remaining))
            except FutureTimeoutError:
                if time.monotonic() >= deadline:
                    raise

    def recognize_audio(self, audio: bytes, *, timeout: Optional[float] = None) -> SpeechRecognitionResult:
        if self._cancelled.is_set():
            self._cancelled.clear()
            return SpeechRecognitionResult(
                transcript="",
                provider=self.provider,
                error=SpeechProviderError(self.provider, "cancelled", "Speech recognition was cancelled."),
            )
        if not audio:
            return SpeechRecognitionResult(transcript="", is_final=True, provider=self.provider)
        if len(audio) < 2:
            return SpeechRecognitionResult(transcript="", is_final=True, provider=self.provider)
        try:
            with self._future_lock:
                if self._transcription_future is not None and not self._transcription_future.done():
                    return SpeechRecognitionResult(
                        transcript="",
                        provider=self.provider,
                        error=SpeechProviderError(
                            self.provider,
                            "recognition_busy",
                            "Previous local speech recognition has not finished.",
                            retryable=True,
                        ),
                    )
                if timeout is None:
                    recognized, log_probabilities, no_speech_probabilities = self._transcribe(audio)
                else:
                    if self._executor is None:
                        self._executor = ThreadPoolExecutor(
                            max_workers=1, thread_name_prefix="jarvis-whisper"
                        )
                    self._transcription_future = self._executor.submit(
                        self._transcribe, audio
                    )
                    future = self._transcription_future
            if timeout is not None:
                result = self._wait_for_transcription(future, timeout)
                if result is None:
                    self._cancelled.clear()
                    return SpeechRecognitionResult(
                        transcript="",
                        provider=self.provider,
                        error=SpeechProviderError(
                            self.provider,
                            "cancelled",
                            "Speech recognition was cancelled.",
                        ),
                    )
                recognized, log_probabilities, no_speech_probabilities = result
            confidence = math.exp(sum(log_probabilities) / len(log_probabilities)) if log_probabilities else 0.0
            if self._cancelled.is_set():
                self._cancelled.clear()
                return SpeechRecognitionResult(
                    transcript="",
                    provider=self.provider,
                    error=SpeechProviderError(self.provider, "cancelled", "Speech recognition was cancelled."),
                )
            metadata = {
                "language": self.language,
                "compute_type": self.compute_type,
                "model": self._model_identifier(),
                "beam_size": self.beam_size,
                **(
                    {
                        "no_speech_probability": sum(no_speech_probabilities)
                        / len(no_speech_probabilities)
                    }
                    if no_speech_probabilities
                    else {}
                ),
                **(
                    {"model_load_ms": self._model_load_ms}
                    if self._model_load_pending
                    else {}
                ),
            }
            self._model_load_pending = False
            return SpeechRecognitionResult(
                transcript=" ".join(recognized),
                is_final=True,
                confidence=confidence,
                provider=self.provider,
                metadata=metadata,
            )
        except FutureTimeoutError:
            return SpeechRecognitionResult(
                transcript="",
                provider=self.provider,
                error=SpeechProviderError(
                    self.provider,
                    "recognition_timeout",
                    "Local speech recognition exceeded its configured time limit.",
                    retryable=True,
                ),
            )
        except Exception as exc:
            code = "dependency_unavailable" if isinstance(exc, ImportError) else "recognition_failed"
            if self._resolved_model_path() is None:
                code = "model_unavailable"
            return SpeechRecognitionResult(
                transcript="",
                provider=self.provider,
                error=SpeechProviderError(
                    self.provider,
                    code,
                    "The local speech model or recognition operation is unavailable.",
                    retryable=code == "recognition_failed",
                ),
            )

    def _model_identifier(self) -> str:
        configured_name = Path(self.model_path).name.casefold()
        if configured_name in {"base", "base.en", "small.en"}:
            return configured_name
        for part in reversed(Path(self.model_path).parts):
            prefix = "models--systran--faster-whisper-"
            if part.casefold().startswith(prefix):
                return part.casefold().removeprefix(prefix)
        return configured_name or "custom"

    @property
    def effective_model_path(self) -> Path | None:
        return self._resolved_model_path()

    def recognize_once(self, transcript: str, *, timeout: Optional[float] = None) -> SpeechRecognitionResult:
        return SpeechRecognitionResult(
            transcript="",
            provider=self.provider,
            error=SpeechProviderError(self.provider, "audio_required", "Faster-Whisper requires PCM audio; text input is not supported."),
        )

    def start_listening(self) -> None:
        self._cancelled.clear()
        self._listening = True

    def stop_listening(self) -> None:
        self._listening = False

    def cancel(self) -> None:
        self._cancelled.set()
        self._listening = False

    def get_status(self) -> Dict[str, Any]:
        installed = self._is_installed()
        model_available = self._resolved_model_path() is not None
        try:
            audio_available: Optional[bool] = bool(self._audio_device_check())
        except Exception:
            audio_available = False
        configured = bool(self.language and self.sample_rate == 16000)
        available = installed and model_available and audio_available
        return {
            "provider": self.name,
            "installed": installed,
            "available": available,
            "model_available": model_available,
            "audio_device_available": audio_available,
            "configuration_valid": configured,
            "details": {
                "model": self._model_identifier(),
                "language": self.language,
                "compute_type": self.compute_type,
                "sample_rate": self.target_sample_rate,
                "vocabulary_hint_configured": bool(self.vocabulary_hint),
                "network_required_at_runtime": False,
            },
        }


class Pyttsx3SpeechEngine(TextToSpeechEngine):
    """Lazy offline pyttsx3 adapter using the operating system's installed speech engine."""

    def __init__(
        self,
        *,
        voice: str = "default",
        rate: float = 1.0,
        pitch: float = 1.0,
        volume: float = 0.8,
        output_device: str = "default",
        engine_factory: Optional[Callable[[], Any]] = None,
        package_available: Optional[bool] = None,
        audio_device_check: Optional[Callable[[], bool]] = None,
    ) -> None:
        super().__init__(name="pyttsx3", voice=voice, rate=rate, pitch=pitch, volume=volume, output_device=output_device)
        self._engine_factory = engine_factory
        self._package_available_override = package_available
        self._audio_device_check = audio_device_check or (lambda: _audio_device_available("output"))
        self._engine: Any = None

    def _is_installed(self) -> bool:
        if self._package_available_override is not None:
            return self._package_available_override
        return _installed("pyttsx3")

    def _get_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        if self._engine_factory is not None:
            self._engine = self._engine_factory()
        else:
            if not self._is_installed():
                raise ImportError("The 'pyttsx3' package is not installed.")
            import pyttsx3

            self._engine = pyttsx3.init()
        self._configure(self._engine)
        return self._engine

    def _configure(self, engine: Any) -> None:
        if self.voice and self.voice != "default":
            voices = engine.getProperty("voices") or []
            selected = next(
                (voice for voice in voices if self.voice.casefold() in {str(getattr(voice, "id", "")).casefold(), str(getattr(voice, "name", "")).casefold()}),
                None,
            )
            if selected is None:
                raise RuntimeError(f"Configured TTS_VOICE is unavailable: {self.voice}")
            engine.setProperty("voice", selected.id)
        engine.setProperty("rate", max(1, int(200 * self.rate)))
        engine.setProperty("volume", max(0.0, min(1.0, self.volume)))

    def speak(self, text: str) -> SpeechOutput:
        if not text or not text.strip():
            return SpeechOutput(text=text, provider=self.name, voice=self.voice, rate=self.rate, pitch=self.pitch, volume=self.volume, output_device=self.output_device)
        try:
            engine = self._get_engine()
            self.state = "SPEAKING"
            engine.say(text)
            engine.runAndWait()
            return SpeechOutput(
                text=text,
                provider=self.name,
                voice=self.voice,
                rate=self.rate,
                pitch=self.pitch,
                volume=self.volume,
                output_device=self.output_device,
                metadata={"pitch_applied": False, "pitch_note": "pyttsx3 does not expose a portable pitch control."},
            )
        except Exception as exc:
            self.state = "ERROR"
            code = "dependency_unavailable" if isinstance(exc, ImportError) else "synthesis_failed"
            return SpeechOutput(
                text=text,
                provider=self.name,
                voice=self.voice,
                rate=self.rate,
                pitch=self.pitch,
                volume=self.volume,
                output_device=self.output_device,
                error=SpeechProviderError(self.name, code, str(exc), retryable=code == "synthesis_failed"),
            )

    def interrupt(self) -> None:
        self.cancel()
        self.state = "INTERRUPTED"

    def cancel(self) -> None:
        if self._engine is not None:
            try:
                self._engine.stop()
            finally:
                self.state = "STOPPED"
        else:
            self.state = "STOPPED"

    def finish(self) -> None:
        self.state = "IDLE"

    def get_status(self) -> Dict[str, Any]:
        installed = self._is_installed()
        try:
            audio_available: Optional[bool] = bool(self._audio_device_check())
        except Exception:
            audio_available = False
        voice_configured = bool(self.voice)
        available = installed and audio_available
        system = platform.system()
        if system == "Linux":
            driver_path = shutil.which("espeak-ng") or shutil.which("espeak")
            platform_driver_available = driver_path is not None
        else:
            driver_path = None
            platform_driver_available = system in {"Windows", "Darwin"}
        return {
            "provider": self.name,
            "installed": installed,
            "available": available and platform_driver_available,
            "model_available": True,
            "audio_device_available": audio_available,
            "configuration_valid": voice_configured and self.rate > 0 and 0.0 <= self.volume <= 1.0,
            "details": {
                "voice": self.voice,
                "rate": self.rate,
                "pitch": self.pitch,
                "pitch_supported": False,
                "output_device": self.output_device,
                "output_device_supported": False,
                "system_speech_driver_available": platform_driver_available,
                "system_speech_driver": driver_path or system,
                "network_required_at_runtime": False,
            },
        }


_CREDENTIAL_SPEECH_PATTERNS = (
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*"),
    re.compile(r"(?i)\b(?:sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{30,}|gh[pousr]_[A-Za-z0-9_]{20,})\b"),
    re.compile(
        r"(?i)\b(password|passphrase|api[ _-]?key|access[ _-]?token|"
        r"credential|secret)\s*(?:is|:|=)\s*[^\s,;]+"
    ),
)


def sanitize_speech_text(text: str) -> str:
    """Keep useful prose while removing markup and recognizable credential values."""
    value = str(text or "")
    if re.search(
        r"(?i)\b(?:private\s+)?(?:form\s+)?draft\s+(?:values|contents|details)\b",
        value,
    ):
        return "I won't read private draft contents aloud."
    value = re.sub(r"```.*?```", lambda match: match.group(0).strip("`"), value, flags=re.S)
    value = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"(?i)\bhttps?://\S+", "web link", value)
    value = re.sub(r"`([^`]*)`", r"\1", value)
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", value)
    value = re.sub(r"(?m)^\s*[-*+]\s+", "", value)
    value = re.sub(r"(?m)^\s*\d+[.)]\s+", "", value)
    value = re.sub(r"(?m)^\s*>\s?", "", value)
    value = re.sub(r"(?m)^\s*\|?[-:| ]+\|?\s*$", "", value)
    value = re.sub(r"[*_~]{1,3}", "", value)
    for pattern in _CREDENTIAL_SPEECH_PATTERNS:
        value = pattern.sub(
            lambda match: f"{match.group(1) if match.lastindex else 'credential'} redacted",
            value,
        )
    return re.sub(r"\s+", " ", value).strip()


def split_speech_chunks(text: str, max_characters: int = 360) -> list[str]:
    if max_characters <= 0:
        raise ValueError("Speech chunk size must be positive.")
    sentences = re.split(r"(?<=[.!?])\s+", sanitize_speech_text(text))
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        remaining = sentence.strip()
        while remaining:
            room = max_characters - len(current) - (1 if current else 0)
            if len(remaining) <= room:
                current = f"{current} {remaining}".strip()
                remaining = ""
                continue
            boundary = remaining.rfind(" ", 0, max(1, room + 1))
            if boundary <= 0:
                boundary = room
            part, remaining = remaining[:boundary].strip(), remaining[boundary:].strip()
            if current:
                chunks.append(current)
                current = ""
            if part:
                chunks.append(part)
    if current:
        chunks.append(current)
    return chunks


class KokoroOnnxSpeechEngine(TextToSpeechEngine):
    """Lazy local Kokoro ONNX synthesis with serialized, cancellable playback."""

    def __init__(
        self,
        *,
        model_path: str = "",
        voices_path: str = "",
        voice: str = "af_heart",
        rate: float = 1.0,
        language: str = "en-us",
        output_device: str = "default",
        model_factory: Optional[Callable[[str, str], Any]] = None,
        playback_factory: Optional[Callable[[Any, int, str], None]] = None,
        playback_stop: Optional[Callable[[], None]] = None,
        package_available: Optional[bool] = None,
        audio_device_check: Optional[Callable[[], bool]] = None,
        max_chunk_characters: int = 360,
    ) -> None:
        super().__init__(
            name="kokoro",
            voice=voice,
            rate=rate,
            output_device=output_device,
        )
        self.model_path = model_path
        self.voices_path = voices_path
        self.language = language
        self._model_factory = model_factory
        self._playback_factory = playback_factory
        self._playback_stop = playback_stop
        self._package_available_override = package_available
        self._audio_device_check = audio_device_check or (
            lambda: _audio_device_available("output")
        )
        self.max_chunk_characters = max_chunk_characters
        self._model: Any = None
        self._model_lock = Lock()
        self._play_lock = Lock()
        self._cancelled = Event()
        self._sounddevice: Any = None
        self._warmed_up = False

    def _is_installed(self) -> bool:
        if self._package_available_override is not None:
            return self._package_available_override
        return _installed("kokoro_onnx")

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is not None:
                return self._model
            model_path = Path(self.model_path).expanduser()
            voices_path = Path(self.voices_path).expanduser()
            if not model_path.is_file() or not voices_path.is_file():
                raise FileNotFoundError("The configured local Kokoro model files are unavailable.")
            if self._model_factory is not None:
                self._model = self._model_factory(str(model_path), str(voices_path))
                return self._model
            if not self._is_installed():
                raise ImportError("The 'kokoro-onnx' package is not installed.")
            from kokoro_onnx import Kokoro

            self._model = Kokoro(str(model_path), str(voices_path))
            return self._model

    def _play(self, samples: Any, sample_rate: int) -> None:
        if self._playback_factory is not None:
            self._playback_factory(samples, sample_rate, self.output_device)
            return
        import sounddevice

        self._sounddevice = sounddevice
        device: Any = self.output_device
        if isinstance(device, str) and device.isdigit():
            device = int(device)
        sounddevice.play(
            samples,
            samplerate=sample_rate,
            device=None if device == "default" else device,
            blocking=True,
        )

    def begin_streaming(self) -> None:
        self._cancelled.clear()
        self.state = "IDLE"

    def synthesize_audio(self, text: str) -> tuple[Any, int]:
        spoken_text = sanitize_speech_text(text)
        if not spoken_text:
            return None, 0
        if self._cancelled.is_set():
            return None, 0
        samples, sample_rate = self._get_model().create(
            spoken_text,
            voice=self.voice,
            speed=self.rate,
            lang=self.language,
        )
        return samples, int(sample_rate)

    def play_audio(self, samples: Any, sample_rate: int) -> None:
        if samples is None or sample_rate <= 0 or self._cancelled.is_set():
            return
        self.state = "SPEAKING"
        self._play(samples, sample_rate)

    def warm_up(self) -> None:
        if self._warmed_up:
            return
        self.synthesize_audio("Ready.")
        self._warmed_up = True

    def speak(self, text: str) -> SpeechOutput:
        spoken_text = sanitize_speech_text(text)
        output = SpeechOutput(
            text=spoken_text,
            provider=self.name,
            voice=self.voice,
            rate=self.rate,
            output_device=self.output_device,
        )
        if not spoken_text:
            return output
        if not self._play_lock.acquire(blocking=False):
            output.error = SpeechProviderError(
                self.name,
                "playback_busy",
                "Speech playback is already active.",
                retryable=True,
            )
            return output
        started = time.monotonic()
        self._cancelled.clear()
        self.state = "SPEAKING"
        try:
            chunks = split_speech_chunks(
                spoken_text, max_characters=self.max_chunk_characters
            )
            for chunk in chunks:
                if self._cancelled.is_set():
                    break
                samples, sample_rate = self.synthesize_audio(chunk)
                if self._cancelled.is_set():
                    break
                self.play_audio(samples, int(sample_rate))
            self.state = "STOPPED" if self._cancelled.is_set() else "IDLE"
            output.metadata = {
                "chunk_count": len(chunks),
                "duration_seconds": round(time.monotonic() - started, 3),
                "cancelled": self._cancelled.is_set(),
                "offline": True,
            }
            return output
        except ImportError:
            self.state = "ERROR"
            output.error = SpeechProviderError(
                self.name,
                "dependency_unavailable",
                "Kokoro or SoundDevice is not installed.",
            )
        except FileNotFoundError:
            self.state = "ERROR"
            output.error = SpeechProviderError(
                self.name,
                "model_unavailable",
                "The local Kokoro model or voice file is unavailable.",
            )
        except Exception:
            self.state = "ERROR"
            output.error = SpeechProviderError(
                self.name,
                "synthesis_failed",
                "Local speech synthesis or playback failed.",
                retryable=True,
            )
        finally:
            self._play_lock.release()
        return output

    def interrupt(self) -> None:
        self.cancel()
        self.state = "INTERRUPTED"

    def cancel(self) -> None:
        self._cancelled.set()
        try:
            if self._playback_stop is not None:
                self._playback_stop()
            elif self._sounddevice is not None:
                self._sounddevice.stop()
        finally:
            self.state = "STOPPED"

    def finish(self) -> None:
        if not self._cancelled.is_set():
            self.state = "IDLE"

    def get_status(self) -> Dict[str, Any]:
        installed = self._is_installed()
        model_available = (
            bool(self.model_path)
            and Path(self.model_path).expanduser().is_file()
            and bool(self.voices_path)
            and Path(self.voices_path).expanduser().is_file()
        )
        try:
            audio_available: Optional[bool] = bool(self._audio_device_check())
        except Exception:
            audio_available = False
        return {
            "provider": self.name,
            "installed": installed,
            "available": installed and model_available and audio_available,
            "model_available": model_available,
            "audio_device_available": audio_available,
            "configuration_valid": bool(self.voice and self.language and self.rate > 0),
            "details": {
                "voice": self.voice,
                "language": self.language,
                "rate": self.rate,
                "offline": True,
                "device_selection_supported": True,
            },
        }


class UnavailableSpeechRecognizer(SpeechRecognizer):
    def __init__(self, name: str, reason: str) -> None:
        super().__init__(name=name, provider=name)
        self.reason = reason

    def _error(self) -> SpeechProviderError:
        return SpeechProviderError(self.name, "provider_unavailable", self.reason)

    def recognize_once(self, transcript: str, *, timeout: Optional[float] = None) -> SpeechRecognitionResult:
        return SpeechRecognitionResult(transcript="", provider=self.name, error=self._error())

    def recognize_audio(self, audio: bytes, *, timeout: Optional[float] = None) -> SpeechRecognitionResult:
        return SpeechRecognitionResult(transcript="", provider=self.name, error=self._error())

    def start_listening(self) -> None:
        return None

    def stop_listening(self) -> None:
        return None

    def cancel(self) -> None:
        return None

    def get_status(self) -> Dict[str, Any]:
        return {"provider": self.name, "installed": False, "available": False, "model_available": False, "audio_device_available": None, "configuration_valid": False, "details": {"error": self.reason}}


class UnavailableTextToSpeechEngine(TextToSpeechEngine):
    def __init__(self, name: str, reason: str) -> None:
        super().__init__(name=name)
        self.reason = reason

    def speak(self, text: str) -> SpeechOutput:
        error = SpeechProviderError(self.name, "provider_unavailable", self.reason)
        self.state = "ERROR"
        return SpeechOutput(text=text, provider=self.name, error=error)

    def interrupt(self) -> None:
        self.state = "INTERRUPTED"

    def cancel(self) -> None:
        self.state = "STOPPED"

    def finish(self) -> None:
        self.state = "IDLE"

    def get_status(self) -> Dict[str, Any]:
        return {"provider": self.name, "installed": False, "available": False, "model_available": None, "audio_device_available": None, "configuration_valid": False, "details": {"error": self.reason}}
