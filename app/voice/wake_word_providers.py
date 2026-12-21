from __future__ import annotations

import importlib.util
from pathlib import Path
from threading import Event
from typing import Any, Callable, Dict, Optional

from .core import WakeWordDetectionResult, WakeWordDetector, WakeWordError
from .local_providers import _audio_device_available


class OpenWakeWordDetector(WakeWordDetector):
    """Offline OpenWakeWord adapter that accepts only explicitly configured local model files."""

    def __init__(
        self,
        *,
        wake_phrase: str = "Hey JARVIS",
        model_path: str = "",
        asset_dir: str = "",
        threshold: float = 0.5,
        model_factory: Optional[Callable[[str], Any]] = None,
        package_available: Optional[bool] = None,
        audio_device_check: Optional[Callable[[], bool]] = None,
    ) -> None:
        super().__init__(wake_phrase, threshold=threshold, name="openwakeword")
        self.model_path = model_path
        self.asset_dir = asset_dir
        self._model_factory = model_factory
        self._package_available_override = package_available
        self._audio_device_check = audio_device_check or (lambda: _audio_device_available("input"))
        self.model: Any = None
        self._cancelled = Event()
        self._pcm_buffer = bytearray()
        self._frame_bytes = 1280 * 2

    def _is_installed(self) -> bool:
        if self._package_available_override is not None:
            return self._package_available_override
        try:
            return importlib.util.find_spec("openwakeword") is not None
        except (ImportError, ValueError):
            return False

    def _local_model_path(self) -> Optional[Path]:
        if not self.model_path:
            return None
        configured_path = Path(self.model_path).expanduser()
        if configured_path.is_file():
            return configured_path.resolve()
        if self.model_path.strip().casefold().replace(" ", "_") != "hey_jarvis":
            return None
        try:
            package_spec = importlib.util.find_spec("openwakeword")
        except (ImportError, ValueError):
            return None
        if package_spec is None or package_spec.origin is None:
            return None
        model_dir = Path(package_spec.origin).parent / "resources" / "models"
        candidates = sorted(model_dir.glob("hey_jarvis*.onnx"))
        return candidates[0].resolve() if candidates else None

    def _local_feature_assets(self) -> tuple[Optional[Path], Optional[Path]]:
        configured_dir = Path(self.asset_dir).expanduser() if self.asset_dir else None
        resolved_model = self._local_model_path()
        configured_model = Path(self.model_path).expanduser() if self.model_path else Path()
        model_parent = (
            resolved_model.parent
            if resolved_model is not None
            else configured_model.parent
        )
        directory = configured_dir or model_parent
        mel_path = directory / "melspectrogram.onnx"
        embedding_path = directory / "embedding_model.onnx"
        return (
            mel_path.resolve() if mel_path.is_file() else None,
            embedding_path.resolve() if embedding_path.is_file() else None,
        )

    def _load_model(self) -> Any:
        if self.model is not None:
            return self.model
        if not self._is_installed():
            raise ImportError("The optional 'openwakeword' package is not installed.")
        model_path = self._local_model_path()
        if model_path is None:
            raise FileNotFoundError("WAKE_WORD_MODEL must point to an existing local OpenWakeWord model file.")
        if self._model_factory is not None:
            self.model = self._model_factory(str(model_path))
        else:
            mel_path, embedding_path = self._local_feature_assets()
            if mel_path is None or embedding_path is None:
                raise FileNotFoundError(
                    "OpenWakeWord requires local melspectrogram.onnx and embedding_model.onnx assets; configure WAKE_WORD_ASSET_DIR."
                )
            from openwakeword.model import Model

            model_identifier = (
                "hey_jarvis"
                if self.model_path.strip().casefold().replace(" ", "_")
                == "hey_jarvis"
                else str(model_path)
            )
            self.model = Model(
                wakeword_models=[model_identifier],
                inference_framework="onnx",
                melspec_model_path=str(mel_path),
                embedding_model_path=str(embedding_path),
            )
        return self.model

    def start(self) -> None:
        self._cancelled.clear()
        self.last_error = None
        try:
            self._load_model()
        except ImportError as exc:
            self.last_error = WakeWordError(self.name, "dependency_unavailable", str(exc))
            raise RuntimeError(str(exc)) from exc
        except FileNotFoundError as exc:
            self.last_error = WakeWordError(self.name, "model_unavailable", str(exc))
            raise RuntimeError(str(exc)) from exc
        self.reset_state()
        self.is_listening = True

    def stop(self) -> None:
        self.is_listening = False
        self.reset_state()

    def reset_state(self) -> None:
        self._pcm_buffer.clear()
        if self.model is not None and hasattr(self.model, "reset"):
            self.model.reset()

    def cancel(self) -> None:
        self._cancelled.set()
        self.stop()

    def detect(self, transcript: str) -> bool:
        return False

    def detect_transcript(self, transcript: str) -> bool:
        return False

    def detect_audio(self, audio: bytes) -> bool:
        return self.detect_audio_result(audio).detected

    def detect_audio_result(self, audio: bytes) -> WakeWordDetectionResult:
        if self._cancelled.is_set():
            return WakeWordDetectionResult(
                False,
                provider=self.name,
                error=WakeWordError(self.name, "cancelled", "Wake-word detection was cancelled."),
            )
        try:
            model = self._load_model()
            self._pcm_buffer.extend(audio)
            confidence = 0.0
            while len(self._pcm_buffer) >= self._frame_bytes:
                import numpy

                frame_data = bytes(self._pcm_buffer[: self._frame_bytes])
                del self._pcm_buffer[: self._frame_bytes]
                frame = numpy.frombuffer(frame_data, dtype=numpy.int16)
                prediction: Dict[str, Any] = model.predict(frame)
                confidence = max(confidence, max((float(score) for score in prediction.values()), default=0.0))
            detected = confidence >= self.threshold
            return WakeWordDetectionResult(detected, confidence, self.name)
        except ImportError as exc:
            error = WakeWordError(self.name, "dependency_unavailable", str(exc))
        except FileNotFoundError as exc:
            error = WakeWordError(self.name, "model_unavailable", str(exc))
        except Exception as exc:
            error = WakeWordError(self.name, "detection_failed", str(exc))
        self.last_error = error
        return WakeWordDetectionResult(False, provider=self.name, error=error)

    def get_status(self) -> Dict[str, Any]:
        package_available = self._is_installed()
        wake_model_available = self._local_model_path() is not None
        mel_path, embedding_path = self._local_feature_assets()
        feature_assets_available = self._model_factory is not None or (mel_path is not None and embedding_path is not None)
        model_available = wake_model_available and feature_assets_available
        try:
            microphone_available: Optional[bool] = bool(self._audio_device_check())
        except Exception:
            microphone_available = False
        configuration_valid = bool(self.wake_phrase and self.model_path and 0.0 <= self.threshold <= 1.0)
        return {
            "provider": self.name,
            "installed": package_available,
            "package_available": package_available,
            "available": package_available and model_available,
            "model_available": model_available,
            "microphone_available": microphone_available,
            "configuration_valid": configuration_valid,
            "enabled": self.enabled,
            "state": "WAKE_LISTENING" if self.is_listening else "IDLE",
            "details": {
                "wake_phrase": self.wake_phrase,
                "model_path": self.model_path,
                "asset_dir": self.asset_dir,
                "feature_assets_available": feature_assets_available,
                "threshold": self.threshold,
                "offline": True,
                "network_required_at_runtime": False,
            },
        }


def resample_pcm16(audio: bytes, source_rate: int, target_rate: int = 16000) -> bytes:
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("Audio sample rates must be positive.")
    if len(audio) % 2:
        audio = audio[:-1]
    if not audio or source_rate == target_rate:
        return audio
    import numpy

    samples = numpy.frombuffer(audio, dtype=numpy.int16)
    if samples.size < 2:
        return b""
    output_size = max(1, int(round(samples.size * target_rate / source_rate)))
    output = numpy.interp(
        numpy.linspace(0, samples.size - 1, output_size),
        numpy.arange(samples.size),
        samples.astype(numpy.float32),
    )
    return numpy.clip(numpy.rint(output), -32768, 32767).astype(numpy.int16).tobytes()


class UnavailableWakeWordDetector(WakeWordDetector):
    def __init__(self, name: str, reason: str, *, wake_phrase: str = "Hey JARVIS") -> None:
        super().__init__(wake_phrase, name=name)
        self.reason = reason
        self.enabled = False
        self.last_error = WakeWordError(name, "provider_unavailable", reason)

    def start(self) -> None:
        self.last_error = WakeWordError(self.name, "provider_unavailable", self.reason)
        raise RuntimeError(self.reason)

    def detect(self, transcript: str) -> bool:
        return False

    def detect_transcript(self, transcript: str) -> bool:
        return False

    def detect_audio(self, audio: bytes) -> bool:
        return False

    def detect_audio_result(self, audio: bytes) -> WakeWordDetectionResult:
        return WakeWordDetectionResult(False, provider=self.name, error=self.last_error)

    def get_status(self) -> Dict[str, Any]:
        return {
            "provider": self.name,
            "installed": False,
            "available": False,
            "package_available": False,
            "model_available": False,
            "microphone_available": None,
            "configuration_valid": False,
            "enabled": self.enabled,
            "state": "WAKE_LISTENING" if self.is_listening else "IDLE",
            "details": {"error": self.reason},
        }
