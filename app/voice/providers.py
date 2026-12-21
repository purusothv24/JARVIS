from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.core.event import Event, EventType
from app.voice.core import AudioDeviceInfo, AudioDeviceManager, AudioInput, SpeechOutput, SpeechRecognitionResult, SpeechRecognizer, TextToSpeechEngine, VoiceMode, VoiceState, WakeWordDetector


class MockAudioInput(AudioInput):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(backend=self, **kwargs)
        self._callback: Any = None
        self._pending_audio: List[bytes] = []

    def start(self, audio_input: Optional[AudioInput] = None, callback: Any = None) -> None:
        if audio_input is None:
            super().start()
            return
        self._callback = callback
        for chunk in self._pending_audio:
            callback(chunk)
        self._pending_audio.clear()

    def stop(self) -> None:
        self._callback = None
        self.started = False
        self.closed = True
        self.capture_enabled = False

    def push_audio(self, audio: bytes) -> None:
        if self._callback is not None:
            self._callback(audio)
        else:
            self._pending_audio.append(audio)


class MockAudioDeviceManager(AudioDeviceManager):
    def __init__(self, *, available: bool = True) -> None:
        super().__init__(
            input_devices=[
                AudioDeviceInfo(device_id="mic-default", name="Default Microphone", kind="input", is_default=True),
                AudioDeviceInfo(device_id="mic-2", name="USB Microphone", kind="input", is_default=False),
            ],
            output_devices=[
                AudioDeviceInfo(device_id="speaker-default", name="Default Speaker", kind="output", is_default=True),
                AudioDeviceInfo(device_id="speaker-2", name="External Speaker", kind="output", is_default=False),
            ],
            available=available,
        )


class MockSpeechRecognizer(SpeechRecognizer):
    def __init__(self, name: str = "mock-stt", *, provider: str = "mock") -> None:
        super().__init__(name=name, provider=provider)

    def recognize_once(self, transcript: str, *, timeout: Optional[float] = None) -> SpeechRecognitionResult:
        text = (transcript or "").strip()
        if not text:
            return SpeechRecognitionResult(transcript="", is_final=True, confidence=0.0, partial=False, provider=self.provider)
        return SpeechRecognitionResult(transcript=text, is_final=True, confidence=0.96, partial=False, provider=self.provider)

    def recognize_audio(self, audio: bytes, *, timeout: Optional[float] = None) -> SpeechRecognitionResult:
        text = audio.decode("utf-8", errors="ignore").strip()
        return self.recognize_once(text, timeout=timeout)

    def start_listening(self) -> None:
        return None

    def stop_listening(self) -> None:
        return None

    def cancel(self) -> None:
        return None

    def get_status(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "installed": True,
            "available": True,
            "model_available": True,
            "audio_device_available": None,
            "configuration_valid": True,
            "details": {"offline": True, "network_required_at_runtime": False},
        }


class MockTextToSpeechEngine(TextToSpeechEngine):
    def __init__(self, *, name: str = "mock-tts", voice: str = "default", rate: float = 1.0, pitch: float = 1.0, volume: float = 0.8, output_device: str = "default") -> None:
        super().__init__(name=name, voice=voice, rate=rate, pitch=pitch, volume=volume, output_device=output_device)
        self.last_output: Optional[SpeechOutput] = None

    def speak(self, text: str) -> SpeechOutput:
        output = SpeechOutput(text=text, provider=self.name, voice=self.voice, rate=self.rate, pitch=self.pitch, volume=self.volume, output_device=self.output_device)
        self.last_output = output
        self.state = "SPEAKING"
        return output

    def interrupt(self) -> None:
        self.state = "INTERRUPTED"

    def cancel(self) -> None:
        self.state = "STOPPED"

    def finish(self) -> None:
        self.state = "IDLE"

    def get_state(self) -> str:
        return self.state

    def get_status(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "installed": True,
            "available": True,
            "model_available": True,
            "audio_device_available": None,
            "configuration_valid": True,
            "details": {"offline": True, "network_required_at_runtime": False},
        }


class MockWakeWordDetector(WakeWordDetector):
    def __init__(
        self,
        wake_phrase: str = "Hey JARVIS",
        *,
        detections: Optional[List[bool]] = None,
        scores: Optional[List[float]] = None,
        threshold: float = 0.5,
    ) -> None:
        super().__init__(wake_phrase=wake_phrase, threshold=threshold, name="mock")
        self.detections = list(detections if detections is not None else [True])
        self.scores = list(scores or [])

    def detect(self, transcript: str) -> bool:
        return self.detect_transcript(transcript)

    @staticmethod
    def _normalize_phrase(value: str) -> str:
        return " ".join(re.sub(r"[^\w\s]", " ", value.casefold()).split())

    def detect_transcript(self, transcript: str) -> bool:
        if not self.enabled:
            return False
        phrase = self._normalize_phrase(self.wake_phrase)
        value = self._normalize_phrase(transcript or "")
        return bool(phrase and (value == phrase or value.startswith(f"{phrase} ")))

    def detect_audio(self, audio: bytes) -> bool:
        if not self.enabled:
            return False
        if self.scores:
            return float(self.scores.pop(0)) >= self.threshold
        return self.detections.pop(0) if self.detections else False

    def get_status(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "installed": True,
            "available": True,
            "package_available": True,
            "model_available": True,
            "microphone_available": None,
            "configuration_valid": bool(self.wake_phrase) and 0.0 <= self.threshold <= 1.0,
            "enabled": self.enabled,
            "state": "WAKE_LISTENING" if self.is_listening else "IDLE",
            "details": {"mode": "test", "network_required_at_runtime": False},
        }


class ErrorSpeechRecognizer(SpeechRecognizer):
    def __init__(self, name: str = "error-stt") -> None:
        super().__init__(name=name, provider="error")

    def recognize_once(self, transcript: str, *, timeout: Optional[float] = None) -> SpeechRecognitionResult:
        raise RuntimeError("Speech recognition failed.")

    def recognize_audio(self, audio: bytes, *, timeout: Optional[float] = None) -> SpeechRecognitionResult:
        raise RuntimeError("Speech recognition failed.")

    def start_listening(self) -> None:
        return None

    def stop_listening(self) -> None:
        return None

    def cancel(self) -> None:
        return None
