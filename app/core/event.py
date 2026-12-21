from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class EventType(str, Enum):
    USER_SPEECH = "USER_SPEECH"
    USER_TEXT = "USER_TEXT"
    USER_MESSAGE_RECEIVED = "USER_MESSAGE_RECEIVED"
    SPEECH_STARTED = "speech_started"
    SPEECH_STOPPED = "speech_stopped"
    PARTIAL_TRANSCRIPT = "partial_transcript"
    FINAL_TRANSCRIPT = "final_transcript"
    RECOGNITION_STARTED = "recognition_started"
    RECOGNITION_FINISHED = "recognition_finished"
    RECOGNITION_ERROR = "recognition_error"
    TTS_STARTED = "tts_started"
    TTS_FINISHED = "tts_finished"
    TTS_INTERRUPTED = "tts_interrupted"
    TTS_ERROR = "tts_error"
    WAKE_WORD_DETECTED = "WAKE_WORD_DETECTED"
    WAKE_WORD_ERROR = "wake_word_error"
    MICROPHONE_CONNECTED = "microphone_connected"
    MICROPHONE_DISCONNECTED = "microphone_disconnected"
    AUDIO_DEVICE_CHANGED = "audio_device_changed"
    VOICE_SESSION_STARTED = "voice_session_started"
    VOICE_SESSION_FINISHED = "voice_session_finished"
    CONVERSATION_STARTED = "CONVERSATION_STARTED"
    AI_REQUEST_STARTED = "AI_REQUEST_STARTED"
    AI_RESPONSE_RECEIVED = "AI_RESPONSE_RECEIVED"
    AI_REQUEST_FAILED = "AI_REQUEST_FAILED"
    AI_RESPONSE = "AI_RESPONSE"
    TOOL_REQUEST = "TOOL_REQUEST"
    TOOL_RESULT = "TOOL_RESULT"
    DEVICE_EVENT = "DEVICE_EVENT"
    NOTIFICATION = "NOTIFICATION"
    SYSTEM_EVENT = "SYSTEM_EVENT"
    ERROR = "ERROR"
    TASK_STARTED = "TASK_STARTED"
    TASK_COMPLETED = "TASK_COMPLETED"
    TASK_FAILED = "TASK_FAILED"
    CONVERSATION_ENDED = "CONVERSATION_ENDED"
    SHUTDOWN = "SHUTDOWN"


@dataclass(slots=True)
class Event:
    type: EventType
    payload: Dict[str, Any] = field(default_factory=dict)
    source: str = "system"
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type.value,
            "payload": self.payload,
            "source": self.source,
            "timestamp": self.timestamp.isoformat(),
        }


class EventRouter:
    def __init__(self) -> None:
        self._handlers: Dict[EventType, List[Callable[[Event], None]]] = {}

    def register(self, event_type: EventType, handler: Callable[[Event], None]) -> None:
        self._handlers.setdefault(event_type, []).append(handler)

    def dispatch(self, event: Event) -> None:
        for handler in self._handlers.get(event.type, []):
            handler(event)

    def remove(self, event_type: EventType, handler: Callable[[Event], None]) -> None:
        handlers = self._handlers.get(event_type, [])
        self._handlers[event_type] = [item for item in handlers if item is not handler]
