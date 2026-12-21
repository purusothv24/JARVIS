from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4


class MessageRole(str, Enum):
    SYSTEM = "SYSTEM"
    USER = "USER"
    ASSISTANT = "ASSISTANT"
    TOOL = "TOOL"


@dataclass(slots=True)
class ModelMessage:
    role: MessageRole | str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.role, str):
            self.role = MessageRole(self.role.upper())


@dataclass(slots=True)
class ToolCall:
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    call_id: str = ""


@dataclass(slots=True)
class ModelRequest:
    messages: List[ModelMessage]
    model: str
    temperature: float = 0.2
    max_tokens: Optional[int] = None
    tools: List[ToolCall] = field(default_factory=list)
    timeout: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    request_id: str = field(default_factory=lambda: uuid4().hex)

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("ModelRequest requires at least one message.")
        self.metadata.setdefault("request_id", self.request_id)


@dataclass(slots=True)
class ModelResponse:
    content: str
    model: str
    provider: str
    usage: Dict[str, int] = field(default_factory=dict)
    finish_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    tool_calls: List[ToolCall] = field(default_factory=list)


@dataclass(slots=True)
class ModelResponseChunk:
    content_delta: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    finish_reason: Optional[str] = None
