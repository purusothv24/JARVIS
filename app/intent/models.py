from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4


class IntentCategory(str, Enum):
    CONVERSATIONAL = "conversational"
    INFORMATIONAL = "informational"
    COMMAND = "command"
    TASK = "task"
    MULTI_STEP_TASK = "multi-step task"
    AUTOMATION = "automation"
    SYSTEM_OPERATION = "system operation"
    APPLICATION_OPERATION = "application operation"
    COMMUNICATION = "communication"
    FILE_OPERATION = "file operation"
    WEB_OPERATION = "web operation"
    DEVICE_OPERATION = "device operation"
    SCHEDULING = "scheduling"
    MEMORY_OPERATION = "memory operation"
    CLARIFICATION_REQUIRED = "clarification-required"
    UNSUPPORTED = "unsupported"


@dataclass(slots=True)
class Entity:
    name: str
    type: str
    value: str
    confidence: float = 1.0
    normalized: Optional[str] = None


@dataclass(slots=True)
class StructuredIntent:
    intent_name: str
    intent_category: IntentCategory
    confidence: float
    original_input: str
    normalized_input: str
    entities: List[Entity] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=dict)
    requested_capability: Optional[str] = None
    target_application: Optional[str] = None
    target_device: Optional[str] = None
    requested_action: Optional[str] = None
    temporal_info: Dict[str, Any] = field(default_factory=dict)
    location_info: Dict[str, Any] = field(default_factory=dict)
    conversation_references: Dict[str, Any] = field(default_factory=dict)
    requires_task_execution: bool = False
    confirmation_required: bool = False
    reasoning_metadata: Dict[str, Any] = field(default_factory=dict)
    ambiguity_state: str = "clear"
    context_id: Optional[str] = None
    generated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if not self.intent_name:
            self.intent_name = "unknown_intent"
        if not self.original_input:
            self.original_input = self.normalized_input
        self.normalized_input = (self.normalized_input or self.original_input or "").strip()
        self.confidence = max(0.0, min(1.0, float(self.confidence)))
        self.reasoning_metadata.setdefault("intent_id", f"intent-{uuid4().hex[:12]}")


@dataclass(slots=True)
class IntentResult:
    structured_intent: StructuredIntent
    accepted: bool
    status: str
    issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
