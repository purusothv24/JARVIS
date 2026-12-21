from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Sequence
from uuid import uuid4


class MemoryType(str, Enum):
    WORKING = "WORKING"
    EPISODIC = "EPISODIC"
    SEMANTIC = "SEMANTIC"
    PREFERENCE = "PREFERENCE"


class MemorySource(str, Enum):
    EXPLICIT_USER_STATEMENT = "explicit_user_statement"
    USER_PREFERENCE = "user_preference"
    CONVERSATION = "conversation"
    TOOL_RESULT = "tool_result"
    IMPORTED_DATA = "imported_data"
    SYSTEM_GENERATED = "system_generated"
    ADMINISTRATOR_CONFIG = "administrator_config"


class MemoryConfidence(str, Enum):
    EXPLICIT = "EXPLICIT"
    INFERRED = "INFERRED"
    OBSERVED = "OBSERVED"
    IMPORTED = "IMPORTED"
    UNKNOWN = "UNKNOWN"


class MemoryImportance(str, Enum):
    LOW = "LOW"
    NORMAL = "NORMAL"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class MemoryScope(str, Enum):
    GLOBAL = "GLOBAL"
    USER = "USER"
    CONVERSATION = "CONVERSATION"
    SESSION = "SESSION"
    TASK = "TASK"


class MemoryStatus(str, Enum):
    ACTIVE = "ACTIVE"
    SUPERSEDED = "SUPERSEDED"
    ARCHIVED = "ARCHIVED"
    DELETED = "DELETED"


class MemoryOperationType(str, Enum):
    STORE = "STORE"
    UPDATE = "UPDATE"
    RETRIEVE = "RETRIEVE"
    DELETE = "DELETE"
    CLEAR = "CLEAR"
    LIST = "LIST"


@dataclass(slots=True)
class MemoryRecord:
    memory_type: MemoryType
    content: str
    normalized_content: str
    source: MemorySource
    confidence: MemoryConfidence
    importance: MemoryImportance
    memory_id: str = field(default_factory=lambda: uuid4().hex)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_accessed_at: Optional[datetime] = None
    access_count: int = 0
    expiration_at: Optional[datetime] = None
    conversation_id: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    active: bool = True
    scope: MemoryScope = MemoryScope.USER
    qualifier: Optional[str] = None
    version: int = 1
    status: MemoryStatus = MemoryStatus.ACTIVE
    superseded_by: Optional[str] = None
    valid_from: Optional[datetime] = None
    valid_until: Optional[datetime] = None

    def __post_init__(self) -> None:
        if isinstance(self.memory_type, str):
            self.memory_type = MemoryType(self.memory_type)
        if isinstance(self.source, str):
            self.source = MemorySource(self.source)
        if isinstance(self.confidence, str):
            self.confidence = MemoryConfidence(self.confidence)
        if isinstance(self.importance, str):
            self.importance = MemoryImportance(self.importance)
        if isinstance(self.scope, str):
            self.scope = MemoryScope(self.scope)
        if isinstance(self.status, str):
            self.status = MemoryStatus(self.status)
        if not self.memory_id:
            self.memory_id = uuid4().hex
        if self.created_at.tzinfo is None:
            self.created_at = self.created_at.replace(tzinfo=timezone.utc)
        if self.updated_at.tzinfo is None:
            self.updated_at = self.updated_at.replace(tzinfo=timezone.utc)
        if self.expiration_at and self.expiration_at.tzinfo is None:
            self.expiration_at = self.expiration_at.replace(tzinfo=timezone.utc)
        if self.valid_from and self.valid_from.tzinfo is None:
            self.valid_from = self.valid_from.replace(tzinfo=timezone.utc)
        if self.valid_until and self.valid_until.tzinfo is None:
            self.valid_until = self.valid_until.replace(tzinfo=timezone.utc)
        self.normalized_content = (self.normalized_content or self.content or "").strip()
        if not self.normalized_content:
            raise ValueError("Memory content cannot be empty.")
        if self.tags is None:
            self.tags = []

    @staticmethod
    def detect_conflict(left: "MemoryRecord", right: "MemoryRecord") -> bool:
        if left.memory_type != right.memory_type:
            return False
        if left.qualifier and right.qualifier:
            left_scope = (left.qualifier or "").lower()
            right_scope = (right.qualifier or "").lower()
            if left_scope != right_scope:
                return False
        return left.normalized_content.lower() != right.normalized_content.lower() and (
            any(token in left.normalized_content.lower() for token in ["prefer", "prefer", "like", "favorite"]) and any(token in right.normalized_content.lower() for token in ["prefer", "like", "favorite"]))

    def touch(self) -> None:
        self.last_accessed_at = datetime.now(timezone.utc)
        self.access_count += 1
        self.updated_at = datetime.now(timezone.utc)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "memory_type": self.memory_type.value,
            "content": self.content,
            "normalized_content": self.normalized_content,
            "source": self.source.value,
            "confidence": self.confidence.value,
            "importance": self.importance.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "last_accessed_at": self.last_accessed_at.isoformat() if self.last_accessed_at else None,
            "access_count": self.access_count,
            "expiration_at": self.expiration_at.isoformat() if self.expiration_at else None,
            "conversation_id": self.conversation_id,
            "tags": self.tags,
            "metadata": self.metadata,
            "active": self.active,
            "scope": self.scope.value,
            "qualifier": self.qualifier,
            "status": self.status.value,
            "version": self.version,
            "superseded_by": self.superseded_by,
            "valid_from": self.valid_from.isoformat() if self.valid_from else None,
            "valid_until": self.valid_until.isoformat() if self.valid_until else None,
        }


class MemoryStore:
    def insert(self, record: MemoryRecord) -> MemoryRecord:
        raise NotImplementedError

    def get(self, memory_id: str) -> Optional[MemoryRecord]:
        raise NotImplementedError

    def update(self, memory_id: str, changes: Dict[str, Any]) -> Optional[MemoryRecord]:
        raise NotImplementedError

    def delete(self, memory_id: str) -> bool:
        raise NotImplementedError

    def clear(self, scope: Optional[MemoryScope] = None) -> int:
        raise NotImplementedError

    def search(self, query: str, *, limit: int = 10, scope: Optional[MemoryScope] = None) -> List[MemoryRecord]:
        raise NotImplementedError

    def count(self, *, active_only: bool = True) -> int:
        raise NotImplementedError

    def list_recent(self, *, limit: int = 10) -> List[MemoryRecord]:
        raise NotImplementedError

    def list_by_type(self, memory_type: MemoryType, *, limit: int = 10) -> List[MemoryRecord]:
        raise NotImplementedError


class MemoryPolicy:
    def __init__(
        self,
        *,
        allowed_types: Optional[Sequence[MemoryType]] = None,
        min_importance: MemoryImportance = MemoryImportance.LOW,
        min_confidence: MemoryConfidence = MemoryConfidence.UNKNOWN,
        max_retention_days: int = 365,
        default_scope: MemoryScope = MemoryScope.USER,
        enable_sensitive_detection: bool = True,
    ) -> None:
        self.allowed_types = tuple(allowed_types or (MemoryType.WORKING, MemoryType.EPISODIC, MemoryType.SEMANTIC, MemoryType.PREFERENCE))
        self.min_importance = min_importance
        self.min_confidence = min_confidence
        self.max_retention_days = max_retention_days
        self.default_scope = default_scope
        self.enable_sensitive_detection = enable_sensitive_detection

    def allow_record(self, record: MemoryRecord) -> bool:
        if record.memory_type not in self.allowed_types:
            return False
        if self.enable_sensitive_detection and self._contains_sensitive_content(record.content):
            return False
        if self._importance_rank(record.importance) < self._importance_rank(self.min_importance):
            return False
        if self._confidence_rank(record.confidence) < self._confidence_rank(self.min_confidence):
            return False
        return True

    def sanitize(self, record: MemoryRecord) -> MemoryRecord:
        sanitized = record
        if self.enable_sensitive_detection:
            sanitized = self._redact_sensitive_record(record)
        return sanitized

    def _contains_sensitive_content(self, content: str) -> bool:
        lowered = content.lower()
        sensitive_markers = [
            "api_key", "apikey", "token", "secret", "password", "passwd", "private key", "credit card",
            "session cookie", "authorization", "bearer ", "ssh key", "credential", "auth token"
        ]
        return any(marker in lowered for marker in sensitive_markers)

    def _redact_sensitive_record(self, record: MemoryRecord) -> MemoryRecord:
        content = record.content
        for marker in ["api_key", "token", "secret", "password", "credit card", "session cookie"]:
            if marker in content.lower():
                content = "[REDACTED: sensitive content omitted]"
        record.content = content
        record.normalized_content = content
        return record

    def _importance_rank(self, importance: MemoryImportance) -> int:
        order = {MemoryImportance.LOW: 1, MemoryImportance.NORMAL: 2, MemoryImportance.HIGH: 3, MemoryImportance.CRITICAL: 4}
        return order.get(importance, 0)

    def _confidence_rank(self, confidence: MemoryConfidence) -> int:
        order = {MemoryConfidence.UNKNOWN: 0, MemoryConfidence.INFERRED: 1, MemoryConfidence.OBSERVED: 2, MemoryConfidence.IMPORTED: 3, MemoryConfidence.EXPLICIT: 4}
        return order.get(confidence, 0)

    def retention_for(self, memory_type: MemoryType) -> timedelta:
        mapping = {
            MemoryType.WORKING: timedelta(days=1),
            MemoryType.EPISODIC: timedelta(days=30),
            MemoryType.SEMANTIC: timedelta(days=365),
            MemoryType.PREFERENCE: timedelta(days=3650),
        }
        return mapping.get(memory_type, timedelta(days=30))


@dataclass(slots=True)
class MemoryOperation:
    action: str | MemoryOperationType
    target_type: Optional[MemoryType] = None
    payload: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.action, str):
            self.action = MemoryOperationType(self.action.upper())
        else:
            self.action = MemoryOperationType(self.action.value)
        if self.target_type is not None and isinstance(self.target_type, str):
            self.target_type = MemoryType(self.target_type)


MemoryOperationRequest = MemoryOperation
