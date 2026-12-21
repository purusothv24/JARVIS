from __future__ import annotations

import logging
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from app.ai.conversation import ConversationContext
from app.config.settings import BASE_DIR, get_settings
from app.core.event import Event, EventRouter, EventType
from app.memory.advanced import MemoryConsolidator, MemoryContext, MemoryContextBudget, MemoryQuery, MemoryQueryBuilder, MemoryRelevanceScorer, MemoryRetriever
from app.memory.base import MemoryConfidence, MemoryImportance, MemoryPolicy, MemoryRecord, MemoryScope, MemorySource, MemoryStatus, MemoryStore, MemoryType
from app.memory.sqlite_store import SQLiteMemoryStore


LEGACY_MEMORY_DATABASE_PATH = BASE_DIR / "data" / "memory" / "memory.sqlite"


def _database_path(database_url: str) -> Path:
    value = database_url.replace("sqlite:///", "").replace("sqlite://", "")
    return Path(value).expanduser().resolve()


def _warn_if_legacy_database_exists(database_url: str) -> None:
    if not LEGACY_MEMORY_DATABASE_PATH.is_file():
        return
    active_path = _database_path(database_url)
    legacy_path = LEGACY_MEMORY_DATABASE_PATH.resolve()
    if active_path == legacy_path:
        message = (
            "Legacy JARVIS memory database detected and configured as the active "
            "database. It will be used in place; no migration is performed."
        )
    else:
        message = (
            "Legacy JARVIS memory database detected at data/memory/memory.sqlite. "
            "It was not opened or migrated. Set MEMORY_DATABASE_URL explicitly "
            "to continue using that database."
        )
    warnings.warn(message, UserWarning, stacklevel=3)


class MemoryManager:
    def __init__(
        self,
        *,
        store: Optional[MemoryStore] = None,
        database_url: Optional[str] = None,
        policy: Optional[MemoryPolicy] = None,
        event_router: Optional[EventRouter] = None,
        auto_consolidation: bool = True,
    ) -> None:
        self.settings = get_settings()
        selected_database_url = (
            database_url
            or self.settings.memory_database_url
            or f"sqlite:///{self.settings.memory_path}/memory.sqlite"
        )
        if store is None:
            _warn_if_legacy_database_exists(selected_database_url)
        self.policy = policy or MemoryPolicy(
            min_importance=MemoryImportance.LOW,
            min_confidence=MemoryConfidence.UNKNOWN,
            default_scope=MemoryScope.USER,
        )
        self.memory_store = store or SQLiteMemoryStore(selected_database_url)
        self.event_router = event_router
        self.auto_consolidation = auto_consolidation
        self.query_builder = MemoryQueryBuilder()
        self.relevance_scorer = MemoryRelevanceScorer()
        self.context_budget = MemoryContextBudget()
        self.retriever = MemoryRetriever(self, query_builder=self.query_builder, scorer=self.relevance_scorer, budget=self.context_budget)
        self.consolidator = MemoryConsolidator()

    def store(self, memory: MemoryRecord) -> MemoryRecord:
        if not self.policy.allow_record(memory):
            memory.active = False
            self._emit_event(EventType.SYSTEM_EVENT, {"memory_rejected": memory.as_dict()})
            raise ValueError("Memory was rejected by the policy.")
        if memory.source == MemorySource.EXPLICIT_USER_STATEMENT and memory.content.lower().startswith("remember"):
            pass
        original_id = memory.memory_id
        memory = self._merge_if_duplicate(memory)
        if memory.memory_id != original_id:
            self._emit_event(EventType.SYSTEM_EVENT, {"memory_updated": {"memory_id": memory.memory_id}})
            return memory
        memory.updated_at = datetime.now(timezone.utc)
        self.memory_store.insert(memory)
        self._emit_event(EventType.SYSTEM_EVENT, {"memory_stored": {"memory_id": memory.memory_id, "type": memory.memory_type.value}})
        return memory

    def retrieve(self, query: str, *, limit: int = 10, scope: Optional[MemoryScope] = None) -> List[MemoryRecord]:
        matches = self.memory_store.search(query, limit=limit, scope=scope)
        if not matches:
            candidates = self.memory_store.list_recent(limit=max(limit * 10, 50))
            if scope is not None:
                candidates = [memory for memory in candidates if memory.scope == scope]
            matches = self._filter_by_query_overlap(candidates, query)
        ordered = self._score_candidates(matches, query)
        return ordered[:limit]

    def get(self, memory_id: str) -> Optional[MemoryRecord]:
        return self.memory_store.get(memory_id)

    def update(self, memory_id: str, changes: Dict[str, Any]) -> Optional[MemoryRecord]:
        updated = self.memory_store.update(memory_id, changes)
        if updated is not None:
            self._emit_event(EventType.SYSTEM_EVENT, {"memory_updated": {"memory_id": memory_id}})
        return updated

    def delete(self, memory_id: str) -> bool:
        removed = self.memory_store.delete(memory_id)
        if removed:
            self._emit_event(EventType.SYSTEM_EVENT, {"memory_deleted": {"memory_id": memory_id}})
        return removed

    def clear(self, scope: Optional[MemoryScope] = None) -> int:
        removed = self.memory_store.clear(scope=scope)
        self._emit_event(EventType.SYSTEM_EVENT, {"memory_cleared": {"scope": scope.value if scope else "all", "count": removed}})
        return removed

    def search(self, query: str, *, limit: int = 10, scope: Optional[MemoryScope] = None) -> List[MemoryRecord]:
        return self.retrieve(query, limit=limit, scope=scope)

    def retrieve_for_context(
        self,
        current_message: str,
        *,
        context: Optional[ConversationContext] = None,
        scope: Optional[MemoryScope] = None,
        limit: int = 5,
    ) -> MemoryContext:
        query = self.query_builder.build(current_message, context=context, scope=scope, limit=limit)
        memories = self.retriever.retrieve(query, context=context, limit=limit)
        memories = [
            memory for memory in memories
            if memory.status == MemoryStatus.ACTIVE and memory.active and self.policy.allow_record(memory)
        ]
        consolidated_summary_records = self.consolidator.consolidate(memories)
        summary = self.consolidator.summarizer.summarize(consolidated_summary_records)
        return MemoryContext(
            query=query,
            memories=memories,
            summary=summary,
            total_characters=sum(len(memory.content) for memory in memories),
        )

    def count(self) -> int:
        return self.memory_store.count()

    def list_recent(self, *, limit: int = 10) -> List[MemoryRecord]:
        return self.memory_store.list_recent(limit=limit)

    def list_by_type(self, memory_type: MemoryType, *, limit: int = 10) -> List[MemoryRecord]:
        return self.memory_store.list_by_type(memory_type, limit=limit)

    def resolve_conflicts(self, candidate: MemoryRecord) -> List[MemoryRecord]:
        if candidate.memory_type != MemoryType.PREFERENCE:
            return []
        existing = self.memory_store.list_by_type(MemoryType.PREFERENCE, limit=200)
        conflicts: List[MemoryRecord] = []
        for memory in existing:
            if (
                memory.memory_type == MemoryType.PREFERENCE
                and memory.memory_id != candidate.memory_id
                and memory.status == MemoryStatus.ACTIVE
                and memory.active
                and MemoryRecord.detect_conflict(memory, candidate)
            ):
                conflicts.append(memory)
        return conflicts

    def _merge_if_duplicate(self, record: MemoryRecord) -> MemoryRecord:
        duplicates = self.search(record.normalized_content, limit=3)
        for existing in duplicates:
            if existing.normalized_content == record.normalized_content and existing.memory_type == record.memory_type:
                existing.updated_at = datetime.now(timezone.utc)
                existing.content = record.content
                existing.metadata.update(record.metadata)
                self.memory_store.update(existing.memory_id, {"content": record.content, "metadata": existing.metadata})
                return existing
        return record

    def _filter_by_query_overlap(self, memories: Iterable[MemoryRecord], query: str) -> List[MemoryRecord]:
        query_tokens = {
            token for token in re.findall(r"[a-z0-9]+", query.lower()) if len(token) > 2
        }
        if not query_tokens:
            return list(memories)
        filtered: List[MemoryRecord] = []
        for memory in memories:
            memory_tokens = {
                token for token in re.findall(r"[a-z0-9]+", memory.normalized_content.lower()) if len(token) > 2
            }
            if query_tokens & memory_tokens:
                filtered.append(memory)
        return filtered

    def _score_candidates(self, memories: Iterable[MemoryRecord], query: str) -> List[MemoryRecord]:
        scored: List[tuple[float, MemoryRecord]] = []
        query_lower = query.lower()
        for memory in memories:
            relevance = 1.0 if memory.normalized_content.lower() in query_lower else 0.0
            if relevance == 0.0:
                relevance = sum(1 for term in query_lower.split() if term in memory.normalized_content.lower()) / max(1, len(query_lower.split()))
            importance_score = {MemoryImportance.LOW: 1.0, MemoryImportance.NORMAL: 2.0, MemoryImportance.HIGH: 3.0, MemoryImportance.CRITICAL: 4.0}[memory.importance]
            confidence_score = {MemoryConfidence.UNKNOWN: 0.0, MemoryConfidence.INFERRED: 1.0, MemoryConfidence.OBSERVED: 2.0, MemoryConfidence.IMPORTED: 3.0, MemoryConfidence.EXPLICIT: 4.0}[memory.confidence]
            recency_score = 1.0 / (1.0 + ((datetime.now(timezone.utc) - (memory.updated_at or memory.created_at)).days or 1))
            access_score = float(memory.access_count) / max(1, memory.access_count + 1)
            total = relevance * 4.0 + importance_score + confidence_score + recency_score + access_score
            scored.append((total, memory))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [memory for _, memory in scored]

    def _emit_event(self, event_type: EventType, payload: Dict[str, Any]) -> None:
        if self.event_router is not None:
            self.event_router.dispatch(Event(event_type, payload, source="memory_manager", timestamp=datetime.now(timezone.utc)))
