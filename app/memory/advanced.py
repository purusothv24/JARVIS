from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from app.ai.conversation import ConversationContext
from app.memory.base import (
    MemoryConfidence,
    MemoryImportance,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    MemoryType,
)


@dataclass(slots=True)
class Entity:
    value: str
    type: str
    confidence: float = 1.0


class EntityExtractor:
    """Deterministic, provider-independent entity extraction for memory retrieval."""

    _PATTERNS: Dict[str, Sequence[str]] = {
        "PERSON": ("i", "me", "myself", "user"),
        "APPLICATION": ("app", "application", "software", "project"),
        "PROGRAMMING_LANGUAGE": ("python", "javascript", "typescript", "java", "rust", "c++", "c#", "go", "swift", "kotlin", "ruby", "php"),
        "DEVICE": ("android", "ios", "phone", "laptop", "desktop", "tablet", "watch"),
        "TECHNOLOGY": ("ai", "ml", "database", "api", "backend", "frontend", "mobile", "cloud", "docker", "kubernetes"),
        "TASK": ("build", "learn", "study", "develop", "ship", "prototype", "debug"),
        "PREFERENCE": ("prefer", "like", "love", "use", "choose"),
    }

    def extract(self, text: str) -> List[Entity]:
        value = (text or "").strip().lower()
        if not value:
            return []
        entities: List[Entity] = []
        seen: Set[Tuple[str, str]] = set()
        for entity_type, labels in self._PATTERNS.items():
            for label in labels:
                if re.search(rf"\b{re.escape(label)}\b", value):
                    key = (label, entity_type)
                    if key not in seen:
                        seen.add(key)
                        entities.append(Entity(value=label, type=entity_type))
        # Token-based fallback for obvious programming terms
        tokens = re.findall(r"[a-z0-9+#.]+", value)
        for token in tokens:
            if token in {"python", "javascript", "typescript", "java", "rust", "go", "swift", "kotlin", "ruby", "php", "c", "csharp", "c++"}:
                key = (token, "PROGRAMMING_LANGUAGE")
                if key not in seen:
                    seen.add(key)
                    entities.append(Entity(value=token, type="PROGRAMMING_LANGUAGE"))
        return entities


class TopicDetector:
    """Rule-based topic detector kept deterministic and replaceable."""

    _TOPIC_PATTERNS: Dict[str, Sequence[str]] = {
        "programming": ("python", "javascript", "java", "rust", "code", "programming", "software", "backend", "frontend", "developer", "language"),
        "projects": ("project", "app", "application", "prototype", "build", "ship", "implementation"),
        "technology": ("api", "database", "cloud", "ai", "ml", "docker", "kubernetes", "system", "technology"),
        "personal preference": ("prefer", "like", "favorite", "choose", "enjoy"),
        "education": ("learn", "study", "school", "course", "university", "semester", "class"),
        "travel": ("travel", "trip", "vacation", "flight", "hotel", "city"),
        "communication": ("message", "chat", "email", "call", "communication", "conversation"),
        "system administration": ("server", "deployment", "linux", "network", "admin", "ops"),
    }

    def detect(self, text: str) -> List[str]:
        lowered = (text or "").lower()
        topics: List[str] = []
        for topic, keywords in self._TOPIC_PATTERNS.items():
            if any(keyword in lowered for keyword in keywords):
                topics.append(topic)
        return topics


@dataclass(slots=True)
class MemoryQuery:
    text: str
    entities: List[str] = field(default_factory=list)
    topics: List[str] = field(default_factory=list)
    memory_types: List[MemoryType] = field(default_factory=list)
    scope: MemoryScope = MemoryScope.USER
    limit: int = 5
    minimum_relevance: float = 0.0
    minimum_confidence: MemoryConfidence = MemoryConfidence.UNKNOWN


class MemoryQueryBuilder:
    """Builds a bounded contextual query from conversation state."""

    def __init__(
        self,
        *,
        entity_extractor: Optional[EntityExtractor] = None,
        topic_detector: Optional[TopicDetector] = None,
    ) -> None:
        self.entity_extractor = entity_extractor or EntityExtractor()
        self.topic_detector = topic_detector or TopicDetector()

    def build(self, current_message: str, *, context: Optional[ConversationContext] = None, scope: Optional[MemoryScope] = None, limit: int = 5) -> MemoryQuery:
        text_parts = [current_message.strip()]
        if context is not None:
            for message in context.messages[-6:]:
                if message.content.strip():
                    text_parts.append(message.content.strip())
            task = context.metadata.get("active_task") if context.metadata else None
            if task:
                text_parts.append(str(task))
            topic = context.metadata.get("conversation_topic") if context.metadata else None
            if topic:
                text_parts.append(str(topic))
        combined = " ".join(part for part in text_parts if part)
        expanded = self._expand_text(combined)
        entities = self.entity_extractor.extract(expanded)
        topics = self.topic_detector.detect(expanded)
        memory_types = self._infer_memory_types(topics)
        resolved_scope = scope or (context.metadata.get("conversation_scope") if context and context.metadata else None) or MemoryScope.USER
        if isinstance(resolved_scope, str):
            resolved_scope = MemoryScope(resolved_scope.upper())
        return MemoryQuery(
            text=combined,
            entities=[entity.value for entity in entities],
            topics=topics,
            memory_types=memory_types,
            scope=resolved_scope,
            limit=max(1, min(limit, 10)),
            minimum_relevance=0.2,
            minimum_confidence=MemoryConfidence.UNKNOWN,
        )

    def _expand_text(self, text: str) -> str:
        lowered = text.lower()
        expansions = {
            "prefer": "preferred language programming language coding language development language",
            "language": "programming language preferred language coding language development language",
            "project": "project application software implementation development",
            "app": "application software project build",
            "build": "build project development implementation",
        }
        expanded_tokens: List[str] = [text]
        for token, expansion in expansions.items():
            if token in lowered:
                expanded_tokens.append(expansion)
        return " ".join(expanded_tokens)

    def _infer_memory_types(self, topics: Sequence[str]) -> List[MemoryType]:
        types = [MemoryType.PREFERENCE, MemoryType.SEMANTIC]
        if any(topic in {"projects", "technology", "programming"} for topic in topics):
            types.insert(0, MemoryType.EPISODIC)
        return types


@dataclass(slots=True)
class MemoryContext:
    query: MemoryQuery
    memories: List[MemoryRecord] = field(default_factory=list)
    summary: str = ""
    total_characters: int = 0

    def __iter__(self):
        return iter(self.memories)

    def __len__(self) -> int:
        return len(self.memories)

    def __bool__(self) -> bool:
        return bool(self.memories)

    def as_prompt_context(self) -> Dict[str, Any]:
        return {
            "memories": [
                {
                    "content": memory.content,
                    "confidence": memory.confidence.value,
                    "importance": memory.importance.value,
                    "scope": memory.scope.value,
                    "status": memory.status.value,
                }
                for memory in self.memories
            ],
            "source": "memory",
            "relevance": "contextual",
            "summary": self.summary,
        }


class MemoryRelevanceScorer:
    """Scores memory candidates independently of the store backend."""

    def __init__(self, *, recency_decay: float = 0.85, importance_weight: float = 1.4, confidence_weight: float = 1.2, scope_weight: float = 1.0) -> None:
        self.recency_decay = recency_decay
        self.importance_weight = importance_weight
        self.confidence_weight = confidence_weight
        self.scope_weight = scope_weight

    def score(self, memory: MemoryRecord, query: MemoryQuery, *, context: Optional[ConversationContext] = None) -> float:
        query_tokens = self._tokenize(query.text)
        memory_tokens = self._tokenize(memory.normalized_content)
        qualifier_tokens = self._tokenize(memory.qualifier or "")

        keyword_overlap = len(set(query_tokens).intersection(memory_tokens)) / max(1, len(set(query_tokens)))
        entity_overlap = len(set(query.entities).intersection({entity.lower() for entity in self._extract_memory_entities(memory)})) / max(1, len(set(query.entities))) if query.entities else 0.0
        topic_overlap = len(set(query.topics).intersection(self._topics_for_memory(memory))) / max(1, len(set(query.topics))) if query.topics else 0.0
        qualifier_overlap = len(set(query_tokens).intersection(qualifier_tokens)) / max(1, len(set(query_tokens)))

        importance_score = {
            MemoryImportance.LOW: 0.5,
            MemoryImportance.NORMAL: 1.0,
            MemoryImportance.HIGH: 1.8,
            MemoryImportance.CRITICAL: 2.5,
        }.get(memory.importance, 1.0)

        confidence_score = {
            MemoryConfidence.UNKNOWN: 0.2,
            MemoryConfidence.INFERRED: 0.6,
            MemoryConfidence.OBSERVED: 1.0,
            MemoryConfidence.IMPORTED: 1.4,
            MemoryConfidence.EXPLICIT: 1.8,
        }.get(memory.confidence, 0.6)

        recency_score = self._recency_score(memory)
        scope_score = self._scope_score(memory.scope, query.scope)
        access_score = 1.0 + min(memory.access_count, 5) * 0.15

        base = (
            keyword_overlap * 4.0
            + entity_overlap * 3.0
            + topic_overlap * 2.5
            + qualifier_overlap * 2.0
            + importance_score * self.importance_weight
            + confidence_score * self.confidence_weight
            + recency_score
            + scope_score * self.scope_weight
            + access_score * 0.25
        )
        return max(0.0, base)

    def _tokenize(self, text: str) -> Set[str]:
        return {token for token in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(token) > 2}

    def _extract_memory_entities(self, memory: MemoryRecord) -> Set[str]:
        return {entity.value.lower() for entity in EntityExtractor().extract(memory.content + " " + (memory.qualifier or ""))}

    def _topics_for_memory(self, memory: MemoryRecord) -> Set[str]:
        return set(TopicDetector().detect(memory.content + " " + (memory.qualifier or "")))

    def _recency_score(self, memory: MemoryRecord) -> float:
        now = datetime.now(timezone.utc)
        age_days = max(1, (now - (memory.updated_at or memory.created_at)).days + 1)
        decay = self.recency_decay ** max(0, age_days - 1)
        if memory.status == MemoryStatus.ACTIVE:
            return 1.0 * decay
        return 0.5 * decay

    def _scope_score(self, memory_scope: MemoryScope, query_scope: MemoryScope) -> float:
        if memory_scope == query_scope:
            return 1.0
        if memory_scope == MemoryScope.USER and query_scope in {MemoryScope.USER, MemoryScope.CONVERSATION, MemoryScope.GLOBAL}:
            return 0.8
        if memory_scope == MemoryScope.GLOBAL and query_scope in {MemoryScope.USER, MemoryScope.CONVERSATION}:
            return 0.7
        if memory_scope == MemoryScope.CONVERSATION and query_scope == MemoryScope.CONVERSATION:
            return 0.9
        return 0.4


class MemoryContextBudget:
    """Applies bounded context selection to keep model prompts compact."""

    def __init__(self, *, max_items: int = 5, max_chars: int = 800, reserved_chars: int = 80, priority_threshold: float = 0.15) -> None:
        self.max_items = max_items
        self.max_chars = max_chars
        self.reserved_chars = reserved_chars
        self.priority_threshold = priority_threshold

    def apply(self, memories: Iterable[MemoryRecord], *, scorer: Optional[MemoryRelevanceScorer] = None, query: Optional[MemoryQuery] = None) -> List[MemoryRecord]:
        ordered = list(memories)
        if scorer is None:
            scorer = MemoryRelevanceScorer()
        if query is not None:
            ordered = sorted(ordered, key=lambda memory: scorer.score(memory, query), reverse=True)
        else:
            ordered = sorted(ordered, key=lambda memory: (memory.importance.value, memory.confidence.value, memory.updated_at), reverse=True)

        selected: List[MemoryRecord] = []
        used_chars = 0
        for memory in ordered:
            if len(selected) >= self.max_items:
                break
            text_len = len(memory.content)
            if used_chars + text_len > self.max_chars - self.reserved_chars:
                continue
            if scorer is not None and query is not None and scorer.score(memory, query) < self.priority_threshold:
                continue
            selected.append(memory)
            used_chars += text_len
        return selected


class MemorySummarizer:
    def summarize(self, memories: Iterable[MemoryRecord]) -> str:
        records = list(memories)
        if not records:
            return "No relevant memories."
        top = records[0]
        if len(records) == 1:
            return f"User context: {top.content}"
        labels = ", ".join(sorted({record.memory_type.value.lower() for record in records}))
        return f"The user context spans {labels} and centers on {top.content}"


class MemoryConsolidator:
    """Groups candidate memories by topic, keeps the best representative, and preserves originals."""

    def __init__(self, *, summarizer: Optional[MemorySummarizer] = None) -> None:
        self.summarizer = summarizer or MemorySummarizer()

    def consolidate(self, memories: Iterable[MemoryRecord]) -> List[MemoryRecord]:
        groups: Dict[str, List[MemoryRecord]] = {}
        for memory in memories:
            key = (memory.memory_type.value, memory.scope.value, (memory.qualifier or "").lower())
            groups.setdefault(str(key), []).append(memory)
        consolidated: List[MemoryRecord] = []
        for items in groups.values():
            representative = max(items, key=lambda record: (record.importance.value, record.confidence.value))
            consolidated.append(representative)
        return consolidated


class MemoryRetriever:
    """Advanced retrieval layer above the existing persistent memory store."""

    def __init__(self, manager: Any, *, query_builder: Optional[MemoryQueryBuilder] = None, scorer: Optional[MemoryRelevanceScorer] = None, budget: Optional[MemoryContextBudget] = None) -> None:
        self.manager = manager
        self.query_builder = query_builder or MemoryQueryBuilder()
        self.scorer = scorer or MemoryRelevanceScorer()
        self.budget = budget or MemoryContextBudget()

    def retrieve(self, query: MemoryQuery | str, *, context: Optional[ConversationContext] = None, limit: Optional[int] = None) -> List[MemoryRecord]:
        built_query = query if isinstance(query, MemoryQuery) else self.query_builder.build(str(query), context=context, limit=limit or 5)
        if limit is not None:
            built_query.limit = max(1, min(limit, 10))
        raw_candidates: List[MemoryRecord] = []
        if hasattr(self.manager, "memory_store"):
            current_scope = built_query.scope
            try:
                candidate_matches = self.manager.memory_store.search(built_query.text, limit=max(20, built_query.limit * 10), scope=current_scope)
            except TypeError:
                candidate_matches = self.manager.memory_store.search(built_query.text, limit=max(20, built_query.limit * 10))
            raw_candidates.extend(candidate_matches)
        if not raw_candidates:
            raw_candidates.extend(self.manager.list_recent(limit=max(20, built_query.limit * 10)))

        filtered = [memory for memory in raw_candidates if memory.status == MemoryStatus.ACTIVE]
        if not filtered:
            return []
        scored: List[Tuple[float, MemoryRecord]] = [(self.scorer.score(memory, built_query, context=context), memory) for memory in filtered]
        scored.sort(key=lambda item: item[0], reverse=True)
        selected = [memory for _, memory in scored if _ >= built_query.minimum_relevance]
        if not selected:
            selected = [memory for _, memory in scored[: built_query.limit]]
        selected = self.budget.apply(selected, scorer=self.scorer, query=built_query)[: built_query.limit]
        return selected

    def retrieve_for_context(self, current_message: str, *, context: Optional[ConversationContext] = None, limit: int = 5) -> MemoryContext:
        query = self.query_builder.build(current_message, context=context, limit=limit)
        memories = self.retrieve(query, context=context, limit=limit)
        summary = self._summarize(memories)
        return MemoryContext(query=query, memories=memories, summary=summary, total_characters=sum(len(memory.content) for memory in memories))

    def _summarize(self, memories: Sequence[MemoryRecord]) -> str:
        if not memories:
            return "No relevant memories."
        top = memories[0]
        topics = sorted({topic for memory in memories for topic in TopicDetector().detect(memory.content)})
        if topics:
            return f"Relevant context: {top.content} ({', '.join(topics)})"
        return f"Relevant context: {top.content}"


class MemoryMaintenanceService:
    """Lightweight maintenance service for retention, cleanup, and cache invalidation."""

    def __init__(self, manager: Any) -> None:
        self.manager = manager

    def run_maintenance(self) -> int:
        cleaned = 0
        if hasattr(self.manager, "memory_store"):
            for record in self.manager.memory_store.list_recent(limit=200):
                if record.status == MemoryStatus.DELETED:
                    self.manager.memory_store.delete(record.memory_id)
                    cleaned += 1
                elif record.expiration_at and record.expiration_at < datetime.now(timezone.utc):
                    record.status = MemoryStatus.ARCHIVED
                    self.manager.memory_store.update(record.memory_id, {"status": record.status.value})
                    cleaned += 1
        return cleaned
