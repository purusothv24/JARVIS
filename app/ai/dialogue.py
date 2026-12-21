from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from app.ai.conversation import ConversationContext, MessageRole
from app.config.settings import Settings
from app.vision.presentation import sanitize_visual_context


@dataclass(slots=True)
class DialogueEntity:
    name: str
    entity_type: str
    source_turn: int
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    confidence: float = 0.8


@dataclass(slots=True)
class DialogueTurn:
    user_text: str
    assistant_text: str
    intent_name: str = "conversation"
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    source: str = "terminal"


@dataclass(slots=True)
class ReferenceResolution:
    resolved_text: str
    referenced_entities: List[str] = field(default_factory=list)
    repeated: bool = False


@dataclass(slots=True)
class VisualSnapshot:
    operation_id: str
    created_at: datetime
    visual_elements: List[Dict[str, Any]]
    text_blocks: List[Dict[str, Any]] = field(default_factory=list)
    visual_regions: List[Dict[str, Any]] = field(default_factory=list)
    localization_requested: bool = True
    text_extraction_requested: bool = False
    region_detection_requested: bool = False
    ui_state_requested: bool = False
    image_dimensions: Optional[Dict[str, int]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "created_at": self.created_at,
            "visual_elements": [
                {
                    **element,
                    "bounding_box": dict(element["bounding_box"]),
                    "states": [
                        dict(state) for state in element.get("states", [])
                    ],
                }
                for element in self.visual_elements
            ],
            "text_blocks": [
                {
                    **block,
                    "bounding_box": dict(block["bounding_box"]),
                }
                for block in self.text_blocks
            ],
            "visual_regions": [
                {
                    **region,
                    "bounding_box": dict(region["bounding_box"]),
                    "element_ids": list(region["element_ids"]),
                    "text_block_ids": list(region["text_block_ids"]),
                }
                for region in self.visual_regions
            ],
            "localization_requested": self.localization_requested,
            "text_extraction_requested": self.text_extraction_requested,
            "region_detection_requested": self.region_detection_requested,
            "ui_state_requested": self.ui_state_requested,
            "image_dimensions": (
                dict(self.image_dimensions) if self.image_dimensions is not None else None
            ),
        }


@dataclass(slots=True)
class VisualDialogueContext(VisualSnapshot):
    conversation_id: str = "default"
    previous_snapshot: Optional[VisualSnapshot] = None

    def to_dict(self) -> Dict[str, Any]:
        current = VisualSnapshot.to_dict(self)
        current["conversation_id"] = self.conversation_id
        current["previous_snapshot"] = (
            self.previous_snapshot.to_dict()
            if self.previous_snapshot is not None
            else None
        )
        return current


@dataclass(slots=True)
class PendingDialogueOperation:
    kind: str
    original_request: str
    slot: str = ""
    detail: str = ""
    confirmation_token: Optional[str] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(slots=True)
class DialogueSession:
    conversation_id: str
    conversation: ConversationContext
    turns: List[DialogueTurn] = field(default_factory=list)
    entities: List[DialogueEntity] = field(default_factory=list)
    current_topic: str = ""
    active_task: Optional[str] = None
    active_plan: Optional[str] = None
    previous_intent: Optional[str] = None
    previous_execution_result: Optional[str] = None
    pending_clarification: Optional[PendingDialogueOperation] = None
    pending_confirmation: Optional[PendingDialogueOperation] = None
    context_summary: str = ""
    total_turn_count: int = 0
    memory_retrieval_count: int = 0
    last_updated: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    visual_context: Optional[VisualDialogueContext] = None
    visual_context_expired: bool = False

    @property
    def turn_count(self) -> int:
        return self.total_turn_count


class DialogueManager:
    """Bounded short-term dialogue context; persistent memory remains in MemoryManager."""

    _ENTITY_PATTERN = re.compile(r"\b(?:who is|who was|what is|what was|tell me about|the name is|called)\s+([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,2})", re.IGNORECASE)
    _LOCATION_PATTERN = re.compile(r"\b(?:in|at|near)\s+([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,2})")
    _RECIPIENT_PATTERN = re.compile(r"\b(?:to|for|send to|message|email)\s+([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,2})")
    _REFERENCE_WORDS = {
        "he": "PERSON",
        "she": "PERSON",
        "they": "PERSON",
        "him": "PERSON",
        "her": "PERSON",
        "them": "PERSON",
        "it": "ANY",
        "this": "ANY",
        "that": "ANY",
        "there": "LOCATION",
        "here": "LOCATION",
    }

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        max_sessions: int = 24,
    ) -> None:
        self.settings = settings or Settings()
        self.max_turns = max(1, int(getattr(self.settings, "conversation_context_max_turns", 12)))
        self.max_tokens = max(64, int(getattr(self.settings, "conversation_context_max_tokens", 2400)))
        self.summary_enabled = bool(getattr(self.settings, "conversation_summary_enabled", True))
        self.summary_threshold = max(1, int(getattr(self.settings, "conversation_summary_threshold", 8)))
        self.entity_ttl = max(0.0, float(getattr(self.settings, "conversation_entity_ttl", 900.0)))
        self.visual_context_ttl = self.entity_ttl
        self.memory_retrieval_limit = max(1, int(getattr(self.settings, "conversation_memory_retrieval_limit", 5)))
        self.max_sessions = max(1, max_sessions)
        self._sessions: Dict[str, DialogueSession] = {}

    def get_session(self, conversation_id: str = "default", *, fresh: bool = False) -> DialogueSession:
        if fresh or conversation_id not in self._sessions:
            self._sessions[conversation_id] = DialogueSession(
                conversation_id=conversation_id,
                conversation=ConversationContext(conversation_id=conversation_id),
            )
        elif conversation_id in self._sessions:
            session = self._sessions.pop(conversation_id)
            self._sessions[conversation_id] = session
        self._expire_visual_context(self._sessions[conversation_id])
        while len(self._sessions) > self.max_sessions:
            oldest_id = next(iter(self._sessions))
            del self._sessions[oldest_id]
        return self._sessions[conversation_id]

    def clear(self, conversation_id: Optional[str] = None) -> None:
        if conversation_id is None:
            self._sessions.clear()
            return
        self._sessions.pop(conversation_id, None)

    def store_visual_context(
        self,
        session: DialogueSession,
        operation_id: str,
        response: Any,
    ) -> bool:
        if not isinstance(operation_id, str) or not operation_id.strip():
            return False
        sanitized = sanitize_visual_context(response)
        if sanitized is None:
            return False
        self._expire_visual_context(session)
        previous_snapshot = self._latest_snapshot(session.visual_context)
        dimensions = sanitized.get("image_dimensions")
        session.visual_context = VisualDialogueContext(
            operation_id=operation_id[:128],
            created_at=datetime.now(timezone.utc),
            visual_elements=sanitized["visual_elements"],
            text_blocks=sanitized["text_blocks"],
            visual_regions=sanitized["visual_regions"],
            localization_requested=sanitized["localization_requested"],
            text_extraction_requested=sanitized["text_extraction_requested"],
            region_detection_requested=sanitized["region_detection_requested"],
            ui_state_requested=sanitized["ui_state_requested"],
            image_dimensions=(
                dict(dimensions) if isinstance(dimensions, dict) else None
            ),
            conversation_id=session.conversation_id,
            previous_snapshot=previous_snapshot,
        )
        session.visual_context_expired = False
        return True

    def get_visual_context(
        self,
        session: DialogueSession,
    ) -> Optional[Dict[str, Any]]:
        self._expire_visual_context(session)
        context = session.visual_context
        if context is None:
            return None
        if context.conversation_id != session.conversation_id:
            session.visual_context = None
            return None
        return context.to_dict()

    def clear_visual_context(self, session: DialogueSession) -> None:
        session.visual_context = None
        session.visual_context_expired = False

    def _latest_snapshot(
        self,
        context: Optional[VisualDialogueContext],
    ) -> Optional[VisualSnapshot]:
        if context is None:
            return None
        return VisualSnapshot(
            operation_id=context.operation_id[:128],
            created_at=context.created_at,
            visual_elements=[
                {
                    **item,
                    "bounding_box": dict(item["bounding_box"]),
                    "states": [
                        dict(state) for state in item.get("states", [])
                    ],
                }
                for item in context.visual_elements[:50]
            ],
            text_blocks=[
                {
                    **item,
                    "bounding_box": dict(item["bounding_box"]),
                }
                for item in context.text_blocks[:100]
            ],
            visual_regions=[
                {
                    **item,
                    "bounding_box": dict(item["bounding_box"]),
                    "element_ids": list(item["element_ids"]),
                    "text_block_ids": list(item["text_block_ids"]),
                }
                for item in context.visual_regions[:30]
            ],
            localization_requested=context.localization_requested,
            text_extraction_requested=context.text_extraction_requested,
            region_detection_requested=context.region_detection_requested,
            ui_state_requested=context.ui_state_requested,
            image_dimensions=(
                dict(context.image_dimensions)
                if context.image_dimensions is not None
                else None
            ),
        )

    def _expire_visual_context(self, session: DialogueSession) -> None:
        context = session.visual_context
        if context is None or self.visual_context_ttl <= 0:
            return
        now = datetime.now(timezone.utc)
        if (now - context.created_at).total_seconds() >= self.visual_context_ttl:
            session.visual_context = None
            session.visual_context_expired = True
            return
        previous = context.previous_snapshot
        if (
            previous is not None
            and (now - previous.created_at).total_seconds() >= self.visual_context_ttl
        ):
            context.previous_snapshot = None

    def resolve_references(self, session: DialogueSession, text: str) -> ReferenceResolution:
        source = (text or "").strip()
        if not source:
            return ReferenceResolution(source)
        lowered = source.casefold().strip(" .!?\t\r\n")
        if lowered in {"again", "do that again", "repeat that", "same thing again", "the same thing"} and session.turns:
            return ReferenceResolution(session.turns[-1].user_text, repeated=True)
        if lowered in {"go back", "go back to that", "the previous one", "previous one"} and session.turns:
            if len(session.turns) > 1:
                return ReferenceResolution(session.turns[-2].user_text, repeated=True)
            if session.entities:
                return ReferenceResolution(session.entities[-1].name)
        if lowered in {"continue", "go on", "keep going"} and session.current_topic:
            return ReferenceResolution(f"Continue discussing {session.current_topic}.")

        self._expire_entities(session)
        resolved = source
        referenced: List[str] = []
        for pronoun, expected_type in self._REFERENCE_WORDS.items():
            match = re.search(rf"\b{re.escape(pronoun)}\b", resolved, flags=re.IGNORECASE)
            if match is None:
                continue
            entity = self._latest_entity(session, expected_type)
            if entity is None:
                continue
            resolved = resolved[: match.start()] + entity.name + resolved[match.end() :]
            referenced.append(entity.name)
        resolved = re.sub(r"^(now|then)\s+", "", resolved, flags=re.IGNORECASE).strip()
        if re.match(r"^(search|look|find|open|launch)\b", resolved, flags=re.IGNORECASE) and session.active_task:
            session.conversation.metadata["active_task"] = session.active_task
        return ReferenceResolution(resolved, referenced)

    def record_turn(
        self,
        session: DialogueSession,
        user_text: str,
        assistant_text: str,
        *,
        intent_name: str = "conversation",
        source: str = "terminal",
        messages_already_added: bool = False,
    ) -> None:
        now = datetime.now(timezone.utc)
        turn = DialogueTurn(user_text=user_text, assistant_text=assistant_text, intent_name=intent_name, timestamp=now, source=source)
        session.turns.append(turn)
        session.total_turn_count += 1
        session.previous_intent = intent_name
        session.last_updated = now
        if not messages_already_added:
            session.conversation.add_message(MessageRole.USER, user_text, source=source)
            session.conversation.add_message(MessageRole.ASSISTANT, assistant_text)
        self._update_topic_and_entities(session, user_text, session.total_turn_count)
        self._bound_context(session)

    def set_pending_clarification(self, session: DialogueSession, request: str, slot: str, question: str) -> None:
        session.pending_clarification = PendingDialogueOperation("clarification", request, slot=slot, detail=question)

    def discard_pending_clarification(self, session: DialogueSession) -> None:
        pending = session.pending_clarification
        if pending is None:
            return
        session.pending_clarification = None
        if (
            not session.turns
            or session.turns[-1].user_text != pending.original_request
            or session.turns[-1].assistant_text != pending.detail
        ):
            return

        discarded_turn_number = session.total_turn_count
        turn = session.turns.pop()
        messages = session.conversation.messages
        if (
            len(messages) >= 2
            and messages[-2].content == turn.user_text
            and messages[-1].content == turn.assistant_text
        ):
            del messages[-2:]
        session.total_turn_count = max(0, session.total_turn_count - 1)
        session.previous_intent = session.turns[-1].intent_name if session.turns else None
        session.entities = [
            entity
            for entity in session.entities
            if entity.source_turn != discarded_turn_number
        ]
        session.current_topic = ""
        for remaining_turn in session.turns:
            topic_match = re.search(
                r"\b(?:who is|who was|what is|what was|tell me about)\s+"
                r"(.+?)[?.!]?$",
                remaining_turn.user_text,
                re.IGNORECASE,
            )
            if topic_match:
                session.current_topic = topic_match.group(1).strip().rstrip("?.!")[:120]
            elif not session.current_topic:
                words = re.findall(r"[A-Za-z0-9]+", remaining_turn.user_text)
                session.current_topic = " ".join(words[:6])[:120]
        session.conversation.metadata["conversation_topic"] = session.current_topic
        session.conversation.metadata["recent_entities"] = [
            entity.name for entity in session.entities[-8:]
        ]
        session.conversation.metadata["active_task"] = session.active_task

    def set_pending_confirmation(
        self,
        session: DialogueSession,
        request: str,
        message: str,
        confirmation_token: Optional[str] = None,
    ) -> None:
        session.pending_confirmation = PendingDialogueOperation(
            "confirmation",
            request,
            detail=message,
            confirmation_token=confirmation_token,
        )

    def get_status(self, conversation_id: str = "default") -> Dict[str, Any]:
        session = self.get_session(conversation_id)
        token_count = self._token_count(session)
        return {
            "conversation_id": session.conversation_id,
            "turn_count": session.total_turn_count,
            "current_topic": session.current_topic,
            "pending_intent": (
                session.pending_confirmation.kind if session.pending_confirmation else
                session.pending_clarification.kind if session.pending_clarification else None
            ),
            "pending_confirmation": session.pending_confirmation is not None,
            "pending_clarification": session.pending_clarification is not None,
            "active_task": bool(session.active_task),
            "active_plan": bool(session.active_plan),
            "context_size_tokens": token_count,
            "memory_retrieval_count": session.memory_retrieval_count,
            "recent_entity_count": len(session.entities),
            "context_summary_present": bool(session.context_summary),
        }

    def record_memory_retrieval(self, session: DialogueSession, count: int) -> None:
        session.memory_retrieval_count += max(0, count)

    def _update_topic_and_entities(self, session: DialogueSession, text: str, turn_number: int) -> None:
        topic_match = re.search(r"\b(?:who is|who was|what is|what was|tell me about)\s+(.+?)[?.!]?$", text, re.IGNORECASE)
        if topic_match:
            session.current_topic = topic_match.group(1).strip().rstrip("?.!")[:120]
        elif not session.current_topic:
            words = re.findall(r"[A-Za-z0-9]+", text)
            session.current_topic = " ".join(words[:6])[:120]

        for match in self._ENTITY_PATTERN.finditer(text):
            name = match.group(1).strip()
            if name.casefold() not in {entity.name.casefold() for entity in session.entities}:
                session.entities.append(DialogueEntity(name, "PERSON_OR_ENTITY", turn_number))
        for match in self._LOCATION_PATTERN.finditer(text):
            name = match.group(1).strip()
            session.entities.append(DialogueEntity(name, "LOCATION", turn_number))
        for match in self._RECIPIENT_PATTERN.finditer(text):
            name = match.group(1).strip()
            if name.casefold() not in {entity.name.casefold() for entity in session.entities}:
                session.entities.append(DialogueEntity(name, "PERSON_OR_ENTITY", turn_number))
        session.entities = session.entities[-32:]
        session.conversation.metadata["conversation_topic"] = session.current_topic
        session.conversation.metadata["recent_entities"] = [entity.name for entity in session.entities[-8:]]
        session.conversation.metadata["active_task"] = session.active_task

    def _latest_entity(self, session: DialogueSession, expected_type: str) -> Optional[DialogueEntity]:
        for entity in reversed(session.entities):
            if expected_type == "ANY" or entity.entity_type == expected_type or (
                expected_type == "PERSON" and entity.entity_type == "PERSON_OR_ENTITY"
            ):
                return entity
        return None

    def _expire_entities(self, session: DialogueSession) -> None:
        if self.entity_ttl <= 0:
            return
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=self.entity_ttl)
        session.entities = [entity for entity in session.entities if entity.timestamp >= cutoff]

    def _token_count(self, session: DialogueSession) -> int:
        message_chars = sum(len(message.content) for message in session.conversation.messages)
        summary_chars = len(session.context_summary)
        return (message_chars + summary_chars + 3) // 4

    def _bound_context(self, session: DialogueSession) -> None:
        removed: List[DialogueTurn] = []
        while session.turns and (
            len(session.turns) > self.max_turns or self._token_count(session) > self.max_tokens
        ):
            removed.append(session.turns.pop(0))
            if len(session.conversation.messages) >= 2:
                session.conversation.messages = session.conversation.messages[2:]
        if removed and self.summary_enabled and session.total_turn_count >= self.summary_threshold:
            entity_names = [entity.name for entity in session.entities[-6:]]
            snippets = [re.sub(r"\s+", " ", turn.user_text).strip()[:42] for turn in removed[-3:]]
            parts = []
            if session.current_topic:
                parts.append(f"Topic: {session.current_topic}.")
            if entity_names:
                parts.append(f"Entities: {', '.join(entity_names)}.")
            if snippets:
                parts.append("Earlier context: " + "; ".join(snippets) + ".")
            message_characters = sum(len(message.content) for message in session.conversation.messages)
            summary_budget = max(0, self.max_tokens * 4 - message_characters)
            session.context_summary = " ".join(parts)[: min(480, summary_budget)]
        session.conversation.metadata["dialogue_summary"] = session.context_summary
        session.conversation.metadata["dialogue_turn_count"] = session.total_turn_count
