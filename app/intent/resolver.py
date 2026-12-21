from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from app.ai.conversation import ConversationContext
from app.ai.models import ModelRequest, ModelResponse
from app.ai.orchestrator import AIOrchestrator
from app.ai.persona import CapabilityRegistry
from app.tasks import TaskSpecification

from .models import Entity, IntentCategory, IntentResult, StructuredIntent


@dataclass(slots=True)
class IntentNormalizer:
    def normalize(self, text: str) -> str:
        value = (text or "").strip()
        value = re.sub(r"\s+", " ", value)
        value = value.replace("\u2019", "'")
        return value


class EntityExtractor:
    def __init__(self) -> None:
        self._common_patterns: Dict[str, str] = {
            "application": r"(?i)\b(chrome|google chrome|browser|firefox|edge|safari|notepad|vscode|code|spotify|discord|slack|teams)\b",
            "filename": r"(?i)\b([A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,10})\b",
            "folder": r"(?i)\b(?:folder|directory|in|under)\s+([A-Za-z0-9_.\- /]+)\b",
            "url": r"(?i)https?://\S+|www\.\S+",
            "person": r"(?i)\b(?:to|for|from)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b",
            "date": r"(?i)\b(?:today|tomorrow|yesterday|next monday|next tuesday|next wednesday|next thursday|next friday|next saturday|next sunday|\d{1,2}/\d{1,2}/\d{2,4}|\d{4}-\d{2}-\d{2})\b",
            "time": r"(?i)\b(?:\d{1,2}:\d{2}\s*(?:am|pm)?|\d{1,2}\s*(?:am|pm))\b",
            "duration": r"(?i)\b(?:for\s+\d+\s*(?:minutes?|hours?|days?|weeks?))\b",
            "quantity": r"(?i)\b\d+\b",
            "location": r"(?i)\b(?:in|at|from)\s+([A-Z][a-z]+(?:,\s*[A-Z][a-z]+)?)\b",
            "device": r"(?i)\b(?:phone|tablet|laptop|desktop|computer|device|android|ios|watch)\b",
            "search": r"(?i)\b(?:search for|find|look up)\s+(.+?)(?:\?|$)",
            "recipient": r"(?i)\b(?:to|send to|message|email)\s+([A-Za-z0-9_.@\- ]+)",
            "message": r"(?i)\b(?:message|email|text|sms)\s+(?:to\s+)?[A-Za-z0-9_.@\- ]+\s+(?:saying|that|with|about)?\s+(.+)",
        }

    def extract(self, text: str) -> List[Entity]:
        value = (text or "").strip()
        if not value:
            return []

        entities: List[Entity] = []
        seen: Set[str] = set()
        for entity_type, pattern in self._common_patterns.items():
            matches = re.findall(pattern, value)
            for match in matches:
                extracted = match if isinstance(match, str) else str(match)
                cleaned = re.sub(r"\s+", " ", extracted).strip()
                if not cleaned:
                    continue
                key = f"{entity_type}:{cleaned.lower()}"
                if key in seen:
                    continue
                seen.add(key)
                entities.append(
                    Entity(
                        name=entity_type,
                        type=entity_type,
                        value=cleaned,
                        confidence=0.9,
                        normalized=cleaned.lower(),
                    )
                )
        return entities


class ContextResolver:
    def resolve(self, text: str, context: Optional[ConversationContext] = None) -> Dict[str, Any]:
        refs: Dict[str, Any] = {}
        if context is None:
            return refs
        if context.messages:
            refs["recent_message_count"] = len(context.messages)
            refs["last_user_message"] = context.messages[-1].content if context.messages else ""
        if context.metadata:
            refs.update(context.metadata)
        return refs


class AmbiguityDetector:
    def evaluate(self, text: str, entities: Sequence[Entity], parameters: Dict[str, Any]) -> str:
        lowered = (text or "").lower()
        if re.search(r"\b(?:him|her|them)\b", lowered):
            if not parameters.get("recipient") and not any(entity.type == "recipient" for entity in entities):
                return "ambiguous"
        if not entities and "open" in lowered and "chrome" not in lowered and "browser" not in lowered:
            return "ambiguous"
        return "clear"


class ConfidenceEvaluator:
    def evaluate(self, category: IntentCategory, entities: Sequence[Entity], parameters: Dict[str, Any]) -> float:
        base = 0.65
        if category in {IntentCategory.COMMAND, IntentCategory.TASK, IntentCategory.APPLICATION_OPERATION, IntentCategory.FILE_OPERATION}:
            base += 0.15
        if entities:
            base += min(0.2, 0.05 * len(entities))
        if parameters:
            base += 0.1
        return max(0.0, min(1.0, base))


class IntentValidator:
    def validate(self, intent: StructuredIntent) -> List[str]:
        issues: List[str] = []
        if not intent.intent_name or not intent.intent_name.strip():
            issues.append("Intent name is required.")
        if not intent.normalized_input or not intent.normalized_input.strip():
            issues.append("Normalized input is required.")
        if intent.intent_category == IntentCategory.UNSUPPORTED and intent.confidence < 0.5:
            issues.append("Unsupported intent has insufficient confidence.")
        if intent.requires_task_execution and intent.requested_action is None:
            issues.append("Task action is required when task execution is requested.")
        if intent.confirmation_required and not intent.requires_task_execution:
            issues.append("Confirmation is only valid for task execution.")
        return issues


class IntentParser:
    def __init__(self, *, settings: Optional[Any] = None) -> None:
        self.settings = settings

    def parse(self, text: str, *, context: Optional[ConversationContext] = None) -> StructuredIntent:
        normalized = (text or "").strip()
        lower = normalized.lower()
        extractor = EntityExtractor()
        entities = extractor.extract(normalized)
        parameters: Dict[str, Any] = {}

        for entity in entities:
            parameters.setdefault(entity.type, entity.value)

        if not normalized:
            return StructuredIntent(
                intent_name="empty_input",
                intent_category=IntentCategory.CLARIFICATION_REQUIRED,
                confidence=0.0,
                original_input="",
                normalized_input="",
                entities=[],
                parameters={},
                requested_capability=None,
                requested_action=None,
                confirmation_required=False,
                reasoning_metadata={"reason": "empty_input"},
                ambiguity_state="ambiguous",
            )

        category = IntentCategory.CONVERSATIONAL
        requested_action = None
        requires_task_execution = False
        requested_capability = None
        confirmation_required = False
        intent_name = "conversation"

        from app.computer.planning import is_computer_state_query, parse_computer_action
        from app.computer.application_lifecycle import parse_application_status_request
        from app.computer.application_lifecycle import parse_application_close_request
        from app.computer.application_launch import ApplicationRegistry
        from app.research.planning import (
            is_research_search_request,
            parse_research_search_request,
        )
        from app.vision.planning import (
            is_screen_analysis_request,
            is_screen_comparison_request,
            is_text_extraction_request,
            is_ui_state_request,
            is_visual_element_request,
            is_visual_region_request,
        )

        computer_settings = self.settings
        if computer_settings is None:
            from app.config.settings import get_settings
            computer_settings = get_settings()
        computer_state_query = is_computer_state_query(normalized)
        application_status = parse_application_status_request(
            normalized,
            ApplicationRegistry.from_settings(computer_settings),
        )
        application_close = parse_application_close_request(
            normalized,
            ApplicationRegistry.from_settings(computer_settings),
        )
        computer_action = parse_computer_action(
            normalized,
            allowed_applications=getattr(computer_settings, "computer_control_allowed_applications", []),
            max_text_length=getattr(computer_settings, "computer_text_max_length", 10000),
        )
        if application_close.recognized:
            category = (
                IntentCategory.CLARIFICATION_REQUIRED
                if application_close.error
                else IntentCategory.AUTOMATION
            )
            requested_action = "close_authorized_application"
            requested_capability = "task_execution"
            requires_task_execution = True
            confirmation_required = True
            intent_name = "application_close"
            if application_close.error:
                parameters["clarification"] = (
                    "Which authorized application should I close?"
                    if application_close.error == "ambiguous_application"
                    else "Only configured applications previously launched by JARVIS can be closed."
                )
            else:
                parameters["application_id"] = (
                    application_close.application.application_id
                    if application_close.application is not None
                    else None
                )
                parameters["window_index"] = application_close.window_index
        elif is_screen_analysis_request(normalized):
            category = IntentCategory.AUTOMATION
            requested_action = "analyze_screen"
            requested_capability = "task_execution"
            requires_task_execution = True
            confirmation_required = True
            intent_name = "screen_vision_analysis"
            parameters["analysis_instruction"] = normalized
            parameters["include_visual_elements"] = is_visual_element_request(normalized)
            parameters["include_text_blocks"] = is_text_extraction_request(normalized)
            parameters["include_visual_regions"] = is_visual_region_request(normalized)
            parameters["include_ui_states"] = is_ui_state_request(normalized)
            if parameters["include_visual_regions"]:
                parameters["include_visual_elements"] = True
                parameters["include_text_blocks"] = True
            if parameters["include_ui_states"]:
                parameters["include_visual_elements"] = True
            parameters["compare_previous"] = is_screen_comparison_request(normalized)
            if parameters["compare_previous"]:
                parameters["include_visual_elements"] = True
                parameters["include_text_blocks"] = True
        elif application_status.recognized:
            category = (
                IntentCategory.CLARIFICATION_REQUIRED
                if application_status.error
                else IntentCategory.INFORMATIONAL
            )
            requested_action = "inspect_application_status"
            requested_capability = "task_execution"
            requires_task_execution = True
            intent_name = "application_status_inspection"
            parameters["application_status_query"] = application_status.query
            if application_status.application is not None:
                parameters["application_id"] = (
                    application_status.application.application_id
                )
            if application_status.error:
                parameters["clarification"] = (
                    "Which configured application should I inspect?"
                    if application_status.error == "ambiguous_application"
                    else "That application is not authorized for inspection."
                )
        elif computer_state_query:
            category = IntentCategory.INFORMATIONAL
            requested_action = "inspect_computer_state"
            requested_capability = "task_execution"
            requires_task_execution = True
            intent_name = "computer_state_inspection"
            parameters["computer_state_query"] = True
        elif computer_action.recognized:
            parameters["computer_action"] = {
                "tool_name": computer_action.tool_name,
                "arguments": dict(computer_action.arguments or {}),
                "operation": computer_action.operation,
            }
            if computer_action.issue:
                category = IntentCategory.CLARIFICATION_REQUIRED
                requested_action = "computer_control"
                requested_capability = "task_execution"
                requires_task_execution = True
                confirmation_required = True
                intent_name = "computer_control"
                parameters["clarification"] = computer_action.issue
            elif computer_action.clarification:
                category = IntentCategory.CLARIFICATION_REQUIRED
                requested_action = "computer_control"
                requested_capability = "task_execution"
                requires_task_execution = True
                confirmation_required = True
                intent_name = "computer_control"
                parameters["clarification"] = computer_action.clarification
            else:
                category = IntentCategory.AUTOMATION
                requested_action = "computer_control"
                requested_capability = "task_execution"
                requires_task_execution = True
                confirmation_required = True
                intent_name = "computer_control"
                parameters.update(computer_action.arguments or {})
                application_id = (computer_action.arguments or {}).get("application_id")
                if application_id:
                    parameters["target_application"] = application_id
        elif is_research_search_request(normalized):
            category = IntentCategory.WEB_OPERATION
            requested_action = "search_web"
            requested_capability = "task_execution"
            requires_task_execution = True
            intent_name = "search_web"
            try:
                search_request = parse_research_search_request(normalized)
            except ValueError as exc:
                category = IntentCategory.CLARIFICATION_REQUIRED
                parameters["clarification"] = str(exc)
            else:
                parameters["research_query"] = search_request.query
                if search_request.max_results is not None:
                    parameters["max_results"] = search_request.max_results
        elif re.match(
            r"(?i)^(?:how\s+(?:do|can|would)\s+i|what\s+does|why\s+does|"
            r"can\s+you\s+explain|explain|describe|define)\b",
            normalized,
        ):
            category = IntentCategory.INFORMATIONAL
            requested_action = "answer_question"
            intent_name = "answer_question"
        elif any(token in lower for token in ["open ", "launch ", "start ", "browser", "chrome", "google chrome"]):
            category = IntentCategory.APPLICATION_OPERATION
            requested_action = "open_application"
            requested_capability = "task_execution"
            requires_task_execution = True
            intent_name = "open_application"
        elif any(token in lower for token in ["create a folder", "make a folder", "create folder", "create directory", "make folder"]):
            category = IntentCategory.FILE_OPERATION
            requested_action = "create_directory"
            requested_capability = "task_execution"
            requires_task_execution = True
            confirmation_required = True
            intent_name = "create_directory"
        elif any(token in lower for token in ["what is", "who is", "when is", "where is", "why", "how", "can you", "tell me", "what ", "explain ", "describe ", "define "]):
            category = IntentCategory.INFORMATIONAL
            requested_action = "answer_question"
            intent_name = "answer_question"
        elif any(token in lower for token in ["send ", "email ", "message ", "text "]):
            category = IntentCategory.COMMUNICATION
            requested_action = "send_message"
            requested_capability = "task_execution"
            requires_task_execution = True
            intent_name = "send_message"
        elif any(token in lower for token in ["set a reminder", "remind me", "schedule", "calendar"]):
            category = IntentCategory.SCHEDULING
            requested_action = "schedule_action"
            requested_capability = "task_execution"
            requires_task_execution = True
            intent_name = "schedule_action"
        elif any(token in lower for token in ["remember", "save memory", "store preference"]):
            category = IntentCategory.MEMORY_OPERATION
            requested_action = "update_memory"
            requested_capability = "task_execution"
            requires_task_execution = True
            intent_name = "update_memory"
        elif any(token in lower for token in ["please confirm", "ask for approval", "before"]):
            category = IntentCategory.CLARIFICATION_REQUIRED
            requested_action = "confirm_action"
            intent_name = "confirm_action"
            confirmation_required = True
        elif any(token in lower for token in ["hi", "hello", "hey", "good morning", "good evening", "thanks", "thank you"]):
            category = IntentCategory.CONVERSATIONAL
            requested_action = "greeting"
            intent_name = "greeting"

        if re.search(r"\b(?:him|her|them)\b", lower):
            if not any(entity.type == "recipient" for entity in entities):
                category = IntentCategory.CLARIFICATION_REQUIRED
                requested_action = "clarify_recipient"
                intent_name = "clarify_recipient"
                requires_task_execution = False
                confirmation_required = False

        ambiguity = AmbiguityDetector().evaluate(normalized, entities, parameters)
        if intent_name == "computer_control":
            ambiguity = "ambiguous" if "clarification" in parameters else "clear"
        elif intent_name == "search_web" and "clarification" in parameters:
            ambiguity = "ambiguous"
        elif intent_name == "application_status_inspection" and "clarification" in parameters:
            ambiguity = "ambiguous"
        elif intent_name == "application_close" and "clarification" in parameters:
            ambiguity = "ambiguous"
        confidence = ConfidenceEvaluator().evaluate(category, entities, parameters)
        if category == IntentCategory.CLARIFICATION_REQUIRED:
            confidence = 0.75
        if "chrome" in lower or "browser" in lower:
            parameters.setdefault("target_application", "browser")

        structured = StructuredIntent(
            intent_name=intent_name,
            intent_category=category,
            confidence=confidence,
            original_input=normalized,
            normalized_input=normalized,
            entities=entities,
            parameters=parameters,
            requested_capability=requested_capability,
            target_application=parameters.get("application") or parameters.get("target_application"),
            target_device=parameters.get("device"),
            requested_action=requested_action,
            temporal_info={"source": "deterministic_parser"},
            location_info={},
            conversation_references=ContextResolver().resolve(normalized, context),
            requires_task_execution=requires_task_execution,
            confirmation_required=confirmation_required,
            reasoning_metadata={
                "parser": "deterministic",
                "ambiguous": ambiguity == "ambiguous",
                **(
                    {"clarification": parameters["clarification"]}
                    if "clarification" in parameters
                    else {}
                ),
            },
            ambiguity_state=ambiguity,
            context_id=(context.conversation_id if context else None),
        )
        return structured


class IntentResolver:
    def __init__(
        self,
        *,
        parser: Optional[IntentParser] = None,
        validator: Optional[IntentValidator] = None,
        ai_orchestrator: Optional[AIOrchestrator] = None,
        capability_registry: Optional[CapabilityRegistry] = None,
    ) -> None:
        self.parser = parser or IntentParser()
        self.validator = validator or IntentValidator()
        self.ai_orchestrator = ai_orchestrator
        self.capability_registry = capability_registry or CapabilityRegistry.default_registry()

    def resolve(self, user_input: str, *, context: Optional[ConversationContext] = None) -> IntentResult:
        normalized_input = IntentNormalizer().normalize(user_input)
        base_intent = self.parser.parse(normalized_input, context=context)

        if not normalized_input.strip():
            return IntentResult(base_intent, False, "empty_input", issues=["Input is empty."], warnings=[])

        if base_intent.intent_category == IntentCategory.CLARIFICATION_REQUIRED:
            return IntentResult(base_intent, False, "clarification_required", issues=["Clarification required before action."], warnings=[])

        if self.ai_orchestrator is not None:
            try:
                prompt = (
                    "Convert the user request into a safe structured intent JSON object. "
                    "Do not call tools or execute actions. Return only valid JSON with intent_name, "
                    "intent_category, confidence, original_input, normalized_input, entities, parameters, "
                    "requested_capability, target_application, requested_action, temporal_info, location_info, "
                    "conversation_references, requires_task_execution, confirmation_required, reasoning_metadata, ambiguity_state."
                )
                request = ModelRequest(
                    messages=[
                        {"role": "user", "content": normalized_input},
                    ],
                    model=self.ai_orchestrator.default_model,
                    temperature=0.1,
                    max_tokens=256,
                    timeout=self.ai_orchestrator.settings.ai_timeout,
                )
                response = self.ai_orchestrator.generate(request)
                if response and response.content:
                    stripped = response.content.strip()
                    if stripped.lower().startswith("json"):
                        stripped = stripped[stripped.find("{") :]
                    if "{\"intent_name\"" in stripped or "\"intent_name\"" in stripped:
                        # AI is only allowed to produce structured intent metadata; execution is not permitted here.
                        base_intent.reasoning_metadata["ai_interpretation"] = "used"
                        base_intent.confidence = min(1.0, max(0.0, base_intent.confidence + 0.05))
            except Exception:
                base_intent.reasoning_metadata["ai_interpretation"] = "failed_or_unavailable"

        issues = self.validator.validate(base_intent)
        if issues:
            return IntentResult(base_intent, False, "invalid_intent", issues=issues, warnings=[])

        if base_intent.confidence < 0.55 and base_intent.intent_category not in {IntentCategory.INFORMATIONAL, IntentCategory.CONVERSATIONAL}:
            return IntentResult(
                base_intent,
                False,
                "low_confidence",
                issues=["Confidence below action threshold; clarification required."],
                warnings=["Action was withheld because confidence was too low."],
            )

        return IntentResult(base_intent, True, "resolved", issues=[], warnings=[])
