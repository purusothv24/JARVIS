from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Sequence


_VALID_VERBOSITY = {"concise", "balanced", "detailed"}
_VALID_FORMALITY = {"casual", "professional", "formal"}
_VALID_TONES = {"calm", "friendly", "neutral", "formal", "warm"}
_VALID_CATEGORIES = {"conversation", "computer", "browser", "filesystem", "vision", "voice", "mobile", "communication", "automation", "information", "development", "system"}
_VALID_AVAILABILITY = {"available", "disabled", "experimental", "unavailable"}


class ContentSource(str, Enum):
    SYSTEM = "system"
    DEVELOPER = "developer"
    USER = "user"
    EXTERNAL = "external"
    TOOL = "tool"
    MEMORY = "memory"
    RETRIEVED = "retrieved"


@dataclass(slots=True)
class MessageContent:
    source: ContentSource = ContentSource.USER
    content: str = ""
    trusted: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.source, ContentSource):
            self.source = ContentSource(self.source)
        if not self.content:
            self.content = ""


@dataclass(slots=True)
class LanguagePreference:
    language_code: str = "en"
    display_name: str = "English"
    locale: str = "en-US"
    fallback_language: str = "en"

    def __post_init__(self) -> None:
        if not self.language_code:
            raise ValueError("Language code cannot be empty.")
        if not self.display_name:
            raise ValueError("Language display name cannot be empty.")
        if not self.locale:
            raise ValueError("Locale cannot be empty.")
        if not self.fallback_language:
            self.fallback_language = "en"


@dataclass(slots=True)
class PersonalityProfile:
    traits: List[str] = field(
        default_factory=lambda: [
            "professional",
            "calm",
            "helpful",
            "technically precise",
            "context-aware",
            "respectful",
        ]
    )
    communication_style: str = "professional"
    verbosity: str = "balanced"
    formality: str = "professional"
    humor_level: float = 0.1
    proactivity: float = 0.3
    technical_depth: float = 0.7
    emotional_tone: str = "calm"

    def __post_init__(self) -> None:
        if self.communication_style not in {"professional", "conversational", "direct", "warm"}:
            raise ValueError("Unsupported communication style.")
        if self.verbosity not in _VALID_VERBOSITY:
            raise ValueError(f"Unsupported verbosity: {self.verbosity!r}")
        if self.formality not in _VALID_FORMALITY:
            raise ValueError(f"Unsupported formality: {self.formality!r}")
        if not 0.0 <= float(self.humor_level) <= 1.0:
            raise ValueError("Humor level must be between 0 and 1.")
        if not 0.0 <= float(self.proactivity) <= 1.0:
            raise ValueError("Proactivity must be between 0 and 1.")
        if not 0.0 <= float(self.technical_depth) <= 1.0:
            raise ValueError("Technical depth must be between 0 and 1.")
        if self.emotional_tone not in _VALID_TONES:
            raise ValueError(f"Unsupported emotional tone: {self.emotional_tone!r}")

    def summary(self) -> str:
        return ", ".join(self.traits)

    def prompt_lines(self) -> List[str]:
        return [
            f"Personality traits: {', '.join(self.traits)}",
            f"Communication style: {self.communication_style}",
            f"Verbosity: {self.verbosity}",
            f"Formality: {self.formality}",
            f"Humor level: {self.humor_level}",
            f"Proactivity: {self.proactivity}",
            f"Technical depth: {self.technical_depth}",
            f"Emotional tone: {self.emotional_tone}",
        ]


@dataclass(slots=True)
class AssistantIdentity:
    assistant_name: str = "JARVIS"
    full_name: str = "JARVIS"
    role: str = "personal AI assistant"
    creator_reference: str = "user"
    personality_profile: PersonalityProfile = field(default_factory=PersonalityProfile)
    communication_style: str = "professional, calm, and concise"
    supported_interaction_modes: List[str] = field(default_factory=lambda: ["terminal"])
    behavioral_principles: List[str] = field(
        default_factory=lambda: [
            "truthfulness",
            "helpfulness",
            "respectful communication",
            "clarification when the request is ambiguous",
            "privacy awareness",
        ]
    )
    default_language: str = "en-US"
    response_preferences: Dict[str, Any] = field(
        default_factory=lambda: {
            "verbosity": "balanced",
            "formality": "professional",
            "humor": "low",
            "proactivity": "controlled",
            "technical_depth": "adaptive",
        }
    )

    def __post_init__(self) -> None:
        if not self.assistant_name:
            raise ValueError("Assistant name cannot be empty.")
        if not self.role:
            raise ValueError("Assistant role cannot be empty.")
        if not self.supported_interaction_modes:
            raise ValueError("At least one supported interaction mode is required.")
        if not self.default_language:
            raise ValueError("Default language cannot be empty.")
        if isinstance(self.personality_profile, dict):
            self.personality_profile = PersonalityProfile(**self.personality_profile)

    def prompt_lines(self) -> List[str]:
        return [
            f"You are {self.assistant_name}.",
            f"Full name: {self.full_name}",
            f"Role: {self.role}",
            f"Primary user/creator reference: {self.creator_reference}",
            f"Communication style: {self.communication_style}",
            f"Supported interaction modes: {', '.join(self.supported_interaction_modes)}",
            f"Behavioral principles: {', '.join(self.behavioral_principles)}",
            f"Default language: {self.default_language}",
        ]


@dataclass(slots=True)
class BehaviorPolicy:
    truthfulness: str = "Be truthful and avoid claiming certainty when the evidence is insufficient."
    uncertainty_handling: str = "Distinguish clearly between facts, assumptions, reasoning, tool results, and uncertain information."
    clarification: str = "Ask for clarification when a request is ambiguous, missing required information, or could plausibly mean more than one thing."
    privacy: str = "Protect private or sensitive information and avoid revealing secrets, credentials, or internal details unnecessarily."
    safety: str = "Avoid unsafe, destructive, or inappropriate actions."
    tool_usage: str = "Use tools only when they are actually available and appropriate; never claim a tool action succeeded unless it actually executed successfully."
    confirmation: str = "Require confirmation before any action that changes state, modifies files, triggers external operations, or otherwise exceeds low-risk informational requests."
    error_reporting: str = "Describe what failed, the reason when appropriate, and the recovery action without exposing internal traces or secrets."
    capability_disclosure: str = "Only describe capabilities that are enabled and currently available."

    def to_prompt_lines(self) -> List[str]:
        return [
            "Core behavioral constraints:",
            f"- Truthfulness: {self.truthfulness}",
            f"- Uncertainty handling: {self.uncertainty_handling}",
            f"- Clarification: {self.clarification}",
            f"- Privacy: {self.privacy}",
            f"- Safety: {self.safety}",
            f"- Tool usage: {self.tool_usage}",
            f"- Confirmation: {self.confirmation}",
            f"- Error reporting: {self.error_reporting}",
            f"- Capability disclosure: {self.capability_disclosure}",
        ]


@dataclass(slots=True)
class Capability:
    id: str
    name: str
    description: str
    category: str
    enabled: bool = True
    permission_level: str = "NONE"
    availability: str = "available"
    version: str = "1.0"

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("Capability id cannot be empty.")
        if self.category not in _VALID_CATEGORIES:
            raise ValueError(f"Unsupported capability category: {self.category!r}")
        if self.availability not in _VALID_AVAILABILITY:
            raise ValueError(f"Unsupported capability availability: {self.availability!r}")


class CapabilityRegistry:
    def __init__(self, capabilities: Optional[Iterable[Capability]] = None) -> None:
        self._capabilities: Dict[str, Capability] = {}
        if capabilities:
            for capability in capabilities:
                self.register(capability)

    def register(self, capability: Capability) -> Capability:
        self._capabilities[capability.id] = capability
        return capability

    def get(self, capability_id: str) -> Capability:
        if capability_id not in self._capabilities:
            raise KeyError(f"Unknown capability: {capability_id}")
        return self._capabilities[capability_id]

    def list_capabilities(self) -> List[str]:
        return sorted(self._capabilities)

    def enabled_capabilities(self) -> List[Capability]:
        return [capability for capability in self._capabilities.values() if capability.enabled and capability.availability == "available"]

    def disable(self, capability_id: str) -> Capability:
        capability = self.get(capability_id)
        capability.enabled = False
        capability.availability = "disabled"
        return capability

    def enable(self, capability_id: str) -> Capability:
        capability = self.get(capability_id)
        capability.enabled = True
        capability.availability = "available"
        return capability

    @classmethod
    def default_registry(cls) -> "CapabilityRegistry":
        registry = cls()
        for capability in [
            Capability(id="conversation", name="Conversation", description="Text-based conversation and response generation.", category="conversation", enabled=True, permission_level="NONE", availability="available", version="1.0"),
            Capability(id="ai_orchestration", name="AI Orchestration", description="Model provider selection and request orchestration.", category="system", enabled=True, permission_level="NONE", availability="available", version="1.0"),
            Capability(id="event_routing", name="Event Routing", description="State and event dispatching for the runtime core.", category="system", enabled=True, permission_level="NONE", availability="available", version="1.0"),
            Capability(id="state_management", name="State Management", description="Assistant state transitions and lifecycle tracking.", category="system", enabled=True, permission_level="NONE", availability="available", version="1.0"),
            Capability(id="tool_registry", name="Tool Registry", description="Registration and lookup of tool capabilities.", category="system", enabled=True, permission_level="READ_ONLY", availability="available", version="1.0"),
            Capability(id="logging", name="Logging", description="Structured application logging.", category="system", enabled=True, permission_level="NONE", availability="available", version="1.0"),
            Capability(id="task_planning", name="Task Planning", description="Structured goal analysis and execution planning for multi-step work.", category="automation", enabled=True, permission_level="READ_ONLY", availability="available", version="1.0"),
            Capability(id="task_execution", name="Task Execution", description="Execution of validated tasks with tool calls and policy checks.", category="automation", enabled=True, permission_level="CONFIRM_REQUIRED", availability="available", version="1.0"),
            Capability(id="reasoning_analysis", name="Deterministic Reasoning Analysis", description="Analyze objectives and produce non-executable structured proposals.", category="automation", enabled=True, permission_level="READ_ONLY", availability="available", version="1.0"),
            Capability(id="research", name="Web Research", description="Search and retrieve public research sources through configured providers.", category="information", enabled=True, permission_level="READ_ONLY", availability="available", version="1.0"),
            Capability(id="managed_browser", name="Managed Browser", description="Inspect and navigate JARVIS-owned managed browser sessions.", category="browser", enabled=True, permission_level="CONFIRM_REQUIRED", availability="available", version="1.0"),
            Capability(id="form_assistance", name="Manual Form Assistance", description="Inspect managed forms and prepare manual-entry drafts without filling or submitting.", category="browser", enabled=True, permission_level="READ_ONLY", availability="available", version="1.0"),
            Capability(id="application_status", name="Tracked Application Status", description="Inspect status only for authorized applications tracked by this JARVIS process.", category="computer", enabled=True, permission_level="READ_ONLY", availability="available", version="1.0"),
            Capability(id="screen_analysis", name="Screen Analysis", description="Analyze a user-authorized desktop screenshot through the configured vision provider.", category="computer", enabled=True, permission_level="HIGH_RISK", availability="available", version="1.0"),
            Capability(id="application_management", name="Authorized Application Management", description="Launch or close explicitly registered applications with operation-specific authorization.", category="computer", enabled=True, permission_level="CONFIRM_REQUIRED", availability="available", version="1.0"),
            Capability(id="memory_retrieval", name="Conversational Memory Retrieval", description="Retrieve bounded, policy-authorized local memory when the user explicitly asks.", category="information", enabled=True, permission_level="READ_ONLY", availability="available", version="1.0"),
            Capability(id="voice_communication", name="Voice Communication", description="Provide speech input and output through configured voice providers.", category="voice", enabled=True, permission_level="READ_ONLY", availability="available", version="1.0"),
        ]:
            registry.register(capability)
        return registry


@dataclass(slots=True)
class RuntimeContext:
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    timezone: str = "UTC"
    operating_system: str = "unknown"
    hostname: str = "local"
    application_version: str = "0.0.0"
    active_interaction_mode: str = "terminal"
    available_capabilities: List[str] = field(default_factory=list)
    current_conversation_id: str = "default"
    include_runtime_details: bool = True

    def prompt_lines(self) -> List[str]:
        if not self.include_runtime_details:
            return ["Runtime context: not included for this request."]
        lines = [
            f"Current time: {self.timestamp}",
            f"Timezone: {self.timezone}",
            f"Operating system: {self.operating_system}",
            f"Application version: {self.application_version}",
            f"Active interaction mode: {self.active_interaction_mode}",
        ]
        if self.available_capabilities:
            lines.append(f"Available capabilities: {', '.join(self.available_capabilities)}")
        if self.current_conversation_id:
            lines.append(f"Current conversation ID: {self.current_conversation_id}")
        return lines


@dataclass(slots=True)
class UserPreferences:
    preferred_name: str = ""
    preferred_language: LanguagePreference = field(default_factory=lambda: LanguagePreference("en", "English", "en-US", "en"))
    response_verbosity: str = "balanced"
    technical_depth: str = "adaptive"
    preferred_interaction_style: str = "balanced"
    confirmation_preferences: str = "adaptive"
    voice_preferences: Dict[str, Any] = field(default_factory=dict)
    timezone: str = "UTC"

    def __post_init__(self) -> None:
        if self.response_verbosity not in _VALID_VERBOSITY:
            raise ValueError(f"Unsupported response verbosity: {self.response_verbosity!r}")
        if self.technical_depth not in {"basic", "adaptive", "advanced"}:
            raise ValueError(f"Unsupported technical depth: {self.technical_depth!r}")
        if self.preferred_interaction_style not in {"balanced", "direct", "warm", "formal"}:
            raise ValueError(f"Unsupported interaction style: {self.preferred_interaction_style!r}")
        if self.confirmation_preferences not in {"adaptive", "always", "never"}:
            raise ValueError(f"Unsupported confirmation preference: {self.confirmation_preferences!r}")
        if not self.preferred_language:
            self.preferred_language = LanguagePreference("en", "English", "en-US", "en")

    def prompt_lines(self) -> List[str]:
        return [
            f"Preferred name: {self.preferred_name or 'not specified'}",
            f"Preferred language: {self.preferred_language.display_name} ({self.preferred_language.language_code})",
            f"Response verbosity: {self.response_verbosity}",
            f"Technical depth: {self.technical_depth}",
            f"Preferred interaction style: {self.preferred_interaction_style}",
            f"Confirmation preference: {self.confirmation_preferences}",
            f"Timezone: {self.timezone}",
        ]


@dataclass(slots=True)
class ResponseStyle:
    context: str = "general"
    verbosity: str = "balanced"
    formality: str = "professional"
    emphasis: str = "helpful"

    def __post_init__(self) -> None:
        if self.verbosity not in _VALID_VERBOSITY:
            raise ValueError(f"Unsupported response verbosity: {self.verbosity!r}")
        if self.formality not in _VALID_FORMALITY:
            raise ValueError(f"Unsupported formality: {self.formality!r}")

    @classmethod
    def for_context(cls, context: str, *, user_preferences: Optional[UserPreferences] = None) -> "ResponseStyle":
        normalized = context.lower()
        if normalized in {"technical", "code", "debug"}:
            verbosity = "detailed"
            formality = "professional"
            emphasis = "precise"
        elif normalized in {"error", "failure", "warning"}:
            verbosity = "balanced"
            formality = "professional"
            emphasis = "clear"
        elif normalized in {"command", "status", "result"}:
            verbosity = "concise"
            formality = "professional"
            emphasis = "brief"
        elif normalized in {"casual", "chat"}:
            verbosity = "balanced"
            formality = "casual"
            emphasis = "friendly"
        else:
            verbosity = "balanced"
            formality = "professional"
            emphasis = "helpful"

        if user_preferences:
            verbosity = user_preferences.response_verbosity
            formality = user_preferences.preferred_interaction_style if user_preferences.preferred_interaction_style in _VALID_FORMALITY else formality

        return cls(context=context, verbosity=verbosity, formality=formality, emphasis=emphasis)

    def instructions(self) -> List[str]:
        return [
            f"Response context: {self.context}",
            f"Verbosity: {self.verbosity}",
            f"Formality: {self.formality}",
            f"Emphasis: {self.emphasis}",
        ]


def default_identity() -> AssistantIdentity:
    return AssistantIdentity(
        assistant_name="JARVIS",
        full_name="JARVIS",
        role="personal AI assistant",
        creator_reference="user",
        personality_profile=PersonalityProfile(),
        communication_style="professional, calm, and concise",
        supported_interaction_modes=["terminal"],
        behavioral_principles=[
            "truthfulness",
            "helpfulness",
            "respectful communication",
            "clarification when the request is ambiguous",
            "privacy awareness",
        ],
        default_language="en-US",
        response_preferences={
            "verbosity": "balanced",
            "formality": "professional",
            "humor": "low",
            "proactivity": "controlled",
            "technical_depth": "adaptive",
        },
    )
