from __future__ import annotations

import pytest

from app.ai.persona import (
    AssistantIdentity,
    BehaviorPolicy,
    Capability,
    CapabilityRegistry,
    LanguagePreference,
    PersonalityProfile,
    RuntimeContext,
    UserPreferences,
    default_identity,
)
from app.ai.prompts import SystemPromptBuilder, SystemPromptComposer


def test_default_identity_is_configured() -> None:
    identity = default_identity()
    assert identity.assistant_name == "JARVIS"
    assert identity.role == "personal AI assistant"


def test_personality_profile_validates_configuration() -> None:
    profile = PersonalityProfile(
        communication_style="professional",
        verbosity="balanced",
        formality="professional",
        humor_level=0.1,
        proactivity=0.3,
        technical_depth=0.7,
        emotional_tone="calm",
    )
    assert profile.verbosity == "balanced"
    assert profile.formality == "professional"

    with pytest.raises(ValueError):
        PersonalityProfile(communication_style="invalid", verbosity="balanced", formality="professional", humor_level=0.9, proactivity=0.3, technical_depth=0.7, emotional_tone="calm")


def test_behavior_policy_has_hard_constraints() -> None:
    policy = BehaviorPolicy()
    instructions = policy.to_prompt_lines()
    assert any("truthfulness" in line.lower() for line in instructions)
    assert any("confirmation" in line.lower() for line in instructions)


def test_prompt_composer_orders_components() -> None:
    builder = SystemPromptBuilder()
    prompt = builder.build(
        identity=default_identity(),
        personality=PersonalityProfile(),
        behavior_rules=BehaviorPolicy().to_prompt_lines(),
        context={"conversation_id": "abc"},
        available_tools=["conversation"],
    )
    assert "JARVIS" in prompt
    assert "Behavior" in prompt or "Behavioral" in prompt
    assert "conversation_id" in prompt


def test_runtime_and_capability_context_is_structured() -> None:
    runtime = RuntimeContext(application_version="1.0", active_interaction_mode="terminal")
    registry = CapabilityRegistry()
    registry.register(Capability(id="conversation", name="Conversation", description="Text conversation", category="conversation", enabled=True, permission_level="NONE", availability="available", version="1.0"))

    assert runtime.active_interaction_mode == "terminal"
    assert registry.get("conversation").enabled is True


def test_language_preference_and_user_preferences_are_typed() -> None:
    prefs = UserPreferences(preferred_name="Alex", preferred_language=LanguagePreference("en", "English", "en-US", "en"))
    assert prefs.preferred_name == "Alex"
    assert prefs.preferred_language.language_code == "en"
