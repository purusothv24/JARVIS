# JARVIS Identity and Personality Architecture

## Overview

JARVIS separates identity, personality, behavior policy, capabilities, runtime context, and user preference data into structured configuration objects. This keeps the logic reusable across terminal, mobile, web, voice, and future multimodal interfaces without creating specialized personalities per channel.

## Identity model

The identity layer is defined in `app/ai/persona.py` via `AssistantIdentity`.

It includes:

- assistant name and full name
- role and creator reference
- personality profile
- communication style
- supported interaction modes
- behavioral principles
- default language
- response preferences

The default identity is created via `default_identity()` and is configuration-driven rather than embedded in the conversation engine.

## Personality profile

The `PersonalityProfile` object captures bounded values such as:

- communication style
- verbosity
- formality
- humor level
- proactivity
- technical depth
- emotional tone

These values are validated before use so invalid configuration fails clearly and early.

## Behavior policy

`BehaviorPolicy` contains separate rules for:

- truthfulness
- uncertainty handling
- clarification
- privacy
- safety
- tool usage
- confirmation requirements
- error reporting
- capability disclosure

This ensures policy instructions remain distinct from the assistant’s tone or persona.

## Capability registry

`CapabilityRegistry` stores structured capability metadata with fields such as:

- id
- name
- description
- category
- enabled
- permission level
- availability
- version

Only the capabilities actually present in the running JARVIS implementation are registered. The system does not invent unavailable features.

## Runtime context and user preferences

`RuntimeContext` and `UserPreferences` separate operational details from the personal interaction profile.

Runtime context supports:

- timestamp
- timezone
- operating system
- application version
- interaction mode
- active conversation ID
- available capabilities

User preferences support:

- preferred name
- preferred language
- response verbosity
- technical depth
- preferred interaction style
- confirmation preferences
- timezone

This remains in-memory/configuration-backed and can later connect to the memory layer without changing the interface.

## System prompt composition

The system-prompt layer was upgraded to a deterministic component architecture built around `SystemPromptComposer` and `PromptComponent` subclasses.

Priority order is enforced so core behavioral instructions are never overwritten by lower-priority runtime context:

1. Core behavioral constraints
2. Identity
3. Safety/privacy rules
4. Personality
5. Available capabilities
6. Runtime context
7. Interaction preferences

The final prompt is assembled from independent pieces instead of one monolithic string in a single function.

## Trust boundaries

The design separates:

- trusted system instructions
- developer/application instructions
- user content
- external content
- tool output

External and tool-originated content stays distinct from trusted system instructions and cannot be treated as privileged directives.

## Architecture diagram

```mermaid
flowchart TD
    U[User] --> C[Conversation Interface]
    C --> E[Conversation Engine]
    E --> S[System Prompt Composer]
    S --> I[Identity]
    S --> P[Personality]
    S --> B[Behavior Policy]
    S --> A[Capabilities]
    S --> R[Runtime Context]
    S --> U2[User Preferences]
    E --> O[AI Orchestrator]
    O --> M[Model Provider]
```

## Response style

`ResponseStyle.for_context()` chooses response style based on context such as technical, error, command status, or casual conversation. This allows JARVIS to stay concise in some situations and more detailed in others without forcing a single format across every interaction.

## Operational guidance

- The personality layer does not execute tools directly.
- Tool failures must be described honestly.
- Unavailable capabilities must not be claimed as active.
- Ambiguous requests should trigger clarification instead of invention.
- The same identity and policy stays consistent across all interfaces.
