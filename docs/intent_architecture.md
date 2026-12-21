# JARVIS Intent Resolution Architecture

## Purpose

The intent-resolution layer turns natural language input into a strongly typed structured intent before the request reaches the existing JARVIS runtime. This layer does not replace or bypass the conversational engine, AI orchestrator, memory system, capability registry, task planner, or validation boundaries.

## Pipeline

1. User input enters JARVIS Core.
2. Conversation context is attached when available.
3. IntentNormalizer normalizes and standardizes text.
4. EntityExtractor finds likely entities such as application names, file paths, dates, times, locations, and recipients.
5. IntentParser classifies the request into a known intent category and action.
6. ContextResolver incorporates active conversation state.
7. AIOrchestrator may be used for a semantic pass, but it is restricted to generating structured intent metadata only.
8. IntentValidator enforces safety and schema rules.
9. ConfidenceEvaluator checks whether the request is trustworthy enough to proceed.
10. AmbiguityDetector flags low-confidence or underspecified requests.
11. If valid and sufficiently confident, the structured intent continues through the existing JARVIS runtime.
12. Otherwise, JARVIS asks for clarification or routes through the normal conversational path.

## Structured Intent Schema

The structured intent includes:

- intent_name
- intent_category
- confidence
- original_input
- normalized_input
- entities
- parameters
- requested_capability
- target_application / target_device
- requested_action
- temporal_info
- location_info
- conversation_references
- requires_task_execution
- confirmation_required
- reasoning_metadata
- ambiguity_state

## Confidence and Ambiguity Handling

- Low-confidence or ambiguous actions do not execute automatically.
- Missing recipients, locations, or required parameters trigger clarification.
- The system will not guess a critical parameter when context is incomplete.
- Requests that are not sufficiently supported are routed to clarification or regular conversation.

## Security Boundary

AI output is never treated as executable code. The AI may generate intent metadata only. Before any capability or task engine is reached, a deterministic validator enforces a strict schema and safety boundary.

## Integration

This layer sits in front of the existing JARVIS runtime but does not replace it. The existing components remain authoritative:

- JARVIS Core
- AIOrchestrator
- ConversationEngine
- Memory system
- TaskEngine
- CapabilityRegistry
- policy system
- event system
- configuration system
- logging
- exception handling

## Intent Categories

- conversational
- informational
- command
- task
- multi-step task
- automation
- system operation
- application operation
- communication
- file operation
- web operation
- device operation
- scheduling
- memory operation
- clarification-required
- unsupported
