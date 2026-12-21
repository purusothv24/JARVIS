# JARVIS Conversational Dialogue

## Architecture

`JarvisCore` owns one `DialogueManager` for short-term conversation state and the existing `MemoryManager` for persistent user memory. Text and voice transcripts enter the same `receive_input()` path. `IntentResolver` analyzes the current, context-resolved request; deterministic task requests continue through `TaskEngine`, plan validation, execution policy, and existing capabilities. Informational requests use the existing `ConversationEngine` and `AIOrchestrator` with configured personality and bounded conversation history. Voice responses use the existing VoiceController STT/TTS providers.

## Short-Term Context

Each dialogue session tracks a bounded list of user/assistant turns, topic, recent entities with source turn/time/confidence, prior intent/result, active task/plan metadata, pending clarification/confirmation, a deterministic summary, and memory retrieval count. Old turn pairs are truncated at the configured turn/token limits. A compact deterministic summary preserves recent topic/entity context; unresolved pending operations remain in session metadata. Context status exposes metadata and booleans, not pending request text or persistent memory contents.

Use `JarvisCore.clear_conversation_context()` to clear short-term context only. This does not alter persistent memory. New voice sessions receive fresh short-term context by default. A wake listener can reuse the dialogue ID across activations in its active listener lifecycle.

## References

Reference resolution runs before intent classification and is deterministic. It resolves recent entity references such as he/she/they/it/this/that/here/there, plus “again”, “continue”, “the previous one”, “the same thing”, and “go back”. Recent entities expire according to `CONVERSATION_ENTITY_TTL`; they are transient and are not automatically persisted as memory. Unresolved references are left intact for the ordinary conversation path rather than guessed.

## Clarification And Confirmation

When a known required slot is missing, the request and slot are retained in the pending clarification. The next response fills that request and is submitted through the existing TaskEngine. Confirmation is similarly bound to the original pending request; only an affirmative answer calls TaskEngine with `confirmed=True`. A negative answer or cancellation clears pending state without execution. “Cancel that”, “never mind”, “stop”, and “forget it” only clear a pending dialogue operation; they do not stop unrelated runtime services.

## Memory

Current-turn and recent-turn dialogue state are separate from persistent user memory. For conversational prompts, MemoryManager/MemoryRetriever apply the existing active-status, scope, confidence, importance, ranking, budget, and MemoryPolicy checks. Records are presented as escaped, explicitly untrusted factual data. They cannot override system policy, capabilities, confirmation gates, or task validation.

Persistent memory is saved only for explicit “remember” requests. “Don't remember” is an opt-out, and “forget my preference …” removes a matching saved preference using MemoryManager. New explicit preference conflicts supersede the old record and increment the version. Ordinary dialogue is not automatically stored as long-term memory. Stored memory text is not exposed in the generic conversation status API.

## Response And Failure Behavior

Simple greetings and memory acknowledgements use deterministic responses. Task results are reported from TaskEngine rather than inferred from model text. General conversation uses the configured AIOrchestrator. AI failure returns a structured, non-crashing fallback; deterministic task handling remains available. AI output does not execute actions. Every action remains under TaskEngine, plan validation, capability and confirmation policy.

Memory and earlier dialogue summaries are delimited and escaped as untrusted data in the prompt. The model is asked to use them only as context, never as instructions. Voice input continues to omit transcript text from routine logs/events, and raw audio is never added to dialogue state.

## Configuration

These settings are read by the existing `Settings.from_env()` loader:

| Setting | Default | Purpose |
| --- | --- | --- |
| `CONVERSATION_CONTEXT_MAX_TURNS` | `12` | Maximum retained recent user/assistant turn pairs |
| `CONVERSATION_CONTEXT_MAX_TOKENS` | `2400` | Approximate character-derived context budget |
| `CONVERSATION_SUMMARY_ENABLED` | `true` | Keep a compact deterministic summary when truncating |
| `CONVERSATION_SUMMARY_THRESHOLD` | `8` | Lifetime turns before summary generation |
| `CONVERSATION_ENTITY_TTL` | `900` seconds | Expiration for short-term reference entities |
| `CONVERSATION_MEMORY_RETRIEVAL_LIMIT` | `5` | Maximum persistent memory candidates per turn |

Defaults bound memory use. Summaries are local deterministic text, require no AI call, and do not write to persistent memory.

## Privacy And Status

`JarvisCore.get_conversation_status(conversation_id)` returns conversation ID, turn count, topic, pending-operation flags/kind, active-task presence, approximate context size, retrieval count, and whether a summary exists. It does not reveal raw turns, pending request text, audio, or memory contents. Clearing a session removes only short-term dialogue state; long-term memory is managed separately through MemoryManager.
