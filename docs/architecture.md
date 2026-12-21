# JARVIS Architecture

## Purpose

This project establishes a safe and extensible foundation for a future personal AI assistant. It aims to support modular capabilities while keeping the initial implementation small and predictable.

## Architectural Principles

- Prefer modular boundaries over a single monolithic script.
- Keep each major capability in a dedicated package.
- Use configuration and logging from a single central place.
- Route all internal communications through typed events.
- Protect sensitive actions behind permissions and confirmation flows.
- Gracefully degrade when a feature is unavailable.

## Runtime Layers

### Configuration Layer

The configuration layer reads environment variables and a local `.env` file when present. It provides default values without embedding secrets in code. The `.env` file is private configuration and must not be published; `.env.example` contains blank credential fields.

Non-secret AI settings persist by default in
`%LOCALAPPDATA%\JARVIS\config.json` on Windows. The loader applies explicit
CLI overrides first, then process environment variables, user-specific
settings, project `.env` values, and safe defaults. A new profile remains on
the mock provider unless the user runs
`python -m app.config.cli setup-hybrid`. That command saves provider, model,
loopback endpoint, fallback, and timeout settings; it never handles a key.

On Windows, `python -m app.config.cli credential set|replace|remove|status`
manages the Gemini API key in the current user's Windows Credential Manager.
The key is never written to the JSON configuration or `.env`; `.env` values
for `AI_API_KEY` and `GEMINI_API_KEY` are ignored. A process environment key
is allowed as an explicit higher-priority override and is not copied into
persistent storage. Credential status prints availability only.

### Runtime Data and Privacy

New installations use a per-user data root outside the source tree: `%LOCALAPPDATA%\JARVIS` on Windows, `~/Library/Application Support/JARVIS` on macOS, and `$XDG_DATA_HOME/JARVIS` or `~/.local/share/JARVIS` on Linux. `JARVIS_DATA_DIR` selects a different root. Memory and logs use its `memory/` and `logs/` subdirectories by default; explicit `MEMORY_DATABASE_URL` and `LOG_DIR` overrides are preserved.

The legacy project-relative `data/memory/memory.sqlite` is only checked for existence. If it is found, JARVIS warns; it does not open, relocate, migrate, or delete it. Users who want to continue using it must select it explicitly with `MEMORY_DATABASE_URL`.

The logging layer redacts common credential patterns and omits explicitly labelled private/binary payloads. Application code must not log raw user requests, form drafts, persistent memory, screenshots, or audio. These protections are best-effort, not a substitute for safe logging practices. SQLite is not encrypted by the application.

When an external AI provider is selected, ordinary conversation sends the current request and bounded dialogue context. Requests that include retrieved personal memory are marked private and routed to a local provider; AI-assisted reasoning sends the objective and local capability allowlist, not persistent memory. Research summarization may send supplied page text when explicitly provider-bound. Privacy detection is heuristic and does not guarantee identification of every sensitive value. These data flows require users to choose and configure providers knowingly; see [SECURITY.md](../SECURITY.md).

### Core Runtime Layer

The core runtime is responsible for:

- starting and shutting down the app
- tracking assistant state
- event routing
- tool registration
- basic user input handling

### AI Layer

The AI layer is deliberately separated from the JARVIS core. The orchestrator accepts typed model requests, selects a provider from the registry, validates request shape, applies timeout and retry logic, and returns normalized model responses. This allows future providers to be swapped without rewriting the core runtime.

The current implementation includes:

- a provider interface for `generate` and `generate_async`
- typed request/response models
- a provider registry populated through the shared provider factory for mock,
  OpenAI, Gemini, and local Ollama adapters
- a deterministic mock provider for local testing
- an optional OpenAI adapter and an optional Google Gen AI SDK adapter using
  the current Gemini Interactions API
- an Ollama adapter using `/api/tags` and `/api/chat`, restricted to HTTP
  loopback hosts and excluding cloud models from offline generation
- safe provider status metadata (implementation, model, dependency and
  credential configuration); ordinary status reads do not probe connectivity
- normalized AI exceptions, retry policy, and timeout handling
- system-prompt composition for future personality and safety configuration

`AI_OPERATING_MODE` accepts `ONLINE`, `OFFLINE`, or `HYBRID`; it defaults to
`ONLINE` to preserve existing `AI_PROVIDER` behavior. `AI_ONLINE_PROVIDER`
defaults to `AI_PROVIDER` when unset, and `AI_OFFLINE_PROVIDER` currently
supports only `ollama`. Gemini requires explicit `GEMINI_API_KEY` and
`GEMINI_MODEL` settings and the optional `google-genai` SDK. Ollama requires an
already-running local service and an explicitly installed `OLLAMA_MODEL`;
JARVIS never installs or pulls models.

The general `AI_TIMEOUT` remains configurable. `AI_ONLINE_TIMEOUT` defaults
to that general timeout, while `AI_OFFLINE_TIMEOUT` defaults to 60 seconds for
local inference. Hybrid setup saves a 15-second online and 60-second offline
timeout by default; either value can be changed independently.

In `OFFLINE`, all model generation is restricted to Ollama. In `HYBRID`,
eligible requests go to the explicitly configured online provider. Recognized
private requests (including retrieved personal memory, credential patterns,
private-content markers, and explicitly tagged private payloads) are routed to
Ollama only when `AI_PRIVATE_REQUESTS_LOCAL_ONLY=true` (the default). Otherwise
they are blocked unless explicitly bound to a local provider; they are never
automatically sent online. If local processing is unavailable, the request
fails closed.
Hybrid fallback is bounded to one local attempt after a single retryable
online failure (rate/quota limit, timeout, or provider unavailability); there
is no switch to another online vendor or to simulation. Explicit provider
bindings used for confirmation-sensitive research remain pinned and are not
silently changed during execution.

`main.py --provider` continues to switch the shared orchestrator in place. In
`ONLINE` and `HYBRID` it changes the configured online provider; in `OFFLINE`
an external provider selection is rejected. Status requests distinguish the
selected provider and configured model from verified connectivity. Gemini
status never probes the API. Local Ollama is probed only for a direct request
about local availability; ordinary status reads use cached/unknown local
availability.

The Gemini free tier is account-, project-, model-, and quota-dependent.
Configuring a key does not guarantee free usage, and Google’s current terms for
the free tier may differ from paid-tier data handling. Review official pricing,
rate limits, and key requirements before use. `OLLAMA_NO_CLOUD=1` is an Ollama
server setting and must apply to the server process; JARVIS independently
rejects non-loopback endpoints and known cloud model identifiers. These
application controls do not replace host firewall or Ollama server security.

### Capability Modules

Future modules can be added under `app/` without changing the overall runtime contract. Each module is expected to communicate through explicit interfaces instead of direct global state access.

### Security and Safety Layer

Security is built around permission levels and confirmation requirements. The default model is intentionally conservative and blocks dangerous actions unless explicitly designed and approved.

Before each tool invocation, `TaskExecutor` validates the tool's declared permission through the shared `ToolRegistry`. Missing or invalid permission metadata, blocked tools, and denied decisions fail the task without invoking the tool. `READ_ONLY` tools are treated as safe; `LOW_RISK` tools follow the task confirmation policy; `CONFIRM_REQUIRED` and `HIGH_RISK` tools require confirmation; `BLOCKED` tools cannot execute.

Required confirmation is held by `TaskExecutor` as a short-lived, single-use token bound to the task, tool instance, arguments, and execution context. `DialogueManager` retains the pending token for the conversation, and `JarvisCore` approves/resumes it only after an explicit affirmative user response. Cancellation removes the token. Permission is rechecked when resuming and immediately before invocation; confirmation does not override a permission denial. The current permission validator allows valid non-`BLOCKED` levels and does not treat `DEFAULT_PERMISSION` as a maximum authorization level.

## Event Flow

The initial event model is intentionally simple:

- `USER_TEXT` and `USER_SPEECH` events flow from input sources.
- `TOOL_REQUEST` and `TOOL_RESULT` enable tool invocation.
- `SYSTEM_EVENT` and `ERROR` provide operational updates.
- `TASK_STARTED`, `TASK_COMPLETED`, and `TASK_FAILED` provide lifecycle tracking.

## Advanced Memory Recall Architecture

The memory system is layered on top of the persistent SQLite-backed memory store. It does not replace the existing memory architecture; instead, it extends it with contextual retrieval and bounded prompt assembly.

### Retrieval pipeline

Conversation
    ↓
Context Analyzer
    ↓
Memory Query Builder
    ↓
Memory Retriever
    ↓
Candidate Memories
    ↓
Relevance Scorer
    ↓
Conflict Resolver
    ↓
Budget Manager
    ↓
Memory Context
    ↓
System Prompt Composer
    ↓
AI Orchestrator
    ↓
Model Provider

### Query construction

`MemoryQueryBuilder` composes a bounded, deterministic query from the current message, recent conversation messages, active task metadata, and current topic hints. It keeps expansion controlled by using a limited set of domain-specific phrases rather than a broad synonym explosion.

### Retrieval scoring

`MemoryRelevanceScorer` ranks candidates using a weighted formula including:

- keyword overlap
- entity overlap
- topic overlap
- memory importance
- memory confidence
- recency decay
- scope relevance
- prior access count

The score remains independently testable and is intentionally separate from persistence logic.

### Qualifiers and temporal memory

`MemoryRecord` supports optional qualifiers such as `for backend development`, context-specific scopes, temporal validity windows, and memory version metadata. This allows preferences like “Python for backend development” and “Rust for systems programming” to coexist without being treated as unconditional contradictions.

### Versioning and history

Memory records support:

- `version`
- `status` (`ACTIVE`, `SUPERSEDED`, `ARCHIVED`, `DELETED`)
- `superseded_by`
- `valid_from`
- `valid_until`

Older memories are preserved for historical interpretation while retrieval prioritizes active memories.

### Context budgeting and diversity

`MemoryContextBudget` limits how much memory is inserted into the prompt context by count and character limits. It keeps only the highest-value candidates and can prune low-value duplicates so the model context remains bounded and focused.

### Safety and trust boundaries

The memory layer is treated as data, not instructions. It cannot override system behavior, tool authorization, or developer policy. Adversarial content remains ordinary memory record text and is never promoted to instruction status.

### Maintenance and observability

The memory system is compatible with periodic maintenance, retention processing, and future cache invalidation flows. It preserves structured metadata and keeps the advanced memory logic external to the storage backend.

## Future Expansion

This foundation is designed to support later additions such as:

- wake word detection
- voice recognition and TTS
- AI reasoning adapters
- richer memory summarization and summarization scheduling
- computer and mobile control
- monitoring and automation
- security policies
- multimodal processing
- plugin-based tools

## Current Scope

This version includes the foundational runtime plus an extensible memory subsystem with contextual recall, scoped retrieval, temporal metadata, bounded prompt contexts, and compatibility with the existing JARVIS architecture.
