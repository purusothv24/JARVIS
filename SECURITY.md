# Security and Privacy

JARVIS is a local desktop-assistant prototype. Its controls reduce risk but do
not make it a security boundary or an operating-system sandbox.

## Credentials and Configuration

- Copy `.env.example` to `.env` only for non-secret configuration.
  `.env` and private variants are ignored by Git, but `.env` files are still
  plaintext and must never contain API keys, passwords, or tokens. JARVIS
  deliberately ignores `AI_API_KEY` and `GEMINI_API_KEY` values loaded from
  `.env`.
- On Windows, use `python -m app.config.cli credential set` or `replace` to
  enter the Gemini API key with masked input. The key is stored as a generic
  credential in the current Windows user's Credential Manager, protected by
  the operating system. `status` reports availability only; `remove` deletes
  the stored value. JARVIS does not copy process environment credentials into
  Credential Manager or user configuration.
- A provider key supplied directly through a process environment variable is
  supported as a higher-priority, temporary override. Do not place that value
  in a shell profile or other plaintext configuration file.
- Non-secret AI settings are stored by default in
  `%LOCALAPPDATA%\JARVIS\config.json` on Windows. The user configuration
  loader rejects credential-like field names and preserves unrelated,
  non-secret settings when JARVIS updates its own AI settings. The file is
  outside the repository and relies on the current Windows profile's access
  controls.
- Configuration precedence is explicit CLI options, process environment,
  user configuration, project `.env` settings, then application defaults.
  Fresh installations continue to use mock mode.
- On Windows, `python -m app.config.cli applications setup` discovers only
  supported applications at known local install locations and saves their
  validated executable paths and aliases in the private user configuration.
  The command does not overwrite unrelated settings or existing custom
  application entries. Real application launches require per-action
  confirmation and invoke only the configured executable path with no shell
  or user-supplied arguments.
- The default AI provider is `mock`. Choosing an external provider is
  opt-in. JARVIS does not silently replace a requested real provider with mock
  output.
- Do not use real credentials in tests. Rotate any credential that is
  accidentally committed or shared.

## Local Memory and Runtime Files

New installations store data under a per-user runtime root:

- Windows: `%LOCALAPPDATA%\JARVIS`
- macOS: `~/Library/Application Support/JARVIS`
- Linux: `$XDG_DATA_HOME/JARVIS`, or `~/.local/share/JARVIS`

Set `JARVIS_DATA_DIR` to choose another root. SQLite memory defaults to the
`memory/` subdirectory and logs to `logs/`. Explicit `MEMORY_DATABASE_URL` and
`LOG_DIR` settings take precedence. An explicit override can point inside the
source tree; keep it private and backed up.

The legacy `data/memory/memory.sqlite` path is checked only for existence. If
detected, JARVIS warns that it was not opened or migrated. It is never copied,
deleted, or automatically relocated. To keep using it, explicitly set
`MEMORY_DATABASE_URL` to that database. Back up the database before changing
storage configuration.

SQLite files are not encrypted by JARVIS. Protect them using the operating
system account and disk protections. Memory is process-local only when memory
is disabled; disabling memory does not erase any existing database.

## External AI Data Disclosure

When an external AI provider is selected:

- A conversation request and bounded dialogue context are sent to that
  provider.
- Retrieved persistent-memory context is marked private and routed to a local
  provider when configured; it is not automatically sent to an online provider.
- AI-assisted reasoning sends the objective and local capability allowlist,
  not persistent memory, screenshots, form drafts, or browser page contents.
- Research summarization and synthesis may transmit the explicitly supplied
  page text to the configured model provider after the existing confirmation
  flow.

`AI_OPERATING_MODE=OFFLINE` restricts model generation to loopback Ollama.
`HYBRID` uses the explicitly configured online provider for eligible requests
and falls back only to local Ollama for retryable provider failures. Requests
marked private, requests containing recognized credential or private-content
patterns, and requests carrying private-data metadata are routed locally; if
local inference is unavailable, the request fails closed. An explicitly
provider-bound research operation is not silently rebound to a different
provider during confirmation/execution.

Provider retention, processing location, and training practices are governed
by the selected provider and account. Do not send information you are not
authorized to disclose. Mock mode makes no external AI calls.

## Voice Privacy

- Microphone capture starts only when explicitly requested with `--voice` (or
  the Core voice API). Normal text startup does not activate the microphone.
- Faster-Whisper recognition and Kokoro/pyttsx3 synthesis run locally. Speech
  text is never sent to an external TTS service. Raw microphone buffers are
  transient and are not written to disk by default.
- Recognized requests enter the same Core dialogue and task path as typed
  requests. Transcripts may remain in bounded in-memory dialogue context for
  the active session according to existing dialogue rules; voice capture does
  not add them to persistent memory itself.
- Eligible transcripts and bounded dialogue context can be sent to Gemini in
  online or hybrid mode. Existing privacy classification routes private
  requests locally when configured and fails closed if local processing is
  unavailable. `AI_OPERATING_MODE=OFFLINE` restricts AI generation to local
  Ollama. Review provider routing before speaking sensitive information.
- TTS removes common Markdown and redacts recognizable credential patterns
  and explicit private-draft responses. This filtering is best-effort and
  cannot identify every sensitive value; do not rely on speech output as a
  confidentiality boundary.
- Spoken commands are not authenticated identity and do not grant permission.
  Consequential operations continue through the existing task planner,
  permission checks, and confirmation flow. Voice mode does not automatically
  approve confirmation prompts.
- Wake mode is opt-in via `python main.py --wake-word`. In standby the
  microphone remains active for local OpenWakeWord detection only; audio is
  neither transcribed nor sent to Gemini/Ollama, and raw frames are discarded.
  Wake-word activation is not identity verification.
- The microphone is muted while JARVIS speaks. Spoken barge-in/interruption is
  not implemented. On Windows, **P** pauses capture, **R** resumes the active
  conversation in `--voice` mode or returns wake mode to standby, **S** stops
  playback, **Q** exits, and Ctrl+C performs graceful shutdown. `--voice` does
  not enable wake-word activation; `--wake-word` is separate and explicit.
- Gemini/Ollama token streaming is limited to ordinary eligible chat. Private
  requests remain locally routed; tool plans, confirmation-bound actions,
  structured requests, and AI-generated action proposals are not forwarded
  to speech incrementally. Hybrid fallback is permitted only before output
  starts; partially emitted responses are never replayed through another
  provider.
- Voice performance diagnostics contain monotonic timing metadata only. The
  reported playback-start marker is the local playback API invocation, not a
  measurement of physical speaker onset.

## Implemented Safeguards

- Tools execute through the existing `TaskEngine`, `PlanValidator`,
  `ToolRegistry`, and `TaskExecutor` path. Permission checks occur at the
  execution boundary; confirmation is separate and does not override denial.
- Windows application names are resolved only against the explicit
  `computer_applications` allowlist. The setup command discovers a bounded set
  of supported apps at known local install paths; it does not accept a path
  from natural language. Real launches are separately enabled and confirmed.
  Running-status inspection is title-free and limited to visible windows whose
  executable paths exactly match configured entries. Close requests remain
  limited to JARVIS-tracked launches and require confirmation; JARVIS sends
  only a graceful close message and never force-terminates a process.
- Reasoning and capability selection are analysis-only and cannot execute
  tools or grant approval.
- Form drafts are process-local, scoped to a conversation and form, expire,
  reject sensitive field names, and require explicit preview to display values.
  Dialogue history records a placeholder instead of entered values. Voice
  previews do not repeat field values.
- Routine logs omit request bodies. The logging filter redacts common
  credential formats and omits explicitly labelled private or binary
  payloads. AI provider errors are sanitized before logging.
- Browser sessions and drafts are JARVIS-owned and bounded; ordinary browser
  profiles and authenticated sessions are not used by managed-browser features.

## Limitations

- Log redaction is best-effort. It cannot recognize every custom token format
  or infer whether arbitrary free text is private. Do not pass user content,
  memory records, form values, screenshots, or audio to logging calls.
- The local SQLite database and `.env` file are plaintext at the application
  layer. There is no application-level encryption, keychain integration, or
  secret vault.
- Provider connectivity and provider-side retention are not verified by
  startup/status checks.
- Windows Credential Manager availability is required to persist the Gemini
  key. If the Windows API or user credential vault is unavailable, setup and
  configured Gemini startup fail with sanitized guidance; there is no
  plaintext-file fallback. Secure credential retrieval is Windows-only.
- A process environment variable can still be exposed by the shell, parent
  process, or diagnostic tooling. Prefer Credential Manager for persistent
  storage and avoid printing the process environment.
- Privacy classification uses explicit metadata and deterministic text
  patterns; it cannot identify every sensitive statement or infer the
  provenance of arbitrary text. Treat it as a fail-safe supplement, not a
  guarantee. Do not send sensitive content to an online provider unless you
  have explicitly reviewed and authorized that data flow.
- Ollama is restricted by JARVIS to loopback URLs and known local model
  metadata, but Ollama must also have cloud features disabled in its own server
  configuration for a strict offline setup. Host-level network restrictions
  provide stronger assurance.
- Permission checks and confirmations are application controls, not a
  substitute for OS isolation. Review enabled providers and configuration
  before using the assistant with sensitive data.
- The project has not been independently security-certified. Passing tests
  does not establish safety for real-world use.

## Reporting a Vulnerability

Do not publish credentials, personal data, or an unpatched vulnerability in a
public issue. Once the project repository is published, use GitHub's private
vulnerability-reporting or Security Advisory workflow if enabled. Before that,
contact the project owner through an agreed private channel and include a
minimal reproduction, affected version, and impact without real user data.
