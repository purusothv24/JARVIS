# JARVIS setup and reference

[Return to the overview](README.md)

### AI Layer

The AI layer keeps the rest of JARVIS independent from any specific provider. Core behavior flows through an orchestrator and a provider interface, with the mock provider used by default for deterministic local testing.

### JARVIS Identity and Personality Layer

JARVIS now uses a structured identity and behavior model built around the `app/ai/persona.py` configuration objects:

- `AssistantIdentity` defines the assistant name, role, supported interface modes, communication style, and core behavioral principles.
- `PersonalityProfile` stores bounded values for verbosity, formality, humor, proactivity, technical depth, and tone.
- `BehaviorPolicy` keeps truthfulness, uncertainty, privacy, safety, confirmation, and tool-use rules in a separate rule layer.
- `CapabilityRegistry` tracks the capabilities that are actually enabled in the current runtime.
- `RuntimeContext` and `UserPreferences` separate runtime details from user-specific preferences.
- `ResponseStyle` adapts output shape based on context such as technical question, error, status, or casual chat.

The final system prompt is composed dynamically rather than built as one long string. The prompt builder now assembles ordered components for behavior constraints, identity, safety, personality, capabilities, runtime context, and user preferences.

## Cognitive Reasoning Foundation

JARVIS provides bounded deterministic reasoning by default, with opt-in AI-assisted and hybrid goal decomposition. The AI path uses the existing `AIOrchestrator` to produce a structured proposal, then validates its schema, dependencies, limits, and capability IDs locally. It receives only the objective and a capability allowlist—not memory, screenshots, browser content, form drafts, credentials, or executable providers. A deterministic capability selector evaluates each subgoal against registered capabilities, tool permissions, enabled settings, provider metadata, user constraints, and typed prerequisites. It reports alternatives and missing requirements without probing providers or running tools. All reasoning and selection modes are analysis-only; proposals never execute tools or grant approval. Any later execution must use the normal planner, `PlanValidator`, `TaskEngine`, and `TaskExecutor` flow. Configure `REASONING_MODE` and explicitly enable `REASONING_AI_ENABLED` to use model-assisted decomposition. See [docs/reasoning_architecture.md](docs/reasoning_architecture.md) for mode behavior, safety boundaries, and limitations.

## AI Provider Usage

```powershell
$Venv = Join-Path $env:LOCALAPPDATA 'JARVIS\venvs\prototype'
& "$Venv\Scripts\python.exe" .\main.py --provider mock
```

The default `mock` provider is deterministic simulation, not an AI model. The
default `ONLINE` mode preserves the legacy `AI_PROVIDER` setting. `OFFLINE`
uses only local Ollama. `HYBRID` sends eligible requests to the configured
online provider and routes private requests to local Ollama; on rate limits,
quota exhaustion, connectivity failure, or timeout it may fall back only to
Ollama. It never silently switches to another online provider.

### Gemini online or hybrid mode

The official Google Gen AI SDK is an optional dependency and is not included in
the default environment:

```powershell
$Venv = Join-Path $env:LOCALAPPDATA 'JARVIS\venvs\prototype'
& "$Venv\Scripts\python.exe" -m pip install -r requirements-gemini.txt
$env:AI_OPERATING_MODE = 'ONLINE'
$env:AI_ONLINE_PROVIDER = 'gemini'
$env:GEMINI_API_KEY = '<set privately in your shell or secret manager>'
$env:GEMINI_MODEL = '<model enabled for your project>'
& "$Venv\Scripts\python.exe" .\main.py
```

Review the current [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing),
[rate limits](https://ai.google.dev/gemini-api/docs/rate-limits), and
[API-key requirements](https://ai.google.dev/gemini-api/docs/api-key) for the
specific project and model before sending requests. Some eligible projects and
models may have a free tier, but a key does not guarantee free access, quotas,
or model availability. Do not enable billing unless you explicitly intend to.

### Local Ollama offline mode

Install Ollama separately using its [official Windows download](https://ollama.com/download/windows),
start its local service, and download a model yourself. JARVIS does not install
Ollama or pull models:

```powershell
$env:AI_OPERATING_MODE = 'OFFLINE'
$env:AI_OFFLINE_PROVIDER = 'ollama'
$env:OLLAMA_BASE_URL = 'http://127.0.0.1:11434'
$env:OLLAMA_MODEL = '<exact locally installed model name>'
$env:OLLAMA_NO_CLOUD = '1'
$Venv = Join-Path $env:LOCALAPPDATA 'JARVIS\venvs\prototype'
& "$Venv\Scripts\python.exe" .\main.py
```

Ollama must be configured with cloud features disabled and restarted for
`OLLAMA_NO_CLOUD=1` to apply to its server process. JARVIS itself only accepts
loopback Ollama URLs, discovers installed models before generation, and rejects
models identified as cloud-hosted. The model identifier must match the local
installation. `OFFLINE` never calls the configured online provider.

### Hybrid mode

Configure `AI_OPERATING_MODE=HYBRID`, an explicit `AI_ONLINE_PROVIDER=gemini`,
and the Gemini settings above, plus the local Ollama settings. Set
`AI_LOCAL_FALLBACK_ENABLED=true` to allow a single local fallback after a
retryable online failure. `AI_PRIVATE_REQUESTS_LOCAL_ONLY=true` routes
recognized private requests to local Ollama; if that service/model is
unavailable, the request fails closed. If this setting is false, unbound
private requests are blocked rather than sent externally. Status questions such
as “Which AI model are you using?” and “Is local AI available?” report
configured status without exposing credentials. The latter checks local Ollama
only.

Existing OpenAI setup remains supported by setting `AI_PROVIDER=openai` and
`AI_API_KEY`, and choosing an `AI_MODEL` available to the account. The standard
prototype install includes the OpenAI SDK; for a minimal environment, install
it with `& "$Venv\Scripts\python.exe" -m pip install -r requirements-ai.txt`.
A selected real provider is never replaced with mock responses.

The status response distinguishes configuration from verified connectivity.
Startup and status checks do not contact Gemini; local availability is probed
only for an explicit local-AI availability question.

### Persistent Windows hybrid setup

The default user configuration is stored outside the project at
`%LOCALAPPDATA%\JARVIS\config.json`. It contains provider and model settings,
never API keys. Precedence is: explicit command-line options, process
environment variables, user-specific settings, project `.env` values, then
safe defaults. The copied `.env.example` uses safe defaults and is lower
priority than the user configuration.

Install the optional Gemini SDK into the existing prototype environment if it
is not already present, then store the key using masked input:

```powershell
$Venv = Join-Path $env:LOCALAPPDATA 'JARVIS\venvs\prototype'
& "$Venv\Scripts\python.exe" -m pip install -r requirements-gemini.txt
& "$Venv\Scripts\python.exe" -m app.config.cli credential set
& "$Venv\Scripts\python.exe" -m app.config.cli setup-hybrid
& "$Venv\Scripts\python.exe" -m app.config.cli show
```

`setup-hybrid` saves the requested Gemini and Ollama model names and loopback
address. It also sets a 60-second general/local timeout and a 15-second online
timeout so a slow local generation is allowed without making online failures
wait 60 seconds. A one-run override is available with `--timeout`,
`--online-timeout`, or `--offline-timeout`; persistent values can be changed
in the non-secret `settings` section of the user configuration.

Credential commands are:

```powershell
& "$Venv\Scripts\python.exe" -m app.config.cli credential status
& "$Venv\Scripts\python.exe" -m app.config.cli credential replace
& "$Venv\Scripts\python.exe" -m app.config.cli credential remove
```

The key is stored in the current Windows user's Credential Manager, not the
JSON configuration or `.env`. Environment credentials are accepted only from
the process environment; `.env` API-key values are deliberately ignored. The
commands report availability only and never display the key. `set` and
`replace` require an interactive terminal for masked entry. Credential
commands fail safely if Windows Credential Manager is unavailable.

After restarting Windows, open PowerShell in the project directory and launch:

```powershell
.\start-jarvis.cmd
```

The launcher resolves `%LOCALAPPDATA%\JARVIS\venvs\prototype\Scripts\python.exe`
and the project entry point relative to the launcher; it contains no account
name or credential.

## Environment Setup (Windows PowerShell)

The target environment is 64-bit CPython 3.13 on Windows 11.
Python 3.13 is the current tested target; other Python versions are not yet
certified. The core application uses only the standard library. The prototype
requirements aggregate separate AI (`requirements-ai.txt`), browser
(`requirements-browser.txt`), vision/screenshot (`requirements-vision.txt`),
and test (`requirements-dev.txt`) groups. The core application itself uses
only the standard library. NumPy is included for tests that exercise optional
voice audio-conversion adapters, but is not required by the core runtime.

Keep the virtual environment outside OneDrive:

```powershell
$Venv = Join-Path $env:LOCALAPPDATA 'JARVIS\venvs\prototype'
python --version
python -m venv $Venv
& "$Venv\Scripts\python.exe" -m pip install --upgrade pip
& "$Venv\Scripts\python.exe" -m pip install --index-url https://pypi.org/simple -r requirements.txt
& "$Venv\Scripts\python.exe" -m playwright install chromium
```

For a repeat installation of the verified prototype dependency set, use
`requirements-prototype.lock.txt` instead of `requirements.txt`. Keep optional
offline voice packages separate; their requirements are in
`requirements-voice.txt` and are not installed by the prototype setup above.
Voice packages can require additional native/runtime support and are not needed
for mock terminal use.

To install the voice dependency group later, use
`& "$Venv\Scripts\python.exe" -m pip install --index-url https://pypi.org/simple -r requirements-voice.txt`.
It includes Faster-Whisper, Kokoro ONNX, the CPU ONNX Runtime, pyttsx3 fallback,
and SoundDevice. The OpenWakeWord package may include its pretrained wake
assets inside the installed environment. Faster-Whisper and Kokoro model files
must already be cached or supplied separately; JARVIS never fetches missing
model assets at startup.

Copy `.env.example` to `.env` only if you need local configuration. The default
mock provider needs no credentials:

```powershell
Copy-Item .env.example .env
```

Do not commit real secrets or API keys.

## Running JARVIS

```powershell
$Venv = Join-Path $env:LOCALAPPDATA 'JARVIS\venvs\prototype'
& "$Venv\Scripts\python.exe" .\main.py --provider mock
```

The terminal app starts JARVIS and accepts simple text input. Example:

```text
User: Hello Jarvis
JARVIS: Good evening. JARVIS is online.
```

## Two-Way Voice

Voice capture is opt-in and does not start during ordinary text startup. On
Windows, save the local voice preferences once, then start voice mode
explicitly:

```powershell
$Venv = Join-Path $env:LOCALAPPDATA 'JARVIS\venvs\prototype'
& "$Venv\Scripts\python.exe" -m app.config.cli voice setup
.\start-jarvis-voice.cmd
```

Equivalent direct invocation is `& "$Venv\Scripts\python.exe" .\main.py --voice`.
The setup selects CPU Faster-Whisper small.en transcription and local Kokoro ONNX
`af_heart` speech (`en-us`, speed 1.0), with pyttsx3 as the configurable local
fallback. The saved voice defaults use cached Faster-Whisper `small.en` with
beam size 5; setup does not download the model. It changes only the private
per-user configuration and preserves other settings. `--voice` opens the
microphone only for that explicit run; `.\start-jarvis.cmd` remains text-only.

The default model paths resolve dynamically beneath
`%LOCALAPPDATA%\JARVIS\models`. Faster-Whisper paths are cache roots: JARVIS
locates an already cached `models--Systran--faster-whisper-small.en/snapshots/`
directory and requires its model files to exist. It will not download a
missing model. The setup command preserves unrelated preferences.
Kokoro uses `kokoro-v1.0.int8.onnx` and `voices-v1.0.bin`. Set `STT_MODEL`,
`KOKORO_MODEL_PATH`, or `KOKORO_VOICES_PATH` only to override those defaults.

In the voice terminal, press **P** to pause the microphone, **R** to resume
only after it is actually paused, **S** to stop current playback, or **Q** to
exit voice mode. Ctrl+C also releases audio resources. JARVIS mutes microphone
capture while speaking; spoken interruption is not implemented. Recognized
voice requests use the existing `JarvisCore` dialogue, privacy, task-planning,
permission, and confirmation path. In online or hybrid mode eligible
transcripts and bounded conversation context may be sent to configured Gemini;
private requests follow the local-only routing policy. Speech recognition and
TTS remain local, and raw microphone audio is not saved by default. See
[docs/voice_architecture.md](docs/voice_architecture.md) and [SECURITY.md](SECURITY.md).

Explicit voice mode remains open through silence and is exited with **Q** or
Ctrl+C; programmatic non-interactive sessions retain their inactivity and
duration limits. Capture defaults to 30 ms frames with 400 ms trailing silence.
Gemini and Ollama support incremental conversational responses; early speech
is limited to complete sanitized sentences. Hybrid fallback is allowed only
before the first streamed text, preventing duplicated speech. To display
privacy-safe stage timings (no audio, transcript, prompt, or response text),
run:

```powershell
& "$Venv\Scripts\python.exe" .\main.py --voice --voice-performance
```

For an explicitly enabled local transcript/routing comparison session, use
`& "$Venv\Scripts\python.exe" .\main.py --voice --voice-debug`. This displays
sanitized recognized text and request diagnostics in the terminal only; it does
not persist diagnostic transcripts.

The playback-start timing is an API-call measurement, not a sensor for actual
speaker onset. Real acoustic latency requires manual microphone/speaker checks.

## Hands-Free Wake Word

Wake-word activation is a separate explicit mode. Save its local settings
once, then start the launcher:

```powershell
& "$Venv\Scripts\python.exe" -m app.config.cli wake setup
.\start-jarvis-wake.cmd
```

Equivalent direct invocation is `& "$Venv\Scripts\python.exe" .\main.py
--wake-word`. Setup stores `small.en`/beam-size-5 transcription and the
`hey_jarvis` OpenWakeWord model identifier in the private user configuration;
it does not download model files. The model and OpenWakeWord feature assets
must already be present in the installed OpenWakeWord package, or be supplied
as local paths outside the source tree. Runtime wake detection is local,
16 kHz mono, and processes 80 ms frames. During standby the microphone is
active for local wake detection only: no Whisper, conversational AI, or audio
recording is used. After activation JARVIS says “Yes, sir?”, accepts follow-up
turns, and returns to standby after 30 seconds of inactivity. Sleep phrases
also return to standby. **P** disables microphone processing, **R** resumes
standby, **S** stops speech, and **Q** exits; `--voice` remains continuous
two-way voice without wake-word detection.

Run `& "$Venv\Scripts\python.exe" .\main.py --wake-check` to observe local
background scores and make five wake-word attempts. It reports per-attempt
score, audio levels, dropped capture chunks, and measurable detection latency;
audio is not saved and no conversational AI or task execution is initialized.
The diagnostic summarizes detections across attempts. It only suggests a lower trial threshold when at least 80% of recorded peaks support it and the background score leaves a margin. Check for false activations before saving a change. To persist a measured sensitivity, use
`& "$Venv\Scripts\python.exe" -m app.config.cli wake setup --threshold 0.40`.
The default remains `0.50`; do not lower it unless the diagnostic shows useful
separation from background noise.

The openWakeWord software is Apache-2.0 licensed. The upstream
[`hey_jarvis` model description](https://github.com/dscripka/openWakeWord/blob/main/docs/models/hey_jarvis.md)
does not identify a separate license for that pretrained model, so verify the
terms attached to the exact model asset before redistribution. Keep any
downloaded or custom model assets under `%LOCALAPPDATA%\JARVIS\models`, not in
the repository. Wake-word detection is not user authentication; spoken
commands continue through existing permissions and confirmations.

To inspect one local recording without contacting AI providers or executing
recognized commands, run:

```powershell
$Venv = Join-Path $env:LOCALAPPDATA 'JARVIS\venvs\prototype'
& "$Venv\Scripts\python.exe" .\main.py --voice-check
```

The check compares direct Faster-Whisper recognition with the normal voice and
wake-conversation transcription boundary using the same in-memory audio. Add
`--voice-check-playback` only if you also want the captured audio played
locally. Nothing is saved. The configured local model must already be cached.

## Local Data and Privacy

New installations store runtime data outside the source tree. On Windows the
default root is `%LOCALAPPDATA%\JARVIS`; macOS uses
`~/Library/Application Support/JARVIS`; Linux uses `$XDG_DATA_HOME/JARVIS` or
`~/.local/share/JARVIS`. Set `JARVIS_DATA_DIR` to choose another root.
SQLite memory is stored in its `memory` subdirectory and logs in `logs`.
`MEMORY_DATABASE_URL` and `LOG_DIR` remain explicit overrides.

The legacy `data/memory/memory.sqlite` database is never opened, copied, or
migrated by the new default. If detected, JARVIS warns and explains how to
select it explicitly with `MEMORY_DATABASE_URL`. Back it up before changing
storage configuration.

SQLite memory is local and is not encrypted by the application. When an
external AI provider is selected, ordinary conversation requests and bounded
dialogue context are sent to that provider; relevant retrieved memory may be
included when memory is enabled. AI-assisted reasoning sends the objective
and capability allowlist, not persistent memory. Research summarization can
send supplied page text to the configured AI provider. See [SECURITY.md](SECURITY.md)
for data-flow details and limitations.

## JARVIS Prompt Architecture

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

## Conversational Dialogue

JARVIS keeps bounded short-term dialogue context separate from explicit persistent user memory. It supports contextual references, pending clarification and confirmation, explicit memory save/forget requests, and safe conversation status. See [docs/conversational_dialogue.md](docs/conversational_dialogue.md) for the architecture, configuration, and privacy behavior.

## Computer-Control Foundation

`app/computer` defines provider interfaces, an in-memory mock, an opt-in read-only Windows provider, and deterministic application launch/status/close capabilities routed through JARVIS Core and the shared TaskEngine/ToolRegistry/TaskExecutor. General mouse and keyboard input remain unsupported. See [docs/computer_control_architecture.md](docs/computer_control_architecture.md).

P6.2 lifecycle handling resolves delegated Windows launches against exact authorized executable paths and process-creation identities. Current top-level and hosted child windows are re-resolved for status and close; a replaced handle is accepted only when process creation is verified during JARVIS's launch and exactly one replacement window remains. Confirmed closure always revalidates the process and window. Requests use graceful `WM_CLOSE` only and never force-terminate or dismiss save prompts. Status checks recognize “open” and “Which applications are running?” requests; process discovery filters a bounded Windows process snapshot by executable name, then verifies each full path against the application allowlist, while hosted windows must correlate to that verified process. Set `COMPUTER_APPLICATION_DIAGNOSTICS_ENABLED=true` to opt in to sanitized application-resolution and lifecycle logs without raw window titles, executable paths, process IDs, or transcript text.

Run `python main.py --application-check calculator` for a read-only, standalone Windows application diagnostic. It resolves the configured application alias and reports sanitized process/window identity, class, ownership, visibility, minimized/foreground state, and package identity without printing titles or executable paths. It does not initialize JARVIS Core, invoke AI, launch applications, or close windows; it cannot authorize a close because it has no active-session launch record.

## Web Research Foundation

`app/research` contains validated search and page-retrieval providers, an opt-in Brave Search adapter, safe bounded HTML retrieval, optional source-grounded webpage summaries, opt-in multi-source comparative reports, and deterministic evidence/source evaluation. Summarization and synthesis use the existing `AIOrchestrator`, execute only through the shared `ToolRegistry`, `TaskEngine`, and `TaskExecutor`, and never receive tool-execution access. External model providers require explicit confirmation before page text is sent; the built-in mock engines make no model calls. Search, retrieval, summarization, and multi-source synthesis are independently disabled by default. PDFs, browser automation, autonomous crawling, external reputation checks, and numerical credibility scoring are not implemented. See [docs/research_architecture.md](docs/research_architecture.md).

Application launching is a separate capability from simulated mouse and keyboard actions. The default mock launch provider only reports that a launch would occur. On Windows, run `python -m app.config.cli applications setup` from the project directory to discover supported applications at known install locations and save their validated executable paths and aliases in the private per-user configuration. Setup preserves unrelated settings and existing custom allowlist entries. Real Windows launching requires the resulting explicit registry, `COMPUTER_APPLICATION_LAUNCH_PROVIDER=windows`, and `COMPUTER_APPLICATION_LAUNCH_ENABLED=true`; every real launch requires confirmation. Conversational input can select only an authorized ID by name or alias and cannot provide a path, arguments, or command. The default launch-verification budget is 10 seconds, configurable from 1–10 with `COMPUTER_APPLICATION_LAUNCH_TIMEOUT_SECONDS`; the TaskExecutor deadline includes an additional 2-second margin. Process/window correlation does not establish that an application is responsive.

Application lifecycle questions such as “Is Chrome running?”, “Show running applications,” and “Show me the applications you launched” use the same READ_ONLY TaskEngine/ToolRegistry/TaskExecutor path. JARVIS tracks at most 50 launches in process-local memory. Windows status checks use a bounded process snapshot to find candidate executable names, then verify the exact configured executable path and process-creation identity; hosted windows are correlated only through a verified application child process. This supports running applications with no visible window without trusting generic host processes. Status checks do not read window titles. Real inspection requires application launch or close to be enabled, `COMPUTER_WINDOWS_INSPECTION_ENABLED=true`, `COMPUTER_WINDOWS_VISIBLE_WINDOWS_ENABLED=true`, and application identity checks enabled. Each inspection has a two-second bound. Process/window observations do not prove that an application is responsive. See [docs/computer_control_architecture.md](docs/computer_control_architecture.md).

Closing is a separate, opt-in action. “Close Chrome,” “Close Notepad,” and “Close the application you just opened” can target only an application previously launched and tracked by this JARVIS process. The mock provider simulates closure. Real Windows requests require `COMPUTER_APPLICATION_CLOSE_ENABLED=true` plus the Windows inspection, identity, and visible-window opt-ins above; JARVIS asks for confirmation and warns about unsaved work. When an application has multiple eligible windows, it asks which numbered window to close. It posts only a graceful window-close message after revalidating the tracked PID, executable path, process creation identity, and direct or verified-child window ownership. If a HWND changes, only a uniquely attributable direct launch may use its sole replacement window; delegated launches fail closed unless the originally correlated handle remains. A submitted request is not proof the process exited; application save dialogs remain under the application's control. No process is force-terminated, restarted, or closed by the standalone diagnostic.

Secure browser navigation is also opt-in and separate from application launching. Configure authorized browser entries in `COMPUTER_APPLICATIONS`, then list their IDs in `COMPUTER_BROWSER_APPLICATION_IDS`; enable with `COMPUTER_BROWSER_NAVIGATION_ENABLED=true`. Requests such as “Open github.com,” “Open YouTube in Chrome,” and “Open the first search result” are resolved deterministically, with HTTPS-only public destinations and explicit confirmation for real navigation. The mock provider simulates navigation. A real Windows provider invokes only the configured browser executable with `shell=False` and the validated URL as one dedicated argument; JARVIS does not submit arbitrary arguments or execute browser automation. Submitting navigation is not verification that DNS, redirects, or the page loaded successfully.

Managed browser sessions are disabled by default. Enable `COMPUTER_MANAGED_BROWSER_SESSIONS_ENABLED=true` for isolated, JARVIS-owned mock sessions or the optional real Playwright provider. JARVIS tracks bounded session/tab identifiers, requested and observed URLs, titles, and load state; read-only status requests use `TaskEngine`/`TaskExecutor` and never access ordinary browser profiles or authenticated sessions. Creation and real-provider navigation retain confirmation. Session cleanup affects only JARVIS-owned sessions.

For real managed sessions, install `playwright` with `python -m pip install -r requirements.txt`, then install Chromium with `python -m playwright install chromium`. Set `COMPUTER_MANAGED_BROWSER_SESSIONS_PROVIDER=real` and enable managed sessions explicitly. Missing packages or browser binaries produce structured unavailable results. Automated tests mock browser operations and must not open a live browser.

Read-only managed-page inspection supports “Read this webpage,” “What is on this page?,” “Show me the links on this website,” “List the headings on this page,” and “Find the GitHub link on this page.” JARVIS extracts bounded visible text, headings, and validated HTTPS links only from JARVIS-owned sessions/tabs. Extracted text is not verified fact and is not sent to external AI providers or retained in persistent memory/dialogue. Scripts, styles, hidden elements, forms, passwords, and sensitive field values are excluded where Playwright DOM visibility APIs allow. Configure extraction with `COMPUTER_BROWSER_INSPECTION_MAX_TEXT_LENGTH`, `_MAX_HEADINGS`, `_MAX_LINKS`, and `_TIMEOUT_SECONDS`.

Managed tabs support controlled creation, switching, listing, refresh, back/forward, closing, and navigation of a specifically identified JARVIS-owned tab to a validated HTTPS destination. Form inspection describes visible labels, required/disabled states and constraints but excludes passwords, payment and authentication fields and never submits or fills values automatically. Bounded workflows can open a destination, inspect page content and report available links; workflow limits are configured with `COMPUTER_BROWSER_WORKFLOW_MAX_STEPS` and `COMPUTER_BROWSER_WORKFLOW_TIMEOUT_SECONDS`.

Tab operations are bound to their owned session/tab/page/provider state and real operations require explicit confirmation. Mock tab history supports bounded back/forward transitions and forward-history invalidation. Form drafts are process-local, conversation/form-scoped, expiring and manually presented; supported draft constraint validation includes required values, text lengths, numeric ranges, email, HTTPS URL, ISO dates and allowed options.

Managed-tab requests such as “Open a new tab,” “Switch to the second tab,” “Close the current tab,” “Refresh this page,” “Go back,” and “Go forward” route through JarvisCore and the existing TaskEngine/ToolRegistry/TaskExecutor. Real tab actions use operation-specific confirmation binding; live Playwright behavior requires separate manual validation.

Form assistance starts from “Help me fill out this form,” asks for field answers, and accepts subsequent `Field: value` answers through the active conversation. Draft show/update/clear requests use the actual TaskExecutor conversation identity. Private draft values are returned only for explicit draft preview/update operations and are not intended for persistent memory or routine logs.

Form assistance now begins with an authorized managed-form inspection and asks only for validated required fields; it does not use fabricated fallback fields. Drafts are bound to conversation, session, tab, page and form identity, and are invalidated after navigation/session/tab/source changes or expiry. Explicit terminal preview shows user values; voice preview provides only field counts and never repeats private values. JARVIS never fills or submits forms automatically.

Discovered links can be selected deterministically with “Open the second link,” “Follow the GitHub link,” “Open the documentation link,” or “Navigate to that link.” References expire, are bounded, and are invalidated when JARVIS-owned sessions close or their originating page changes. JARVIS navigates provider-level to the validated destination rather than clicking DOM elements; real navigation requires confirmation bound to destination/session/tab/page identity. Prompt or AI-generated text cannot create or activate a link reference.

Bounded browser workflows are planned deterministically by the existing task planner and executed one operation at a time through `PlanValidator`, `TaskEngine`, the shared `ToolRegistry`, and `TaskExecutor`. Examples include “Open GitHub and show me the available links,” “Open example.com and list its headings,” following a currently inspected documentation link and inspecting its destination, and switching to a named managed tab before inspection. “Open GitHub and Wikipedia in separate tabs and show me their page titles” uses one JARVIS-managed session, creates a second tab in that same browser context, navigates the specifically identified tab to Wikipedia, then inspects both tab identities. When there is one existing managed session, the workflow reuses it; multiple active sessions require clarification. Requests explicitly asking for “separate sessions” retain isolated-session behavior. Two-site title requests ask for both destinations when ambiguous. Each state-changing operation gets its own operation-specific confirmation; rejecting or cancelling stops dependent steps. “What are you doing?”, “Which step are you on?”, “Show the workflow progress,” and “Cancel this workflow” report or control the conversation-scoped workflow. “Dry run: …” validates the ordered plan without browser operations. Workflow step count and total deadline are bounded by `COMPUTER_BROWSER_WORKFLOW_MAX_STEPS` and `COMPUTER_BROWSER_WORKFLOW_TIMEOUT_SECONDS`. Page content remains untrusted data and cannot add steps or trigger tools.

Form-assistance workflow requests reuse the existing authorized inspection and manual-entry draft flow; forms are never automatically populated or submitted. Automated tests mock browser providers; real Playwright navigation, tab lifecycle, cancellation timing, and page extraction still require separate manual validation.

Search and page retrieval are both disabled by default; enable `RESEARCH_ENABLED=true` and `RESEARCH_FETCH_ENABLED=true` to opt in. Retrieval uses `RESEARCH_FETCH_PROVIDER=safe_http`, HTTPS by default, standard ports only, and `text/html` only; set `RESEARCH_FETCH_ALLOW_HTTP=true` only when cleartext HTTP is acceptable. Every resolved address must be public and the connection is pinned to the validated address. Redirects are rejected. Extracted text and metadata are untrusted webpage content, distinct from search-result snippets; JavaScript-rendered content and PDFs are not extracted.

Summarization additionally requires `RESEARCH_SUMMARIZATION_ENABLED=true`. Set conservative limits with `RESEARCH_SUMMARIZATION_MAX_INPUT_LENGTH`, `RESEARCH_SUMMARIZATION_MAX_OUTPUT_LENGTH`, and `RESEARCH_SUMMARIZATION_MAX_KEY_FINDINGS`. Page content is kept only in a bounded in-memory source cache for the active process, not in persistent memory or dialogue history. Summaries include verbatim evidence excerpts validated against the retrieved text, and are not independently verified.

Multi-source comparison additionally requires `RESEARCH_MULTI_SOURCE_ENABLED=true`. Requests must explicitly select at least two numbered results (up to `RESEARCH_MULTI_SOURCE_MAX_SOURCES`, default 3); only those sources are retrieved. Input and output are bounded by `RESEARCH_MULTI_SOURCE_MAX_INPUT_LENGTH` and `RESEARCH_MULTI_SOURCE_MAX_OUTPUT_LENGTH`. External model transmission requires explicit confirmation. Reports validate source references and verbatim excerpts against the retrieved pages, disclose partial retrieval and truncation, and are not independently verified; reported agreements are not established facts.

Use requests such as “Evaluate these research sources,” “Are these sources independent?” or “How well supported is this research report?” to assess validated search metadata and currently cached page/report evidence. Explicit numbered results are supported. Evaluation is deterministic, uses only the bounded in-process cache, and never retrieves pages or calls an AI/reputation provider. It reports missing publication dates as unknown, distinguishes excerpt attribution from factual correctness, flags exact/substantially similar retrieved text, and treats hostname diversity only as an indicator—not proof—of independence. Claims without currently matching cached excerpts are marked insufficiently supported. No numerical credibility scores or independent fact-checking are provided. Raw page text and generated reports are not added to persistent memory or dialogue history.

## Running Tests

```bash
python -m pytest -q
```

## Development Principles

- Keep modules independent.
- Use explicit permission boundaries.
- Add functionality incrementally.
- Prefer maintainability over cleverness.
- Document planned and partial features clearly.
- Never silently perform high-risk actions.
- Never bypass the permission and confirmation model.
