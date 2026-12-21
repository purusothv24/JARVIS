# JARVIS

**Windows personal assistant · v0.1.0 · Experimental**

Ask a question, check an application or start a research task from one conversation. JARVIS accepts text and optional voice input. A shared Python core routes requests to a model or a tool and checks permissions before taking action.

[Setup guide](GUIDE.md#environment-setup-windows-powershell) · [Architecture](docs/architecture.md) · [Privacy](SECURITY.md) · [Release notes](CHANGELOG.md)

## Try it in PowerShell

Open the extracted project folder in a terminal with Python 3.13 installed. Start with the built-in mock provider to check the terminal without a model download or API key.

```powershell
python .\main.py --provider mock
```

Type `Hello` and press Enter. Type `exit` to shut down. Mock replies are simulated. For real answers, configure [Ollama or Gemini](GUIDE.md#ai-provider-usage). On an existing installation, saved settings can enable other capabilities.

## What you can try

| Request | What happens | Setup |
| --- | --- | --- |
| “Explain how a CPU works.” | Routes a question to the selected model. | [AI providers](GUIDE.md#ai-provider-usage) |
| “Hey JARVIS” | Starts a voice conversation in wake mode. Wait for the acknowledgement before asking a question. | [Local speech and wake models](GUIDE.md#hands-free-wake-word) |
| “Is Calculator running?” | Checks the configured app and distinguishes a running process from a visible window. | [Windows controls](docs/computer_control_architecture.md) |
| “Open Notepad.” | Requests approval to launch a configured application. Close requests require verified window ownership. | [Application setup](GUIDE.md#computer-control-foundation) |

The optional browser tools can navigate, inspect pages and draft form entries. The [research module](docs/research_architecture.md) supports evidence-based summaries. Read [SECURITY.md](SECURITY.md) before enabling external providers or desktop access.

## How requests flow

```mermaid
flowchart TD
  A[Text or local speech] --> B[Core and intent resolution]
  B --> C[Conversation]
  B --> D[Task planner]
  C --> E[Configured model]
  D --> F[Permission checks]
  F --> G[Enabled tools]
  G --> H[Result]
  E --> H
  H --> I[Terminal or local speech]
```

## Test the project

From an activated development environment, run these commands.

```powershell
python -m pip install -r requirements-dev.txt -r requirements-vision.txt
python -m pytest -q
python -m compileall -q app tests main.py
```

See [voice diagnostics](docs/voice_architecture.md) for hardware checks. Automated tests use simulated devices and providers.

## Current limits

- Wake detection and transcription vary by speaker and microphone. The local diagnostics do not measure end-to-end conversation quality.
- Windows can delegate a launch or reuse a tab. JARVIS may report an app as running and still decline to close an unverified window.
- Voice, wake and browser assets require separate setup. Keep models, private settings and credentials outside the repository.
- The long-term goal is to complete multi-app tasks from a single instruction. General desktop control and automatic video editing remain future work.

## Release scope and Windows checks

This preview comes from a filtered source export. Nine original test files were excluded before review. The independent checks in `tests/test_release_boundaries.py` cover selected cases in those areas. They cannot establish parity with the original suite.

On a configured Windows machine, run these checks from the extracted project directory. Use the Python interpreter from the JARVIS environment.

```powershell
$Python = "$env:LOCALAPPDATA\JARVIS\venvs\prototype\Scripts\python.exe"
& $Python .\main.py --voice-check --voice-check-playback
& $Python .\main.py --wake-check
& $Python .\main.py --wake-word --voice-debug
```

1. Check the selected model, listen for missing words, and compare the three transcripts. Wake detection and subsequent transcription are separate steps.
2. Say “Hey JARVIS” once per prompt. Repeat the check and compare both detection counts. In standby, also try ordinary speech to check for accidental wakes. Avoid sharing debug transcripts.
3. After the acknowledgement, ask a question, then say “That's all.” Check that standby resumes. Quit with Q.
4. After application setup, start the text interface. Use a blank test window with no unsaved work. Ask to open an app, switch back to the terminal, check its status and request a close. Confirm only if prompted. Check the actual window. Repeat with an already open tab and verify that the existing window stays open.

## Roadmap

The next priorities are reliable first-attempt voice activation, shared Windows application controls and fewer interruptions for routine actions. Longer-term goals include screen-aware workflows across apps, directions to a saved destination, assisted form entry and editing media from a spoken brief. These are goals for future versions.
