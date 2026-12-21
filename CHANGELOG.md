# Release notes

## v0.1.0 · Experimental Windows prototype

- Text and optional local voice input, wake detection, model routing and permission-aware tools.
- Local wake diagnostics report successful attempts and account for weak attempts, noise and dropped audio before suggesting a trial threshold.
- Windows application discovery uses Windows path rules. Packaged application paths are built from individual directory components.
- The default speech vocabulary hint is generic. Use `STT_VOCABULARY_HINT` to personalize it.
- The Windows Credential Manager adapter is included in Git. Runtime secrets and model files remain excluded.
- Tests make their simulated Windows platform explicit. The repository includes a Windows test workflow.

### Before a live demo

Use a clean profile and check mock startup. Verify the selected model and microphone with `python main.py --voice-check`. Run `python main.py --wake-check` twice and check false activations during ordinary speech. Save work before testing application closing. A status check alone cannot authorize closing a window.

### Pre-publication review

- Shared launch tracking checks for exited launchers, redirected executable paths and multiple competing processes. Read-only status can inspect an app even if launch ownership remains unresolved.
- Wake diagnostics reset detector state after a microphone queue overflow.
- Added offline tests for privacy routing, browser destinations, search and page parsing, audio cleanup, and delegated launches.
