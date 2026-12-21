# JARVIS Voice Architecture

## Overview

The JARVIS voice subsystem is designed as a provider-independent speech layer that sits alongside the existing runtime rather than replacing it. It transports user audio into text and returns assistant audio output while preserving the same JARVIS core, conversation engine, task engine, security policies, and event system.

## Pipeline

1. Microphone capture and device selection
2. Voice activity detection
3. Speech recognition with provider abstraction
4. Transcript forwarding to the existing JARVIS runtime
5. Conversation, intent, or task processing through the current core path
6. Response generation by the existing runtime
7. Local text-to-speech with bounded phrase synthesis/playback queues
8. Return to listening according to the configured mode

`JarvisCore.run_voice_conversation(interactive=True)` is used by explicit `--voice` startup. It captures 30 ms frames by default, uses adaptive energy thresholds, a short pre-roll, and configurable trailing silence to delimit utterances, then sends each complete utterance through Faster-Whisper and the existing `JarvisCore.process_voice_input()` route. Explicit interactive mode continues after silence and is stopped by the user or a fatal device/provider failure. Programmatic non-interactive sessions retain their configured idle and maximum-duration bounds. A bounded utterance buffer and bounded capture queue cap memory use.

The microphone capture stream stays open during AI generation and playback, but its callback is gated and queued audio is discarded while JARVIS processes or speaks. This prevents feedback without reopening the audio device after each response. The Core task planner and confirmation path remain authoritative; streamed callbacks are only enabled for safe ordinary conversation with no tool calls, structured purpose, or private-data routing. Gemini uses its native Interactions event stream and Ollama uses its local NDJSON stream. If a provider fails before emitting text, the existing hybrid policy may fall back to Ollama; after any output is emitted, the partial response is not replayed through another provider.

Complete safe sentences are sent to a bounded producer/consumer pipeline. Kokoro synthesis runs locally while earlier audio is played in order. Markdown/credential/private-draft filtering is applied before synthesis. A provider failure never causes a partially spoken response to restart automatically.

Only one conversation loop may run per controller. Each session also serializes request processing and suppresses duplicate normalized transcripts for the remainder of that session. Call `JarvisCore.stop_voice()` or `VoiceController.cancel_active_session()` to cancel an active loop; the capture stream is stopped immediately and session cleanup transitions the session to `STOPPED`.

## State Model

The voice layer enforces a clear finite-state model:

- IDLE
- LISTENING
- PROCESSING
- SPEAKING
- PAUSED
- INTERRUPTED
- ERROR
- STOPPED

Transitions are validated explicitly so invalid flows raise a runtime error rather than silently continuing.

## Provider Independence

Speech recognition and text-to-speech are provider interfaces with registries selected by `STT_PROVIDER` and `TTS_PROVIDER`. A provider implements `SpeechRecognizer` or `TextToSpeechEngine` and is registered by its provider name. Unknown names resolve to unavailable-provider adapters so JARVIS still starts and reports the configuration error through provider status and structured operation errors. The bundled `mock` implementations make the entire path deterministic.

`FasterWhisperRecognizer` loads the explicitly configured cached CPU INT8 model lazily. The default path is a Hugging Face download root beneath `%LOCALAPPDATA%\JARVIS\models\whisper\small.en`; cache-only selection of `base`, `base.en`, or `small.en` is supported through `STT_MODEL`. The adapter resolves only that selected model's existing `models--Systran--faster-whisper-<model>/snapshots/<revision>` directory and never loads a hub model name or downloads missing assets. Microphone PCM16 is downmixed to mono where needed, converted to normalized float32, and resampled to 16 kHz when the device requires another native rate. Whisper's second VAD filter is disabled because JARVIS already segments speech; this avoids a second pass trimming quiet word beginnings/endings. `STT_VOCABULARY_HINT` is an optional recognition prompt, not a forced transcript; previous-text conditioning is disabled between independent utterances to reduce prompt carryover.

The optional Silero VAD uses the existing local `silero_vad.onnx` asset from
OpenWakeWord when available (the upstream VAD wrapper identifies the Silero
model under MIT terms). It loads lazily on the first active voice capture. If
the local model is unavailable, JARVIS reports the fallback and uses adaptive
energy detection; no VAD assets are fetched.

`KokoroOnnxSpeechEngine` lazily reuses one local Kokoro ONNX instance, defaults to `af_heart`/`en-us`/1.0, chunks long replies at sentence boundaries, cleans common Markdown, and plays samples through SoundDevice. It uses no external TTS service. Playback is serialized and cancellable. If configured and Kokoro fails, the controller can use local `pyttsx3`; this fallback does not expose portable pitch/device selection. Both TTS providers initialize only when used. Microphone capture/device discovery and Kokoro playback use the optional `sounddevice`/PortAudio layer.

### Installation

Install the optional adapter packages into the prototype environment. The
OpenWakeWord package can include pretrained assets, but JARVIS does not issue
any separate model-download requests:

```powershell
$Venv = Join-Path $env:LOCALAPPDATA 'JARVIS\venvs\prototype'
& "$Venv\Scripts\python.exe" -m pip install -r requirements-voice.txt
```

The installed Kokoro ONNX files are expected at:

```text
%LOCALAPPDATA%\JARVIS\models\kokoro\kokoro-v1.0.int8.onnx
%LOCALAPPDATA%\JARVIS\models\kokoro\voices-v1.0.bin
```

For Whisper, JARVIS discovers a cached snapshot from the configured model's download root:

```text
%LOCALAPPDATA%\JARVIS\models\whisper\small.en\models--Systran--faster-whisper-small.en\snapshots\<revision>
```

`base`, `base.en`, and `small.en` are selectable only when their snapshots
already exist. To explicitly download one later (this is never done by JARVIS),
use the optional Faster-Whisper package and a per-model cache directory:

```powershell
$Venv = Join-Path $env:LOCALAPPDATA 'JARVIS\venvs\prototype'
$ModelName = 'base.en' # or 'small.en'
$ModelRoot = Join-Path $env:LOCALAPPDATA "JARVIS\models\whisper\$ModelName"
$env:WHISPER_DOWNLOAD_ROOT = $ModelRoot
& "$Venv\Scripts\python.exe" -c "import os; from faster_whisper import WhisperModel; WhisperModel('$ModelName', device='cpu', compute_type='int8', download_root=os.environ['WHISPER_DOWNLOAD_ROOT'])"
$env:STT_MODEL = $ModelRoot
& "$Venv\Scripts\python.exe" .\main.py --voice
```

The voice setup command saves private preferences without overriding unrelated
settings. Normal text startup remains microphone-free:

```powershell
& "$Venv\Scripts\python.exe" -m app.config.cli voice setup
.\start-jarvis-voice.cmd
```

Equivalent direct invocation is `& "$Venv\Scripts\python.exe" .\main.py --voice`.
If the files or local audio devices are missing, the providers return
structured errors; JARVIS does not automatically download models. Explicit
`KOKORO_MODEL_PATH`, `KOKORO_VOICES_PATH`, and `STT_MODEL` overrides are
available. `JarvisCore.get_voice_provider_status()` reports dependency/model
and device status without loading model weights or initializing TTS.

## Configuration

Voice settings are loaded by the existing `Settings.from_env()` configuration path:

| Setting | Purpose | Default |
| --- | --- | --- |
| `VOICE_ENABLED` | Explicitly permit capture | `false` |
| `VOICE_MODE` | `push-to-talk`, `continuous-listening`, or `wake-word` | `continuous-listening` |
| `STT_PROVIDER` / `TTS_PROVIDER` | Registered provider names | `mock` |
| `STT_MODEL` | Local Whisper model directory or selected download/cache root | `%LOCALAPPDATA%\JARVIS\models\whisper\small.en` |
| `STT_LANGUAGE` | Whisper language code | `en` |
| `STT_VOCABULARY_HINT` | Optional decoding prompt, never a fixed transcript | `JARVIS` |
| `STT_BEAM_SIZE` | Whisper beam size (1–10); higher values trade speed for decoding search | `5` in saved wake setup |
| `STT_MIN_CONFIDENCE` | Reject local Whisper transcripts below this exponential log-probability score | `0.15` |
| `STT_NO_SPEECH_THRESHOLD` | Reject local Whisper segments marked at or above this no-speech probability | `0.6` |
| `KOKORO_MODEL_PATH` / `KOKORO_VOICES_PATH` | Local Kokoro ONNX model and voice assets | under `%LOCALAPPDATA%\JARVIS\models\kokoro` |
| `TTS_LANGUAGE` / `TTS_VOICE` / `TTS_RATE` | Kokoro language, voice, and speed | `en-us` / `af_heart` / `1.0` |
| `TTS_FALLBACK_ENABLED` / `TTS_FALLBACK_PROVIDER` | Allow local TTS fallback after Kokoro failure | `true` / `pyttsx3` |
| `WAKE_WORD_ENABLED` / `WAKE_WORD` | Enable detector and configure its phrase | `false` / `Hey JARVIS` |
| `VOICE_SAMPLE_RATE` / `VOICE_CHANNELS` / `VOICE_CHUNK_SIZE` | Microphone stream format; 480 samples is 30 ms at 16 kHz | `16000` / `1` / `480` |
| `INPUT_DEVICE` / `OUTPUT_DEVICE` | Device id or `default` | `default` |
| `STT_TIMEOUT` | Recognition time limit | `30.0` seconds |
| `VAD_SILENCE_TIMEOUT` | Trailing silence before completing an utterance | `0.7` seconds |
| `VAD_PRE_ROLL_MS` | Audio retained before speech onset | `400` ms |
| `VAD_MIN_SPEECH_DURATION` | Reject shorter detected speech | `0.25` seconds |
| `VAD_NEURAL_ENABLED` / `VAD_NEURAL_THRESHOLD` | Use local Silero ONNX VAD and speech threshold | `true` / `0.35` |
| `VOICE_CONVERSATION_TIMEOUT` | Inactivity limit for non-interactive sessions; explicit `--voice` ignores it | `30.0` seconds |
| `VOICE_MAX_SESSION_DURATION` | Maximum for non-interactive sessions; explicit `--voice` exits on user request or fatal failure | `300.0` seconds |
| `VOICE_MAX_UTTERANCE_SECONDS` | Maximum buffered utterance duration | `20.0` seconds |
| `VAD_ENABLED` / `VAD_SILENCE_TIMEOUT` / `VAD_THRESHOLD` | Local Silero VAD with adaptive energy fallback and trailing-silence limit | `true` / `0.7` seconds / `0.008` |

`mock`, `faster-whisper`, `kokoro`, and `pyttsx3` are local/offline providers.
Dependency installation may require internet; speech recognition and
synthesis do not require it after dependencies and models are present. A
recognized request can still go to Gemini under existing online/hybrid
routing. Voice transcripts are not logged or persisted by the voice layer,
but remain subject to active bounded dialogue-context rules.

### Streaming and performance diagnostics

Use optional switches while explicitly starting voice mode:

```powershell
& "$Venv\Scripts\python.exe" .\main.py --voice --voice-performance
# Transcript/routing diagnostics are local and opt-in:
& "$Venv\Scripts\python.exe" .\main.py --voice --voice-debug
```

Performance diagnostics report monotonic stage durations only (not transcripts, audio,
prompts, or generated text), including VAD end decision, transcription,
AI first token and total generation, first complete speakable phrase, first
TTS audio generation, playback API start, response completion, and return to
microphone readiness. A `cold`/`warm` label separates the first voice turn from
later turns. Playback API start is a software-side proxy; actual speaker
acoustic onset and end-to-end human-perceived latency require manual hardware
measurement. Timings are reset for every recognition attempt; empty attempts
are identified separately and do not inherit completed-turn measurements.
`--voice-debug` additionally displays the sanitized transcript, speech-start
and end detections, VAD provider and thresholds, captured speech duration,
effective Whisper model and beam size, microphone readiness after playback,
confidence indicators, rejection reason, termination detection, return to
standby, intent, provider/fallback, and response source in the local terminal. Sensitive
credentials and common PII patterns are redacted; diagnostic transcript text
is not persisted to logs. Timings are observations, not guaranteed performance
targets.

The Whisper and Kokoro models are reused, initialized/warmed only during
explicit voice startup, and are not loaded in ordinary text mode. Local Silero
VAD is used when its already-installed model is available; adaptive energy is
the fallback. Speech accepted by VAD is not subjected to a second fixed RMS
rejection gate, while the energy fallback adapts its threshold to the observed
noise floor. Speech-like background noise can still trigger recognition.

## Wake-word Architecture

Wake listening is a separate, explicit controller lifecycle:

`IDLE -> WAKE_LISTENING -> WAKE_DETECTED -> VOICE_CONVERSATION -> RETURN_TO_WAKE_LISTENING`

Pause from standby enters `PAUSED` and stops microphone capture; resume re-enters standby. Cancellation, configured standby timeout, device/provider errors, and application shutdown close the detector and audio stream. The default standby timeout is unlimited. On detection, `VoiceController` stops the wake detector and disables capture, acknowledges with “Yes, sir?”, then runs the existing conversation loop without requiring another wake phrase between turns. The microphone stream is reused across wake/conversation cycles; queued audio is cleared while capture is disabled for playback and processing. After 30 seconds of conversational inactivity (configurable), it returns to wake standby rather than terminating the application.

`WakeWordDetector` exposes audio and test-transcript detection, lifecycle control, cancellation, and structured provider status. The `mock` detector supports deterministic tests. `openwakeword` uses the installed package's local `hey_jarvis` ONNX model and feature assets when present, or explicitly configured local asset paths. JARVIS verifies that all required files already exist before constructing the model; it does not download assets. Audio is converted to 16 kHz mono PCM before detection, including when a device can only capture at its native rate, then buffered into 80 ms/1,280-sample frames. The default threshold is 0.50 and can be persisted with `wake setup --threshold 0.40` after measuring.

Save the wake-word and voice preferences once:

```powershell
$Venv = Join-Path $env:LOCALAPPDATA 'JARVIS\venvs\prototype'
& "$Venv\Scripts\python.exe" -m app.config.cli wake setup
```

This writes only JARVIS voice/wake settings into the private user configuration; unrelated settings and credentials are preserved. It selects the existing Faster-Whisper `small.en` cache (CPU INT8, English, beam size 5), Kokoro `af_heart` at speed 1.0, 700 ms trailing silence, 400 ms pre-roll, and the `hey_jarvis` model identifier. It does not download Whisper or OpenWakeWord assets. Launch with `python main.py --wake-word` or `start-jarvis-wake.cmd`. `--voice` remains the separate continuous conversation mode.

`python main.py --wake-check` runs a local background-noise period followed by five separate attempts. It reports peak model score, capture levels, dropped chunks, and detection latency when available. It keeps audio in memory only, does not call conversational AI, and never executes a recognized phrase.

Wake conversations recognize exact standalone stop/sleep phrases such as
“That’s all,” “That is all,” “That’s it,” “You can sleep now,” “Stop
listening,” “Goodbye JARVIS,” “Bye JARVIS,” and “Nothing else.” The command is
handled locally before dialogue routing, acknowledges “Standing by,” and
returns to the local wake detector. Similar words embedded in a longer
sentence do not end a conversation.

The installed OpenWakeWord package may provide the pretrained model under its own environment directory. If separately obtaining model assets, store them outside the repository, such as `%LOCALAPPDATA%\JARVIS\models\openwakeword`, and point `WAKE_WORD_MODEL` and `WAKE_WORD_ASSET_DIR` at those local files. Status reports unavailable if the selected model or `melspectrogram.onnx` / `embedding_model.onnx` is missing. The OpenWakeWord software is Apache-2.0 licensed; the upstream [`hey_jarvis` model description](https://github.com/dscripka/openWakeWord/blob/main/docs/models/hey_jarvis.md) does not state a separate pretrained-model license. Review terms for the exact asset before redistribution.

`JarvisCore.start_wake_word()` begins wake listening only when both voice and wake-word capture are enabled; `stop_wake_word()` cancels it. The CLI enables capture only for an explicit `--wake-word` invocation. `get_wake_word_status()` reports selected provider, package/model/microphone availability, configuration validity, enabled state, current lifecycle state, activation count, and structured errors. The Core methods delegate to VoiceController without depending on an implementation class. Standby performs local wake detection only: it does not call Whisper, conversational AI, or persistent memory.

Troubleshooting: `dependency_unavailable` means install `requirements-voice.txt`; `model_unavailable` means check that the local pretrained model and feature files are present; `microphone_unavailable` means check PortAudio, permissions, and `INPUT_DEVICE`; `configuration_valid=false` points to a missing phrase/model setting or an invalid threshold. Raise the threshold to reduce false activations. To disable wake listening, set `WAKE_WORD_ENABLED=false`; for all voice capture, also set `VOICE_ENABLED=false`.
| `WAKE_WORD_ENABLED` | Explicit opt-in to continuous wake listening | `false` |
| `WAKE_WORD` | Phrase associated with the selected detector/model | `Hey JARVIS` |
| `WAKE_WORD_PROVIDER` | `mock` or `openwakeword` | `mock` |
| `WAKE_WORD_MODEL` | Installed model identifier `hey_jarvis` or an existing local ONNX file | `hey_jarvis` |
| `WAKE_WORD_ASSET_DIR` | Directory containing local `melspectrogram.onnx` and `embedding_model.onnx` | empty |
| `WAKE_WORD_THRESHOLD` | Detection confidence threshold, from 0 to 1 | `0.5` |
| `WAKE_WORD_TIMEOUT` | Maximum wake-listening duration in seconds; `0` means no timeout | `0.0` |
| `WAKE_WORD_COOLDOWN` | Delay after activation before another wake can trigger | `1.0` seconds |
`mock`, `openwakeword`, `faster-whisper`, and `pyttsx3` are offline providers. Explicit package installation or operator-selected model acquisition may require internet; runtime processing does not. No cloud provider is included.

## Security Model

- microphone access is explicit and controlled
- voice capture defaults off and `start_voice()` rejects disabled configuration
- raw audio is processed transiently and never logged or saved by default
- Faster-Whisper and Kokoro/pyttsx3 are local; no raw audio is transmitted by these providers
- transcripts may remain in the active bounded in-memory dialogue context and eligible requests may be sent to Gemini according to existing AI routing and privacy policy
- TTS removes common Markdown and applies best-effort credential/private-draft filtering before local synthesis
- voice transcripts use the existing task planner, execution permissions, and confirmation flow; speech is not authenticated identity
- no hidden background recording occurs while the feature is disabled
- no second session can open the microphone while a conversation loop is active
- wake listening requires both voice and wake-word opt-ins
- audio frames are processed transiently and are not stored; wake events contain provider, timestamp, confidence, and activation id only
- standby keeps the microphone active for local wake detection, but does not transcribe or send audio to an AI provider
- wake-word detection is not identity authentication; voice commands do not bypass task permissions or confirmations

## Interruption Handling

Spoken barge-in is not implemented: the microphone is closed while JARVIS speaks.
Kokoro playback can be cancelled by the Windows **S** keyboard control or Core
API. In wake mode, **P** disables microphone processing and **R** resumes
standby; **Q** exits and Ctrl+C performs graceful cleanup. In continuous
`--voice` mode, **P** pauses and **R** resumes the active conversation. The
explicit `--voice` entry does not start wake-word detection.

## Testing Strategy

All automated voice tests use mocked recognizers, Kokoro models, playback,
microphone streams, and AI providers. They require no real microphone, speaker,
external API, or network access. Tests cover local model discovery, voice
selection, fallback, VAD and recording bounds, multi-turn Core routing,
hybrid provider selection, pause/resume/cancel, privacy filtering,
confirmation boundaries, and cleanup.
