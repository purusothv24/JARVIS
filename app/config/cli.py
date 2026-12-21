from __future__ import annotations

import argparse
import getpass
import os
import sys
from collections.abc import Callable
from typing import Any

from app.config.credentials import CredentialStoreError, WindowsCredentialStore
from app.config.user_config import (
    PERSISTED_VOICE_SETTINGS,
    PERSISTED_USER_SETTINGS,
    UserConfigStore,
    UserConfigurationError,
)
from app.computer.application_catalog import discover_windows_applications
from app.config.settings import Settings
from app.voice.local_providers import default_whisper_download_root

HYBRID_DEFAULTS: dict[str, Any] = {
    "ai_operating_mode": "hybrid",
    "ai_provider": "gemini",
    "ai_online_provider": "gemini",
    "ai_offline_provider": "ollama",
    "ai_local_fallback_enabled": True,
    "ai_timeout": 60.0,
    "ai_online_timeout": 15.0,
    "ai_offline_timeout": 60.0,
    "gemini_model": "gemini-3.1-flash-lite",
    "ollama_model": "qwen2.5:1.5b",
    "ollama_base_url": "http://127.0.0.1:11434",
}
VOICE_DEFAULTS: dict[str, Any] = {
    "voice_enabled": True,
    "voice_mode": "continuous-listening",
    "stt_provider": "faster-whisper",
    "stt_model": str(default_whisper_download_root("small.en")),
    "stt_language": "en",
    "stt_vocabulary_hint": "JARVIS",
    "stt_beam_size": 5,
    "stt_min_confidence": 0.15,
    "stt_no_speech_threshold": 0.6,
    "tts_provider": "kokoro",
    "tts_language": "en-us",
    "tts_voice": "af_heart",
    "tts_rate": 1.0,
    "tts_fallback_enabled": True,
    "tts_fallback_provider": "pyttsx3",
    "tts_fallback_voice": "default",
    "vad_enabled": True,
    "vad_silence_timeout": 0.7,
    "vad_threshold": 0.008,
    "vad_pre_roll_ms": 400,
    "vad_min_speech_duration": 0.25,
    "vad_neural_enabled": True,
    "vad_neural_threshold": 0.35,
    "stt_timeout": 30.0,
    "voice_max_utterance_seconds": 20.0,
    "voice_conversation_timeout": 30.0,
    "voice_sample_rate": 16000,
    "voice_channels": 1,
    "voice_chunk_size": 480,
}
WAKE_WORD_DEFAULTS: dict[str, Any] = {
    **VOICE_DEFAULTS,
    "voice_mode": "wake-word",
    "wake_word": "Hey JARVIS",
    "wake_word_enabled": True,
    "wake_word_provider": "openwakeword",
    "wake_word_model": "hey_jarvis",
    "wake_word_asset_dir": "",
    "wake_word_threshold": 0.5,
    "wake_word_timeout": 0.0,
    "wake_word_cooldown": 1.0,
}
WAKE_WORD_MIN_THRESHOLD = 0.25
WAKE_WORD_MAX_THRESHOLD = 0.9


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manage private JARVIS settings and credentials."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "setup-hybrid",
        help="Save the tested Gemini and local Ollama settings for this user.",
    )
    commands.add_parser("show", help="Show saved non-secret AI settings.")

    voice = commands.add_parser("voice", help="Configure optional local voice I/O.")
    voice.add_argument("action", choices=("setup", "status"))
    wake = commands.add_parser(
        "wake",
        help="Configure local wake-word activation.",
    )
    wake.add_argument("action", choices=("setup", "status"))
    wake.add_argument(
        "--threshold",
        type=float,
        help=(
            "Persist wake sensitivity from "
            f"{WAKE_WORD_MIN_THRESHOLD:.2f} to {WAKE_WORD_MAX_THRESHOLD:.1f}."
        ),
    )
    applications = commands.add_parser(
        "applications",
        help="Discover supported Windows apps and configure the local allowlist.",
    )
    applications.add_argument("action", choices=("setup", "status"))

    credential = commands.add_parser(
        "credential",
        help="Manage the Gemini key in Windows Credential Manager.",
    )
    credential.add_argument(
        "action",
        choices=("set", "replace", "remove", "status"),
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    config_store: UserConfigStore | None = None,
    credential_store: Any = None,
    prompt_secret: Callable[[str], str] = getpass.getpass,
    application_discoverer: Callable[[], list[dict[str, Any]]] | None = None,
    output: Callable[[str], Any] = print,
    error_output: Callable[[str], Any] | None = None,
) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = config_store if config_store is not None else UserConfigStore()
    emit_error = error_output or (lambda text: print(text, file=sys.stderr))

    try:
        if args.command == "setup-hybrid":
            config.update(HYBRID_DEFAULTS)
            output("Hybrid Gemini/Ollama settings saved for this Windows user.")
            output(
                "Set the Gemini credential separately with "
                "'python -m app.config.cli credential set'."
            )
            return 0
        if args.command == "voice" and args.action == "setup":
            config.update(VOICE_DEFAULTS)
            output(
                "Local Faster-Whisper small.en (CPU INT8, English, beam size 5) "
                "and Kokoro af_heart preferences saved. "
                "Voice capture still starts only with 'python main.py --voice'."
            )
            return 0
        if args.command == "voice" and args.action == "status":
            values = config.load()
            for key in sorted(PERSISTED_VOICE_SETTINGS):
                if key in values:
                    output(f"{key}={values[key]}")
            return 0
        if args.command == "wake" and args.action == "setup":
            threshold = args.threshold
            if threshold is not None and not (
                WAKE_WORD_MIN_THRESHOLD <= threshold <= WAKE_WORD_MAX_THRESHOLD
            ):
                raise ValueError(
                    "Wake threshold must be between "
                    f"{WAKE_WORD_MIN_THRESHOLD:.2f} and {WAKE_WORD_MAX_THRESHOLD:.1f}."
                )
            config.update(
                {
                    **WAKE_WORD_DEFAULTS,
                    **(
                        {"wake_word_threshold": threshold}
                        if threshold is not None
                        else {}
                    ),
                }
            )
            output(
                "Local Hey JARVIS wake-word settings saved with Faster-Whisper "
                "small.en (CPU INT8, English, beam size 5) and Kokoro af_heart. "
                "Model assets are not downloaded; wake-word startup requires "
                "the local OpenWakeWord package and model. "
                f"Wake threshold: {config.load()['wake_word_threshold']:.2f}."
            )
            return 0
        if args.command == "wake" and args.action == "status":
            values = config.load()
            for key in sorted(PERSISTED_VOICE_SETTINGS):
                if key.startswith("wake_word") or key in {
                    "voice_mode",
                    "stt_model",
                    "stt_provider",
                    "stt_beam_size",
                }:
                    if key in values:
                        output(f"{key}={values[key]}")
            return 0
        if args.command == "applications" and args.action == "setup":
            applications = (
                application_discoverer
                if application_discoverer is not None
                else discover_windows_applications
            )()
            if not applications:
                output(
                    "No supported Windows applications were found in trusted install locations. "
                    "No application settings were changed."
                )
                return 1
            existing = config.load().get("computer_applications", [])
            if not isinstance(existing, list) or any(
                not isinstance(entry, dict)
                or not isinstance(entry.get("application_id"), str)
                for entry in existing
            ):
                raise UserConfigurationError(
                    "The saved application allowlist is invalid; no settings were changed."
                )
            merged = {
                entry["application_id"].casefold(): entry
                for entry in existing
            }
            merged.update(
                {
                    item["application_id"].casefold(): item
                    for item in applications
                }
            )
            application_entries = list(merged.values())
            Settings(memory_enabled=False, computer_applications=application_entries)
            config.update(
                {
                    "computer_applications": application_entries,
                    "computer_application_launch_enabled": True,
                    "computer_application_launch_provider": "windows",
                    "computer_application_close_enabled": True,
                    "computer_windows_inspection_enabled": True,
                    "computer_windows_visible_windows_enabled": True,
                    "computer_windows_window_titles_enabled": False,
                }
            )
            output(
                "Supported applications found and saved to the private user configuration: "
                + ", ".join(item["display_name"] for item in applications)
                + ". Real launches require per-action confirmation; close requests are "
                "graceful and require confirmation."
            )
            return 0
        if args.command == "applications" and args.action == "status":
            values = config.load()
            entries = values.get("computer_applications", [])
            enabled = values.get("computer_application_launch_enabled", False)
            provider = values.get("computer_application_launch_provider", "mock")
            output(
                f"application_launch_enabled={enabled}; provider={provider}; "
                f"configured_count={len(entries) if isinstance(entries, list) else 0}"
            )
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, dict) and isinstance(entry.get("display_name"), str):
                        output(f"authorized_application={entry['display_name']}")
            return 0
        if args.command == "show":
            values = config.load()
            for key in sorted(PERSISTED_USER_SETTINGS):
                if key in values:
                    output(f"{key}={values[key]}")
            output("gemini_credential=available" if _credential_available(
                credential_store
            ) else "gemini_credential=not configured")
            return 0
        if args.command == "credential":
            return _manage_credential(
                args.action,
                credential_store=credential_store,
                prompt_secret=prompt_secret,
                output=output,
            )
        parser.error("Unsupported configuration command.")
    except (CredentialStoreError, UserConfigurationError, ValueError, OSError) as exc:
        emit_error(f"Error: {exc}")
        return 1
    return 2


def _manage_credential(
    action: str,
    *,
    credential_store: Any,
    prompt_secret: Callable[[str], str],
    output: Callable[[str], Any],
) -> int:
    store = (
        credential_store
        if credential_store is not None
        else WindowsCredentialStore()
    )
    if action == "status":
        if os.getenv("GEMINI_API_KEY"):
            output("Gemini credential is available from the process environment.")
        elif store.get():
            output("Gemini credential is available in Windows Credential Manager.")
        else:
            output("Gemini credential is not configured.")
        return 0
    if action == "remove":
        removed = store.delete()
        output(
            "Gemini credential removed from Windows Credential Manager."
            if removed
            else "No Gemini credential was stored."
        )
        return 0

    if action == "set" and store.get():
        raise CredentialStoreError(
            "A Gemini credential is already stored. Use 'replace' to change it."
        )
    if prompt_secret is getpass.getpass and (
        not sys.stdin.isatty() or not sys.stderr.isatty()
    ):
        raise CredentialStoreError(
            "Credential setup requires an interactive terminal for masked input."
        )
    secret = prompt_secret("Gemini API key (input is hidden): ")
    if not secret.strip():
        raise CredentialStoreError("A non-empty Gemini API key is required.")
    store.set(secret.strip())
    output("Gemini credential saved in Windows Credential Manager.")
    return 0


def _credential_available(credential_store: Any) -> bool:
    if os.getenv("GEMINI_API_KEY"):
        return True
    store = (
        credential_store
        if credential_store is not None
        else WindowsCredentialStore()
    )
    return bool(store.get())


if __name__ == "__main__":
    raise SystemExit(main())
