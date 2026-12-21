from __future__ import annotations

import argparse
import os
import sys
import threading

from app.ai.exceptions import AIError
from app.config.settings import Settings
from app.core.jarvis import JarvisCore
from app.voice import VoiceController


def main() -> None:
    parser = argparse.ArgumentParser(description="JARVIS terminal interface")
    parser.add_argument("--provider", default=None, help="AI provider name, such as mock")
    parser.add_argument(
        "--mode",
        choices=("online", "offline", "hybrid"),
        help="AI operating mode override.",
    )
    parser.add_argument("--timeout", type=float, help="General AI timeout in seconds.")
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Start an explicit two-way local voice conversation.",
    )
    parser.add_argument(
        "--wake-word",
        action="store_true",
        help="Start hands-free local wake-word listening.",
    )
    parser.add_argument(
        "--voice-check",
        action="store_true",
        help="Record one local utterance and compare speech-recognition paths.",
    )
    parser.add_argument(
        "--voice-check-playback",
        action="store_true",
        help="Play the in-memory voice-check recording locally.",
    )
    parser.add_argument(
        "--wake-check",
        action="store_true",
        help="Measure local wake-word detection without starting JARVIS AI.",
    )
    parser.add_argument(
        "--voice-performance",
        action="store_true",
        help="Display privacy-safe voice latency measurements.",
    )
    parser.add_argument(
        "--voice-debug",
        action="store_true",
        help="Display sanitized local transcription and routing diagnostics.",
    )
    parser.add_argument(
        "--application-check",
        metavar="APPLICATION",
        help="Inspect one configured Windows application without starting JARVIS AI.",
    )
    parser.add_argument(
        "--online-timeout",
        type=float,
        help="Online AI timeout override in seconds.",
    )
    parser.add_argument(
        "--offline-timeout",
        type=float,
        help="Local AI timeout override in seconds.",
    )
    args = parser.parse_args()

    if args.voice and args.wake_word:
        parser.error("--voice and --wake-word are mutually exclusive.")
    if args.voice_check and (args.voice or args.wake_word):
        parser.error("--voice-check cannot be combined with --voice or --wake-word.")
    if args.wake_check and (args.voice or args.wake_word or args.voice_check):
        parser.error("--wake-check cannot be combined with voice session or voice-check modes.")
    if args.application_check is not None and not args.application_check.strip():
        parser.error("--application-check requires an application name or alias.")
    if args.application_check is not None and (
        args.voice
        or args.wake_word
        or args.voice_check
        or args.wake_check
        or args.voice_performance
        or args.voice_debug
    ):
        parser.error("--application-check must run as a standalone diagnostic.")
    if args.voice_check_playback and not args.voice_check:
        parser.error("--voice-check-playback requires --voice-check.")

    if args.wake_check:
        try:
            settings = Settings.from_env(
                cli_overrides={"voice_enabled": True, "wake_word_enabled": True},
                voice_diagnostics=True,
            )
        except (AIError, ValueError, RuntimeError) as exc:
            parser.exit(2, f"JARVIS configuration error: {exc}\n")
        from app.voice.diagnostics import run_wake_check

        raise SystemExit(run_wake_check(settings))

    if args.voice_check:
        try:
            settings = Settings.from_env(
                cli_overrides={"voice_enabled": True},
                voice_diagnostics=True,
            )
        except (AIError, ValueError, RuntimeError) as exc:
            parser.exit(2, f"JARVIS configuration error: {exc}\n")
        from app.voice.diagnostics import run_voice_check

        raise SystemExit(
            run_voice_check(settings, playback=args.voice_check_playback)
        )

    if args.application_check is not None:
        try:
            settings = Settings.from_env(voice_diagnostics=True)
        except (AIError, ValueError, RuntimeError) as exc:
            parser.exit(2, f"JARVIS configuration error: {exc}\n")
        from app.computer.diagnostics import run_application_check

        raise SystemExit(
            run_application_check(settings, args.application_check)
        )

    overrides = {}
    if args.provider:
        overrides["ai_provider"] = args.provider
        overrides["ai_online_provider"] = args.provider
        if args.mode is None:
            overrides["ai_operating_mode"] = (
                "offline" if args.provider.casefold() == "ollama" else "online"
            )
    if args.mode is not None:
        overrides["ai_operating_mode"] = args.mode
    if args.timeout is not None:
        overrides["ai_timeout"] = args.timeout
    if args.online_timeout is not None:
        overrides["ai_online_timeout"] = args.online_timeout
    if args.offline_timeout is not None:
        overrides["ai_offline_timeout"] = args.offline_timeout
    if args.voice:
        overrides["voice_enabled"] = True
        overrides["voice_mode"] = "continuous-listening"
    if args.wake_word:
        overrides["voice_enabled"] = True
        overrides["voice_mode"] = "wake-word"
        overrides["wake_word_enabled"] = True
    try:
        settings = Settings.from_env(cli_overrides=overrides)
        if args.wake_word and settings.wake_word_provider != "openwakeword":
            parser.exit(
                2,
                "JARVIS wake-word configuration error: run "
                "'python -m app.config.cli wake setup' first.\n",
            )
        app = JarvisCore(settings=settings)
        if args.provider:
            app.orchestrator.set_provider(args.provider)
    except (AIError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"JARVIS configuration error: {exc}\n")

    app.start()
    if args.voice or args.wake_word:
        if args.wake_word:
            print(
                "Wake-word controls: P pause and disable the microphone, "
                "R resume to standby, S stop playback, Q exit."
            )
        else:
            print(
                "Voice controls: P pause microphone, R resume when paused, "
                "S stop playback, Q exit. Spoken interruption is not active."
            )
        app.voice_controller.performance_diagnostics = args.voice_performance
        app.voice_controller.voice_debug = args.voice_debug
        app.voice_controller.status_callback = print
        stop_keyboard = threading.Event()
        keyboard_thread = _start_voice_keyboard_controls(
            app.voice_controller, stop_keyboard, wake_word=args.wake_word
        )
        try:
            if args.wake_word:
                state = app.start_wake_word()
                if getattr(state, "value", state) == "ERROR":
                    status = app.get_wake_word_status()
                    error = status.get("error") or {}
                    print(
                        "Wake-word startup failed: "
                        + str(error.get("message", "provider or microphone unavailable")),
                        file=sys.stderr,
                    )
            else:
                app.run_voice_conversation(interactive=True)
        except KeyboardInterrupt:
            if args.wake_word:
                app.stop_wake_word()
                print("\nWake-word session stopping.")
            else:
                app.stop_voice()
                print("\nVoice session stopping.")
        finally:
            stop_keyboard.set()
            if keyboard_thread is not None:
                keyboard_thread.join(timeout=0.5)
            app.shutdown()
        return
    print("JARVIS ready. Type 'exit' to shutdown.")

    try:
        while app.running:
            user_input = input("User: ")
            if user_input.strip().casefold() == "exit":
                break
            response = app.receive_input(user_input)
            print(f"JARVIS: {response}")
    except KeyboardInterrupt:
        print("\nJARVIS shutdown requested.")
    finally:
        app.shutdown()


def _start_voice_keyboard_controls(
    controller: VoiceController,
    stop_event: threading.Event,
    *,
    wake_word: bool = False,
) -> threading.Thread | None:
    if os.name != "nt" or not sys.stdin.isatty():
        return None

    import msvcrt

    def monitor() -> None:
        while not stop_event.wait(0.05):
            if not msvcrt.kbhit():
                continue
            key = msvcrt.getwch().casefold()
            if key == "p":
                controller.pause_listening()
            elif key == "r":
                controller.resume_listening()
            elif key == "s":
                controller.stop_playback()
            elif key in {"q", "\x03"}:
                if wake_word:
                    controller.stop_wake_word()
                else:
                    controller.cancel_active_session()
                return

    thread = threading.Thread(
        target=monitor,
        name="jarvis-voice-keyboard",
        daemon=True,
    )
    thread.start()
    return thread


if __name__ == "__main__":
    main()
