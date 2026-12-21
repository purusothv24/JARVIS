from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping


class UserConfigurationError(ValueError):
    """Raised when the private user configuration is unsafe or invalid."""


PERSISTED_AI_SETTINGS = {
    "ai_operating_mode",
    "ai_provider",
    "ai_online_provider",
    "ai_offline_provider",
    "ai_local_fallback_enabled",
    "ai_timeout",
    "ai_online_timeout",
    "ai_offline_timeout",
    "gemini_model",
    "ollama_model",
    "ollama_base_url",
}
PERSISTED_VOICE_SETTINGS = {
    "voice_enabled",
    "voice_mode",
    "stt_provider",
    "stt_model",
    "stt_language",
    "stt_vocabulary_hint",
    "stt_beam_size",
    "stt_min_confidence",
    "stt_no_speech_threshold",
    "tts_provider",
    "tts_voice",
    "tts_rate",
    "tts_pitch",
    "tts_volume",
    "tts_fallback_enabled",
    "tts_fallback_provider",
    "tts_fallback_voice",
    "tts_language",
    "input_device",
    "output_device",
    "voice_sample_rate",
    "voice_channels",
    "voice_chunk_size",
    "voice_conversation_timeout",
    "voice_max_session_duration",
    "voice_max_utterance_seconds",
    "vad_enabled",
    "vad_silence_timeout",
    "vad_threshold",
    "vad_pre_roll_ms",
    "vad_min_speech_duration",
    "vad_neural_enabled",
    "vad_neural_threshold",
    "stt_timeout",
    "kokoro_model_path",
    "kokoro_voices_path",
    "wake_word",
    "wake_word_enabled",
    "wake_word_provider",
    "wake_word_model",
    "wake_word_asset_dir",
    "wake_word_threshold",
    "wake_word_timeout",
    "wake_word_cooldown",
}
PERSISTED_APPLICATION_SETTINGS = {
    "computer_application_launch_enabled",
    "computer_application_launch_provider",
    "computer_application_launch_timeout_seconds",
    "computer_application_close_enabled",
    "computer_application_diagnostics_enabled",
    "computer_applications",
    "computer_windows_inspection_enabled",
    "computer_windows_visible_windows_enabled",
    "computer_windows_window_titles_enabled",
}
PERSISTED_USER_SETTINGS = (
    PERSISTED_AI_SETTINGS | PERSISTED_VOICE_SETTINGS | PERSISTED_APPLICATION_SETTINGS
)

_SECRET_KEY_PARTS = ("api_key", "secret", "password", "token", "credential")
_SECRET_VALUE_PATTERNS = (
    re.compile(r"(?i)\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"(?i)\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"(?i)\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*"),
)


def default_user_config_path() -> Path:
    configured = os.environ.get("JARVIS_CONFIG_PATH", "").strip()
    if configured:
        path = Path(configured).expanduser()
        _ensure_outside_source_tree(path)
        return path
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        path = Path(local_app_data) / "JARVIS" / "config.json"
    elif os.name == "nt":
        path = Path.home() / "AppData" / "Local" / "JARVIS" / "config.json"
    else:
        xdg_config = os.environ.get("XDG_CONFIG_HOME", "").strip()
        root = Path(xdg_config).expanduser() if xdg_config else Path.home() / ".config"
        path = root / "JARVIS" / "config.json"
    _ensure_outside_source_tree(path)
    return path


def _ensure_outside_source_tree(path: Path) -> None:
    project_root = Path(__file__).resolve().parents[2]
    try:
        path.resolve().relative_to(project_root)
    except ValueError:
        return
    raise UserConfigurationError(
        "The JARVIS user configuration must be stored outside the project directory."
    )


class UserConfigStore:
    """Stores non-secret per-user settings outside the project directory."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else default_user_config_path()

    def load(self) -> dict[str, Any]:
        document = self._read_document()
        settings = document.get("settings", document)
        if not isinstance(settings, dict):
            raise UserConfigurationError(
                "The JARVIS user configuration must contain a settings object."
            )
        self._reject_secret_fields(document)
        return {
            key: value
            for key, value in settings.items()
            if key in PERSISTED_USER_SETTINGS
        }

    def update(self, values: Mapping[str, Any]) -> None:
        unexpected = set(values) - PERSISTED_USER_SETTINGS
        if unexpected:
            raise UserConfigurationError(
                "The requested user configuration contains unsupported settings."
            )
        document = self._read_document()
        self._reject_secret_fields(document)
        existing = document.get("settings")
        if existing is None:
            if any(key in document for key in PERSISTED_USER_SETTINGS):
                settings: dict[str, Any] = document
            else:
                settings = {}
                document["settings"] = settings
        elif isinstance(existing, dict):
            settings = existing
        else:
            raise UserConfigurationError(
                "The JARVIS user configuration must contain a settings object."
            )
        settings.update(values)
        self._write_document(document)

    def remove_settings(self, keys: set[str]) -> None:
        unexpected = keys - PERSISTED_USER_SETTINGS
        if unexpected:
            raise UserConfigurationError(
                "The requested user configuration contains unsupported settings."
            )
        document = self._read_document()
        self._reject_secret_fields(document)
        settings = document.get("settings", document)
        if not isinstance(settings, dict):
            raise UserConfigurationError(
                "The JARVIS user configuration must contain a settings object."
            )
        for key in keys:
            settings.pop(key, None)
        self._write_document(document)

    def _read_document(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        if self.path.is_symlink():
            raise UserConfigurationError(
                "The JARVIS user configuration cannot be a symbolic link."
            )
        try:
            document = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            raise UserConfigurationError(
                "The JARVIS user configuration could not be read as valid JSON."
            ) from None
        if not isinstance(document, dict):
            raise UserConfigurationError(
                "The JARVIS user configuration must be a JSON object."
            )
        self._reject_secret_fields(document)
        return document

    def _write_document(self, document: dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.is_symlink():
                raise UserConfigurationError(
                    "The JARVIS user configuration cannot be a symbolic link."
                )
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                newline="\n",
                dir=self.path.parent,
                prefix=self.path.name + ".",
                suffix=".tmp",
                delete=False,
            ) as output:
                temporary_path = Path(output.name)
                json.dump(document, output, indent=2, sort_keys=True)
                output.write("\n")
            os.replace(temporary_path, self.path)
        except UserConfigurationError:
            raise
        except OSError:
            if "temporary_path" in locals():
                temporary_path.unlink(missing_ok=True)
            raise UserConfigurationError(
                "The JARVIS user configuration could not be saved."
            ) from None

    @classmethod
    def _reject_secret_fields(cls, value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                normalized = "".join(
                    character
                    for character in str(key).casefold()
                    if character.isalnum()
                )
                if any(
                    "".join(character for character in part if character.isalnum())
                    in normalized
                    for part in _SECRET_KEY_PARTS
                ):
                    raise UserConfigurationError(
                        "A credential-like field was found in the user configuration. "
                        "Remove it and use the secure credential command."
                    )
                cls._reject_secret_fields(item)
        elif isinstance(value, list):
            for item in value:
                cls._reject_secret_fields(item)
        elif isinstance(value, str) and any(
            pattern.search(value) for pattern in _SECRET_VALUE_PATTERNS
        ):
            raise UserConfigurationError(
                "A credential-like value was found in the user configuration. "
                "Remove it and use the secure credential command."
            )
