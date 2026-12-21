from __future__ import annotations

import os
import re
import json
import sys
import ipaddress
from pathlib import PureWindowsPath
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from app.config.credentials import CredentialStoreError, WindowsCredentialStore
from app.config.user_config import (
    PERSISTED_USER_SETTINGS,
    UserConfigStore,
    UserConfigurationError,
)

BASE_DIR = Path(__file__).resolve().parents[2]
ENV_PATH = BASE_DIR / ".env"
MAX_RESEARCH_RESULT_COUNT = 50
MAX_RESEARCH_TIMEOUT_SECONDS = 120.0
MAX_RESEARCH_RESPONSE_SIZE_BYTES = 10 * 1024 * 1024
MAX_RESEARCH_FETCH_TIMEOUT_SECONDS = 30.0
MAX_RESEARCH_FETCH_BODY_BYTES = 10 * 1024 * 1024
MAX_RESEARCH_FETCH_TEXT_LENGTH = 100_000
MAX_RESEARCH_SUMMARY_INPUT_LENGTH = 100_000
MAX_RESEARCH_SUMMARY_OUTPUT_LENGTH = 10_000
MAX_RESEARCH_SUMMARY_FINDINGS = 10
MAX_RESEARCH_SYNTHESIS_SOURCES = 5
MAX_RESEARCH_SYNTHESIS_INPUT_LENGTH = 100_000
MAX_RESEARCH_SYNTHESIS_OUTPUT_LENGTH = 20_000


def _default_runtime_data_dir() -> str:
    configured = os.getenv("JARVIS_DATA_DIR", "").strip()
    if configured:
        return str(Path(configured).expanduser())
    if os.name == "nt":
        local_app_data = os.getenv("LOCALAPPDATA", "").strip()
        if local_app_data:
            return str(Path(local_app_data) / "JARVIS")
        return str(Path.home() / "AppData" / "Local" / "JARVIS")
    if sys.platform == "darwin":
        return str(Path.home() / "Library" / "Application Support" / "JARVIS")
    data_home = os.getenv("XDG_DATA_HOME", "").strip()
    return str(Path(data_home).expanduser() / "JARVIS") if data_home else str(
        Path.home() / ".local" / "share" / "JARVIS"
    )


def _default_voice_models_dir() -> Path:
    local_app_data = os.getenv("LOCALAPPDATA", "").strip()
    if local_app_data:
        return Path(local_app_data) / "JARVIS" / "models"
    return Path(_default_runtime_data_dir()) / "models"


def _default_whisper_download_root() -> Path:
    return _default_voice_models_dir() / "whisper" / "small.en"


def _default_kokoro_model_path() -> Path:
    return _default_voice_models_dir() / "kokoro" / "kokoro-v1.0.int8.onnx"


def _default_kokoro_voices_path() -> Path:
    return _default_voice_models_dir() / "kokoro" / "voices-v1.0.bin"


_USER_CONFIG_ENV_KEYS = {
    "AI_OPERATING_MODE",
    "AI_PROVIDER",
    "AI_ONLINE_PROVIDER",
    "AI_OFFLINE_PROVIDER",
    "AI_LOCAL_FALLBACK_ENABLED",
    "AI_TIMEOUT",
    "AI_ONLINE_TIMEOUT",
    "AI_OFFLINE_TIMEOUT",
    "GEMINI_MODEL",
    "OLLAMA_MODEL",
    "OLLAMA_BASE_URL",
    "VOICE_ENABLED",
    "VOICE_MODE",
    "STT_PROVIDER",
    "STT_MODEL",
    "STT_LANGUAGE",
    "STT_VOCABULARY_HINT",
    "STT_BEAM_SIZE",
    "STT_MIN_CONFIDENCE",
    "STT_NO_SPEECH_THRESHOLD",
    "TTS_PROVIDER",
    "TTS_VOICE",
    "TTS_RATE",
    "TTS_PITCH",
    "TTS_VOLUME",
    "TTS_FALLBACK_ENABLED",
    "TTS_FALLBACK_PROVIDER",
    "TTS_FALLBACK_VOICE",
    "TTS_LANGUAGE",
    "INPUT_DEVICE",
    "OUTPUT_DEVICE",
    "VOICE_SAMPLE_RATE",
    "VOICE_CHANNELS",
    "VOICE_CHUNK_SIZE",
    "VOICE_CONVERSATION_TIMEOUT",
    "VOICE_MAX_SESSION_DURATION",
    "VOICE_MAX_UTTERANCE_SECONDS",
    "VAD_ENABLED",
    "VAD_SILENCE_TIMEOUT",
    "VAD_THRESHOLD",
    "VAD_PRE_ROLL_MS",
    "VAD_MIN_SPEECH_DURATION",
    "VAD_NEURAL_ENABLED",
    "VAD_NEURAL_THRESHOLD",
    "STT_TIMEOUT",
    "KOKORO_MODEL_PATH",
    "KOKORO_VOICES_PATH",
    "WAKE_WORD",
    "WAKE_WORD_ENABLED",
    "WAKE_WORD_PROVIDER",
    "WAKE_WORD_MODEL",
    "WAKE_WORD_ASSET_DIR",
    "WAKE_WORD_THRESHOLD",
    "WAKE_WORD_TIMEOUT",
    "WAKE_WORD_COOLDOWN",
    "COMPUTER_APPLICATION_LAUNCH_ENABLED",
    "COMPUTER_APPLICATION_LAUNCH_PROVIDER",
    "COMPUTER_APPLICATION_LAUNCH_TIMEOUT_SECONDS",
    "COMPUTER_APPLICATION_CLOSE_ENABLED",
    "COMPUTER_APPLICATION_DIAGNOSTICS_ENABLED",
    "COMPUTER_APPLICATIONS",
    "COMPUTER_WINDOWS_INSPECTION_ENABLED",
    "COMPUTER_WINDOWS_VISIBLE_WINDOWS_ENABLED",
    "COMPUTER_WINDOWS_WINDOW_TITLES_ENABLED",
}


def _read_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}

    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        raise UserConfigurationError(
            "The project environment configuration could not be read."
        ) from None
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key in {
            "AI_API_KEY",
            "GEMINI_API_KEY",
            "JARVIS_CONFIG_PATH",
            "LOCALAPPDATA",
            "XDG_CONFIG_HOME",
        }:
            continue
        value = value.strip().strip('"').strip("'")
        if key in _USER_CONFIG_ENV_KEYS:
            values[key] = value
            continue
        os.environ.setdefault(key, value)
    return values


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _coerce_bool_strict(value: str, field_name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{field_name} must be a boolean value.")


def _setting_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return _coerce_bool_strict(value, field_name)
    raise ValueError(f"{field_name} must be a boolean value.")


def _optional_float(value: Any, field_name: str) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a number.")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field_name} must be a number.") from None


def _setting_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a number.")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field_name} must be a number.") from None


def _validate_personality_enum(value: str, valid_values: set[str], field_name: str) -> str:
    if value not in valid_values:
        raise ValueError(f"Invalid {field_name} value: {value!r}. Allowed values: {sorted(valid_values)}")
    return value


def _validate_personality_float(value: Any, field_name: str) -> float:
    numeric = float(value)
    if not 0.0 <= numeric <= 1.0:
        raise ValueError(f"{field_name} must be between 0.0 and 1.0.")
    return numeric


def _validate_loopback_http_url(value: str) -> None:
    if not isinstance(value, str):
        raise ValueError("OLLAMA_BASE_URL must be a loopback HTTP URL.")
    try:
        parsed = urlsplit(value.strip())
        host = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ValueError("OLLAMA_BASE_URL must be a valid loopback URL.") from exc
    if (
        parsed.scheme != "http"
        or host is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("OLLAMA_BASE_URL must use HTTP and a loopback host.")
    try:
        loopback = host.casefold() == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host.casefold() == "localhost"
    if not loopback or (port is not None and not 1 <= port <= 65535):
        raise ValueError("OLLAMA_BASE_URL must use a valid loopback address and port.")


@dataclass(slots=True)
class Settings:
    app_name: str = "JARVIS"
    environment: str = "development"
    log_level: str = "INFO"
    language: str = "en-US"
    wake_word: str = "Hey JARVIS"
    runtime_data_dir: str = field(default_factory=_default_runtime_data_dir)
    ai_provider: str = "mock"
    ai_model: str = "mock-model"
    ai_api_key: str = field(default="", repr=False)
    ai_base_url: str = ""
    ai_operating_mode: str = "online"
    ai_online_provider: str = ""
    ai_offline_provider: str = "ollama"
    gemini_api_key: str = field(default="", repr=False)
    gemini_model: str = ""
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = ""
    ai_local_fallback_enabled: bool = True
    ai_private_requests_local_only: bool = True
    ai_temperature: float = 0.2
    ai_max_tokens: int = 256
    ai_timeout: float = 10.0
    ai_online_timeout: float | None = None
    ai_offline_timeout: float = 60.0
    reasoning_engine_enabled: bool = True
    reasoning_mode: str = "deterministic"
    reasoning_ai_enabled: bool = False
    reasoning_max_subgoals: int = 8
    reasoning_max_dependency_depth: int = 4
    reasoning_max_input_length: int = 4000
    reasoning_timeout_seconds: float = 2.0
    reasoning_ai_timeout_seconds: float = 4.0
    reasoning_max_response_size_bytes: int = 16_384
    reasoning_fallback_to_deterministic: bool = True
    ai_retry_count: int = 2
    ai_retry_delay: float = 0.5
    jarvis_name: str = "JARVIS"
    jarvis_verbosity: str = "balanced"
    jarvis_formality: str = "professional"
    jarvis_humor: float = 0.1
    jarvis_proactivity: float = 0.3
    jarvis_technical_depth: float = 0.7
    allow_unsafe_tools: bool = False
    require_confirmation: bool = True
    default_permission: str = "READ_ONLY"
    android_device_id: str = ""
    android_host: str = ""
    android_port: int = 5555
    memory_path: str = ""
    memory_enabled: bool = True
    memory_database_url: str = ""
    memory_max_retrieval_results: int = 5
    memory_min_importance: str = "LOW"
    memory_min_confidence: str = "UNKNOWN"
    memory_retention_days: int = 365
    memory_semantic_search_enabled: bool = False
    memory_auto_consolidation_enabled: bool = True
    computer_text_max_length: int = 10000
    computer_control_enabled: bool = False
    computer_control_provider: str = "mock"
    computer_control_screenshot_enabled: bool = False
    computer_control_mouse_enabled: bool = False
    computer_control_typing_enabled: bool = False
    computer_control_max_scroll_amount: int = 10
    computer_control_allowed_applications: list[str] = field(default_factory=list)
    computer_application_launch_enabled: bool = False
    computer_application_launch_provider: str = "mock"
    computer_application_launch_timeout_seconds: float = 10.0
    computer_application_close_enabled: bool = False
    computer_application_diagnostics_enabled: bool = False
    computer_applications: list[dict[str, Any]] = field(default_factory=list)
    computer_browser_navigation_enabled: bool = False
    computer_browser_navigation_provider: str = "mock"
    computer_browser_application_ids: list[str] = field(default_factory=list)
    computer_managed_browser_sessions_enabled: bool = False
    computer_managed_browser_sessions_provider: str = "mock"
    computer_managed_browser_session_max_sessions: int = 5
    computer_managed_browser_session_timeout_seconds: float = 30.0
    computer_browser_inspection_max_text_length: int = 12_000
    computer_browser_inspection_max_headings: int = 50
    computer_browser_inspection_max_links: int = 50
    computer_browser_inspection_timeout_seconds: float = 10.0
    computer_browser_workflow_max_steps: int = 8
    computer_browser_workflow_timeout_seconds: float = 60.0
    computer_windows_inspection_enabled: bool = False
    computer_windows_window_titles_enabled: bool = False
    computer_windows_visible_windows_enabled: bool = False
    computer_windows_max_visible_windows: int = 10
    computer_windows_application_identity_enabled: bool = True
    computer_windows_executable_path_enabled: bool = False
    vision_enabled: bool = False
    vision_provider: str = "mock"
    vision_model: str = "gpt-4o-mini"
    vision_api_timeout_seconds: float = 30.0
    vision_max_image_size_bytes: int = 10 * 1024 * 1024
    vision_max_request_size_bytes: int = 15 * 1024 * 1024
    vision_max_instruction_length: int = 2000
    vision_max_response_tokens: int = 1200
    vision_max_response_size_bytes: int = 64 * 1024
    research_enabled: bool = False
    research_provider: str = "mock"
    research_max_search_results: int = 10
    research_timeout_seconds: float = 15.0
    research_max_response_size_bytes: int = 1024 * 1024
    brave_search_api_key: str = field(default="", repr=False)
    research_fetch_enabled: bool = False
    research_fetch_provider: str = "safe_http"
    research_fetch_timeout_seconds: float = 10.0
    research_fetch_max_response_size_bytes: int = 1024 * 1024
    research_fetch_max_text_length: int = 20_000
    research_fetch_allowed_content_types: tuple[str, ...] = ("text/html",)
    research_fetch_allow_http: bool = False
    research_summarization_enabled: bool = False
    research_summarization_max_input_length: int = 8_000
    research_summarization_max_output_length: int = 3_000
    research_summarization_max_key_findings: int = 5
    research_multi_source_enabled: bool = False
    research_multi_source_max_sources: int = 3
    research_multi_source_max_input_length: int = 24_000
    research_multi_source_max_output_length: int = 6_000
    log_dir: str = ""
    voice_enabled: bool = False
    voice_mode: str = "continuous-listening"
    stt_provider: str = "mock"
    stt_model: str = ""
    stt_language: str = "en"
    stt_vocabulary_hint: str = "JARVIS"
    stt_beam_size: int = 3
    stt_min_confidence: float = 0.15
    stt_no_speech_threshold: float = 0.6
    tts_provider: str = "mock"
    tts_fallback_enabled: bool = True
    tts_fallback_provider: str = "pyttsx3"
    tts_fallback_voice: str = "default"
    tts_language: str = "en-us"
    wake_word_enabled: bool = False
    wake_word_provider: str = "mock"
    wake_word_model: str = ""
    wake_word_asset_dir: str = ""
    wake_word_threshold: float = 0.5
    wake_word_timeout: float = 0.0
    wake_word_cooldown: float = 1.0
    vad_enabled: bool = True
    vad_silence_timeout: float = 0.7
    vad_threshold: float = 0.008
    vad_pre_roll_ms: int = 400
    vad_min_speech_duration: float = 0.25
    vad_neural_enabled: bool = True
    vad_neural_threshold: float = 0.35
    stt_timeout: float = 8.0
    tts_rate: float = 1.0
    tts_pitch: float = 1.0
    tts_volume: float = 0.8
    input_device: str = "default"
    output_device: str = "default"
    voice_sample_rate: int = 16000
    voice_channels: int = 1
    voice_chunk_size: int = 480
    tts_voice: str = "af_heart"
    kokoro_model_path: str = field(
        default_factory=lambda: str(_default_kokoro_model_path())
    )
    kokoro_voices_path: str = field(
        default_factory=lambda: str(_default_kokoro_voices_path())
    )
    voice_conversation_timeout: float = 30.0
    voice_max_session_duration: float = 300.0
    voice_max_utterance_seconds: float = 20.0
    conversation_context_max_turns: int = 12
    conversation_context_max_tokens: int = 2400
    conversation_summary_enabled: bool = True
    conversation_summary_threshold: int = 8
    conversation_entity_ttl: float = 900.0
    conversation_memory_retrieval_limit: int = 5

    def __post_init__(self) -> None:
        if not isinstance(self.runtime_data_dir, str) or not self.runtime_data_dir.strip():
            raise ValueError("JARVIS_DATA_DIR must be a non-empty path.")
        self.runtime_data_dir = str(Path(self.runtime_data_dir).expanduser())
        if (
            not isinstance(self.ai_provider, str)
            or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", self.ai_provider.strip().casefold())
        ):
            raise ValueError("AI_PROVIDER is not a supported provider name.")
        self.ai_provider = self.ai_provider.strip().casefold()
        if not isinstance(self.ai_operating_mode, str):
            raise ValueError("AI_OPERATING_MODE must be ONLINE, OFFLINE, or HYBRID.")
        self.ai_operating_mode = self.ai_operating_mode.strip().casefold()
        if self.ai_operating_mode not in {"online", "offline", "hybrid"}:
            raise ValueError("AI_OPERATING_MODE must be ONLINE, OFFLINE, or HYBRID.")
        if not self.ai_online_provider:
            self.ai_online_provider = self.ai_provider
        if not isinstance(self.ai_online_provider, str):
            raise ValueError("AI_ONLINE_PROVIDER is not a supported provider.")
        self.ai_online_provider = self.ai_online_provider.strip().casefold()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", self.ai_online_provider):
            raise ValueError("AI_ONLINE_PROVIDER is not a supported provider.")
        if not isinstance(self.ai_offline_provider, str):
            raise ValueError("AI_OFFLINE_PROVIDER must currently be ollama.")
        if not isinstance(self.gemini_model, str) or not isinstance(
            self.ollama_model, str
        ):
            raise ValueError("AI provider model settings must be text values.")
        self.ai_offline_provider = self.ai_offline_provider.strip().casefold()
        if self.ai_offline_provider != "ollama":
            raise ValueError("AI_OFFLINE_PROVIDER must currently be ollama.")
        _validate_loopback_http_url(self.ollama_base_url)
        if not isinstance(self.ai_local_fallback_enabled, bool):
            raise ValueError("AI_LOCAL_FALLBACK_ENABLED must be a boolean.")
        if not isinstance(self.ai_private_requests_local_only, bool):
            raise ValueError("AI_PRIVATE_REQUESTS_LOCAL_ONLY must be a boolean.")
        for value, name in (
            (self.ai_timeout, "AI_TIMEOUT"),
            (self.ai_online_timeout, "AI_ONLINE_TIMEOUT"),
            (self.ai_offline_timeout, "AI_OFFLINE_TIMEOUT"),
        ):
            if value is None and name == "AI_ONLINE_TIMEOUT":
                continue
            if value is None or (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0.05 <= value <= 300
            ):
                raise ValueError(f"{name} must be between 0.05 and 300 seconds.")
        if not self.memory_path:
            self.memory_path = str(Path(self.runtime_data_dir) / "memory")
        if not self.memory_database_url:
            database_path = (Path(self.memory_path) / "memory.sqlite").as_posix()
            self.memory_database_url = f"sqlite:///{database_path}"
        if not self.log_dir:
            self.log_dir = str(Path(self.runtime_data_dir) / "logs")
        if not isinstance(self.reasoning_engine_enabled, bool):
            raise ValueError("REASONING_ENGINE_ENABLED must be a boolean.")
        if (
            not isinstance(self.reasoning_mode, str)
            or self.reasoning_mode.strip().lower()
            not in {"deterministic", "ai-assisted", "hybrid"}
        ):
            raise ValueError(
                "REASONING_MODE must be deterministic, ai-assisted, or hybrid."
            )
        self.reasoning_mode = self.reasoning_mode.strip().lower()
        if not isinstance(self.reasoning_ai_enabled, bool):
            raise ValueError("REASONING_AI_ENABLED must be a boolean.")
        if (
            isinstance(self.reasoning_max_subgoals, bool)
            or not isinstance(self.reasoning_max_subgoals, int)
            or not 1 <= self.reasoning_max_subgoals <= 16
        ):
            raise ValueError("REASONING_MAX_SUBGOALS must be between 1 and 16.")
        if (
            isinstance(self.reasoning_max_dependency_depth, bool)
            or not isinstance(self.reasoning_max_dependency_depth, int)
            or not 1 <= self.reasoning_max_dependency_depth <= 8
        ):
            raise ValueError(
                "REASONING_MAX_DEPENDENCY_DEPTH must be between 1 and 8."
            )
        if (
            isinstance(self.reasoning_max_input_length, bool)
            or not isinstance(self.reasoning_max_input_length, int)
            or not 128 <= self.reasoning_max_input_length <= 20_000
        ):
            raise ValueError(
                "REASONING_MAX_INPUT_LENGTH must be between 128 and 20000."
            )
        if (
            isinstance(self.reasoning_timeout_seconds, bool)
            or not isinstance(self.reasoning_timeout_seconds, (int, float))
            or not 0.05 <= self.reasoning_timeout_seconds <= 10
        ):
            raise ValueError(
                "REASONING_TIMEOUT_SECONDS must be between 0.05 and 10."
            )
        if (
            isinstance(self.reasoning_ai_timeout_seconds, bool)
            or not isinstance(self.reasoning_ai_timeout_seconds, (int, float))
            or not 0.05 <= self.reasoning_ai_timeout_seconds <= 30
        ):
            raise ValueError(
                "REASONING_AI_TIMEOUT_SECONDS must be between 0.05 and 30."
            )
        if (
            isinstance(self.reasoning_max_response_size_bytes, bool)
            or not isinstance(self.reasoning_max_response_size_bytes, int)
            or not 1_024 <= self.reasoning_max_response_size_bytes <= 131_072
        ):
            raise ValueError(
                "REASONING_MAX_RESPONSE_SIZE_BYTES must be between 1024 and 131072."
            )
        if not isinstance(self.reasoning_fallback_to_deterministic, bool):
            raise ValueError(
                "REASONING_FALLBACK_TO_DETERMINISTIC must be a boolean."
            )
        if not isinstance(self.computer_application_launch_enabled, bool):
            raise ValueError("COMPUTER_APPLICATION_LAUNCH_ENABLED must be a boolean.")
        if (
            isinstance(self.computer_application_launch_timeout_seconds, bool)
            or not isinstance(self.computer_application_launch_timeout_seconds, (int, float))
            or not 1.0 <= self.computer_application_launch_timeout_seconds <= 10.0
        ):
            raise ValueError(
                "COMPUTER_APPLICATION_LAUNCH_TIMEOUT_SECONDS must be between 1 and 10 seconds."
            )
        if not isinstance(self.computer_application_close_enabled, bool):
            raise ValueError("COMPUTER_APPLICATION_CLOSE_ENABLED must be a boolean.")
        if not isinstance(self.computer_application_diagnostics_enabled, bool):
            raise ValueError("COMPUTER_APPLICATION_DIAGNOSTICS_ENABLED must be a boolean.")
        if (
            not isinstance(self.computer_application_launch_provider, str)
            or not re.fullmatch(
                r"[a-z0-9][a-z0-9_-]{0,63}",
                self.computer_application_launch_provider.strip().lower(),
            )
        ):
            raise ValueError("COMPUTER_APPLICATION_LAUNCH_PROVIDER must be a valid provider name.")
        self.computer_application_launch_provider = (
            self.computer_application_launch_provider.strip().lower()
        )
        if not isinstance(self.computer_applications, list) or len(self.computer_applications) > 50:
            raise ValueError("COMPUTER_APPLICATIONS must be a list of at most 50 entries.")
        required_application_fields = {
            "application_id",
            "display_name",
            "aliases",
            "executable_path",
            "enabled",
        }
        allowed_application_fields = required_application_fields | {
            "process_executable_paths"
        }
        configured_ids: set[str] = set()
        configured_aliases: set[str] = set()
        for application in self.computer_applications:
            if (
                not isinstance(application, dict)
                or frozenset(application)
                not in {
                    frozenset(required_application_fields),
                    frozenset(allowed_application_fields),
                }
                or not isinstance(application.get("aliases"), list)
                or not isinstance(application.get("enabled"), bool)
                or not isinstance(application.get("application_id"), str)
                or not re.fullmatch(
                    r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}",
                    application["application_id"],
                )
                or not isinstance(application.get("display_name"), str)
                or not isinstance(application.get("executable_path"), str)
                or (
                    "process_executable_paths" in application
                    and (
                        not isinstance(application["process_executable_paths"], list)
                        or len(application["process_executable_paths"]) > 10
                        or any(
                            not isinstance(process_path, str)
                            for process_path in application["process_executable_paths"]
                        )
                    )
                )
            ):
                raise ValueError("COMPUTER_APPLICATIONS contains an invalid entry.")
            application_id = application["application_id"].casefold()
            if application_id in configured_ids:
                raise ValueError("COMPUTER_APPLICATIONS contains duplicate application IDs.")
            configured_ids.add(application_id)
            path = PureWindowsPath(application["executable_path"])
            if (
                not path.is_absolute()
                or not path.drive
                or application["executable_path"].startswith("\\\\")
                or path.suffix.casefold() != ".exe"
                or any(part == ".." for part in path.parts)
                or any(
                    character in application["executable_path"]
                    for character in ('\x00', '"', "'", "*", "?")
                )
            ):
                raise ValueError(
                    "Configured application paths must be absolute local .exe paths."
                )
            aliases = [application["display_name"], *application["aliases"]]
            if len(aliases) > 21 or any(
                not isinstance(alias, str)
                or not alias.strip()
                or len(alias.strip()) > 80
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._+-]{0,79}", alias.strip())
                for alias in aliases
            ):
                raise ValueError("COMPUTER_APPLICATIONS contains invalid aliases.")
            for alias in aliases:
                key = " ".join(alias.casefold().split())
                if key in configured_aliases:
                    raise ValueError("COMPUTER_APPLICATIONS contains conflicting aliases.")
                configured_aliases.add(key)
            executable_paths = [
                application["executable_path"],
                *application.get("process_executable_paths", []),
            ]
            normalized_paths: set[str] = set()
            for executable_path in executable_paths:
                process_path = PureWindowsPath(executable_path)
                if (
                    not process_path.is_absolute()
                    or not process_path.drive
                    or executable_path.startswith("\\\\")
                    or process_path.suffix.casefold() != ".exe"
                    or any(part == ".." for part in process_path.parts)
                    or any(
                        character in executable_path
                        for character in ('\x00', '"', "'", "*", "?")
                    )
                    or executable_path.casefold() in normalized_paths
                ):
                    raise ValueError(
                        "COMPUTER_APPLICATIONS contains invalid process executable paths."
                    )
                normalized_paths.add(executable_path.casefold())
        if not isinstance(self.computer_browser_navigation_enabled, bool):
            raise ValueError("COMPUTER_BROWSER_NAVIGATION_ENABLED must be a boolean.")
        if (
            not isinstance(self.computer_browser_navigation_provider, str)
            or not re.fullmatch(
                r"[a-z0-9][a-z0-9_-]{0,63}",
                self.computer_browser_navigation_provider.strip().lower(),
            )
        ):
            raise ValueError(
                "COMPUTER_BROWSER_NAVIGATION_PROVIDER must be a valid provider name."
            )
        self.computer_browser_navigation_provider = (
            self.computer_browser_navigation_provider.strip().lower()
        )
        if (
            not isinstance(self.computer_browser_application_ids, list)
            or len(self.computer_browser_application_ids) > 20
            or any(
                not isinstance(application_id, str)
                or not re.fullmatch(
                    r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}",
                    application_id,
                )
                or application_id.casefold() not in configured_ids
                for application_id in self.computer_browser_application_ids
            )
            or len(
                {
                    application_id.casefold()
                    for application_id in self.computer_browser_application_ids
                    if isinstance(application_id, str)
                }
            )
            != len(self.computer_browser_application_ids)
        ):
            raise ValueError(
                "COMPUTER_BROWSER_APPLICATION_IDS must contain unique configured application IDs."
            )
        if not isinstance(self.computer_managed_browser_sessions_enabled, bool):
            raise ValueError("COMPUTER_MANAGED_BROWSER_SESSIONS_ENABLED must be a boolean.")
        if (
            not isinstance(self.computer_managed_browser_sessions_provider, str)
            or not re.fullmatch(
                r"[a-z0-9][a-z0-9_-]{0,63}",
                self.computer_managed_browser_sessions_provider.strip().lower(),
            )
        ):
            raise ValueError("COMPUTER_MANAGED_BROWSER_SESSIONS_PROVIDER is invalid.")
        self.computer_managed_browser_sessions_provider = (
            self.computer_managed_browser_sessions_provider.strip().lower()
        )
        if (
            isinstance(self.computer_managed_browser_session_max_sessions, bool)
            or not isinstance(self.computer_managed_browser_session_max_sessions, int)
            or not 1 <= self.computer_managed_browser_session_max_sessions <= 20
        ):
            raise ValueError("COMPUTER_MANAGED_BROWSER_SESSION_MAX_SESSIONS is invalid.")
        if (
            isinstance(self.computer_managed_browser_session_timeout_seconds, bool)
            or not isinstance(self.computer_managed_browser_session_timeout_seconds, (int, float))
            or not 0 < self.computer_managed_browser_session_timeout_seconds <= 300
        ):
            raise ValueError("COMPUTER_MANAGED_BROWSER_SESSION_TIMEOUT_SECONDS is invalid.")
        for value, name, maximum in (
            (self.computer_browser_inspection_max_text_length, "COMPUTER_BROWSER_INSPECTION_MAX_TEXT_LENGTH", 100_000),
            (self.computer_browser_inspection_max_headings, "COMPUTER_BROWSER_INSPECTION_MAX_HEADINGS", 500),
            (self.computer_browser_inspection_max_links, "COMPUTER_BROWSER_INSPECTION_MAX_LINKS", 500),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
                raise ValueError(f"{name} is invalid.")
        if (
            isinstance(self.computer_browser_inspection_timeout_seconds, bool)
            or not isinstance(self.computer_browser_inspection_timeout_seconds, (int, float))
            or not 0 < self.computer_browser_inspection_timeout_seconds <= 60
        ):
            raise ValueError("COMPUTER_BROWSER_INSPECTION_TIMEOUT_SECONDS is invalid.")
        if isinstance(self.computer_browser_workflow_max_steps, bool) or not isinstance(self.computer_browser_workflow_max_steps, int) or not 1 <= self.computer_browser_workflow_max_steps <= 20:
            raise ValueError("COMPUTER_BROWSER_WORKFLOW_MAX_STEPS is invalid.")
        if isinstance(self.computer_browser_workflow_timeout_seconds, bool) or not isinstance(self.computer_browser_workflow_timeout_seconds, (int, float)) or not 0 < self.computer_browser_workflow_timeout_seconds <= 300:
            raise ValueError("COMPUTER_BROWSER_WORKFLOW_TIMEOUT_SECONDS is invalid.")
        if not isinstance(self.research_enabled, bool):
            raise ValueError("RESEARCH_ENABLED must be a boolean.")
        if (
            not isinstance(self.research_provider, str)
            or not re.fullmatch(
                r"[a-z0-9][a-z0-9_-]{0,63}",
                self.research_provider.strip().lower(),
            )
        ):
            raise ValueError("RESEARCH_PROVIDER must be a valid provider name.")
        self.research_provider = self.research_provider.strip().lower()
        if (
            isinstance(self.research_max_search_results, bool)
            or not isinstance(self.research_max_search_results, int)
            or not 1
            <= self.research_max_search_results
            <= MAX_RESEARCH_RESULT_COUNT
        ):
            raise ValueError(
                f"RESEARCH_MAX_SEARCH_RESULTS must be between 1 and "
                f"{MAX_RESEARCH_RESULT_COUNT}."
            )
        if (
            isinstance(self.research_timeout_seconds, bool)
            or not isinstance(self.research_timeout_seconds, (int, float))
            or not 0 < self.research_timeout_seconds <= MAX_RESEARCH_TIMEOUT_SECONDS
        ):
            raise ValueError(
                f"RESEARCH_TIMEOUT_SECONDS must be greater than zero and at most "
                f"{MAX_RESEARCH_TIMEOUT_SECONDS}."
            )
        if (
            isinstance(self.research_max_response_size_bytes, bool)
            or not isinstance(self.research_max_response_size_bytes, int)
            or not 1
            <= self.research_max_response_size_bytes
            <= MAX_RESEARCH_RESPONSE_SIZE_BYTES
        ):
            raise ValueError(
                "RESEARCH_MAX_RESPONSE_SIZE_BYTES must be between 1 and "
                f"{MAX_RESEARCH_RESPONSE_SIZE_BYTES}."
            )
        if not isinstance(self.research_fetch_enabled, bool):
            raise ValueError("RESEARCH_FETCH_ENABLED must be a boolean.")
        if (
            not isinstance(self.research_fetch_provider, str)
            or not re.fullmatch(
                r"[a-z0-9][a-z0-9_-]{0,63}",
                self.research_fetch_provider.strip().lower(),
            )
        ):
            raise ValueError("RESEARCH_FETCH_PROVIDER must be a valid provider name.")
        self.research_fetch_provider = self.research_fetch_provider.strip().lower()
        if (
            isinstance(self.research_fetch_timeout_seconds, bool)
            or not isinstance(self.research_fetch_timeout_seconds, (int, float))
            or not 0 < self.research_fetch_timeout_seconds <= MAX_RESEARCH_FETCH_TIMEOUT_SECONDS
        ):
            raise ValueError(
                "RESEARCH_FETCH_TIMEOUT_SECONDS must be greater than zero and at "
                f"most {MAX_RESEARCH_FETCH_TIMEOUT_SECONDS}."
            )
        if (
            isinstance(self.research_fetch_max_response_size_bytes, bool)
            or not isinstance(self.research_fetch_max_response_size_bytes, int)
            or not 1
            <= self.research_fetch_max_response_size_bytes
            <= MAX_RESEARCH_FETCH_BODY_BYTES
        ):
            raise ValueError(
                "RESEARCH_FETCH_MAX_RESPONSE_SIZE_BYTES must be between 1 byte "
                f"and {MAX_RESEARCH_FETCH_BODY_BYTES}."
            )
        if (
            isinstance(self.research_fetch_max_text_length, bool)
            or not isinstance(self.research_fetch_max_text_length, int)
            or not 1
            <= self.research_fetch_max_text_length
            <= MAX_RESEARCH_FETCH_TEXT_LENGTH
        ):
            raise ValueError(
                "RESEARCH_FETCH_MAX_TEXT_LENGTH must be between 1 and "
                f"{MAX_RESEARCH_FETCH_TEXT_LENGTH}."
            )
        if not isinstance(self.research_fetch_allow_http, bool):
            raise ValueError("RESEARCH_FETCH_ALLOW_HTTP must be a boolean.")
        if (
            not isinstance(self.research_fetch_allowed_content_types, (tuple, list))
            or not self.research_fetch_allowed_content_types
            or any(
                not isinstance(content_type, str)
                or content_type.strip().lower() != "text/html"
                for content_type in self.research_fetch_allowed_content_types
            )
        ):
            raise ValueError(
                "RESEARCH_FETCH_ALLOWED_CONTENT_TYPES currently supports text/html only."
            )
        self.research_fetch_allowed_content_types = ("text/html",)
        if not isinstance(self.research_summarization_enabled, bool):
            raise ValueError("RESEARCH_SUMMARIZATION_ENABLED must be a boolean.")
        if (
            isinstance(self.research_summarization_max_input_length, bool)
            or not isinstance(self.research_summarization_max_input_length, int)
            or not 1
            <= self.research_summarization_max_input_length
            <= MAX_RESEARCH_SUMMARY_INPUT_LENGTH
        ):
            raise ValueError(
                "RESEARCH_SUMMARIZATION_MAX_INPUT_LENGTH must be between 1 and "
                f"{MAX_RESEARCH_SUMMARY_INPUT_LENGTH}."
            )
        if (
            isinstance(self.research_summarization_max_output_length, bool)
            or not isinstance(self.research_summarization_max_output_length, int)
            or not 1
            <= self.research_summarization_max_output_length
            <= MAX_RESEARCH_SUMMARY_OUTPUT_LENGTH
        ):
            raise ValueError(
                "RESEARCH_SUMMARIZATION_MAX_OUTPUT_LENGTH must be between 1 and "
                f"{MAX_RESEARCH_SUMMARY_OUTPUT_LENGTH}."
            )
        if (
            isinstance(self.research_summarization_max_key_findings, bool)
            or not isinstance(self.research_summarization_max_key_findings, int)
            or not 1
            <= self.research_summarization_max_key_findings
            <= MAX_RESEARCH_SUMMARY_FINDINGS
        ):
            raise ValueError(
                "RESEARCH_SUMMARIZATION_MAX_KEY_FINDINGS must be between 1 and "
                f"{MAX_RESEARCH_SUMMARY_FINDINGS}."
            )
        if not isinstance(self.research_multi_source_enabled, bool):
            raise ValueError("RESEARCH_MULTI_SOURCE_ENABLED must be a boolean.")
        if (
            isinstance(self.research_multi_source_max_sources, bool)
            or not isinstance(self.research_multi_source_max_sources, int)
            or not 2
            <= self.research_multi_source_max_sources
            <= MAX_RESEARCH_SYNTHESIS_SOURCES
        ):
            raise ValueError(
                "RESEARCH_MULTI_SOURCE_MAX_SOURCES must be between 2 and "
                f"{MAX_RESEARCH_SYNTHESIS_SOURCES}."
            )
        if (
            isinstance(self.research_multi_source_max_input_length, bool)
            or not isinstance(self.research_multi_source_max_input_length, int)
            or not 1
            <= self.research_multi_source_max_input_length
            <= MAX_RESEARCH_SYNTHESIS_INPUT_LENGTH
        ):
            raise ValueError(
                "RESEARCH_MULTI_SOURCE_MAX_INPUT_LENGTH must be between 1 and "
                f"{MAX_RESEARCH_SYNTHESIS_INPUT_LENGTH}."
            )
        if (
            isinstance(self.research_multi_source_max_output_length, bool)
            or not isinstance(self.research_multi_source_max_output_length, int)
            or not 1
            <= self.research_multi_source_max_output_length
            <= MAX_RESEARCH_SYNTHESIS_OUTPUT_LENGTH
        ):
            raise ValueError(
                "RESEARCH_MULTI_SOURCE_MAX_OUTPUT_LENGTH must be between 1 and "
                f"{MAX_RESEARCH_SYNTHESIS_OUTPUT_LENGTH}."
            )
        for value, name, maximum in (
            (self.vad_silence_timeout, "VAD_SILENCE_TIMEOUT", 10.0),
            (self.stt_timeout, "STT_TIMEOUT", 300.0),
            (self.voice_conversation_timeout, "VOICE_CONVERSATION_TIMEOUT", 3600.0),
            (self.voice_max_session_duration, "VOICE_MAX_SESSION_DURATION", 86_400.0),
            (self.voice_max_utterance_seconds, "VOICE_MAX_UTTERANCE_SECONDS", 120.0),
            (self.tts_rate, "TTS_RATE", 4.0),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value <= 0
                or value > maximum
            ):
                raise ValueError(f"{name} must be greater than 0 and no more than {maximum}.")
        if (
            isinstance(self.vad_threshold, bool)
            or not isinstance(self.vad_threshold, (int, float))
            or not 0.0 < self.vad_threshold <= 1.0
        ):
            raise ValueError("VAD_THRESHOLD must be between 0 and 1.")
        if (
            isinstance(self.vad_pre_roll_ms, bool)
            or not isinstance(self.vad_pre_roll_ms, int)
            or not 0 <= self.vad_pre_roll_ms <= 1000
        ):
            raise ValueError("VAD_PRE_ROLL_MS must be between 0 and 1000.")
        if (
            isinstance(self.vad_min_speech_duration, bool)
            or not isinstance(self.vad_min_speech_duration, (int, float))
            or not 0 <= self.vad_min_speech_duration <= 5.0
        ):
            raise ValueError("VAD_MIN_SPEECH_DURATION must be between 0 and 5 seconds.")
        if not isinstance(self.vad_neural_enabled, bool):
            raise ValueError("VAD_NEURAL_ENABLED must be a boolean.")
        if (
            isinstance(self.vad_neural_threshold, bool)
            or not isinstance(self.vad_neural_threshold, (int, float))
            or not 0.0 < self.vad_neural_threshold <= 1.0
        ):
            raise ValueError("VAD_NEURAL_THRESHOLD must be between 0 and 1.")
        if (
            isinstance(self.stt_beam_size, bool)
            or not isinstance(self.stt_beam_size, int)
            or not 1 <= self.stt_beam_size <= 10
        ):
            raise ValueError("STT_BEAM_SIZE must be between 1 and 10.")
        for value, name in (
            (self.stt_min_confidence, "STT_MIN_CONFIDENCE"),
            (self.stt_no_speech_threshold, "STT_NO_SPEECH_THRESHOLD"),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0.0 <= value <= 1.0
            ):
                raise ValueError(f"{name} must be between 0 and 1.")
        if (
            not isinstance(self.voice_enabled, bool)
            or not isinstance(self.vad_enabled, bool)
        ):
            raise ValueError("VOICE_ENABLED and VAD_ENABLED must be boolean values.")
        if not isinstance(self.tts_fallback_enabled, bool):
            raise ValueError("TTS_FALLBACK_ENABLED must be a boolean.")
        if self.tts_fallback_provider not in {"pyttsx3", "mock"}:
            raise ValueError("TTS_FALLBACK_PROVIDER must be pyttsx3 or mock.")
        if self.voice_sample_rate <= 0 or self.voice_channels != 1 or self.voice_chunk_size <= 0:
            raise ValueError("Voice capture requires a positive sample rate, mono audio, and positive chunk size.")

    @classmethod
    def from_env(
        cls,
        *,
        cli_overrides: dict[str, Any] | None = None,
        user_config_store: UserConfigStore | None = None,
        credential_store: Any = None,
        voice_diagnostics: bool = False,
    ) -> "Settings":
        if not isinstance(voice_diagnostics, bool):
            raise ValueError("voice_diagnostics must be a boolean.")
        process_environment = {
            key: value
            for key, value in os.environ.items()
            if not voice_diagnostics
            or not any(
                secret_part in key.casefold()
                for secret_part in (
                    "api_key",
                    "secret",
                    "password",
                    "token",
                    "credential",
                )
            )
        }
        env_file = _read_env_file(ENV_PATH)
        overrides = dict(cli_overrides or {})
        unknown_overrides = set(overrides) - PERSISTED_USER_SETTINGS
        if unknown_overrides:
            raise UserConfigurationError(
                "The command-line configuration contains unsupported settings."
            )
        persisted = (
            user_config_store if user_config_store is not None else UserConfigStore()
        ).load()

        def setting_value(
            name: str,
            environment_name: str,
            default: Any,
        ) -> Any:
            if name in overrides:
                return overrides[name]
            if environment_name in process_environment:
                return process_environment[environment_name]
            if name in persisted:
                return persisted[name]
            return env_file.get(environment_name, default)

        def voice_setting(name: str, environment_name: str, default: Any) -> Any:
            return setting_value(name, environment_name, default)

        def boolean_setting(name: str, environment_name: str, default: bool) -> bool:
            value = setting_value(name, environment_name, default)
            if isinstance(value, bool):
                return value
            return _coerce_bool_strict(str(value), environment_name)

        application_entries = setting_value(
            "computer_applications",
            "COMPUTER_APPLICATIONS",
            [],
        )
        if isinstance(application_entries, str):
            application_entries = json.loads(application_entries)

        ai_provider = (
            "mock"
            if voice_diagnostics
            else setting_value("ai_provider", "AI_PROVIDER", "mock")
        )
        if voice_diagnostics:
            ai_online_provider = "mock"
        elif "ai_online_provider" in overrides:
            ai_online_provider = overrides["ai_online_provider"]
        elif "AI_ONLINE_PROVIDER" in process_environment:
            ai_online_provider = process_environment["AI_ONLINE_PROVIDER"]
        elif "ai_provider" in overrides or "AI_PROVIDER" in process_environment:
            ai_online_provider = ai_provider
        elif "ai_online_provider" in persisted:
            ai_online_provider = persisted["ai_online_provider"]
        elif env_file.get("AI_ONLINE_PROVIDER"):
            ai_online_provider = env_file["AI_ONLINE_PROVIDER"]
        else:
            ai_online_provider = ai_provider
        ai_operating_mode = (
            "offline"
            if voice_diagnostics
            else setting_value(
                "ai_operating_mode",
                "AI_OPERATING_MODE",
                "online",
            )
        )
        gemini_api_key = (
            "" if voice_diagnostics else process_environment.get("GEMINI_API_KEY", "")
        )
        if not voice_diagnostics and (
            not gemini_api_key
            and str(ai_online_provider).strip().casefold() == "gemini"
            and str(ai_operating_mode).strip().casefold() != "offline"
        ):
            try:
                secret_store = (
                    credential_store
                    if credential_store is not None
                    else WindowsCredentialStore()
                )
                gemini_api_key = secret_store.get() or ""
            except CredentialStoreError:
                raise UserConfigurationError(
                    "Secure Gemini credential storage is unavailable. "
                    "Use GEMINI_API_KEY in the process environment or restore "
                    "Windows Credential Manager access."
                ) from None
        return cls(
            app_name=os.getenv("APP_NAME", "JARVIS"),
            environment=os.getenv("ENVIRONMENT", "development"),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            language=os.getenv("LANGUAGE", "en-US"),
            wake_word=voice_setting("wake_word", "WAKE_WORD", "Hey JARVIS"),
            runtime_data_dir=os.getenv("JARVIS_DATA_DIR", "") or _default_runtime_data_dir(),
            ai_provider=ai_provider,
            ai_model=(
                "mock-model"
                if voice_diagnostics
                else os.getenv("AI_MODEL", "mock-model")
            ),
            ai_api_key=(
                "" if voice_diagnostics else os.getenv("AI_API_KEY", "")
            ),
            ai_base_url="" if voice_diagnostics else os.getenv("AI_BASE_URL", ""),
            ai_operating_mode=ai_operating_mode,
            ai_online_provider=ai_online_provider,
            ai_offline_provider=(
                "ollama"
                if voice_diagnostics
                else setting_value(
                    "ai_offline_provider",
                    "AI_OFFLINE_PROVIDER",
                    "ollama",
                )
            ),
            gemini_api_key=gemini_api_key,
            gemini_model=(
                ""
                if voice_diagnostics
                else setting_value("gemini_model", "GEMINI_MODEL", "")
            ),
            ollama_base_url=(
                "http://127.0.0.1:11434"
                if voice_diagnostics
                else setting_value(
                    "ollama_base_url",
                    "OLLAMA_BASE_URL",
                    "http://127.0.0.1:11434",
                )
            ),
            ollama_model=(
                ""
                if voice_diagnostics
                else setting_value("ollama_model", "OLLAMA_MODEL", "")
            ),
            ai_local_fallback_enabled=_setting_bool(
                True
                if voice_diagnostics
                else setting_value(
                    "ai_local_fallback_enabled",
                    "AI_LOCAL_FALLBACK_ENABLED",
                    True,
                ),
                "AI_LOCAL_FALLBACK_ENABLED",
            ),
            ai_private_requests_local_only=_coerce_bool_strict(
                "true"
                if voice_diagnostics
                else os.getenv("AI_PRIVATE_REQUESTS_LOCAL_ONLY", "true"),
                "AI_PRIVATE_REQUESTS_LOCAL_ONLY",
            ),
            ai_temperature=(
                0.2 if voice_diagnostics else float(os.getenv("AI_TEMPERATURE", "0.2"))
            ),
            ai_max_tokens=(
                256 if voice_diagnostics else int(os.getenv("AI_MAX_TOKENS", "256"))
            ),
            ai_timeout=_setting_float(
                10.0
                if voice_diagnostics
                else setting_value("ai_timeout", "AI_TIMEOUT", 10.0),
                "AI_TIMEOUT",
            ),
            ai_online_timeout=_optional_float(
                None
                if voice_diagnostics
                else setting_value("ai_online_timeout", "AI_ONLINE_TIMEOUT", None),
                "AI_ONLINE_TIMEOUT",
            ),
            ai_offline_timeout=_setting_float(
                60.0
                if voice_diagnostics
                else setting_value("ai_offline_timeout", "AI_OFFLINE_TIMEOUT", 60.0),
                "AI_OFFLINE_TIMEOUT",
            ),
            reasoning_engine_enabled=_coerce_bool_strict(
                "true"
                if voice_diagnostics
                else os.getenv("REASONING_ENGINE_ENABLED", "true"),
                "REASONING_ENGINE_ENABLED",
            ),
            reasoning_mode=(
                "deterministic"
                if voice_diagnostics
                else os.getenv("REASONING_MODE", "deterministic")
            ),
            reasoning_ai_enabled=_coerce_bool_strict(
                "false"
                if voice_diagnostics
                else os.getenv("REASONING_AI_ENABLED", "false"),
                "REASONING_AI_ENABLED",
            ),
            reasoning_max_subgoals=int(
                "8"
                if voice_diagnostics
                else os.getenv("REASONING_MAX_SUBGOALS", "8")
            ),
            reasoning_max_dependency_depth=int(
                "4"
                if voice_diagnostics
                else os.getenv("REASONING_MAX_DEPENDENCY_DEPTH", "4")
            ),
            reasoning_max_input_length=int(
                "4000"
                if voice_diagnostics
                else os.getenv("REASONING_MAX_INPUT_LENGTH", "4000")
            ),
            reasoning_timeout_seconds=float(
                "2.0"
                if voice_diagnostics
                else os.getenv("REASONING_TIMEOUT_SECONDS", "2.0")
            ),
            reasoning_ai_timeout_seconds=float(
                "4.0"
                if voice_diagnostics
                else os.getenv("REASONING_AI_TIMEOUT_SECONDS", "4.0")
            ),
            reasoning_max_response_size_bytes=int(
                "16384"
                if voice_diagnostics
                else os.getenv("REASONING_MAX_RESPONSE_SIZE_BYTES", "16384")
            ),
            reasoning_fallback_to_deterministic=_coerce_bool_strict(
                "true"
                if voice_diagnostics
                else os.getenv("REASONING_FALLBACK_TO_DETERMINISTIC", "true"),
                "REASONING_FALLBACK_TO_DETERMINISTIC",
            ),
            ai_retry_count=(
                2 if voice_diagnostics else int(os.getenv("AI_RETRY_COUNT", "2"))
            ),
            ai_retry_delay=(
                0.5 if voice_diagnostics else float(os.getenv("AI_RETRY_DELAY", "0.5"))
            ),
            jarvis_name=os.getenv("JARVIS_NAME", "JARVIS"),
            jarvis_verbosity=_validate_personality_enum(os.getenv("JARVIS_VERBOSITY", "balanced"), {"concise", "balanced", "detailed"}, "JARVIS_VERBOSITY"),
            jarvis_formality=_validate_personality_enum(os.getenv("JARVIS_FORMALITY", "professional"), {"casual", "professional", "formal"}, "JARVIS_FORMALITY"),
            jarvis_humor=_validate_personality_float(os.getenv("JARVIS_HUMOR", "0.1"), "JARVIS_HUMOR"),
            jarvis_proactivity=_validate_personality_float(os.getenv("JARVIS_PROACTIVITY", "0.3"), "JARVIS_PROACTIVITY"),
            jarvis_technical_depth=_validate_personality_float(os.getenv("JARVIS_TECHNICAL_DEPTH", "0.7"), "JARVIS_TECHNICAL_DEPTH"),
            allow_unsafe_tools=_coerce_bool(os.getenv("ALLOW_UNSAFE_TOOLS", "false"), False),
            require_confirmation=_coerce_bool(os.getenv("REQUIRE_CONFIRMATION", "true"), True),
            default_permission=os.getenv("DEFAULT_PERMISSION", "READ_ONLY"),
            android_device_id=os.getenv("ANDROID_DEVICE_ID", ""),
            android_host=os.getenv("ANDROID_HOST", ""),
            android_port=int(os.getenv("ANDROID_PORT", "5555")),
            memory_path=os.getenv("MEMORY_PATH", ""),
            memory_enabled=_coerce_bool(os.getenv("MEMORY_ENABLED", "true"), True),
            memory_database_url=os.getenv("MEMORY_DATABASE_URL", ""),
            memory_max_retrieval_results=int(os.getenv("MEMORY_MAX_RETRIEVAL_RESULTS", "5")),
            memory_min_importance=os.getenv("MEMORY_MIN_IMPORTANCE", "LOW"),
            memory_min_confidence=os.getenv("MEMORY_MIN_CONFIDENCE", "UNKNOWN"),
            memory_retention_days=int(os.getenv("MEMORY_RETENTION_DAYS", "365")),
            memory_semantic_search_enabled=_coerce_bool(os.getenv("MEMORY_SEMANTIC_SEARCH_ENABLED", "false"), False),
            memory_auto_consolidation_enabled=_coerce_bool(os.getenv("MEMORY_AUTO_CONSOLIDATION_ENABLED", "true"), True),
            computer_text_max_length=int(os.getenv("COMPUTER_TEXT_MAX_LENGTH", "10000")),
            computer_control_enabled=_coerce_bool(os.getenv("COMPUTER_CONTROL_ENABLED", "false"), False),
            computer_control_provider=os.getenv("COMPUTER_CONTROL_PROVIDER", "mock"),
            computer_control_screenshot_enabled=_coerce_bool(
                os.getenv("COMPUTER_CONTROL_SCREENSHOT_ENABLED", "false"),
                False,
            ),
            computer_control_mouse_enabled=_coerce_bool(
                os.getenv("COMPUTER_CONTROL_MOUSE_ENABLED", "false"),
                False,
            ),
            computer_control_typing_enabled=_coerce_bool(
                os.getenv("COMPUTER_CONTROL_TYPING_ENABLED", "false"),
                False,
            ),
            computer_control_max_scroll_amount=int(os.getenv("COMPUTER_CONTROL_MAX_SCROLL_AMOUNT", "10")),
            computer_control_allowed_applications=[
                application.strip()
                for application in os.getenv("COMPUTER_CONTROL_ALLOWED_APPLICATIONS", "").split(",")
                if application.strip()
            ],
            computer_application_launch_enabled=_coerce_bool_strict(
                str(setting_value(
                    "computer_application_launch_enabled",
                    "COMPUTER_APPLICATION_LAUNCH_ENABLED",
                    False,
                )),
                "COMPUTER_APPLICATION_LAUNCH_ENABLED",
            ),
            computer_application_launch_provider=setting_value(
                "computer_application_launch_provider",
                "COMPUTER_APPLICATION_LAUNCH_PROVIDER",
                "mock",
            ),
            computer_application_launch_timeout_seconds=float(
                setting_value(
                    "computer_application_launch_timeout_seconds",
                    "COMPUTER_APPLICATION_LAUNCH_TIMEOUT_SECONDS",
                    10.0,
                )
            ),
            computer_application_close_enabled=boolean_setting(
                "computer_application_close_enabled",
                "COMPUTER_APPLICATION_CLOSE_ENABLED",
                False,
            ),
            computer_application_diagnostics_enabled=boolean_setting(
                "computer_application_diagnostics_enabled",
                "COMPUTER_APPLICATION_DIAGNOSTICS_ENABLED",
                False,
            ),
            computer_applications=application_entries,
            computer_browser_navigation_enabled=_coerce_bool_strict(
                os.getenv("COMPUTER_BROWSER_NAVIGATION_ENABLED", "false"),
                "COMPUTER_BROWSER_NAVIGATION_ENABLED",
            ),
            computer_browser_navigation_provider=os.getenv(
                "COMPUTER_BROWSER_NAVIGATION_PROVIDER",
                "mock",
            ),
            computer_browser_application_ids=json.loads(
                os.getenv("COMPUTER_BROWSER_APPLICATION_IDS", "[]")
            ),
            computer_managed_browser_sessions_enabled=_coerce_bool_strict(
                os.getenv("COMPUTER_MANAGED_BROWSER_SESSIONS_ENABLED", "false"),
                "COMPUTER_MANAGED_BROWSER_SESSIONS_ENABLED",
            ),
            computer_managed_browser_sessions_provider=os.getenv(
                "COMPUTER_MANAGED_BROWSER_SESSIONS_PROVIDER",
                "mock",
            ),
            computer_managed_browser_session_max_sessions=int(
                os.getenv("COMPUTER_MANAGED_BROWSER_SESSION_MAX_SESSIONS", "5")
            ),
            computer_managed_browser_session_timeout_seconds=float(
                os.getenv("COMPUTER_MANAGED_BROWSER_SESSION_TIMEOUT_SECONDS", "30")
            ),
            computer_browser_inspection_max_text_length=int(
                os.getenv("COMPUTER_BROWSER_INSPECTION_MAX_TEXT_LENGTH", "12000")
            ),
            computer_browser_inspection_max_headings=int(
                os.getenv("COMPUTER_BROWSER_INSPECTION_MAX_HEADINGS", "50")
            ),
            computer_browser_inspection_max_links=int(
                os.getenv("COMPUTER_BROWSER_INSPECTION_MAX_LINKS", "50")
            ),
            computer_browser_inspection_timeout_seconds=float(
                os.getenv("COMPUTER_BROWSER_INSPECTION_TIMEOUT_SECONDS", "10")
            ),
            computer_browser_workflow_max_steps=int(
                os.getenv("COMPUTER_BROWSER_WORKFLOW_MAX_STEPS", "8")
            ),
            computer_browser_workflow_timeout_seconds=float(
                os.getenv("COMPUTER_BROWSER_WORKFLOW_TIMEOUT_SECONDS", "60")
            ),
            computer_windows_inspection_enabled=_coerce_bool(
                setting_value(
                    "computer_windows_inspection_enabled",
                    "COMPUTER_WINDOWS_INSPECTION_ENABLED",
                    False,
                ),
                False,
            ),
            computer_windows_window_titles_enabled=_coerce_bool(
                setting_value(
                    "computer_windows_window_titles_enabled",
                    "COMPUTER_WINDOWS_WINDOW_TITLES_ENABLED",
                    False,
                ),
                False,
            ),
            computer_windows_visible_windows_enabled=_coerce_bool(
                setting_value(
                    "computer_windows_visible_windows_enabled",
                    "COMPUTER_WINDOWS_VISIBLE_WINDOWS_ENABLED",
                    False,
                ),
                False,
            ),
            computer_windows_max_visible_windows=int(
                os.getenv("COMPUTER_WINDOWS_MAX_VISIBLE_WINDOWS", "10")
            ),
            computer_windows_application_identity_enabled=_coerce_bool(
                os.getenv("COMPUTER_WINDOWS_APPLICATION_IDENTITY_ENABLED", "true"),
                True,
            ),
            computer_windows_executable_path_enabled=_coerce_bool(
                os.getenv("COMPUTER_WINDOWS_EXECUTABLE_PATH_ENABLED", "false"),
                False,
            ),
            vision_enabled=_coerce_bool(os.getenv("VISION_ENABLED", "false"), False),
            vision_provider=os.getenv("VISION_PROVIDER", "mock"),
            vision_model=os.getenv("VISION_MODEL", "gpt-4o-mini"),
            vision_api_timeout_seconds=float(
                os.getenv("VISION_API_TIMEOUT_SECONDS", "30.0")
            ),
            vision_max_image_size_bytes=int(
                os.getenv("VISION_MAX_IMAGE_SIZE_BYTES", str(10 * 1024 * 1024))
            ),
            vision_max_request_size_bytes=int(
                os.getenv(
                    "VISION_MAX_REQUEST_SIZE_BYTES",
                    str(15 * 1024 * 1024),
                )
            ),
            vision_max_instruction_length=int(
                os.getenv("VISION_MAX_INSTRUCTION_LENGTH", "2000")
            ),
            vision_max_response_tokens=int(
                os.getenv("VISION_MAX_RESPONSE_TOKENS", "1200")
            ),
            vision_max_response_size_bytes=int(
                os.getenv("VISION_MAX_RESPONSE_SIZE_BYTES", str(64 * 1024))
            ),
            research_enabled=_coerce_bool_strict(
                os.getenv("RESEARCH_ENABLED", "false"),
                "RESEARCH_ENABLED",
            ),
            research_provider=os.getenv("RESEARCH_PROVIDER", "mock"),
            research_max_search_results=int(
                os.getenv("RESEARCH_MAX_SEARCH_RESULTS", "10")
            ),
            research_timeout_seconds=float(
                os.getenv("RESEARCH_TIMEOUT_SECONDS", "15.0")
            ),
            research_max_response_size_bytes=int(
                os.getenv(
                    "RESEARCH_MAX_RESPONSE_SIZE_BYTES",
                    str(1024 * 1024),
                )
            ),
            brave_search_api_key=os.getenv("BRAVE_SEARCH_API_KEY", ""),
            research_fetch_enabled=_coerce_bool_strict(
                os.getenv("RESEARCH_FETCH_ENABLED", "false"),
                "RESEARCH_FETCH_ENABLED",
            ),
            research_fetch_provider=os.getenv(
                "RESEARCH_FETCH_PROVIDER",
                "safe_http",
            ),
            research_fetch_timeout_seconds=float(
                os.getenv("RESEARCH_FETCH_TIMEOUT_SECONDS", "10.0")
            ),
            research_fetch_max_response_size_bytes=int(
                os.getenv(
                    "RESEARCH_FETCH_MAX_RESPONSE_SIZE_BYTES",
                    str(1024 * 1024),
                )
            ),
            research_fetch_max_text_length=int(
                os.getenv("RESEARCH_FETCH_MAX_TEXT_LENGTH", "20000")
            ),
            research_fetch_allowed_content_types=tuple(
                content_type.strip().lower()
                for content_type in os.getenv(
                    "RESEARCH_FETCH_ALLOWED_CONTENT_TYPES",
                    "text/html",
                ).split(",")
                if content_type.strip()
            ),
            research_fetch_allow_http=_coerce_bool_strict(
                os.getenv("RESEARCH_FETCH_ALLOW_HTTP", "false"),
                "RESEARCH_FETCH_ALLOW_HTTP",
            ),
            research_summarization_enabled=_coerce_bool_strict(
                os.getenv("RESEARCH_SUMMARIZATION_ENABLED", "false"),
                "RESEARCH_SUMMARIZATION_ENABLED",
            ),
            research_summarization_max_input_length=int(
                os.getenv("RESEARCH_SUMMARIZATION_MAX_INPUT_LENGTH", "8000")
            ),
            research_summarization_max_output_length=int(
                os.getenv("RESEARCH_SUMMARIZATION_MAX_OUTPUT_LENGTH", "3000")
            ),
            research_summarization_max_key_findings=int(
                os.getenv("RESEARCH_SUMMARIZATION_MAX_KEY_FINDINGS", "5")
            ),
            research_multi_source_enabled=_coerce_bool_strict(
                os.getenv("RESEARCH_MULTI_SOURCE_ENABLED", "false"),
                "RESEARCH_MULTI_SOURCE_ENABLED",
            ),
            research_multi_source_max_sources=int(
                os.getenv("RESEARCH_MULTI_SOURCE_MAX_SOURCES", "3")
            ),
            research_multi_source_max_input_length=int(
                os.getenv("RESEARCH_MULTI_SOURCE_MAX_INPUT_LENGTH", "24000")
            ),
            research_multi_source_max_output_length=int(
                os.getenv("RESEARCH_MULTI_SOURCE_MAX_OUTPUT_LENGTH", "6000")
            ),
            log_dir=os.getenv("LOG_DIR", ""),
            voice_enabled=_coerce_bool(
                voice_setting("voice_enabled", "VOICE_ENABLED", "false"), False
            ),
            voice_mode=voice_setting(
                "voice_mode", "VOICE_MODE", "continuous-listening"
            ),
            stt_provider=voice_setting("stt_provider", "STT_PROVIDER", "mock"),
            stt_model=(
                voice_setting(
                    "stt_model",
                    "STT_MODEL",
                    str(_default_whisper_download_root()),
                )
                or str(_default_whisper_download_root())
            ),
            stt_language=voice_setting("stt_language", "STT_LANGUAGE", "en"),
            stt_vocabulary_hint=voice_setting(
                "stt_vocabulary_hint",
                "STT_VOCABULARY_HINT",
                "JARVIS",
            ),
            stt_beam_size=int(
                voice_setting("stt_beam_size", "STT_BEAM_SIZE", "3")
            ),
            stt_min_confidence=float(
                voice_setting("stt_min_confidence", "STT_MIN_CONFIDENCE", "0.15")
            ),
            stt_no_speech_threshold=float(
                voice_setting(
                    "stt_no_speech_threshold",
                    "STT_NO_SPEECH_THRESHOLD",
                    "0.6",
                )
            ),
            tts_provider=voice_setting("tts_provider", "TTS_PROVIDER", "mock"),
            tts_fallback_enabled=_coerce_bool(
                voice_setting("tts_fallback_enabled", "TTS_FALLBACK_ENABLED", "true"),
                True,
            ),
            tts_fallback_provider=voice_setting(
                "tts_fallback_provider", "TTS_FALLBACK_PROVIDER", "pyttsx3"
            ),
            tts_fallback_voice=voice_setting(
                "tts_fallback_voice", "TTS_FALLBACK_VOICE", "default"
            ),
            tts_language=voice_setting("tts_language", "TTS_LANGUAGE", "en-us"),
            wake_word_enabled=_coerce_bool(
                voice_setting("wake_word_enabled", "WAKE_WORD_ENABLED", "false"),
                False,
            ),
            wake_word_provider=voice_setting(
                "wake_word_provider", "WAKE_WORD_PROVIDER", "mock"
            ),
            wake_word_model=voice_setting(
                "wake_word_model", "WAKE_WORD_MODEL", "hey_jarvis"
            ),
            wake_word_asset_dir=voice_setting(
                "wake_word_asset_dir", "WAKE_WORD_ASSET_DIR", ""
            ),
            wake_word_threshold=float(
                voice_setting("wake_word_threshold", "WAKE_WORD_THRESHOLD", "0.5")
            ),
            wake_word_timeout=float(
                voice_setting("wake_word_timeout", "WAKE_WORD_TIMEOUT", "0.0")
            ),
            wake_word_cooldown=float(
                voice_setting("wake_word_cooldown", "WAKE_WORD_COOLDOWN", "1.0")
            ),
            vad_enabled=_coerce_bool(
                voice_setting("vad_enabled", "VAD_ENABLED", "true"), True
            ),
            vad_silence_timeout=float(
                voice_setting("vad_silence_timeout", "VAD_SILENCE_TIMEOUT", "0.7")
            ),
            vad_threshold=float(
                voice_setting("vad_threshold", "VAD_THRESHOLD", "0.02")
            ),
            vad_pre_roll_ms=int(
                voice_setting("vad_pre_roll_ms", "VAD_PRE_ROLL_MS", "400")
            ),
            vad_min_speech_duration=float(
                voice_setting(
                    "vad_min_speech_duration",
                    "VAD_MIN_SPEECH_DURATION",
                    "0.25",
                )
            ),
            vad_neural_enabled=_coerce_bool(
                voice_setting("vad_neural_enabled", "VAD_NEURAL_ENABLED", "true"),
                True,
            ),
            vad_neural_threshold=float(
                voice_setting(
                    "vad_neural_threshold",
                    "VAD_NEURAL_THRESHOLD",
                    "0.5",
                )
            ),
            stt_timeout=float(voice_setting("stt_timeout", "STT_TIMEOUT", "30.0")),
            tts_rate=float(voice_setting("tts_rate", "TTS_RATE", "1.0")),
            tts_pitch=float(voice_setting("tts_pitch", "TTS_PITCH", "1.0")),
            tts_volume=float(voice_setting("tts_volume", "TTS_VOLUME", "0.8")),
            input_device=voice_setting("input_device", "INPUT_DEVICE", "default"),
            output_device=voice_setting("output_device", "OUTPUT_DEVICE", "default"),
            voice_sample_rate=int(
                voice_setting("voice_sample_rate", "VOICE_SAMPLE_RATE", "16000")
            ),
            voice_channels=int(voice_setting("voice_channels", "VOICE_CHANNELS", "1")),
            voice_chunk_size=int(
                voice_setting("voice_chunk_size", "VOICE_CHUNK_SIZE", "480")
            ),
            tts_voice=voice_setting("tts_voice", "TTS_VOICE", "af_heart"),
            kokoro_model_path=(
                voice_setting(
                    "kokoro_model_path",
                    "KOKORO_MODEL_PATH",
                    str(_default_kokoro_model_path()),
                )
                or str(_default_kokoro_model_path())
            ),
            kokoro_voices_path=(
                voice_setting(
                    "kokoro_voices_path",
                    "KOKORO_VOICES_PATH",
                    str(_default_kokoro_voices_path()),
                )
                or str(_default_kokoro_voices_path())
            ),
            voice_conversation_timeout=float(
                voice_setting(
                    "voice_conversation_timeout",
                    "VOICE_CONVERSATION_TIMEOUT",
                    "30.0",
                )
            ),
            voice_max_session_duration=float(
                voice_setting(
                    "voice_max_session_duration",
                    "VOICE_MAX_SESSION_DURATION",
                    "300.0",
                )
            ),
            voice_max_utterance_seconds=float(
                voice_setting(
                    "voice_max_utterance_seconds",
                    "VOICE_MAX_UTTERANCE_SECONDS",
                    "20.0",
                )
            ),
            conversation_context_max_turns=int(os.getenv("CONVERSATION_CONTEXT_MAX_TURNS", "12")),
            conversation_context_max_tokens=int(os.getenv("CONVERSATION_CONTEXT_MAX_TOKENS", "2400")),
            conversation_summary_enabled=_coerce_bool(os.getenv("CONVERSATION_SUMMARY_ENABLED", "true"), True),
            conversation_summary_threshold=int(os.getenv("CONVERSATION_SUMMARY_THRESHOLD", "8")),
            conversation_entity_ttl=float(os.getenv("CONVERSATION_ENTITY_TTL", "900.0")),
            conversation_memory_retrieval_limit=int(os.getenv("CONVERSATION_MEMORY_RETRIEVAL_LIMIT", "5")),
        )


def get_settings(
    *,
    cli_overrides: dict[str, Any] | None = None,
    user_config_store: UserConfigStore | None = None,
    credential_store: Any = None,
) -> Settings:
    return Settings.from_env(
        cli_overrides=cli_overrides,
        user_config_store=user_config_store,
        credential_store=credential_store,
    )
