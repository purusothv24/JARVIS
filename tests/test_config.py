import pytest

from app.config.settings import Settings


def test_settings_default_values() -> None:
    settings = Settings()
    assert settings.app_name == "JARVIS"
    assert settings.environment == "development"
    assert settings.require_confirmation is True
    assert settings.computer_text_max_length == 10000
    assert settings.computer_control_enabled is False
    assert settings.computer_control_provider == "mock"
    assert settings.computer_control_screenshot_enabled is False
    assert settings.computer_control_mouse_enabled is False
    assert settings.computer_control_typing_enabled is False
    assert settings.computer_control_max_scroll_amount == 10
    assert settings.computer_control_allowed_applications == []
    assert settings.computer_application_launch_enabled is False
    assert settings.computer_application_launch_provider == "mock"
    assert settings.computer_application_close_enabled is False
    assert settings.computer_applications == []
    assert settings.computer_browser_navigation_enabled is False
    assert settings.computer_browser_navigation_provider == "mock"
    assert settings.computer_browser_application_ids == []
    assert settings.computer_managed_browser_sessions_enabled is False
    assert settings.computer_managed_browser_sessions_provider == "mock"
    assert settings.computer_managed_browser_session_max_sessions == 5
    assert settings.computer_managed_browser_session_timeout_seconds == 30.0
    assert settings.computer_browser_inspection_max_text_length == 12000
    assert settings.computer_browser_inspection_max_headings == 50
    assert settings.computer_browser_inspection_max_links == 50
    assert settings.computer_browser_inspection_timeout_seconds == 10.0
    assert settings.computer_browser_workflow_max_steps == 8
    assert settings.computer_browser_workflow_timeout_seconds == 60.0
    assert settings.computer_windows_inspection_enabled is False
    assert settings.computer_windows_window_titles_enabled is False
    assert settings.computer_windows_visible_windows_enabled is False
    assert settings.computer_windows_max_visible_windows == 10
    assert settings.computer_windows_application_identity_enabled is True
    assert settings.computer_windows_executable_path_enabled is False
    assert settings.vision_enabled is False
    assert settings.vision_provider == "mock"
    assert settings.vision_model == "gpt-4o-mini"
    assert settings.vision_api_timeout_seconds == 30.0
    assert settings.vision_max_image_size_bytes == 10 * 1024 * 1024
    assert settings.vision_max_request_size_bytes == 15 * 1024 * 1024
    assert settings.vision_max_instruction_length == 2000
    assert settings.vision_max_response_tokens == 1200
    assert settings.vision_max_response_size_bytes == 64 * 1024


def test_settings_from_env_reads_data() -> None:
    import os

    os.environ["APP_NAME"] = "JARVIS_TEST"
    os.environ["LOG_LEVEL"] = "DEBUG"
    os.environ["REQUIRE_CONFIRMATION"] = "false"

    settings = Settings.from_env()

    assert settings.app_name == "JARVIS_TEST"
    assert settings.log_level == "DEBUG"
    assert settings.require_confirmation is False

    del os.environ["APP_NAME"]
    del os.environ["LOG_LEVEL"]
    del os.environ["REQUIRE_CONFIRMATION"]


def test_computer_text_limit_loads_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("COMPUTER_TEXT_MAX_LENGTH", "321")

    settings = Settings.from_env()

    assert settings.computer_text_max_length == 321


def test_computer_control_settings_load_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("COMPUTER_CONTROL_ENABLED", "true")
    monkeypatch.setenv("COMPUTER_CONTROL_PROVIDER", "windows")
    monkeypatch.setenv("COMPUTER_CONTROL_SCREENSHOT_ENABLED", "true")

    settings = Settings.from_env()

    assert settings.computer_control_enabled is True
    assert settings.computer_control_provider == "windows"
    assert settings.computer_control_screenshot_enabled is True


def test_mock_input_settings_load_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("COMPUTER_CONTROL_ENABLED", "true")
    monkeypatch.setenv("COMPUTER_CONTROL_MOUSE_ENABLED", "true")
    monkeypatch.setenv("COMPUTER_CONTROL_TYPING_ENABLED", "true")
    monkeypatch.setenv("COMPUTER_CONTROL_MAX_SCROLL_AMOUNT", "7")
    monkeypatch.setenv("COMPUTER_CONTROL_ALLOWED_APPLICATIONS", "editor, browser")

    settings = Settings.from_env()

    assert settings.computer_control_mouse_enabled is True
    assert settings.computer_control_typing_enabled is True
    assert settings.computer_control_max_scroll_amount == 7
    assert settings.computer_control_allowed_applications == ["editor", "browser"]


def test_windows_inspection_settings_load_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("COMPUTER_WINDOWS_INSPECTION_ENABLED", "true")
    monkeypatch.setenv("COMPUTER_WINDOWS_WINDOW_TITLES_ENABLED", "true")
    monkeypatch.setenv("COMPUTER_WINDOWS_VISIBLE_WINDOWS_ENABLED", "true")
    monkeypatch.setenv("COMPUTER_WINDOWS_MAX_VISIBLE_WINDOWS", "4")

    settings = Settings.from_env()

    assert settings.computer_windows_inspection_enabled is True
    assert settings.computer_windows_window_titles_enabled is True
    assert settings.computer_windows_visible_windows_enabled is True
    assert settings.computer_windows_max_visible_windows == 4


def test_windows_application_identity_settings_load_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("COMPUTER_WINDOWS_APPLICATION_IDENTITY_ENABLED", "false")
    monkeypatch.setenv("COMPUTER_WINDOWS_EXECUTABLE_PATH_ENABLED", "true")

    settings = Settings.from_env()

    assert settings.computer_windows_application_identity_enabled is False
    assert settings.computer_windows_executable_path_enabled is True


def test_application_launch_settings_load_from_environment(monkeypatch) -> None:
    import json

    monkeypatch.setenv("COMPUTER_APPLICATION_LAUNCH_ENABLED", "true")
    monkeypatch.setenv("COMPUTER_APPLICATION_LAUNCH_PROVIDER", "windows")
    monkeypatch.setenv(
        "COMPUTER_APPLICATIONS",
        json.dumps(
            [
                {
                    "application_id": "notepad",
                    "display_name": "Notepad",
                    "aliases": ["Text Editor"],
                    "executable_path": r"C:\Windows\System32\notepad.exe",
                    "enabled": True,
                }
            ]
        ),
    )

    settings = Settings.from_env()

    assert settings.computer_application_launch_enabled is True
    assert settings.computer_application_launch_provider == "windows"
    assert settings.computer_applications[0]["application_id"] == "notepad"


def test_application_launch_settings_fail_closed_on_invalid_environment(monkeypatch) -> None:
    monkeypatch.setenv("COMPUTER_APPLICATION_LAUNCH_ENABLED", "maybe")
    with pytest.raises(ValueError, match="must be a boolean"):
        Settings.from_env()


def test_application_close_settings_load_and_fail_closed(monkeypatch) -> None:
    monkeypatch.setenv("COMPUTER_APPLICATION_CLOSE_ENABLED", "true")
    assert Settings.from_env().computer_application_close_enabled is True

    monkeypatch.setenv("COMPUTER_APPLICATION_CLOSE_ENABLED", "maybe")
    with pytest.raises(ValueError, match="must be a boolean"):
        Settings.from_env()


def test_browser_navigation_settings_load_and_validate(monkeypatch) -> None:
    monkeypatch.setenv("COMPUTER_APPLICATIONS", '[{"application_id":"chrome","display_name":"Google Chrome","aliases":["Chrome"],"executable_path":"C:\\\\Program Files\\\\Google\\\\Chrome\\\\chrome.exe","enabled":true}]')
    monkeypatch.setenv("COMPUTER_BROWSER_NAVIGATION_ENABLED", "true")
    monkeypatch.setenv("COMPUTER_BROWSER_NAVIGATION_PROVIDER", "mock")
    monkeypatch.setenv("COMPUTER_BROWSER_APPLICATION_IDS", '["chrome"]')

    settings = Settings.from_env()

    assert settings.computer_browser_navigation_enabled is True
    assert settings.computer_browser_navigation_provider == "mock"
    assert settings.computer_browser_application_ids == ["chrome"]

    monkeypatch.setenv("COMPUTER_BROWSER_NAVIGATION_ENABLED", "maybe")
    with pytest.raises(ValueError, match="must be a boolean"):
        Settings.from_env()


def test_managed_browser_session_settings_load(monkeypatch) -> None:
    monkeypatch.setenv("COMPUTER_MANAGED_BROWSER_SESSIONS_ENABLED", "true")
    monkeypatch.setenv("COMPUTER_MANAGED_BROWSER_SESSIONS_PROVIDER", "mock")
    monkeypatch.setenv("COMPUTER_MANAGED_BROWSER_SESSION_MAX_SESSIONS", "7")
    monkeypatch.setenv("COMPUTER_MANAGED_BROWSER_SESSION_TIMEOUT_SECONDS", "12")

    settings = Settings.from_env()

    assert settings.computer_managed_browser_sessions_enabled is True
    assert settings.computer_managed_browser_sessions_provider == "mock"
    assert settings.computer_managed_browser_session_max_sessions == 7
    assert settings.computer_managed_browser_session_timeout_seconds == 12


def test_managed_browser_inspection_limits_load(monkeypatch) -> None:
    monkeypatch.setenv("COMPUTER_BROWSER_INSPECTION_MAX_TEXT_LENGTH", "1234")
    monkeypatch.setenv("COMPUTER_BROWSER_INSPECTION_MAX_HEADINGS", "12")
    monkeypatch.setenv("COMPUTER_BROWSER_INSPECTION_MAX_LINKS", "13")
    monkeypatch.setenv("COMPUTER_BROWSER_INSPECTION_TIMEOUT_SECONDS", "4")

    settings = Settings.from_env()

    assert settings.computer_browser_inspection_max_text_length == 1234
    assert settings.computer_browser_inspection_max_headings == 12
    assert settings.computer_browser_inspection_max_links == 13
    assert settings.computer_browser_inspection_timeout_seconds == 4


def test_managed_browser_workflow_limits_load(monkeypatch) -> None:
    monkeypatch.setenv("COMPUTER_BROWSER_WORKFLOW_MAX_STEPS", "6")
    monkeypatch.setenv("COMPUTER_BROWSER_WORKFLOW_TIMEOUT_SECONDS", "45")

    settings = Settings.from_env()

    assert settings.computer_browser_workflow_max_steps == 6
    assert settings.computer_browser_workflow_timeout_seconds == 45


def test_vision_settings_load_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("VISION_ENABLED", "true")
    monkeypatch.setenv("VISION_PROVIDER", "openai")
    monkeypatch.setenv("VISION_MODEL", "vision-test-model")
    monkeypatch.setenv("VISION_API_TIMEOUT_SECONDS", "12.5")
    monkeypatch.setenv("VISION_MAX_IMAGE_SIZE_BYTES", "524288")
    monkeypatch.setenv("VISION_MAX_REQUEST_SIZE_BYTES", "734003")
    monkeypatch.setenv("VISION_MAX_INSTRUCTION_LENGTH", "1500")
    monkeypatch.setenv("VISION_MAX_RESPONSE_TOKENS", "600")
    monkeypatch.setenv("VISION_MAX_RESPONSE_SIZE_BYTES", "32768")

    settings = Settings.from_env()

    assert settings.vision_enabled is True
    assert settings.vision_provider == "openai"
    assert settings.vision_model == "vision-test-model"
    assert settings.vision_api_timeout_seconds == 12.5
    assert settings.vision_max_image_size_bytes == 524288
    assert settings.vision_max_request_size_bytes == 734003
    assert settings.vision_max_instruction_length == 1500
    assert settings.vision_max_response_tokens == 600
    assert settings.vision_max_response_size_bytes == 32768


def test_research_fetch_settings_are_safe_by_default_and_load_from_environment(
    monkeypatch,
) -> None:
    settings = Settings()
    assert settings.research_fetch_enabled is False
    assert settings.research_fetch_provider == "safe_http"
    assert settings.research_fetch_timeout_seconds == 10.0
    assert settings.research_fetch_max_response_size_bytes == 1024 * 1024
    assert settings.research_fetch_max_text_length == 20_000
    assert settings.research_fetch_allowed_content_types == ("text/html",)
    assert settings.research_fetch_allow_http is False

    monkeypatch.setenv("RESEARCH_ENABLED", "true")
    monkeypatch.setenv("RESEARCH_FETCH_ENABLED", "true")
    monkeypatch.setenv("RESEARCH_FETCH_PROVIDER", "safe_http")
    monkeypatch.setenv("RESEARCH_FETCH_TIMEOUT_SECONDS", "3.5")
    monkeypatch.setenv("RESEARCH_FETCH_MAX_RESPONSE_SIZE_BYTES", "4096")
    monkeypatch.setenv("RESEARCH_FETCH_MAX_TEXT_LENGTH", "1200")
    monkeypatch.setenv("RESEARCH_FETCH_ALLOWED_CONTENT_TYPES", "text/html")
    monkeypatch.setenv("RESEARCH_FETCH_ALLOW_HTTP", "true")

    loaded = Settings.from_env()
    assert loaded.research_fetch_enabled is True
    assert loaded.research_fetch_timeout_seconds == 3.5
    assert loaded.research_fetch_max_response_size_bytes == 4096
    assert loaded.research_fetch_max_text_length == 1200
    assert loaded.research_fetch_allowed_content_types == ("text/html",)
    assert loaded.research_fetch_allow_http is True


def test_research_fetch_settings_reject_unsafe_or_unsupported_values() -> None:
    with pytest.raises(ValueError):
        Settings(research_fetch_timeout_seconds=31)
    with pytest.raises(ValueError):
        Settings(research_fetch_max_response_size_bytes=10 * 1024 * 1024 + 1)
    with pytest.raises(ValueError):
        Settings(research_fetch_max_text_length=100_001)
    with pytest.raises(ValueError):
        Settings(research_fetch_allowed_content_types=("application/pdf",))


def test_research_summarization_settings_are_opt_in_and_bounded(monkeypatch) -> None:
    settings = Settings()

    assert settings.research_summarization_enabled is False
    assert settings.research_summarization_max_input_length == 8_000
    assert settings.research_summarization_max_output_length == 3_000
    assert settings.research_summarization_max_key_findings == 5

    monkeypatch.setenv("RESEARCH_SUMMARIZATION_ENABLED", "true")
    monkeypatch.setenv("RESEARCH_SUMMARIZATION_MAX_INPUT_LENGTH", "12000")
    monkeypatch.setenv("RESEARCH_SUMMARIZATION_MAX_OUTPUT_LENGTH", "4000")
    monkeypatch.setenv("RESEARCH_SUMMARIZATION_MAX_KEY_FINDINGS", "8")
    loaded = Settings.from_env()

    assert loaded.research_summarization_enabled is True
    assert loaded.research_summarization_max_input_length == 12_000
    assert loaded.research_summarization_max_output_length == 4_000
    assert loaded.research_summarization_max_key_findings == 8


@pytest.mark.parametrize(
    "overrides",
    [
        {"research_summarization_max_input_length": 0},
        {"research_summarization_max_input_length": 100_001},
        {"research_summarization_max_output_length": 0},
        {"research_summarization_max_output_length": 10_001},
        {"research_summarization_max_key_findings": 0},
        {"research_summarization_max_key_findings": 11},
        {"research_summarization_enabled": "true"},
    ],
)
def test_research_summarization_settings_reject_invalid_values(overrides) -> None:
    with pytest.raises(ValueError):
        Settings(**overrides)


def test_multi_source_research_settings_are_disabled_and_bounded(monkeypatch) -> None:
    settings = Settings()
    assert settings.research_multi_source_enabled is False
    assert settings.research_multi_source_max_sources == 3
    assert settings.research_multi_source_max_input_length == 24_000
    assert settings.research_multi_source_max_output_length == 6_000

    monkeypatch.setenv("RESEARCH_MULTI_SOURCE_ENABLED", "true")
    monkeypatch.setenv("RESEARCH_MULTI_SOURCE_MAX_SOURCES", "4")
    monkeypatch.setenv("RESEARCH_MULTI_SOURCE_MAX_INPUT_LENGTH", "12000")
    monkeypatch.setenv("RESEARCH_MULTI_SOURCE_MAX_OUTPUT_LENGTH", "5000")
    loaded = Settings.from_env()

    assert loaded.research_multi_source_enabled is True
    assert loaded.research_multi_source_max_sources == 4
    assert loaded.research_multi_source_max_input_length == 12_000
    assert loaded.research_multi_source_max_output_length == 5_000


@pytest.mark.parametrize(
    "overrides",
    [
        {"research_multi_source_enabled": "true"},
        {"research_multi_source_max_sources": 1},
        {"research_multi_source_max_sources": 6},
        {"research_multi_source_max_input_length": 0},
        {"research_multi_source_max_input_length": 100_001},
        {"research_multi_source_max_output_length": 0},
        {"research_multi_source_max_output_length": 20_001},
    ],
)
def test_multi_source_research_settings_reject_invalid_values(overrides) -> None:
    with pytest.raises(ValueError):
        Settings(**overrides)
