from __future__ import annotations

from app.computer import (
    ApplicationWindow,
    ComputerControlProvider,
    ComputerControlProviderRegistry,
    ComputerControlResult,
    MockApplicationAuthorization,
    MockComputerControlProvider,
    ScreenDimensions,
    Screenshot,
    UnavailableComputerControlProvider,
)
from app.config.settings import Settings


def enabled_mock_settings(**overrides) -> Settings:
    values = {
        "computer_control_enabled": True,
        "computer_control_mouse_enabled": True,
        "computer_control_typing_enabled": True,
        "computer_control_allowed_applications": ["editor"],
    }
    values.update(overrides)
    return Settings(**values)


def test_mock_provider_implements_every_operation_without_os_access() -> None:
    provider = MockComputerControlProvider(settings=enabled_mock_settings())

    dimensions = provider.get_screen_dimensions()
    active_window = provider.get_active_window()
    windows = provider.list_windows()
    moved = provider.move_mouse(20, 30, application_id="editor")
    clicked = provider.click(20, 30, application_id="editor")
    double_clicked = provider.double_click(20, 30, application_id="editor")
    right_clicked = provider.right_click(20, 30, application_id="editor")
    scrolled = provider.scroll(-3, x=20, y=30, application_id="editor")
    typed = provider.type_text("Hello", application_id="editor")
    key = provider.press_key("enter", application_id="editor")
    shortcut = provider.press_shortcut(["ctrl", "c"], application_id="editor")
    clipboard_written = provider.write_clipboard_text("clipboard")
    clipboard_read = provider.read_clipboard_text()
    screenshot = provider.capture_screenshot()
    focused = provider.focus_window("window-2")
    minimized = provider.minimize_window("window-2")
    maximized = provider.maximize_window("window-2")
    restored = provider.restore_window("window-2")
    closed = provider.close_window("window-2")

    results = [
        dimensions, active_window, windows, moved, clicked, double_clicked,
        right_clicked, scrolled, typed, key, shortcut, clipboard_written,
        clipboard_read, screenshot, focused, minimized, maximized, restored, closed,
    ]
    assert all(result.success for result in results)
    assert all(isinstance(result, ComputerControlResult) for result in results)
    assert isinstance(dimensions.data, ScreenDimensions)
    assert isinstance(active_window.data, ApplicationWindow)
    assert all(isinstance(window, ApplicationWindow) for window in windows.data)
    assert clipboard_read.data == "clipboard"
    assert isinstance(screenshot.data, Screenshot)
    assert screenshot.data.is_mock is True
    assert screenshot.data.image_data is None
    assert provider.get_status()["details"]["operating_system_access"] is False
    assert len(provider.actions) == 19
    assert all(
        action["data"].get("simulated") is True
        for action in provider.actions
        if action["operation"] in {
            "move_mouse", "click", "double_click", "right_click", "scroll",
            "type_text", "press_key", "press_shortcut",
        }
    )
    assert "Hello" not in repr(provider.actions)


def test_mouse_coordinates_are_checked_against_mock_screen() -> None:
    provider = MockComputerControlProvider(
        settings=enabled_mock_settings(),
        screen_width=100,
        screen_height=80,
    )

    assert provider.move_mouse(99, 79, application_id="editor").success is True
    invalid = provider.click(100, 79, application_id="editor")

    assert invalid.success is False
    assert invalid.error is not None
    assert invalid.error.code == "invalid_coordinates"


def test_text_length_uses_configured_limit_for_typing_and_clipboard() -> None:
    provider = MockComputerControlProvider(
        settings=enabled_mock_settings(computer_text_max_length=4)
    )

    assert provider.type_text("1234", application_id="editor").success is True
    assert provider.write_clipboard_text("1234").success is True
    too_long = provider.type_text("12345", application_id="editor")
    clipboard_too_long = provider.write_clipboard_text("12345")

    assert too_long.error is not None
    assert too_long.error.code == "text_too_long"
    assert clipboard_too_long.error is not None
    assert clipboard_too_long.error.code == "text_too_long"


def test_empty_and_invalid_keys_and_shortcuts_are_rejected() -> None:
    provider = MockComputerControlProvider(settings=enabled_mock_settings())

    for result in (
        provider.press_key("", application_id="editor"),
        provider.press_key(" ", application_id="editor"),
        provider.press_shortcut([], application_id="editor"),
        provider.press_shortcut(["ctrl", ""], application_id="editor"),
        provider.press_shortcut(["ctrl", "ctrl"], application_id="editor"),
    ):
        assert result.success is False
        assert result.error is not None

    assert provider.press_key("F12", application_id="editor").success is True
    assert provider.press_shortcut(["ctrl", "shift", "s"], application_id="editor").success is True


def test_invalid_window_identifiers_are_rejected() -> None:
    provider = MockComputerControlProvider()

    for result in (
        provider.focus_window(""),
        provider.minimize_window("unknown"),
        provider.maximize_window("unknown"),
        provider.restore_window("unknown"),
        provider.close_window("unknown"),
    ):
        assert result.success is False
        assert result.error is not None
        assert result.error.code == "invalid_window_id"


def test_invalid_arguments_return_structured_failures_without_recording_actions() -> None:
    provider = MockComputerControlProvider(settings=enabled_mock_settings())

    invalid = [
        provider.move_mouse(-1, 0, application_id="editor"),
        provider.double_click(0, 1080, application_id="editor"),
        provider.right_click(0, 0.5, application_id="editor"),
        provider.click(0, 0, button="invalid", application_id="editor"),
        provider.click(0, 0, button=[], application_id="editor"),
        provider.click(0, 0, button="middle", application_id="editor"),
        provider.scroll(0),
        provider.scroll(2, x=1),
        provider.scroll(11, application_id="editor"),
        provider.type_text(None, application_id="editor"),
        provider.type_text("", application_id="editor"),
        provider.write_clipboard_text("x" * (provider.max_text_length + 1)),
    ]

    assert all(result.success is False for result in invalid)
    assert all(result.error is not None and result.operation for result in invalid)
    assert provider.actions == []


def test_mock_application_authorization_requires_allowlisted_enabled_identifier() -> None:
    authorization = MockApplicationAuthorization(["editor", "browser"])

    approved = authorization.authorize("editor")
    unknown = authorization.authorize("terminal")
    missing = authorization.authorize(None)
    disabled = authorization.set_enabled("browser", False)
    denied_disabled = authorization.authorize("browser")
    attempt_to_enable_unknown = authorization.set_enabled("terminal", True)

    assert approved.success is True
    assert approved.data == {"application_id": "editor", "authorized": True}
    assert unknown.error is not None and unknown.error.code == "unknown_application"
    assert missing.error is not None and missing.error.code == "application_required"
    assert disabled.success is True
    assert denied_disabled.error is not None and denied_disabled.error.code == "application_disabled"
    assert attempt_to_enable_unknown.error is not None
    assert attempt_to_enable_unknown.error.code == "unknown_application"


def test_input_operations_require_application_and_respect_feature_flags() -> None:
    settings = enabled_mock_settings(computer_control_allowed_applications=[])
    provider = MockComputerControlProvider(settings=settings)
    missing_application = provider.move_mouse(1, 2)

    assert missing_application.error is not None
    assert missing_application.error.code == "application_required"

    disabled_mouse = MockComputerControlProvider(
        settings=enabled_mock_settings(computer_control_mouse_enabled=False)
    ).click(1, 2, application_id="editor")
    disabled_typing = MockComputerControlProvider(
        settings=enabled_mock_settings(computer_control_typing_enabled=False)
    ).type_text("hi", application_id="editor")
    global_disabled = MockComputerControlProvider(
        settings=enabled_mock_settings(computer_control_enabled=False)
    ).click(1, 2, application_id="editor")

    assert disabled_mouse.error is not None and disabled_mouse.error.code == "mouse_control_disabled"
    assert disabled_typing.error is not None and disabled_typing.error.code == "typing_disabled"
    assert global_disabled.error is not None and global_disabled.error.code == "computer_control_disabled"
    assert provider.actions == []


def test_input_operations_reject_unknown_and_disabled_applications() -> None:
    provider = MockComputerControlProvider(settings=enabled_mock_settings())

    unknown = provider.click(1, 2, application_id="unknown")
    disabled_app = provider.set_application_enabled("editor", False)
    disabled = provider.type_text("text", application_id="editor")

    assert unknown.error is not None and unknown.error.code == "unknown_application"
    assert disabled_app.success is True
    assert disabled.error is not None and disabled.error.code == "application_disabled"
    assert provider.actions == []


def test_keyboard_shortcuts_are_allowlisted_and_inputs_are_not_recorded() -> None:
    provider = MockComputerControlProvider(settings=enabled_mock_settings())

    accepted = provider.press_shortcut(["ctrl", "c"], application_id="editor")
    blocked = [
        provider.press_shortcut(["win", "r"], application_id="editor"),
        provider.press_shortcut(["ctrl", "alt", "delete"], application_id="editor"),
        provider.press_shortcut(["ctrl", "shift", "esc"], application_id="editor"),
    ]
    typed = provider.type_text("private text", application_id="editor")
    pressed = provider.press_key("enter", application_id="editor")

    assert accepted.success is True
    assert all(result.error is not None and result.error.code == "shortcut_not_allowed" for result in blocked)
    assert typed.success is True and typed.data["simulated"] is True
    assert pressed.success is True and pressed.data["simulated"] is True
    assert "private text" not in repr(provider.actions)
    assert "private text" not in repr(typed.to_dict())
    assert "enter" not in repr(provider.actions)


def test_emergency_stop_rejects_input_until_explicit_reset() -> None:
    provider = MockComputerControlProvider(settings=enabled_mock_settings())

    stopped = provider.activate_emergency_stop()
    rejected = provider.move_mouse(1, 2, application_id="editor")
    reset = provider.reset_emergency_stop()
    allowed = provider.move_mouse(1, 2, application_id="editor")

    assert stopped.success is True and stopped.data["active"] is True
    assert rejected.error is not None and rejected.error.code == "emergency_stop_active"
    assert reset.success is True and reset.data["active"] is False
    assert allowed.success is True
    assert provider.emergency_stop_active is False


def test_concurrent_operations_cannot_bypass_active_emergency_stop() -> None:
    from concurrent.futures import ThreadPoolExecutor

    provider = MockComputerControlProvider(settings=enabled_mock_settings())
    provider.activate_emergency_stop()

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(
            executor.map(
                lambda index: provider.click(index, index, application_id="editor"),
                range(8),
            )
        )

    assert all(result.error is not None for result in results)
    assert all(result.error.code == "emergency_stop_active" for result in results if result.error)
    assert provider.actions == []


def test_mock_input_configuration_defaults_disabled_and_invalid_values_fail_closed() -> None:
    settings = Settings()
    provider = MockComputerControlProvider(settings=settings)

    assert settings.computer_control_mouse_enabled is False
    assert settings.computer_control_typing_enabled is False
    assert settings.computer_control_max_scroll_amount == 10
    assert settings.computer_control_allowed_applications == []
    assert provider.get_status()["details"]["approved_applications"] == {}
    assert provider.move_mouse(1, 2, application_id="editor").error.code == "computer_control_disabled"

    for invalid_settings in (
        Settings(computer_control_max_scroll_amount=0),
        Settings(computer_control_max_scroll_amount=True),
        Settings(computer_control_allowed_applications=["bad app"]),
        Settings(computer_control_allowed_applications=["editor", "EDITOR"]),
    ):
        try:
            MockComputerControlProvider(settings=invalid_settings)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected invalid mock input settings to fail: {invalid_settings}")


def test_provider_status_registry_and_unavailable_provider() -> None:
    mock = MockComputerControlProvider(name="mock")
    registry = ComputerControlProviderRegistry([mock])
    unavailable = registry.get("missing")

    assert isinstance(mock, ComputerControlProvider)
    assert registry.list_providers() == ["mock"]
    assert registry.get_status()["mock"]["available"] is True
    assert isinstance(unavailable, UnavailableComputerControlProvider)
    assert unavailable.get_status()["available"] is False
    assert unavailable.get_status()["configuration_valid"] is False
    result = unavailable.get_screen_dimensions()
    assert result.success is False
    assert result.error is not None
    assert result.error.code == "provider_unavailable"


def test_registry_rejects_duplicate_provider_names() -> None:
    registry = ComputerControlProviderRegistry([MockComputerControlProvider(name="mock")])

    try:
        registry.register(MockComputerControlProvider(name="mock"))
    except ValueError as exc:
        assert "already registered" in str(exc)
    else:
        raise AssertionError("Expected duplicate provider registration to fail.")


def test_mock_provider_rejects_invalid_configuration() -> None:
    for kwargs in (
        {"max_text_length": 0},
        {"max_text_length": True},
        {"screen_width": 0},
        {"screen_height": -1},
    ):
        try:
            MockComputerControlProvider(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected invalid provider configuration to fail: {kwargs}")
