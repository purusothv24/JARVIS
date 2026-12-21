from __future__ import annotations

from app.computer import is_computer_state_query, parse_computer_action
from app.config.settings import Settings
from app.core.jarvis import JarvisCore
from app.intent import IntentParser, IntentResolver
from app.tasks import DeterministicTaskPlanner, TaskStatus


def computer_settings(**overrides) -> Settings:
    values = {
        "memory_enabled": False,
        "computer_control_enabled": True,
        "computer_control_mouse_enabled": True,
        "computer_control_typing_enabled": True,
        "computer_control_allowed_applications": ["editor"],
    }
    values.update(overrides)
    return Settings(**values)


def test_mouse_movement_parsing_creates_structured_arguments() -> None:
    parsed = parse_computer_action(
        "Move the mouse to coordinates 400, 300 in application editor.",
        allowed_applications=["editor"],
    )

    assert parsed.recognized is True
    assert parsed.tool_name == "computer_mouse_move"
    assert parsed.arguments == {
        "x": 400,
        "y": 300,
        "application_id": "editor",
    }


def test_click_scroll_type_and_key_planning_select_expected_tools() -> None:
    cases = [
        (
            "Left click in application editor.",
            "computer_mouse_click",
            {"click_type": "left", "application_id": "editor"},
        ),
        (
            "Double click in application editor.",
            "computer_mouse_click",
            {"click_type": "double", "application_id": "editor"},
        ),
        (
            "Right click at 50, 60 in application editor.",
            "computer_mouse_click",
            {
                "click_type": "right",
                "x": 50,
                "y": 60,
                "application_id": "editor",
            },
        ),
        (
            "Scroll down in application editor.",
            "computer_vertical_scroll",
            {"amount": -1, "application_id": "editor"},
        ),
        (
            "Type hello world in application editor.",
            "computer_type_text",
            {"text": "hello world", "application_id": "editor"},
        ),
        (
            "Press Enter in application editor.",
            "computer_key_input",
            {"key": "enter", "application_id": "editor"},
        ),
        (
            "Press Ctrl+C in application editor.",
            "computer_key_input",
            {"keys": ["ctrl", "c"], "application_id": "editor"},
        ),
    ]

    for request, expected_tool, expected_arguments in cases:
        parsed = parse_computer_action(request, allowed_applications=["editor"])
        assert parsed.recognized is True
        assert parsed.tool_name == expected_tool
        assert parsed.arguments == expected_arguments


def test_planner_generates_execution_plan_for_natural_language_action() -> None:
    settings = computer_settings()
    planner = DeterministicTaskPlanner(settings=settings)

    plan = planner.plan("Move the mouse to coordinates 400, 300 in application editor.")

    assert plan.specification.metadata["operation"] == "move_mouse"
    assert plan.specification.metadata["simulated"] is True
    assert plan.steps[0].tool_name == "computer_mouse_move"
    assert plan.steps[0].parameters == {
        "x": 400,
        "y": 300,
        "application_id": "editor",
    }
    assert plan.specification.confirmation_policy is not None
    assert plan.specification.confirmation_policy.always_required is True


def test_intent_recognition_does_not_execute_provider_operations() -> None:
    settings = computer_settings()
    core = JarvisCore(settings=settings)
    intent = IntentParser(settings=settings).parse(
        "Press Ctrl+C in application editor."
    )

    assert intent.requires_task_execution is True
    assert intent.intent_name == "computer_control"
    assert intent.parameters["computer_action"]["tool_name"] == "computer_key_input"
    assert intent.parameters["keys"] == ["ctrl", "c"]
    assert core._computer_control_provider.actions == []
    core.shutdown()


def test_missing_coordinates_application_and_invalid_keys_need_clarification() -> None:
    settings = computer_settings()

    movement = parse_computer_action(
        "Move the mouse.",
        allowed_applications=["editor"],
    )
    application = parse_computer_action(
        "Left click.",
        allowed_applications=["editor"],
    )
    invalid_coordinates = parse_computer_action(
        "Move the mouse to coordinates -1, 300 in application editor.",
        allowed_applications=["editor"],
    )
    unsupported_key = parse_computer_action(
        "Press Alt+F4 in application editor.",
        allowed_applications=["editor"],
    )
    unsupported_shortcut = parse_computer_action(
        "Press Ctrl+Alt+Delete in application editor.",
        allowed_applications=["editor"],
    )
    unknown_application = parse_computer_action(
        "Left click in application terminal.",
        allowed_applications=["editor"],
    )

    assert movement.clarification
    assert application.clarification == "Which configured application ID should I use?"
    assert invalid_coordinates.issue
    assert unsupported_key.issue or unsupported_key.clarification
    assert unsupported_shortcut.issue
    assert unknown_application.issue

    intent = IntentResolver(parser=IntentParser(settings=settings)).resolve("Move the mouse.")
    assert intent.accepted is False
    assert intent.structured_intent.ambiguity_state == "ambiguous"
    assert intent.structured_intent.parameters["clarification"]


def test_text_length_and_ambiguous_click_require_clarification() -> None:
    parsed_text = parse_computer_action(
        "Type " + ("x" * 10001) + " in application editor.",
        allowed_applications=["editor"],
        max_text_length=10000,
    )
    ambiguous_click = parse_computer_action(
        "Click.",
        allowed_applications=["editor"],
    )

    assert parsed_text.issue
    assert "limit" in parsed_text.issue
    assert ambiguous_click.clarification


def test_core_nl_action_requests_confirmation_and_yes_executes_simulation() -> None:
    core = JarvisCore(settings=computer_settings())

    prompt = core.receive_input(
        "Move the mouse to coordinates 400, 300 in application editor."
    )

    assert "move the mouse to coordinates (400, 300)" in prompt.casefold()
    assert "application editor" in prompt.casefold()
    assert "do you approve?" in prompt.casefold()
    assert core._computer_control_provider.actions == []

    response = core.receive_input("Yes.")

    assert "completed" in response.casefold()
    assert len(core._computer_control_provider.actions) == 1
    action = core._computer_control_provider.actions[0]
    assert action["operation"] == "move_mouse"
    assert action["data"]["simulated"] is True
    core.shutdown()


def test_core_nl_action_missing_application_requests_clarification() -> None:
    core = JarvisCore(settings=computer_settings())

    response = core.receive_input("Left click.")

    assert "application" in response.lower()
    assert core._computer_control_provider.actions == []
    assert core.get_conversation_status()["pending_clarification"] is True
    core.shutdown()


def test_voice_and_terminal_use_the_same_computer_planning_route() -> None:
    core = JarvisCore(settings=computer_settings())

    terminal_prompt = core.receive_input(
        "Press Enter in application editor.",
        source="terminal",
    )
    assert "press Enter" in terminal_prompt
    core.receive_input("No.", source="terminal")

    voice_prompt = core.receive_input(
        "Type hello world in application editor.",
        source="voice",
    )
    assert "type 'hello world'" in voice_prompt
    core.receive_input("Yes.", source="voice")

    assert len(core._computer_control_provider.actions) == 1
    assert core._computer_control_provider.actions[0]["operation"] == "type_text"
    assert core._computer_control_provider.actions[0]["data"]["simulated"] is True
    core.shutdown()


def test_ambiguous_confirmation_response_does_not_execute_pending_action() -> None:
    core = JarvisCore(settings=computer_settings())

    preview = core.receive_input("Left click in application editor.")
    response = core.receive_input("Maybe.")

    assert "left-click" in preview
    assert "answer yes" in response.casefold()
    assert core._computer_control_provider.actions == []
    assert core.get_conversation_status()["pending_confirmation"] is True

    core.receive_input("Yes.")
    assert len(core._computer_control_provider.actions) == 1
    core.shutdown()


def test_typed_text_is_not_written_to_application_logs(caplog) -> None:
    core = JarvisCore(settings=computer_settings())

    with caplog.at_level("INFO"):
        preview = core.receive_input(
            "Type private phrase in application editor.",
            source="terminal",
        )

    assert "private phrase" in preview
    assert "private phrase" not in caplog.text
    assert core._computer_control_provider.actions == []
    core.shutdown()


def test_computer_state_questions_create_read_only_inspection_plans() -> None:
    settings = computer_settings()
    planner = DeterministicTaskPlanner(settings=settings)
    queries = [
        "Where is the mouse?",
        "Which application is currently selected in the mock environment?",
        "Is computer control enabled?",
        "Is the emergency stop active?",
        "What computer actions are supported?",
        "What simulated actions have occurred recently?",
        "Which application is currently active?",
        "Which application am I using?",
        "What is the foreground application?",
        "Which process is active?",
        "What is running in the foreground?",
        "What is my screen resolution?",
    ]

    for query in queries:
        intent = IntentParser(settings=settings).parse(query)
        plan = planner.plan(query)

        assert is_computer_state_query(query) is True
        assert intent.intent_name == "computer_state_inspection"
        assert intent.requires_task_execution is True
        assert intent.confirmation_required is False
        assert plan.steps[0].tool_name == "computer_state_inspection"
        assert plan.specification.confirmation_policy is not None
        assert plan.specification.confirmation_policy.always_required is False


def test_state_inspection_uses_terminal_and_voice_routes_without_input_actions() -> None:
    core = JarvisCore(settings=computer_settings())

    terminal_response = core.receive_input("Where is the mouse?", source="terminal")
    voice_response = core.receive_input("Is the emergency stop active?", source="voice")

    assert core._computer_state_inspection_provider is core._computer_control_provider
    assert "Simulated pointer position: (0, 0)." in terminal_response
    assert "Emergency stop active: False." in voice_response
    assert core._computer_control_provider.actions == []
    core.shutdown()
