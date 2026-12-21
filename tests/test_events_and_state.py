from app.core.event import Event, EventRouter, EventType
from app.core.state import AssistantState, StateManager


def test_event_creation_and_serialization() -> None:
    event = Event(EventType.USER_TEXT, {"text": "hello"}, source="terminal")
    assert event.type == EventType.USER_TEXT
    data = event.to_dict()
    assert data["type"] == "USER_TEXT"
    assert data["payload"]["text"] == "hello"


def test_event_routing() -> None:
    router = EventRouter()
    calls = []

    def handler(event: Event) -> None:
        calls.append(event.payload["text"])

    router.register(EventType.USER_TEXT, handler)
    router.dispatch(Event(EventType.USER_TEXT, {"text": "hello"}, source="terminal"))

    assert calls == ["hello"]


def test_state_transitions() -> None:
    state_manager = StateManager(AssistantState.OFFLINE)
    state_manager.transition(AssistantState.STARTING, "start")
    assert state_manager.get_state() == AssistantState.STARTING
    state_manager.transition(AssistantState.IDLE, "ready")
    assert state_manager.get_state() == AssistantState.IDLE
    assert len(state_manager.history) == 2
