from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional


class AssistantState(str, Enum):
    OFFLINE = "OFFLINE"
    STARTING = "STARTING"
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    EXECUTING = "EXECUTING"
    SPEAKING = "SPEAKING"
    ERROR = "ERROR"
    SHUTTING_DOWN = "SHUTTING_DOWN"


@dataclass(slots=True)
class StateTransition:
    from_state: AssistantState
    to_state: AssistantState
    reason: str = ""


class StateManager:
    def __init__(self, initial_state: AssistantState = AssistantState.OFFLINE) -> None:
        self.current_state = initial_state
        self.history: List[StateTransition] = []

    def transition(self, new_state: AssistantState, reason: str = "") -> AssistantState:
        previous = self.current_state
        self.current_state = new_state
        self.history.append(StateTransition(previous, new_state, reason))
        return self.current_state

    def get_state(self) -> AssistantState:
        return self.current_state

    def reset(self, state: AssistantState = AssistantState.OFFLINE) -> AssistantState:
        self.current_state = state
        self.history.clear()
        return self.current_state
