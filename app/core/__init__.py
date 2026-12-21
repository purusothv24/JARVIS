from typing import TYPE_CHECKING, Any

from .event import Event, EventRouter, EventType
from .permissions import PermissionLevel, PermissionValidator
from .state import AssistantState, StateManager
from .tooling import BaseTool, ToolRegistry, ToolResult

if TYPE_CHECKING:
    from .jarvis import JarvisCore

__all__ = [
    "AssistantState",
    "BaseTool",
    "Event",
    "EventRouter",
    "EventType",
    "JarvisCore",
    "PermissionLevel",
    "PermissionValidator",
    "StateManager",
    "ToolRegistry",
    "ToolResult",
]


def __getattr__(name: str) -> Any:
    if name == "JarvisCore":
        from .jarvis import JarvisCore

        return JarvisCore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
