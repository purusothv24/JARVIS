from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .permissions import PermissionLevel, PermissionValidator, normalize_permission

@dataclass(slots=True)
class ToolResult:
    success: bool
    message: str
    data: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "message": self.message,
            "data": self.data,
            "error": self.error,
        }


class BaseTool:
    """Base class for user and system tools. Dangerous actions are never allowed by default."""

    name: str = "base_tool"
    description: str = "Base tool description."
    parameters: Dict[str, str] = field(default_factory=dict)
    permission_level: PermissionLevel = PermissionLevel.BLOCKED

    def __init__(self, name: str | None = None, description: str | None = None) -> None:
        if name:
            self.name = name
        if description:
            self.description = description

    def validate(self, arguments: Dict[str, Any]) -> bool:
        if not arguments:
            return True
        required = set(self.parameters)
        provided = set(arguments)
        return required.issubset(provided)

    def execute(self, **kwargs: Any) -> ToolResult:
        raise NotImplementedError("Tool implementations must override execute().")


class ToolRegistry:
    def __init__(self, permission_validator: Optional[PermissionValidator] = None) -> None:
        self._tools: Dict[str, BaseTool] = {}
        self.permission_validator = permission_validator or PermissionValidator()

    def register(self, tool: BaseTool) -> None:
        existing = self._tools.get(tool.name)
        if existing is not None and existing is not tool:
            raise ValueError(f"Tool {tool.name!r} is already registered.")
        self._tools[tool.name] = tool

    def list_tools(self) -> List[str]:
        return sorted(self._tools)

    def get(self, name: str) -> BaseTool:
        return self._tools[name]

    def has(self, name: str) -> bool:
        return name in self._tools

    def validate_permission(self, tool_name: str, required_level: PermissionLevel | str) -> bool:
        try:
            tool = self.get(tool_name)
            required = normalize_permission(required_level)
            declared = normalize_permission(getattr(tool, "permission_level", None))
        except (AttributeError, KeyError, TypeError, ValueError):
            return False

        if required == PermissionLevel.BLOCKED or declared == PermissionLevel.BLOCKED:
            return False

        permission = self.permission_validator.validate(declared, tool_name)
        if not permission.allowed:
            return False
        if required.value in {PermissionLevel.READ_ONLY.value, PermissionLevel.LOW_RISK.value}:
            return True
        if required.value == PermissionLevel.CONFIRM_REQUIRED.value:
            return True
        return required == declared
