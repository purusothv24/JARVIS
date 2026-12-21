import pytest

from app.core.permissions import PermissionLevel
from app.core.tooling import BaseTool, ToolRegistry


class ExampleTool(BaseTool):
    name = "example_tool"
    description = "A simple tool used in tests."
    parameters = {"query": "string"}
    permission_level = PermissionLevel.READ_ONLY

    def execute(self, **kwargs):
        return {"success": True, "message": "ok", "data": kwargs}


def test_tool_registration() -> None:
    registry = ToolRegistry()
    registry.register(ExampleTool())
    assert registry.has("example_tool")
    assert registry.list_tools() == ["example_tool"]


def test_duplicate_tool_registration_is_idempotent_for_same_instance_and_rejects_replacement() -> None:
    registry = ToolRegistry()
    tool = ExampleTool()
    registry.register(tool)
    registry.register(tool)

    with pytest.raises(ValueError, match="already registered"):
        registry.register(ExampleTool())

    assert registry.get("example_tool") is tool


def test_permission_validation() -> None:
    registry = ToolRegistry()
    registry.register(ExampleTool())
    assert registry.validate_permission("example_tool", PermissionLevel.READ_ONLY)


@pytest.mark.parametrize(
    ("permission_level", "allowed"),
    [
        (PermissionLevel.READ_ONLY, True),
        (PermissionLevel.LOW_RISK, True),
        (PermissionLevel.CONFIRM_REQUIRED, True),
        (PermissionLevel.HIGH_RISK, True),
        (PermissionLevel.BLOCKED, False),
    ],
)
def test_permission_levels_keep_their_existing_validation_behavior(
    permission_level: PermissionLevel,
    allowed: bool,
) -> None:
    tool = ExampleTool()
    tool.permission_level = permission_level
    registry = ToolRegistry()
    registry.register(tool)

    assert registry.validate_permission("example_tool", permission_level) is allowed


def test_permission_validation_fails_closed_for_invalid_permission() -> None:
    tool = ExampleTool()
    tool.permission_level = "INVALID"
    registry = ToolRegistry()
    registry.register(tool)

    assert registry.validate_permission("example_tool", tool.permission_level) is False
