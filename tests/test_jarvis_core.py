from app.core.jarvis import JarvisCore
from app.core.permissions import PermissionLevel
from app.core.tooling import BaseTool, ToolResult


def test_basic_startup_and_shutdown() -> None:
    core = JarvisCore()
    core.start()
    assert core.running is True
    assert core.state.get_state().value == "IDLE"

    response = core.receive_input("Hello Jarvis")
    assert response == "Good evening. JARVIS is online."

    core.shutdown()
    assert core.running is False
    assert core.state.get_state().value == "SHUTTING_DOWN"


def test_conversational_requests_continue_via_existing_ai_path() -> None:
    core = JarvisCore()
    core.start()

    response = core.receive_input("What is the capital of France?")

    assert response.startswith("JARVIS mock response:")
    assert core._should_use_task_engine("What is the capital of France?") is False
    assert core.task_engine is not None
    assert core.conversation_engine is not None

    core.shutdown()


def test_task_oriented_requests_route_through_task_engine() -> None:
    core = JarvisCore()

    class CreateDirectoryTool(BaseTool):
        permission_level = PermissionLevel.HIGH_RISK

        def __init__(self) -> None:
            super().__init__("create_directory", "Create a directory.")

        def execute(self, **kwargs):
            return ToolResult(success=True, message="Directory created.")

    core.register_tool(CreateDirectoryTool())
    core.start()

    assert core._should_use_task_engine("Create a folder called Test in my Downloads folder.") is True
    assert core._should_use_task_engine("What is the capital of France?") is False

    response = core.receive_input("Create a folder called Test in my Downloads folder.")

    assert "confirm" in response.lower()
    assert "folder" in response.lower()

    core.shutdown()


def test_core_registered_tool_executes_through_task_engine() -> None:
    class EchoTool(BaseTool):
        permission_level = PermissionLevel.READ_ONLY

        def __init__(self) -> None:
            super().__init__("echo", "Echo a value back.")
            self.values = []

        def execute(self, **kwargs):
            self.values.append(kwargs.get("value"))
            return ToolResult(success=True, message="echo ok")

    core = JarvisCore()
    tool = EchoTool()
    core.register_tool(tool)

    result = core.task_engine.submit("Echo the word ready.")

    assert result.success is True
    assert tool.values == ["ready"]

    core.shutdown()
