from __future__ import annotations

import pytest

from app.computer.browser_sessions import (
    ManagedBrowserSession,
    ManagedBrowserSessionCreateTool,
    ManagedBrowserSessionInspectionTool,
    ManagedBrowserPageInspectionTool,
    ManagedBrowserSessionRegistry,
    MockManagedBrowserSessionProvider,
    RealManagedBrowserSessionProvider,
    parse_browser_session_request,
)
from app.config.settings import Settings
from app.tool_execution_context import _task_executor_invocation


def test_session_request_recognition() -> None:
    assert parse_browser_session_request("What website is open?").operation == "state"
    assert parse_browser_session_request("Show me my JARVIS browser tabs.").operation == "tabs"
    assert parse_browser_session_request("What is the title of this webpage?").operation == "title"
    assert parse_browser_session_request("Create a JARVIS browser session").operation == "create"
    assert parse_browser_session_request("Create a JARVIS browser session at https://example.com").url == "https://example.com"
    assert parse_browser_session_request("Open Google in a managed browser").url == "https://Google.com"
    assert parse_browser_session_request("Navigate to github.com").url == "https://github.com"
    assert parse_browser_session_request("Close the JARVIS browser session").operation == "close"


def test_mock_session_create_inspect_and_cleanup() -> None:
    provider = MockManagedBrowserSessionProvider()
    with _task_executor_invocation():
        created = provider.create("https://example.com")
        inspected = provider.inspect()
        closed = provider.close(created.data["session_id"])

    assert created.success
    assert created.data["simulated"] is True
    assert inspected.success
    assert inspected.data["sessions"][0]["tabs"][0]["loading_status"] == "loaded"
    assert closed.success


def test_direct_managed_browser_tools_reject_execution() -> None:
    settings = Settings(computer_managed_browser_sessions_enabled=True)
    provider = MockManagedBrowserSessionProvider()
    create = ManagedBrowserSessionCreateTool(provider, settings=settings)
    inspect = ManagedBrowserSessionInspectionTool(provider, settings=settings)

    assert create.execute(url="https://example.com").error == "TASK_EXECUTOR_REQUIRED"
    assert inspect.execute().error == "TASK_EXECUTOR_REQUIRED"


def test_bounded_session_registry() -> None:
    registry = ManagedBrowserSessionRegistry(max_sessions=2)
    for index in range(3):
        registry.record(
            ManagedBrowserSession(
                f"session-{index}",
                (),
                True,
                "mock",
                True,
            )
        )
    assert [session.session_id for session in registry.list()] == [
        "session-1",
        "session-2",
    ]


class _FakePage:
    def __init__(self, final_url: str = "https://example.com") -> None:
        self.url = final_url
        self.closed = False

    def goto(self, url: str, **_kwargs):
        self.url = url
        return object()

    def title(self) -> str:
        from urllib.parse import urlsplit

        return (urlsplit(self.url).hostname or "example").split(".")[0].title()

    def is_closed(self) -> bool:
        return self.closed

    def wait_for_load_state(self, *_args, **_kwargs) -> None:
        return None

    def locator(self, _selector):
        return _FakeLocator()


class _FakeLocator:
    first = None

    def __init__(self) -> None:
        self.first = self

    def count(self) -> int:
        return 0

    def inner_text(self, **_kwargs) -> str:
        return "Safe page text"


class _FakeContext:
    def __init__(self) -> None:
        self.pages = []
        self.page = self.new_page()
        self.closed = False

    def new_page(self):
        page = _FakePage()
        self.pages.append(page)
        return page

    def close(self) -> None:
        self.closed = True


class _FakeBrowser:
    def __init__(self) -> None:
        self.context = _FakeContext()

    def new_context(self, **_kwargs):
        return self.context

    def close(self) -> None:
        pass


class _FakePlaywright:
    def __init__(self) -> None:
        self.chromium = type("Chromium", (), {"launch": lambda *args, **kwargs: _FakeBrowser()})()

    def stop(self) -> None:
        pass


class _FakePlaywrightManager:
    def start(self) -> _FakePlaywright:
        return _FakePlaywright()


class _FakeSyncPlaywrightFactory:
    def __call__(self):
        return _FakePlaywrightManager()


def test_real_provider_initializes_with_mocked_playwright_and_creates_isolated_context() -> None:
    provider = RealManagedBrowserSessionProvider(sync_playwright_factory=_FakeSyncPlaywrightFactory())

    with _task_executor_invocation():
        result = provider.create("https://example.com")
        inspected = provider.inspect()
        session_id = result.data["session_id"]
        closed = provider.close(session_id)

    assert result.success
    assert result.data["simulated"] is False
    assert inspected.success
    assert closed.success


def test_real_provider_missing_dependency_and_binary_are_structured() -> None:
    class MissingDependency:
        def __call__(self):
            class Manager:
                def start(self):
                    raise ImportError("playwright is missing")

            return Manager()

    provider = RealManagedBrowserSessionProvider(sync_playwright_factory=MissingDependency())
    with _task_executor_invocation():
        result = provider.create(None)
    assert not result.success
    assert result.error is not None
    assert result.error.code == "playwright_dependency_missing"


def test_real_provider_navigation_timeout_is_structured() -> None:
    class TimeoutPage(_FakePage):
        def goto(self, url: str, **_kwargs):
            raise TimeoutError("navigation timeout")

    class TimeoutContext(_FakeContext):
        def __init__(self) -> None:
            self.page = TimeoutPage()

    class TimeoutBrowser(_FakeBrowser):
        def __init__(self) -> None:
            self.context = TimeoutContext()

    class PW:
        def __init__(self) -> None:
            self.chromium = type("Chromium", (), {"launch": lambda *args, **kwargs: TimeoutBrowser()})()

        def stop(self) -> None:
            pass

    class Manager:
        def start(self):
            return PW()

    provider = RealManagedBrowserSessionProvider(
        sync_playwright_factory=lambda: Manager()
    )
    with _task_executor_invocation():
        result = provider.create("https://example.com")
    assert not result.success
    assert result.error is not None
    assert result.error.code == "navigation_timeout"


def test_mock_page_inspection_is_structured_and_direct_execution_is_rejected() -> None:
    settings = Settings(computer_managed_browser_sessions_enabled=True)
    provider = MockManagedBrowserSessionProvider()
    with _task_executor_invocation():
        created = provider.create("https://example.com")
        inspection = provider.inspect_page(created.data["session_id"])

    assert inspection.success
    assert inspection.data["title"]
    assert inspection.data["text"]
    assert inspection.data["headings"]
    assert inspection.data["links"][0]["url"] == "https://example.com"

    tool = ManagedBrowserPageInspectionTool(provider, settings=settings)
    direct = tool.execute(session_id=created.data["session_id"])
    assert direct.error == "TASK_EXECUTOR_REQUIRED"


def test_mock_and_real_providers_navigate_and_inspect_specific_managed_tabs() -> None:
    mock = MockManagedBrowserSessionProvider()
    with _task_executor_invocation():
        mock_created = mock.create("https://github.com")
        mock_session_id = mock_created.data["session_id"]
        mock_tabs = mock.manage_tabs(mock_session_id, "create")
        mock_tab_id = mock_tabs.data["selected_tab_id"]
        mock_navigated = mock.navigate_tab(
            mock_session_id,
            mock_tab_id,
            "https://wikipedia.org",
        )
        mock_first = mock.inspect_page(mock_session_id, mock_created.data["tabs"][0]["tab_id"])
        mock_second = mock.inspect_page(mock_session_id, mock_tab_id)

    assert mock_created.success and mock_tabs.success and mock_navigated.success
    assert mock_first.data["url"] == "https://github.com"
    assert mock_second.data["title"] == "Wikipedia"
    assert mock_first.data["tab_id"] != mock_second.data["tab_id"]

    real = RealManagedBrowserSessionProvider(
        sync_playwright_factory=_FakeSyncPlaywrightFactory()
    )
    with _task_executor_invocation():
        real_created = real.create("https://github.com")
        real_session_id = real_created.data["session_id"]
        real_tabs = real.manage_tabs(real_session_id, "create")
        real_tab_id = real_tabs.data["selected_tab_id"]
        real_navigated = real.navigate_tab(
            real_session_id,
            real_tab_id,
            "https://wikipedia.org",
        )
        real_first = real.inspect_page(
            real_session_id,
            real_created.data["tabs"][0]["tab_id"],
        )
        real_second = real.inspect_page(real_session_id, real_tab_id)

    assert real_created.success and real_tabs.success and real_navigated.success
    assert real_first.data["title"] == "Github"
    assert real_second.data["title"] == "Wikipedia"
    assert real_first.data["tab_id"] != real_second.data["tab_id"]


def test_browser_link_registry_numbered_and_named_resolution() -> None:
    from app.computer.browser_links import BrowserLinkRegistry

    registry = BrowserLinkRegistry(ttl_seconds=60)
    references = registry.register_page_links(
        session_id="session-1",
        tab_id="tab-1",
        page_identity="https://example.com",
        links=[
            {"label": "GitHub", "url": "https://github.com"},
            {"label": "Documentation", "url": "https://docs.example.com"},
        ],
    )

    assert [reference.label for reference in references] == ["GitHub", "Documentation"]
    assert registry.resolve("second")[0].url == "https://docs.example.com"
    assert registry.resolve("GitHub")[0].url == "https://github.com"


def test_tab_request_recognition_and_mock_tab_lifecycle() -> None:
    from app.computer.browser_tabs import parse_tab_request

    assert parse_tab_request("Open a new tab") == ("create", None)
    assert parse_tab_request("Switch to the second tab") == ("switch", "second")
    assert parse_tab_request("Refresh this page") == ("refresh", None)

    provider = MockManagedBrowserSessionProvider()
    with _task_executor_invocation():
        created = provider.create("https://example.com")
        session_id = created.data["session_id"]
        listed = provider.manage_tabs(session_id, "list")
        created_tab = provider.manage_tabs(session_id, "create")
        closed = provider.manage_tabs(session_id, "close")

    assert listed.success
    assert created_tab.success
    assert len(created_tab.data["tabs"]) == 2
    assert closed.success


def test_mock_tab_history_back_forward_and_forward_invalidation() -> None:
    from app.computer.browser_tabs import MockManagedTabHistory

    history = MockManagedTabHistory()
    history.navigate("https://example.com")
    history.navigate("https://github.com")
    assert history.back() == "https://example.com"
    assert history.forward() == "https://github.com"
    assert history.back() == "https://example.com"
    history.navigate("https://docs.example.com")
    assert history.forward() is None
    assert history.entries == ["https://example.com", "https://docs.example.com"]


def test_tab_confirmation_binding_revalidates_target_and_provider() -> None:
    from app.computer.browser_tabs import ManagedTabTool, ManagedTabRegistry

    settings = Settings(computer_managed_browser_sessions_enabled=True)
    provider = MockManagedBrowserSessionProvider(settings=settings)
    tool = ManagedTabTool(provider, ManagedTabRegistry(), settings)

    with _task_executor_invocation():
        provider.create("https://example.com")
    bound = tool.bind_confirmation_arguments({"operation": "refresh", "reference": None})
    assert bound["_session_id"]
    assert bound["_provider_identity"].startswith("mock:")

    provider.available = False
    with pytest.raises(ValueError, match="unavailable"):
        tool.bind_confirmation_arguments({"operation": "refresh", "reference": None})


def test_mock_form_inspection_excludes_sensitive_fields() -> None:
    provider = MockManagedBrowserSessionProvider()
    with _task_executor_invocation():
        created = provider.create("https://example.com")
        result = provider.inspect_form(created.data["session_id"])

    assert result.success
    serialized = str(result.data)
    assert "password" not in serialized.casefold()
    assert "payment" not in serialized.casefold()


def test_form_draft_create_update_show_and_clear() -> None:
    from app.computer.browser_forms import FormDraftRegistry, ManagedBrowserFormDraftTool

    tool = ManagedBrowserFormDraftTool(FormDraftRegistry())
    with _task_executor_invocation():
        created = tool.execute(
            action="create",
            conversation_id="conversation-1",
            form_identity="form-1",
        )
        updated = tool.execute(
            action="update",
            conversation_id="conversation-1",
            form_identity="form-1",
            field_id="name",
            value="Ada",
        )
        shown = tool.execute(
            action="show",
            conversation_id="conversation-1",
            form_identity="form-1",
        )
        cleared = tool.execute(
            action="clear",
            conversation_id="conversation-1",
            form_identity="form-1",
        )

    assert created.success
    assert updated.success
    assert shown.data["draft"]["name"] == "Ada"
    assert cleared.success


def test_form_draft_sensitive_field_is_rejected() -> None:
    from app.computer.browser_forms import FormDraftRegistry, ManagedBrowserFormDraftTool

    tool = ManagedBrowserFormDraftTool(FormDraftRegistry())
    with _task_executor_invocation():
        result = tool.execute(
            action="update",
            conversation_id="conversation-1",
            form_identity="form-1",
            field_id="password",
            value="secret",
        )
    assert not result.success
    assert result.error == "SENSITIVE_FIELD"


def test_draft_constraint_validator_supported_types() -> None:
    from app.computer.browser_forms import validate_draft_value

    cases = [
        ("Ada", {"required": True, "min_length": 2, "max_length": 5}, True),
        ("ab", {"kind": "integer", "minimum": 1, "maximum": 5}, False),
        ("3", {"kind": "integer", "minimum": 1, "maximum": 5}, True),
        ("Ada@example.com", {"kind": "email"}, True),
        ("https://example.com", {"kind": "url"}, True),
        ("2026-12-17", {"kind": "date"}, True),
        ("support", {"options": ["general", "support"]}, True),
    ]
    for value, constraints, expected in cases:
        valid, _ = validate_draft_value(value, constraints)
        assert valid is expected

    valid, errors = validate_draft_value("bad", {"unsupported": "future constraint"})
    assert not valid
    assert errors


def test_mock_provider_selected_tab_navigation_history() -> None:
    settings = Settings(computer_managed_browser_sessions_enabled=True)
    provider = MockManagedBrowserSessionProvider(settings=settings)
    with _task_executor_invocation():
        created = provider.create("https://example.com")
        session_id = created.data["session_id"]
        provider.manage_tabs(session_id, "create")
        provider.manage_tabs(session_id, "switch", "second")
        provider.navigate(session_id, "https://github.com")
        provider.manage_tabs(session_id, "back")
        provider.navigate(session_id, "https://docs.example.com")
        forward = provider.histories[
            provider.selected_tab_ids[session_id]
        ].forward()
    assert forward is None
    assert provider.selected_tab_ids[session_id].endswith("-tab-2")
