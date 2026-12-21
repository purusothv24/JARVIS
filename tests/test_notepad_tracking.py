"""Synthetic Windows Notepad scenarios, no real application launches."""
import unittest
from types import SimpleNamespace
from datetime import datetime, timezone, timedelta
from app.computer.application_launch import ApplicationRegistry, WindowsApplicationLaunchProvider
from app.computer.application_lifecycle import (ApplicationLifecycleRegistry,
    ApplicationStatusTool, WindowsApplicationStatusProvider, WindowsApplicationCloseProvider)
from app.computer.models import ApplicationWindow
from app.computer.windows import WindowsComputerControlProvider
from app.config.settings import Settings
from app.tool_execution_context import _task_executor_invocation

SYSTEM = r"C:\Windows\System32\notepad.exe"
PACKAGE = r"C:\Program Files\WindowsApps\Microsoft.WindowsNotepad_1_x64__8wekyb3d8bbwe\Notepad\Notepad.exe"


class Desktop:
    started = False
    path = PACKAGE
    sent = None
    launcher_pid = 200
    visible = True

    def list_processes(self, **kwargs):
        return [dict(process_id=200, executable_name="Notepad.exe")] if self.started else []

    def list_windows(self, **kwargs):
        return [ApplicationWindow("77", "", "other", process_id=70)]

    def get_windows_for_process(self, pid, **kwargs):
        return [ApplicationWindow("909", "", "Notepad", process_id=200)] if self.started and self.visible else []

    def get_child_windows(self, hwnd):
        return []

    def get_active_window(self, **kwargs):
        return self.list_windows()[0]

    def get_process_metadata(self, pid, **kwargs):
        if pid != 200:
            return dict(status="unavailable", error_code="process_exited")
        return dict(status="available", process_status="running", executable_path=self.path,
                    process_creation_time=self.created, process_identity="windows-filetime:200")

    def launch(self, *args, **kwargs):
        if not self.started:
            self.started = True
            self.created = (datetime.now(timezone.utc) + timedelta(milliseconds=1)).isoformat()
        return SimpleNamespace(pid=self.launcher_pid)

    def request_graceful_window_close(self, hwnd, **kwargs):
        self.sent = (hwnd, kwargs["expected_process_id"])
        self.visible = False
        return True


class NotepadTests(unittest.TestCase):
    app_id = "notepad"

    def setUp(self):
        self.settings = Settings(computer_control_enabled=True, computer_windows_inspection_enabled=True,
            computer_windows_visible_windows_enabled=True, computer_application_close_enabled=True,
            computer_applications=[dict(application_id=self.app_id, display_name="Notepad",
                aliases=["Notepad.exe"], executable_path=SYSTEM, process_executable_paths=[PACKAGE], enabled=True)])
        self.apps = ApplicationRegistry.from_settings(self.settings)
        self.app = self.apps.get(self.app_id)
        self.api = Desktop()
        self.provider = WindowsComputerControlProvider(settings=self.settings, platform_name="win32",
                                                       windows_api=self.api)
        self.clock = 0.0
        self.launcher = WindowsApplicationLaunchProvider(platform_name="nt", popen=self.api.launch,
            is_file=lambda p: True, resolve_path=lambda p:p, process_identity_resolver=lambda pid:"launcher",
            application_resolver=self.provider, startup_timeout_seconds=0.3,
            monotonic=lambda:self.clock, sleep=lambda dt:setattr(self, "clock", self.clock + dt))
        self.closer = WindowsApplicationCloseProvider(self.provider)
        self.registry = ApplicationLifecycleRegistry()

    def record(self):
        data = self.launcher.launch(self.app).data
        return self.registry.record_launch(self.app, provider="windows",
            **{key:data[key] for key in ("simulated", "process_id", "process_identity",
               "process_resolution", "process_executable_path", "window_ids", "process_created_during_launch")})

    def test_redirected_same_pid(self):
        with _task_executor_invocation():
            record = self.record()
            self.assertEqual(record.process_executable_path, PACKAGE)
            self.assertEqual(self.closer.prepare(self.app, record).data["window_ids"], ["909"])
            self.assertTrue(self.closer.close(self.app, record, "909").success)
            self.assertEqual(self.api.sent, ("909", 200))

    def test_classic(self):
        self.api.path = SYSTEM
        with _task_executor_invocation():
            self.assertEqual(self.record().window_ids, ("909",))

    def test_delegated(self):
        self.api.launcher_pid = 100
        with _task_executor_invocation():
            self.assertEqual(self.record().process_resolution, "delegated_correlated")

    def test_existing_tab_status_only(self):
        self.api.launcher_pid = 100
        self.api.started = True
        self.api.created = "2020-01-01T00:00:00+00:00"
        with _task_executor_invocation():
            record = self.record()
            self.assertIsNone(record.process_id)
            tool = ApplicationStatusTool(self.apps, self.registry,
                WindowsApplicationStatusProvider(self.provider), settings=self.settings)
            result = tool.execute(query="running", application_id=self.app_id)
            self.assertIn("running", result.message)
            self.assertFalse(self.closer.prepare(self.app, record).success)
            self.assertIsNone(self.api.sent)

    def test_unapproved_path(self):
        self.api.path = r"C:\Other\Notepad.exe"
        with _task_executor_invocation():
            self.assertIsNone(self.record().process_id)


class SharedTrackingTests(NotepadTests):
    """Exercise the same scenarios under an unrelated registry identifier."""

    app_id = "editor"

    def test_exited_launcher_does_not_mask_live_application(self):
        def launch(*args, **kwargs):
            self.api.launch()
            return SimpleNamespace(pid=100, poll=lambda: 0)

        original = self.api.get_process_metadata

        def metadata(pid, **kwargs):
            if pid == 100:
                raise OSError("stale launcher")
            return original(pid, **kwargs)

        self.launcher._popen = launch
        self.api.get_process_metadata = metadata
        with _task_executor_invocation():
            record = self.record()
            self.assertEqual(record.process_id, 200)
            self.assertTrue(self.closer.close(self.app, record, "909").success)
            self.assertEqual(self.api.sent, ("909", 200))
