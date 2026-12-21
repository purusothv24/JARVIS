"""Synthetic Windows desktop. No real applications, credentials or devices."""
import unittest
from types import SimpleNamespace
from datetime import datetime, timezone, timedelta

from app.computer.application_launch import ApplicationRegistry, WindowsApplicationLaunchProvider
from app.computer.application_lifecycle import ApplicationLifecycleRegistry, WindowsApplicationCloseProvider
from app.computer.models import ApplicationWindow
from app.computer.windows import WindowsComputerControlProvider
from app.config.settings import Settings
from app.tool_execution_context import _task_executor_invocation

CALC = r"C:\Windows\System32\calc.exe"
PACKAGE = r"C:\Program Files\WindowsApps\Microsoft.WindowsCalculator_1_x64__8wekyb3d8bbwe\CalculatorApp.exe"


class Desktop:
    started = False
    visible = True
    transient = False
    failed = False
    identity = "windows-filetime:200"
    path = PACKAGE
    sent = None
    hwnd = "909"

    def list_processes(self, *, max_count):
        if self.started and (self.transient or self.failed):
            self.transient = False
            raise OSError("snapshot interrupted")
        rows = [dict(process_id=0, executable_name="System Idle Process"),
                dict(process_id=70, executable_name="Other.exe")]
        if self.started:
            rows.append(dict(process_id=200, executable_name="CalculatorApp.exe"))
        return rows

    def list_windows(self, **kwargs):
        rows = [ApplicationWindow("77", "", "other", process_id=70)]
        if self.started and self.visible:
            rows.append(ApplicationWindow(self.hwnd, "", "host", process_id=90, visible=True))
        return rows

    def get_child_windows(self, hwnd):
        return [ApplicationWindow("888", "", "calc", process_id=200)] if hwnd == self.hwnd else []

    def get_active_window(self, **kwargs):
        return self.list_windows()[0]

    def get_process_metadata(self, pid, **kwargs):
        if pid == 100:
            return dict(status="unavailable", error_code="process_exited")
        if pid != 200:
            return dict(status="unavailable", error_code="access_denied")
        return dict(status="available", process_status="running", executable_path=self.path,
                    process_creation_time=self.created, process_identity=self.identity)

    def launch(self, *args, **kwargs):
        self.started = True
        self.created = (datetime.now(timezone.utc) + timedelta(milliseconds=1)).isoformat()
        return SimpleNamespace(pid=100)

    def request_graceful_window_close(self, hwnd, **kwargs):
        self.sent = (hwnd, kwargs["expected_process_id"])
        self.visible = False
        return True


class CalculatorTests(unittest.TestCase):
    def setUp(self):
        settings = Settings(computer_control_enabled=True, computer_windows_inspection_enabled=True,
            computer_windows_visible_windows_enabled=True, computer_application_close_enabled=True,
            computer_applications=[dict(application_id="calculator", display_name="Calculator",
                aliases=["Calc"], executable_path=CALC, process_executable_paths=[PACKAGE], enabled=True)])
        self.app = ApplicationRegistry.from_settings(settings).get("calculator")
        self.api = Desktop()
        self.provider = WindowsComputerControlProvider(settings=settings, platform_name="win32",
                                                       windows_api=self.api)
        self.clock = 0.0
        self.launcher = WindowsApplicationLaunchProvider(platform_name="nt", popen=self.api.launch,
            is_file=lambda p: True, resolve_path=lambda p:p, process_identity_resolver=lambda pid:"launcher",
            application_resolver=self.provider, startup_timeout_seconds=0.3,
            monotonic=lambda:self.clock, sleep=lambda dt:setattr(self, "clock", self.clock + dt))
        self.closer = WindowsApplicationCloseProvider(self.provider)

    def record(self):
        data = self.launcher.launch(self.app).data
        return ApplicationLifecycleRegistry().record_launch(self.app, provider="windows",
            **{key:data[key] for key in ("simulated", "process_id", "process_identity",
               "process_resolution", "process_executable_path", "window_ids", "process_created_during_launch")})

    def test_hosted_lifecycle(self):
        with _task_executor_invocation():
            record = self.record()
            self.assertEqual(record.process_resolution, "delegated_correlated")
            self.assertEqual(record.process_id, 200)
            self.assertEqual(record.window_ids, ("909",))
            self.api.hwnd = "920"
            status = self.provider.inspect_authorized_process(200, expected_executable_path=PACKAGE,
                expected_process_identity=self.api.identity, application_id="calculator")
            self.assertEqual(status.data["window_status"], "visible")
            self.assertEqual(self.closer.prepare(self.app, record).data["window_ids"], ["920"])
            self.assertEqual(self.closer.close(self.app, record, "920").data["window_status"], "closed")
            self.assertEqual(self.api.sent, ("920", 200))

    def test_interrupted_first_poll(self):
        self.api.transient = True
        with _task_executor_invocation():
            self.assertEqual(self.record().process_id, 200)
            self.assertGreater(self.clock, 0)

    def test_persistent_failure(self):
        self.api.failed = True
        with _task_executor_invocation():
            record = self.record()
            self.assertIsNone(record.process_id)
            self.assertFalse(self.closer.prepare(self.app, record).success)
            self.assertAlmostEqual(self.clock, 0.3)

    def test_unapproved_path(self):
        self.api.path = r"C:\Other\CalculatorApp.exe"
        with _task_executor_invocation():
            self.assertIsNone(self.record().process_id)

    def test_pid_reuse(self):
        with _task_executor_invocation():
            record = self.record()
            self.assertTrue(self.closer.prepare(self.app, record).success)
            self.api.identity = "different"
            self.assertFalse(self.closer.close(self.app, record, "909").success)
            self.assertIsNone(self.api.sent)

    def test_idle_filtered(self):
        self.api.started = True
        self.assertEqual(self.provider._application_process_candidate_ids(self.api, [PACKAGE]), [200])

    def test_invalid_process_ids(self):
        for invalid in (-1, False, None):
            self.api.list_processes = lambda **kw: [dict(process_id=invalid, executable_name="calc.exe")]
            with self.assertRaises(ValueError):
                self.provider._application_process_candidate_ids(self.api, [CALC])

    def test_no_new_window(self):
        self.api.visible = False
        with _task_executor_invocation():
            self.assertFalse(self.closer.prepare(self.app, self.record()).success)

    def test_empty_child_enumeration(self):
        import ctypes
        from unittest.mock import Mock, patch
        from app.computer.windows import _WindowsDesktopApi
        adapter = _WindowsDesktopApi.__new__(_WindowsDesktopApi)
        adapter._user32 = SimpleNamespace(IsWindow=lambda h: True, EnumChildWindows=Mock(return_value=0))
        with patch.object(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE, create=True):
            self.assertEqual(adapter.get_child_windows("99"), [])
