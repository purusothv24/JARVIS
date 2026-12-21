from __future__ import annotations

import ntpath
import os

import pytest

from app.computer.application_catalog import discover_windows_applications
from app.computer.application_launch import ApplicationRegistry
from app.config.cli import main as config_main
from app.config.settings import Settings
from app.config.user_config import UserConfigStore


def test_discovery_uses_supported_aliases_and_only_existing_known_paths() -> None:
    system_root = r"C:\Windows"
    program_files = r"C:\Program Files"
    program_files_x86 = r"C:\Program Files (x86)"
    local_app_data = r"C:\Users\Tester\AppData\Local"
    installed = {
        ntpath.join(system_root, "System32", "notepad.exe"),
        ntpath.join(system_root, "System32", "calc.exe"),
        ntpath.join(system_root, "System32", "mspaint.exe"),
        ntpath.join(system_root, "explorer.exe"),
        ntpath.join(program_files, "Google", "Chrome", "Application", "chrome.exe"),
        ntpath.join(program_files_x86, "Microsoft", "Edge", "Application", "msedge.exe"),
        ntpath.join(local_app_data, "Programs", "Microsoft VS Code", "Code.exe"),
    }

    discovered = discover_windows_applications(
        platform_name="win32",
        system_root=system_root,
        program_files=program_files,
        program_files_x86=program_files_x86,
        local_app_data=local_app_data,
        is_file=lambda path: path in installed,
    )
    registry = ApplicationRegistry.from_settings(
        Settings(memory_enabled=False, computer_applications=discovered)
    )

    assert {application.application_id for application in registry.entries()} == {
        "notepad",
        "calculator",
        "paint",
        "file-explorer",
        "chrome",
        "edge",
        "vscode",
    }
    assert registry.resolve("VS Code")[0].application_id == "vscode"
    assert registry.resolve("Explorer")[0].application_id == "file-explorer"
    assert registry.resolve("MS Paint")[0].application_id == "paint"
    assert registry.resolve("Open Notepad")[1] == "unknown"
    assert registry.resolve("Outlook")[1] == "unknown"


def test_discovery_adds_only_existing_packaged_notepad_and_calculator_process_paths(
    tmp_path,
) -> None:
    program_files = tmp_path / "Program Files"
    notepad_package = (
        program_files
        / "WindowsApps"
        / "Microsoft.WindowsNotepad_11.0_8wekyb3d8bbwe"
        / "Notepad"
    )
    calculator_package = (
        program_files
        / "WindowsApps"
        / "Microsoft.WindowsCalculator_11.0_8wekyb3d8bbwe"
    )
    notepad_package.mkdir(parents=True)
    calculator_package.mkdir(parents=True)
    notepad_exe = notepad_package / "Notepad.exe"
    calculator_exe = calculator_package / "CalculatorApp.exe"
    notepad_exe.touch()
    calculator_exe.touch()
    known_launchers = {
        r"C:\Windows\System32\notepad.exe",
        r"C:\Windows\System32\calc.exe",
    }

    discovered = discover_windows_applications(
        platform_name="win32",
        system_root=r"C:\Windows",
        program_files=str(program_files),
        program_files_x86=r"C:\Program Files (x86)",
        local_app_data=r"C:\Users\Tester\AppData\Local",
        is_file=lambda path: path in known_launchers or path in {
            str(notepad_exe), str(calculator_exe)
        },
    )
    # Verify actual discovery before projecting POSIX temporary paths onto
    # a Windows drive for the platform-independent registry validator.
    expected = {"notepad": notepad_exe, "calculator": calculator_exe}
    for item in discovered:
        package = expected[item["application_id"]]
        assert item["process_executable_paths"] == [str(package)]
        if os.name != "nt":
            item["process_executable_paths"] = [ntpath.normpath("C:" + str(package))]
    if os.name != "nt":
        notepad_exe = ntpath.normpath("C:" + str(notepad_exe))
        calculator_exe = ntpath.normpath("C:" + str(calculator_exe))
    registry = ApplicationRegistry.from_settings(
        Settings(memory_enabled=False, computer_applications=discovered)
    )

    assert registry.get("notepad").process_executable_paths == (str(notepad_exe),)
    assert registry.get("calculator").process_executable_paths == (
        str(calculator_exe),
    )


def test_discovery_does_not_infer_missing_installations_or_run_off_windows() -> None:
    assert discover_windows_applications(
        platform_name="win32",
        system_root=r"C:\Windows",
        program_files=r"C:\Program Files",
        program_files_x86=r"C:\Program Files (x86)",
        local_app_data=r"C:\Users\Tester\AppData\Local",
        is_file=lambda _path: False,
    ) == []
    with pytest.raises(OSError, match="only on Windows"):
        discover_windows_applications(platform_name="linux")


def test_application_setup_persists_only_application_preferences(tmp_path) -> None:
    store = UserConfigStore(tmp_path / "jarvis.json")
    custom_application = {
        "application_id": "custom",
        "display_name": "Custom Tool",
        "aliases": ["Custom"],
        "executable_path": r"C:\Apps\Custom.exe",
        "enabled": True,
    }
    store.update(
        {
            "stt_beam_size": 5,
            "ai_offline_provider": "ollama",
            "computer_applications": [custom_application],
        }
    )
    applications = [
        {
            "application_id": "notepad",
            "display_name": "Notepad",
            "aliases": ["Notepad.exe"],
            "executable_path": r"C:\Windows\System32\notepad.exe",
            "enabled": True,
        }
    ]
    output: list[str] = []

    result = config_main(
        ["applications", "setup"],
        config_store=store,
        application_discoverer=lambda: applications,
        output=output.append,
    )

    saved = store.load()
    assert result == 0
    assert saved["computer_applications"] == [custom_application, *applications]
    assert saved["computer_application_launch_enabled"] is True
    assert saved["computer_application_launch_provider"] == "windows"
    assert saved["computer_application_close_enabled"] is True
    assert saved["computer_windows_visible_windows_enabled"] is True
    assert saved["computer_windows_window_titles_enabled"] is False
    assert saved["stt_beam_size"] == 5
    assert saved["ai_offline_provider"] == "ollama"
    assert any("Notepad" in line for line in output)


def test_application_setup_with_no_discoveries_does_not_change_config(tmp_path) -> None:
    store = UserConfigStore(tmp_path / "jarvis.json")
    store.update({"stt_beam_size": 5})
    output: list[str] = []

    result = config_main(
        ["applications", "setup"],
        config_store=store,
        application_discoverer=lambda: [],
        output=output.append,
    )

    assert result == 1
    assert store.load() == {"stt_beam_size": 5}
    assert "No supported Windows applications" in output[0]


def test_persisted_application_setup_is_loaded_by_settings(tmp_path, monkeypatch) -> None:
    store = UserConfigStore(tmp_path / "jarvis.json")
    applications = [
        {
            "application_id": "notepad",
            "display_name": "Notepad",
            "aliases": ["Notepad.exe"],
            "executable_path": r"C:\Windows\System32\notepad.exe",
            "enabled": True,
        }
    ]
    store.update(
        {
            "computer_applications": applications,
            "computer_application_launch_enabled": True,
            "computer_application_launch_provider": "windows",
            "computer_application_close_enabled": True,
            "computer_windows_inspection_enabled": True,
            "computer_windows_visible_windows_enabled": True,
            "computer_windows_window_titles_enabled": False,
        }
    )
    for key in (
        "COMPUTER_APPLICATIONS",
        "COMPUTER_APPLICATION_LAUNCH_ENABLED",
        "COMPUTER_APPLICATION_LAUNCH_PROVIDER",
        "COMPUTER_APPLICATION_CLOSE_ENABLED",
        "COMPUTER_WINDOWS_INSPECTION_ENABLED",
        "COMPUTER_WINDOWS_VISIBLE_WINDOWS_ENABLED",
        "COMPUTER_WINDOWS_WINDOW_TITLES_ENABLED",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = Settings.from_env(user_config_store=store)

    assert settings.computer_applications == applications
    assert settings.computer_application_launch_enabled is True
    assert settings.computer_application_launch_provider == "windows"
    assert settings.computer_application_close_enabled is True
    assert settings.computer_windows_inspection_enabled is True
    assert settings.computer_windows_visible_windows_enabled is True
    assert settings.computer_windows_window_titles_enabled is False
