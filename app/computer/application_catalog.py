from __future__ import annotations

import ntpath
import os
import sys
from collections.abc import Callable
from pathlib import Path, PureWindowsPath
from typing import Any


_APPLICATIONS: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "notepad",
        "Notepad",
        ("Notepad.exe",),
        ("System32\\notepad.exe", "SysWOW64\\notepad.exe"),
    ),
    (
        "calculator",
        "Calculator",
        ("Calc", "Windows Calculator", "Calculator.exe"),
        ("System32\\calc.exe",),
    ),
    (
        "paint",
        "Paint",
        ("Microsoft Paint", "MS Paint", "mspaint.exe"),
        ("System32\\mspaint.exe",),
    ),
    (
        "file-explorer",
        "File Explorer",
        ("Explorer", "Windows Explorer", "explorer.exe"),
        ("explorer.exe", "System32\\explorer.exe"),
    ),
    (
        "chrome",
        "Google Chrome",
        ("Chrome", "Chrome Browser", "chrome.exe"),
        (
            "Google\\Chrome\\Application\\chrome.exe",
            "Google\\Chrome\\Application\\chrome.exe",
        ),
    ),
    (
        "edge",
        "Microsoft Edge",
        ("Edge", "Edge Browser", "msedge.exe"),
        (
            "Microsoft\\Edge\\Application\\msedge.exe",
            "Microsoft\\Edge\\Application\\msedge.exe",
        ),
    ),
    (
        "vscode",
        "Visual Studio Code",
        ("VS Code", "VSCode", "Code", "Code.exe"),
        (
            "Microsoft VS Code\\Code.exe",
            "Programs\\Microsoft VS Code\\Code.exe",
        ),
    ),
)


def discover_windows_applications(
    *,
    platform_name: str | None = None,
    system_root: str | None = None,
    program_files: str | None = None,
    program_files_x86: str | None = None,
    local_app_data: str | None = None,
    is_file: Callable[[str], bool] | None = None,
) -> list[dict[str, Any]]:
    """Return only supported apps found at known, local Windows install paths."""
    if (platform_name or sys.platform) != "win32":
        raise OSError("Application discovery is available only on Windows.")

    system_root = system_root or os.environ.get("SystemRoot", r"C:\Windows")
    program_files = program_files or os.environ.get(
        "ProgramW6432", os.environ.get("ProgramFiles", r"C:\Program Files")
    )
    program_files_x86 = program_files_x86 or os.environ.get(
        "ProgramFiles(x86)", r"C:\Program Files (x86)"
    )
    local_app_data = local_app_data or os.environ.get(
        "LOCALAPPDATA", str(Path.home() / "AppData" / "Local")
    )
    file_exists = is_file or os.path.isfile
    app_data: list[dict[str, Any]] = []

    for application_id, display_name, aliases, relatives in _APPLICATIONS:
        roots: tuple[str, ...]
        if application_id in {"notepad", "calculator", "paint", "file-explorer"}:
            roots = (system_root,)
        elif application_id == "chrome":
            roots = (program_files, program_files_x86, local_app_data)
        elif application_id == "edge":
            roots = (program_files_x86, program_files, local_app_data)
        else:
            roots = (program_files, local_app_data)

        candidates = [
            ntpath.join(root, relative)
            for root in roots
            for relative in relatives
        ]
        if application_id == "paint":
            candidates.extend(_paint_package_candidates(program_files))
        executable = next(
            (path for path in candidates if _is_absolute_local_exe(path) and file_exists(path)),
            None,
        )
        if executable is None:
            continue
        process_executable_paths = []
        if application_id in {"notepad", "calculator"}:
            process_executable_paths = [
                path
                for path in _packaged_application_candidates(
                    program_files,
                    application_id,
                )
                if path.casefold() != executable.casefold() and file_exists(path)
            ]
        app_data.append(
            {
                "application_id": application_id,
                "display_name": display_name,
                "aliases": list(aliases),
                "executable_path": executable,
                "enabled": True,
                "process_executable_paths": process_executable_paths,
            }
        )
    return app_data


def _packaged_application_candidates(
    program_files: str,
    application_id: str,
) -> list[str]:
    package_info = {
        "notepad": (
            "Microsoft.WindowsNotepad_",
            ("Notepad\\Notepad.exe", "Notepad.exe"),
        ),
        "calculator": (
            "Microsoft.WindowsCalculator_",
            ("CalculatorApp.exe", "Calculator.exe"),
        ),
    }.get(application_id)
    if package_info is None:
        return []
    prefix, relative_paths = package_info
    windows_apps = Path(program_files) / "WindowsApps"
    try:
        packages = sorted(
            (
                path
                for path in windows_apps.iterdir()
                if path.is_dir()
                and path.name.startswith(prefix)
                and path.name.endswith("_8wekyb3d8bbwe")
            ),
            reverse=True,
        )
    except OSError:
        return []
    return [
        str(package.joinpath(*PureWindowsPath(relative).parts))
        for package in packages
        for relative in relative_paths
    ]


def _paint_package_candidates(program_files: str) -> list[str]:
    windows_apps = Path(program_files) / "WindowsApps"
    try:
        packages = sorted(
            (
                path
                for path in windows_apps.iterdir()
                if path.is_dir()
                and path.name.startswith("Microsoft.Paint_")
                and path.name.endswith("_8wekyb3d8bbwe")
            ),
            reverse=True,
        )
    except OSError:
        return []
    return [
        str(package / "PaintApp" / "mspaint.exe")
        for package in packages
    ]


def _is_absolute_local_exe(path: str) -> bool:
    normalized = ntpath.normpath(path)
    drive, _ = ntpath.splitdrive(normalized)
    return bool(drive) and ntpath.isabs(normalized) and normalized.casefold().endswith(".exe") and not normalized.startswith("\\\\")
