from __future__ import annotations

import ipaddress
import os
import socket
from pathlib import Path

import pytest

import app.config.settings as settings_module
import app.config.cli as config_cli_module
import app.memory.manager as memory_manager_module


class _IsolatedCredentialStore:
    def get(self) -> None:
        return None

    def set(self, _value: str) -> None:
        raise AssertionError("Tests must inject explicit mocked credentials.")

    def delete(self) -> bool:
        return False


@pytest.fixture(autouse=True)
def isolate_personal_runtime_data(monkeypatch, tmp_path) -> None:
    original_getaddrinfo = socket.getaddrinfo
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def local_only_getaddrinfo(host, *args, **kwargs):
        if host is None or str(host).casefold() == "localhost":
            return original_getaddrinfo(host, *args, **kwargs)
        try:
            address = ipaddress.ip_address(str(host))
        except ValueError:
            raise OSError("External network access is disabled during tests.") from None
        if not address.is_loopback:
            raise OSError("External network access is disabled during tests.")
        return original_getaddrinfo(host, *args, **kwargs)

    def require_loopback(address):
        if not isinstance(address, tuple) or not address:
            return
        host = str(address[0])
        if host.casefold() == "localhost":
            return
        try:
            resolved = ipaddress.ip_address(host)
        except ValueError:
            raise OSError("External network access is disabled during tests.") from None
        if not resolved.is_loopback:
            raise OSError("External network access is disabled during tests.")

    def local_only_connect(connection, address):
        require_loopback(address)
        return original_connect(connection, address)

    def local_only_connect_ex(connection, address):
        require_loopback(address)
        return original_connect_ex(connection, address)

    monkeypatch.setattr(socket, "getaddrinfo", local_only_getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", local_only_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", local_only_connect_ex)
    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "jarvis-runtime"))
    monkeypatch.setenv(
        "MEMORY_DATABASE_URL",
        "sqlite:///" + (tmp_path / "memory.sqlite").as_posix(),
    )
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(tmp_path / "jarvis-user-config.json"))
    test_support = str(Path(__file__).parent)
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv(
        "PYTHONPATH",
        test_support
        + (os.pathsep + existing_pythonpath if existing_pythonpath else ""),
    )
    monkeypatch.setenv("AI_PROVIDER", "mock")
    monkeypatch.setenv("AI_OPERATING_MODE", "online")
    monkeypatch.delenv("AI_ONLINE_PROVIDER", raising=False)
    monkeypatch.setenv("AI_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "")
    monkeypatch.setenv("RESEARCH_PROVIDER", "mock")
    monkeypatch.setenv("RESEARCH_ENABLED", "false")
    monkeypatch.setenv("RESEARCH_FETCH_ENABLED", "false")
    monkeypatch.setenv("VISION_ENABLED", "false")
    monkeypatch.setenv("VOICE_ENABLED", "false")
    monkeypatch.setattr(
        settings_module,
        "ENV_PATH",
        tmp_path / "no-private-env",
    )
    monkeypatch.setattr(
        memory_manager_module,
        "LEGACY_MEMORY_DATABASE_PATH",
        tmp_path / "legacy-memory.sqlite",
    )
    monkeypatch.setattr(
        settings_module,
        "WindowsCredentialStore",
        _IsolatedCredentialStore,
    )
    monkeypatch.setattr(
        config_cli_module,
        "WindowsCredentialStore",
        _IsolatedCredentialStore,
    )
