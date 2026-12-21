from __future__ import annotations

import json
import io
from types import SimpleNamespace

import pytest

from app.ai.exceptions import AuthenticationError
from app.ai.models import MessageRole, ModelMessage, ModelRequest
from app.ai.orchestrator import AIOrchestrator
from app.ai.conversation import ConversationContext, ConversationEngine
from app.ai.providers.gemini_provider import GeminiModelProvider
from app.ai.providers.mock_provider import MockModelProvider
from app.ai.providers.ollama_provider import OllamaModelProvider
from app.config.cli import HYBRID_DEFAULTS, main as config_main
from app.config.credentials import CredentialStoreError
from app.config.settings import Settings
from app.config.user_config import (
    UserConfigStore,
    UserConfigurationError,
    default_user_config_path,
)


class _FakeCredentialStore:
    def __init__(self, value: str | None = None, *, fail: bool = False) -> None:
        self.value = value
        self.fail = fail
        self.writes: list[str] = []
        self.read_count = 0

    def get(self) -> str | None:
        self.read_count += 1
        if self.fail:
            raise CredentialStoreError("secure store failure")
        return self.value

    def set(self, value: str) -> None:
        if self.fail:
            raise CredentialStoreError("secure store failure")
        self.value = value
        self.writes.append(value)

    def delete(self) -> bool:
        if self.fail:
            raise CredentialStoreError("secure store failure")
        if self.value is None:
            return False
        self.value = None
        return True


def _clear_ai_environment(monkeypatch) -> None:
    for key in (
        "AI_PROVIDER",
        "AI_ONLINE_PROVIDER",
        "AI_OFFLINE_PROVIDER",
        "AI_OPERATING_MODE",
        "AI_LOCAL_FALLBACK_ENABLED",
        "AI_TIMEOUT",
        "AI_ONLINE_TIMEOUT",
        "AI_OFFLINE_TIMEOUT",
        "GEMINI_MODEL",
        "GEMINI_API_KEY",
        "OLLAMA_MODEL",
        "OLLAMA_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)


def _request() -> ModelRequest:
    return ModelRequest(
        messages=[ModelMessage(MessageRole.USER, "hello")],
        model="",
    )


def test_persistent_settings_survive_reloads_and_keep_other_user_values(
    tmp_path, monkeypatch
) -> None:
    _clear_ai_environment(monkeypatch)
    store = UserConfigStore(tmp_path / "jarvis-config.json")
    store.path.write_text(
        json.dumps({"theme": "dark", "settings": {"language": "en-US"}}),
        encoding="utf-8",
    )
    store.update(HYBRID_DEFAULTS)
    credential_store = _FakeCredentialStore("synthetic-secret")

    first = Settings.from_env(
        user_config_store=store,
        credential_store=credential_store,
    )
    second = Settings.from_env(
        user_config_store=UserConfigStore(store.path),
        credential_store=credential_store,
    )

    assert first.ai_operating_mode == second.ai_operating_mode == "hybrid"
    assert first.ai_provider == second.ai_provider == "gemini"
    assert first.gemini_api_key == "synthetic-secret"
    assert second.ai_offline_timeout == 60.0
    saved = json.loads(store.path.read_text(encoding="utf-8"))
    assert saved["theme"] == "dark"
    assert saved["settings"]["language"] == "en-US"
    assert "gemini_api_key" not in store.path.read_text(encoding="utf-8")


def test_default_user_configuration_path_is_under_local_app_data(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.delenv("JARVIS_CONFIG_PATH", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalAppData"))

    path = default_user_config_path()

    assert path == tmp_path / "LocalAppData" / "JARVIS" / "config.json"
    assert "PROJECTS" not in str(path)


def test_persistent_hybrid_settings_construct_actual_configured_providers(
    tmp_path, monkeypatch
) -> None:
    _clear_ai_environment(monkeypatch)
    import app.ai.providers.gemini_provider as gemini_module

    class FakeClient:
        def __init__(self, *, api_key: str, http_options: object) -> None:
            self.api_key = api_key
            self.http_options = http_options
            self.interactions = object()

    monkeypatch.setattr(
        gemini_module,
        "genai",
        SimpleNamespace(Client=FakeClient),
    )
    monkeypatch.setattr(
        gemini_module,
        "types",
        SimpleNamespace(HttpOptions=lambda **kwargs: kwargs),
    )
    store = UserConfigStore(tmp_path / "jarvis-config.json")
    store.update(HYBRID_DEFAULTS)
    settings = Settings.from_env(
        user_config_store=store,
        credential_store=_FakeCredentialStore("synthetic-secret"),
    )
    orchestrator = AIOrchestrator(settings=settings)
    local_provider = orchestrator._get_offline_provider()

    assert isinstance(orchestrator.provider, GeminiModelProvider)
    assert orchestrator.provider.model == "gemini-3.1-flash-lite"
    assert isinstance(local_provider, OllamaModelProvider)
    assert local_provider.model == "qwen2.5:1.5b"


def test_persistent_offline_mode_does_not_read_online_credentials(
    tmp_path, monkeypatch
) -> None:
    _clear_ai_environment(monkeypatch)
    store = UserConfigStore(tmp_path / "jarvis-config.json")
    store.update(
        {
            "ai_operating_mode": "offline",
            "ai_provider": "gemini",
            "ai_online_provider": "gemini",
            "ai_offline_provider": "ollama",
            "ollama_model": "local-test",
        }
    )
    credential_store = _FakeCredentialStore(fail=True)

    settings = Settings.from_env(
        user_config_store=store,
        credential_store=credential_store,
    )
    orchestrator = AIOrchestrator(settings=settings)

    assert isinstance(orchestrator.provider, OllamaModelProvider)
    assert orchestrator.provider.model == "local-test"
    assert credential_store.read_count == 0


def test_environment_and_cli_overrides_precede_saved_settings(
    tmp_path, monkeypatch
) -> None:
    _clear_ai_environment(monkeypatch)
    store = UserConfigStore(tmp_path / "jarvis-config.json")
    store.update(HYBRID_DEFAULTS)
    monkeypatch.setenv("AI_PROVIDER", "mock")
    monkeypatch.setenv("AI_OPERATING_MODE", "offline")
    environment_settings = Settings.from_env(
        user_config_store=store,
        credential_store=_FakeCredentialStore(fail=True),
    )
    cli_settings = Settings.from_env(
        cli_overrides={
            "ai_provider": "gemini",
            "ai_online_provider": "gemini",
            "ai_operating_mode": "hybrid",
        },
        user_config_store=store,
        credential_store=_FakeCredentialStore("synthetic-secret"),
    )

    assert environment_settings.ai_provider == "mock"
    assert environment_settings.ai_online_provider == "mock"
    assert environment_settings.ai_operating_mode == "offline"
    assert cli_settings.ai_operating_mode == "hybrid"
    assert cli_settings.ai_online_provider == "gemini"


def test_user_settings_override_project_dotenv_values(
    tmp_path, monkeypatch
) -> None:
    _clear_ai_environment(monkeypatch)
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "AI_PROVIDER=mock\nAI_OPERATING_MODE=ONLINE\nAI_TIMEOUT=10.0\n",
        encoding="utf-8",
    )
    import app.config.settings as settings_module

    monkeypatch.setattr(settings_module, "ENV_PATH", dotenv)
    store = UserConfigStore(tmp_path / "jarvis-config.json")
    store.update(HYBRID_DEFAULTS)
    settings = Settings.from_env(
        user_config_store=store,
        credential_store=_FakeCredentialStore("synthetic-secret"),
    )

    assert settings.ai_provider == "gemini"
    assert settings.ai_operating_mode == "hybrid"
    assert settings.ai_timeout == 60.0
    assert "GEMINI_API_KEY" not in __import__("os").environ


def test_process_credentials_override_secure_storage_without_being_saved(
    tmp_path, monkeypatch
) -> None:
    _clear_ai_environment(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-environment-key")
    store = UserConfigStore(tmp_path / "jarvis-config.json")
    store.update(HYBRID_DEFAULTS)
    credential_store = _FakeCredentialStore("synthetic-vault-key")

    settings = Settings.from_env(
        user_config_store=store,
        credential_store=credential_store,
    )

    assert settings.gemini_api_key == "synthetic-environment-key"
    assert credential_store.read_count == 0
    assert "synthetic-environment-key" not in store.path.read_text(encoding="utf-8")
    assert "synthetic-environment-key" not in repr(settings)


def test_credential_never_enters_dialogue_or_exception_output(
    tmp_path, caplog
) -> None:
    secret = "synthetic-private-key-not-dialogue"
    settings = Settings(
        gemini_api_key=secret,
        ai_api_key=secret,
        memory_enabled=False,
        runtime_data_dir=str(tmp_path / "runtime"),
    )
    orchestrator = AIOrchestrator(
        provider=MockModelProvider(name="mock"),
        default_model="mock-model",
        settings=settings,
    )
    engine = ConversationEngine(orchestrator=orchestrator)
    context = ConversationContext("credential-test")

    response = engine.handle_user_message(context, "Hello JARVIS")
    rendered = repr(context.get_messages()) + context.system_instructions[0] + response.content

    assert secret not in repr(settings)
    assert secret not in rendered
    assert secret not in caplog.text


def test_fresh_configuration_remains_mock_without_touching_secure_storage(
    tmp_path, monkeypatch
) -> None:
    _clear_ai_environment(monkeypatch)
    settings = Settings.from_env(
        user_config_store=UserConfigStore(tmp_path / "missing.json"),
        credential_store=_FakeCredentialStore(fail=True),
    )

    assert settings.ai_provider == "mock"
    assert settings.ai_operating_mode == "online"
    assert settings.ai_timeout == 10.0


def test_ai_offline_provider_ollama_passes_normal_environment_validation(
    tmp_path, monkeypatch
) -> None:
    _clear_ai_environment(monkeypatch)
    monkeypatch.setenv("AI_OFFLINE_PROVIDER", "ollama")

    settings = Settings.from_env(
        user_config_store=UserConfigStore(tmp_path / "missing.json"),
        credential_store=_FakeCredentialStore(fail=True),
    )

    assert settings.ai_offline_provider == "ollama"


def test_invalid_ai_offline_provider_still_fails_normal_startup(
    tmp_path, monkeypatch
) -> None:
    _clear_ai_environment(monkeypatch)
    monkeypatch.setenv("AI_OFFLINE_PROVIDER", "mock")

    with pytest.raises(ValueError, match="AI_OFFLINE_PROVIDER must currently be ollama"):
        Settings.from_env(user_config_store=UserConfigStore(tmp_path / "missing.json"))


def test_voice_diagnostic_settings_ignore_conversational_ai_and_credentials(
    tmp_path, monkeypatch
) -> None:
    _clear_ai_environment(monkeypatch)
    monkeypatch.setenv("AI_OFFLINE_PROVIDER", "ollama")
    monkeypatch.setenv("AI_OPERATING_MODE", "hybrid")
    monkeypatch.setenv("AI_ONLINE_PROVIDER", "gemini")
    monkeypatch.setenv("AI_PRIVATE_REQUESTS_LOCAL_ONLY", "not-a-boolean")
    monkeypatch.setenv("REASONING_MODE", "invalid-mode")
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-diagnostic-key")
    monkeypatch.setenv("AI_API_KEY", "synthetic-provider-key")
    credential_store = _FakeCredentialStore(fail=True)

    settings = Settings.from_env(
        user_config_store=UserConfigStore(tmp_path / "missing.json"),
        credential_store=credential_store,
        voice_diagnostics=True,
    )

    assert settings.ai_provider == "mock"
    assert settings.ai_online_provider == "mock"
    assert settings.ai_offline_provider == "ollama"
    assert settings.ai_operating_mode == "offline"
    assert settings.gemini_api_key == ""
    assert settings.ai_api_key == ""
    assert credential_store.read_count == 0


def test_missing_gemini_credential_fails_without_exposing_a_value(
    tmp_path, monkeypatch
) -> None:
    _clear_ai_environment(monkeypatch)
    settings = Settings.from_env(
        user_config_store=UserConfigStore(tmp_path / "missing.json"),
        credential_store=_FakeCredentialStore(),
    )
    settings.ai_provider = "gemini"
    settings.ai_online_provider = "gemini"
    settings.gemini_model = "gemini-test"
    orchestrator = AIOrchestrator(settings=settings)

    with pytest.raises(AuthenticationError, match="GEMINI_API_KEY") as raised:
        orchestrator.generate(_request())
    assert "synthetic" not in str(raised.value)


def test_unavailable_secure_store_has_safe_configuration_error(
    tmp_path, monkeypatch
) -> None:
    _clear_ai_environment(monkeypatch)
    store = UserConfigStore(tmp_path / "jarvis-config.json")
    store.update(HYBRID_DEFAULTS)

    with pytest.raises(UserConfigurationError, match="Secure Gemini credential"):
        Settings.from_env(user_config_store=store, credential_store=_FakeCredentialStore(fail=True))


def test_invalid_persistent_ai_values_fail_with_safe_configuration_errors(
    tmp_path, monkeypatch
) -> None:
    _clear_ai_environment(monkeypatch)
    store = UserConfigStore(tmp_path / "jarvis-config.json")
    store.update({"ai_operating_mode": "unsupported-mode"})

    with pytest.raises(ValueError, match="AI_OPERATING_MODE"):
        Settings.from_env(
            user_config_store=store,
            credential_store=_FakeCredentialStore(),
        )


def test_dotenv_does_not_load_plaintext_ai_credentials(
    tmp_path, monkeypatch
) -> None:
    _clear_ai_environment(monkeypatch)
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "AI_PROVIDER=gemini\n"
        "AI_API_KEY=synthetic-openai-dotenv-secret\n"
        "GEMINI_API_KEY=synthetic-dotenv-secret\n",
        encoding="utf-8",
    )
    import app.config.settings as settings_module

    monkeypatch.setattr(settings_module, "ENV_PATH", dotenv)
    settings = Settings.from_env(
        user_config_store=UserConfigStore(tmp_path / "missing.json"),
        credential_store=_FakeCredentialStore(),
    )

    assert settings.ai_provider == "gemini"
    assert settings.gemini_api_key == ""
    assert settings.ai_api_key == ""
    assert "GEMINI_API_KEY" not in __import__("os").environ


def test_credential_set_replace_remove_and_status_never_echo_values(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    store = _FakeCredentialStore()
    config = UserConfigStore(tmp_path / "jarvis-config.json")
    output: list[str] = []
    errors: list[str] = []
    key = "synthetic-secret-never-print"

    assert config_main(
        ["credential", "set"],
        config_store=config,
        credential_store=store,
        prompt_secret=lambda _prompt: key,
        output=output.append,
        error_output=errors.append,
    ) == 0
    assert store.value == key
    assert key not in "".join(output + errors)

    assert config_main(
        ["credential", "replace"],
        config_store=config,
        credential_store=store,
        prompt_secret=lambda _prompt: "replacement-synthetic-secret",
        output=output.append,
        error_output=errors.append,
    ) == 0
    assert store.value == "replacement-synthetic-secret"

    assert config_main(
        ["credential", "status"],
        config_store=config,
        credential_store=store,
        output=output.append,
        error_output=errors.append,
    ) == 0
    assert output[-1] == "Gemini credential is available in Windows Credential Manager."

    assert config_main(
        ["credential", "remove"],
        config_store=config,
        credential_store=store,
        output=output.append,
        error_output=errors.append,
    ) == 0
    assert store.value is None
    assert not errors


def test_credential_setup_requires_masked_interactive_terminal(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO())
    monkeypatch.setattr("sys.stderr", io.StringIO())
    credential_store = _FakeCredentialStore()
    errors: list[str] = []

    result = config_main(
        ["credential", "set"],
        config_store=UserConfigStore(tmp_path / "config.json"),
        credential_store=credential_store,
        error_output=errors.append,
    )

    assert result == 1
    assert credential_store.writes == []
    assert "interactive terminal" in errors[0]


def test_credential_setup_does_not_copy_environment_value(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-process-environment-secret")
    credential_store = _FakeCredentialStore()
    result = config_main(
        ["credential", "set"],
        config_store=UserConfigStore(tmp_path / "config.json"),
        credential_store=credential_store,
        prompt_secret=lambda _prompt: "separately-entered-synthetic-secret",
        output=lambda _text: None,
    )

    assert result == 0
    assert credential_store.writes == ["separately-entered-synthetic-secret"]
    assert "synthetic-process-environment-secret" not in repr(credential_store.writes)


def test_setup_hybrid_and_show_preserve_config_without_printing_credentials(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    config = UserConfigStore(tmp_path / "jarvis-config.json")
    config.path.write_text(
        json.dumps({"unrelated": {"setting": "preserve"}}),
        encoding="utf-8",
    )
    credentials = _FakeCredentialStore("synthetic-private-value")
    output: list[str] = []

    assert config_main(
        ["setup-hybrid"],
        config_store=config,
        credential_store=credentials,
        output=output.append,
    ) == 0
    assert config.load()["ai_operating_mode"] == "hybrid"
    assert json.loads(config.path.read_text(encoding="utf-8"))["unrelated"] == {
        "setting": "preserve"
    }

    output.clear()
    assert config_main(
        ["show"],
        config_store=config,
        credential_store=credentials,
        output=output.append,
    ) == 0
    rendered = "\n".join(output)
    assert "ai_provider=gemini" in rendered
    assert "gemini_credential=available" in rendered
    assert "synthetic-private-value" not in rendered
    assert "gemini_api_key" not in rendered


def test_user_configuration_rejects_plaintext_credentials_without_echoing_them(
    tmp_path,
) -> None:
    path = tmp_path / "jarvis-config.json"
    secret = "synthetic-config-secret"
    path.write_text(
        json.dumps({"settings": {"GEMINI_API_KEY": secret}}),
        encoding="utf-8",
    )

    with pytest.raises(UserConfigurationError) as raised:
        UserConfigStore(path).load()

    assert secret not in str(raised.value)


def test_user_configuration_rejects_credential_like_values_in_unrelated_fields(
    tmp_path,
) -> None:
    path = tmp_path / "jarvis-config.json"
    secret = "AIzaSy" + "A" * 36
    path.write_text(
        json.dumps({"unrelated_setting": "keep " + secret}),
        encoding="utf-8",
    )

    with pytest.raises(UserConfigurationError) as raised:
        UserConfigStore(path).update({"ai_operating_mode": "hybrid"})

    assert secret not in str(raised.value)


def test_offline_timeout_is_applied_and_online_failure_uses_shorter_timeout(
    tmp_path, monkeypatch
) -> None:
    _clear_ai_environment(monkeypatch)
    settings = Settings(
        ai_operating_mode="hybrid",
        ai_provider="mock",
        ai_online_provider="mock",
        ai_timeout=60.0,
        ai_online_timeout=12.0,
        ai_offline_timeout=60.0,
        ollama_model="local-test",
    )
    orchestrator = AIOrchestrator(settings=settings)
    online = orchestrator._get_online_provider()
    online_request_timeout: list[float] = []

    def fail(request):
        online_request_timeout.append(request.timeout)
        from app.ai.exceptions import ProviderUnavailableError

        raise ProviderUnavailableError("synthetic failure")

    online.generate = fail
    local = orchestrator._get_offline_provider()
    local_request_timeout: list[float] = []

    def local_generate(request):
        local_request_timeout.append(request.timeout)
        from app.ai.models import ModelResponse

        return ModelResponse("local", request.model, "ollama")

    local.generate = local_generate
    response = orchestrator.generate(_request())

    assert response.provider == "ollama"
    assert online_request_timeout == [12.0]
    assert local_request_timeout == [60.0]


def test_hybrid_recovers_to_online_provider_after_local_fallback(
    tmp_path,
) -> None:
    from app.ai.exceptions import ProviderUnavailableError
    from app.ai.interfaces.model_provider import BaseModelProvider
    from app.ai.models import ModelResponse
    from app.ai.registry import ProviderRegistry

    class OnlineProvider(BaseModelProvider):
        def __init__(self) -> None:
            super().__init__(name="gemini")
            self.attempts = 0

        def generate(self, request: ModelRequest) -> ModelResponse:
            self.attempts += 1
            if self.attempts == 1:
                raise ProviderUnavailableError("synthetic outage")
            return ModelResponse("online recovered", request.model, self.name)

    class LocalProvider(BaseModelProvider):
        def __init__(self) -> None:
            super().__init__(name="ollama")
            self.attempts = 0

        def generate(self, request: ModelRequest) -> ModelResponse:
            self.attempts += 1
            return ModelResponse("local fallback", request.model, self.name)

    online = OnlineProvider()
    local = LocalProvider()
    registry = ProviderRegistry()
    registry.register(online)
    registry.register(local)
    settings = Settings(
        ai_operating_mode="hybrid",
        ai_provider="gemini",
        ai_online_provider="gemini",
        ai_offline_provider="ollama",
        gemini_model="gemini-test",
        ollama_model="local-test",
    )
    orchestrator = AIOrchestrator(registry=registry, settings=settings)

    fallback = orchestrator.generate(_request())
    recovered = orchestrator.generate(_request())

    assert fallback.content == "local fallback"
    assert recovered.content == "online recovered"
    assert online.attempts == 2
    assert local.attempts == 1
