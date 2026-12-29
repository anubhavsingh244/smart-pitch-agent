"""Tests for the runtime chat-model factory (Requirement 13)."""

from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from app.agent import llm as llm_module
from app.agent.llm import (
    LLMRequestConfig,
    UnsupportedProviderError,
    build_chat_model,
    classify_provider_error,
    normalize_provider,
    retry_after,
)
from app.config import Settings

KEY = "header-supplied-key-123456"


def config(provider: str, **extra: Any) -> LLMRequestConfig:
    return LLMRequestConfig(provider=provider, model="some-model", api_key=SecretStr(KEY), **extra)


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    captured: list[dict[str, Any]] = []

    def fake_init_chat_model(**kwargs: Any) -> object:
        captured.append(kwargs)
        return object()

    monkeypatch.setattr(llm_module, "init_chat_model", fake_init_chat_model)
    return captured


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("groq", "groq"),
        (" Groq ", "groq"),
        ("GEMINI", "google_genai"),
        ("google_genai", "google_genai"),
        ("OpenAI", "openai"),
        ("azure", "azure_openai"),
        ("Azure_OpenAI", "azure_openai"),
    ],
)
def test_provider_names_and_aliases(raw: str, expected: str) -> None:
    assert normalize_provider(raw) == expected


def test_unsupported_provider_lists_choices_without_echoing_input() -> None:
    with pytest.raises(UnsupportedProviderError) as error:
        normalize_provider("anthropic-secret-name")
    assert "groq" in str(error.value)
    assert "anthropic-secret-name" not in str(error.value)


def test_header_key_is_passed_explicitly(
    calls: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("GROQ_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(name, "decoy-from-environment")
    build_chat_model(config("gemini"), Settings(llm_temperature=0.3, llm_max_retries=4))
    [kwargs] = calls
    assert kwargs["api_key"] == KEY
    assert kwargs["model_provider"] == "google_genai"
    assert kwargs["model"] == "some-model"
    assert kwargs["temperature"] == 0.3
    assert kwargs["max_retries"] == 4


def test_a_new_model_is_built_for_every_request(calls: list[dict[str, Any]]) -> None:
    first = build_chat_model(config("groq"), Settings())
    second = build_chat_model(config("groq"), Settings())
    assert first is not second
    assert len(calls) == 2


def test_azure_uses_endpoint_version_and_deployment(calls: list[dict[str, Any]]) -> None:
    settings = Settings(azure_openai_default_api_version="2024-10-21")
    build_chat_model(config("azure", azure_endpoint="https://example.test"), settings)
    build_chat_model(
        config(
            "azure_openai", azure_endpoint="https://example.test", azure_api_version="2025-01-01"
        ),
        settings,
    )
    assert calls[0]["azure_endpoint"] == "https://example.test"
    assert calls[0]["azure_deployment"] == "some-model"
    assert calls[0]["api_version"] == "2024-10-21"
    assert calls[1]["api_version"] == "2025-01-01"


def test_azure_without_endpoint_is_rejected(calls: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match="endpoint"):
        build_chat_model(config("azure_openai"), Settings())
    assert calls == []


@pytest.mark.parametrize(
    "provider_config",
    [
        config("groq"),
        config("openai"),
        config("gemini"),
        config("azure", azure_endpoint="https://example.openai.azure.com"),
    ],
)
def test_real_provider_classes_accept_the_arguments(provider_config: LLMRequestConfig) -> None:
    """Construct real LangChain models offline; no request is sent."""
    model = build_chat_model(provider_config, Settings())
    assert isinstance(model, BaseChatModel)


def _error(name: str, **attributes: Any) -> Exception:
    error_type = type(name, (Exception,), {})
    error = error_type("provider failure")
    for key, value in attributes.items():
        setattr(error, key, value)
    return error


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (_error("APIStatusError", status_code=401), "auth"),
        (_error("APIStatusError", status_code=403), "auth"),
        (_error("APIStatusError", status_code=429), "rate_limit"),
        (_error("APIStatusError", status_code=500), "other"),
        (_error("ClientError", code=429), "rate_limit"),
        (_error("HTTPError", response=SimpleNamespace(status_code=401)), "auth"),
        (_error("AuthenticationError"), "auth"),
        (_error("ResourceExhausted"), "rate_limit"),
        (_error("TimeoutError"), "other"),
    ],
)
def test_provider_errors_are_classified(error: Exception, kind: str) -> None:
    assert classify_provider_error(error) == kind


def test_retry_after_is_read_from_the_response() -> None:
    error = _error("RateLimitError", response=SimpleNamespace(headers={"retry-after": "7"}))
    assert retry_after(error) == "7"
    assert retry_after(_error("RateLimitError")) is None
