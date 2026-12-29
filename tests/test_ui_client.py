"""Tests for the Advisor UI's HTTP client (Requirement 16)."""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from ui.api_client import ApiClient, ApiError, LLMSettings

KEY = "gsk_ui_client_test_key_0123456789"
Handler = Callable[[httpx.Request], httpx.Response]


def groq(**overrides: Any) -> LLMSettings:
    values = {"provider": "groq", "model": "openai/gpt-oss-120b", "api_key": KEY, **overrides}
    return LLMSettings(**values)


def client_for(handler: Handler) -> ApiClient:
    return ApiClient("http://api.test/", transport=httpx.MockTransport(handler))


def test_headers_carry_the_runtime_llm_settings() -> None:
    assert groq(model=" openai/gpt-oss-120b ").headers() == {
        "X-LLM-Provider": "groq",
        "X-LLM-Model": "openai/gpt-oss-120b",
        "X-LLM-API-Key": KEY,
    }


def test_azure_headers_add_the_endpoint_and_version() -> None:
    settings = groq(
        provider="azure_openai",
        model="pitch-deployment",
        azure_endpoint=" https://example.openai.azure.com ",
        azure_api_version="2025-01-01",
    )
    headers = settings.headers()
    assert headers["X-LLM-Azure-Endpoint"] == "https://example.openai.azure.com"
    assert headers["X-LLM-Azure-API-Version"] == "2025-01-01"
    assert "X-LLM-Azure-API-Version" not in groq(provider="azure_openai").headers()


def test_missing_settings_are_named() -> None:
    assert groq().missing() == []
    assert groq(api_key="   ", model="").missing() == ["model", "API key"]
    assert groq(provider="azure_openai").missing() == ["Azure endpoint"]


def test_the_key_is_left_out_of_the_repr() -> None:
    assert KEY not in repr(groq())


def test_generate_sends_the_headers_and_returns_the_body() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["key"] = request.headers["X-LLM-API-Key"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"thread_id": "t-1", "status": "awaiting_approval"})

    result = client_for(handler).generate(7, groq())
    assert result == {"thread_id": "t-1", "status": "awaiting_approval"}
    assert seen == {"path": "/pitches/generate", "key": KEY, "body": {"customer_id": 7}}


def test_approve_sends_null_when_the_text_is_unchanged() -> None:
    bodies: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append((request.url.path, json.loads(request.content)))
        assert "X-LLM-API-Key" not in request.headers
        return httpx.Response(200, json={"status": "approved", "pitch_id": 3})

    client_for(handler).approve("t-1", None)
    assert bodies == [("/pitches/t-1/approve", {"edited_pitch": None})]


def test_a_noncompliant_edit_carries_its_issues() -> None:
    issue = {"code": "PROHIBITED_CLAIM", "detail": "Contains the prohibited claim 'risk-free'."}

    def handler(request: httpx.Request) -> httpx.Response:
        error = {
            "code": "edited_pitch_noncompliant",
            "message": "The edited pitch failed compliance checks.",
            "request_id": "req-1",
            "details": [issue],
        }
        return httpx.Response(422, json={"error": error})

    with pytest.raises(ApiError) as error:
        client_for(handler).approve("t-1", "It is risk-free.")
    assert error.value.code == "edited_pitch_noncompliant"
    assert error.value.status == 422
    assert error.value.details == [issue]


def test_graphql_errors_use_the_extension_code() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        error = {"message": "Customer not found.", "extensions": {"code": "NOT_FOUND"}}
        return httpx.Response(200, json={"data": {"customer": None}, "errors": [error]})

    with pytest.raises(ApiError) as error:
        client_for(handler).customer_details("999")
    assert (error.value.code, error.value.message) == ("NOT_FOUND", "Customer not found.")


def test_graphql_data_is_returned() -> None:
    customers = [{"id": "1", "customerRef": "CUST-0001"}]

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["variables"] == {"limit": 100}
        return httpx.Response(200, json={"data": {"customers": customers}})

    assert client_for(handler).customers() == customers


def test_an_unreachable_api_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(ApiError) as error:
        client_for(handler).customers()
    assert error.value.code == "api_unreachable"


def test_errors_without_a_json_body_use_the_status() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="Bad gateway")

    with pytest.raises(ApiError) as error:
        client_for(handler).generate(7, groq())
    assert (error.value.code, error.value.status) == ("http_502", 502)
