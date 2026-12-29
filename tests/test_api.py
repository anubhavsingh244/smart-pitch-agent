"""REST API tests: LLM headers, error mapping, approval, health, and log hygiene."""

import itertools
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import structlog
from fastapi import FastAPI
from sqlalchemy.exc import OperationalError

from app.agent.compliance import ComplianceIssue, IssueCode
from app.agent.llm import LLMRequestConfig
from app.main import AppServices, create_app
from app.observability import configure_logging, reset_secrets
from app.pitch_service import (
    CustomerNotFound,
    EditedPitchNotCompliant,
    LLMProviderError,
    NotAwaitingApproval,
    ThreadNotFound,
)
from tests.fakes import FakeRedis, UnavailableRedis
from tests.support import make_settings

API_KEY = "sk-live-api-test-0123456789abcdef"
HEADERS = {
    "X-LLM-API-Key": API_KEY,
    "X-LLM-Provider": "groq",
    "X-LLM-Model": "llama-3.3-70b-versatile",
}
THREAD = "6f1c2b9e-1a2b-4c3d-8e9f-0123456789ab"
GENERATED = {
    "thread_id": THREAD,
    "status": "awaiting_approval",
    "pitch_id": None,
    "eligibility": {"eligible": [], "ineligible": []},
    "draft": {"headline": "Hello", "body": "Text [1]."},
    "sources": [],
    "compliance": {"passed": True, "attempts": 1, "history": []},
    "metrics": {"generation_latency_ms": 12, "llm_calls": 1},
}
APPROVED = {
    "thread_id": THREAD,
    "pitch_id": 5,
    "status": "approved",
    "advisor_edited": False,
    "final_text": "Text [1].",
    "sources": [],
    "generation_latency_ms": 12,
}
MISSING_COMBINATIONS = [
    combination for size in (1, 2, 3) for combination in itertools.combinations(HEADERS, size)
]


class FakePitchService:
    def __init__(self) -> None:
        self.generate_calls: list[tuple[int, LLMRequestConfig]] = []
        self.approve_calls: list[tuple[str, str | None]] = []
        self.generate_error: Exception | None = None
        self.approve_error: Exception | None = None

    async def generate(self, customer_id: int, llm_config: LLMRequestConfig) -> dict[str, Any]:
        self.generate_calls.append((customer_id, llm_config))
        # Deliberately log the raw key to prove the redaction processor removes it.
        key = llm_config.api_key.get_secret_value()
        structlog.get_logger("fake").info("fake.generate", leaked=key)
        if self.generate_error is not None:
            raise self.generate_error
        return GENERATED

    async def approve(self, thread_id: str, edited_pitch: str | None) -> dict[str, Any]:
        self.approve_calls.append((thread_id, edited_pitch))
        if self.approve_error is not None:
            raise self.approve_error
        return APPROVED


class FakeSession:
    def __init__(self, healthy: bool) -> None:
        self.healthy = healthy

    async def __aenter__(self) -> "FakeSession":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    async def execute(self, statement: object) -> None:
        if not self.healthy:
            raise OSError("database is down")

    async def scalar(self, statement: object) -> int:
        if not self.healthy:
            raise OSError("database is down")
        return 1


def make_app(service: FakePitchService, *, database_up: bool = True, redis: Any = None) -> FastAPI:
    def session_factory() -> FakeSession:
        return FakeSession(database_up)

    services = AppServices(
        settings=make_settings(),
        session_factory=session_factory,  # type: ignore[arg-type]
        redis=redis if redis is not None else FakeRedis(),
        embedder=object(),
        pitch_service=service,
    )
    return create_app(services)


@pytest.fixture
def service() -> FakePitchService:
    return FakePitchService()


@pytest.fixture
async def client(service: FakePitchService) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=make_app(service), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


async def generate(client: httpx.AsyncClient, headers: dict[str, str]) -> httpx.Response:
    return await client.post("/pitches/generate", json={"customer_id": 7}, headers=headers)


@pytest.mark.parametrize("blank", [False, True])
@pytest.mark.parametrize("missing", MISSING_COMBINATIONS)
async def test_missing_llm_headers_are_rejected(
    client: httpx.AsyncClient,
    service: FakePitchService,
    missing: tuple[str, ...],
    blank: bool,
) -> None:
    headers = dict(HEADERS)
    for name in missing:
        if blank:
            headers[name] = "   "
        else:
            del headers[name]
    response = await generate(client, headers)
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "missing_llm_headers"
    assert error["details"] == list(missing)
    assert service.generate_calls == []


async def test_unsupported_provider_is_rejected(
    client: httpx.AsyncClient,
    service: FakePitchService,
) -> None:
    response = await generate(client, {**HEADERS, "X-LLM-Provider": "cohere"})
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "unsupported_llm_provider"
    assert error["details"] == ["groq", "google_genai", "openai", "azure_openai"]
    assert service.generate_calls == []


async def test_azure_requires_an_endpoint(client: httpx.AsyncClient) -> None:
    response = await generate(client, {**HEADERS, "X-LLM-Provider": "azure"})
    assert response.status_code == 400
    assert response.json()["error"]["details"] == ["X-LLM-Azure-Endpoint"]


async def test_generate_passes_a_normalized_config(
    client: httpx.AsyncClient,
    service: FakePitchService,
) -> None:
    headers = {**HEADERS, "X-LLM-Provider": "Gemini", "X-Request-ID": "req-42"}
    response = await generate(client, headers)
    assert response.status_code == 200
    body = response.json()
    assert body["thread_id"] == THREAD
    assert body["status"] == "awaiting_approval"
    assert body["metrics"]["llm_calls"] == 1
    [(customer_id, config)] = service.generate_calls
    assert customer_id == 7
    assert config.provider == "google_genai"
    assert config.api_key.get_secret_value() == API_KEY
    assert API_KEY not in response.text
    assert response.headers["X-Request-ID"] == "req-42"


async def test_azure_endpoint_is_forwarded(
    client: httpx.AsyncClient,
    service: FakePitchService,
) -> None:
    headers = {
        **HEADERS,
        "X-LLM-Provider": "azure",
        "X-LLM-Azure-Endpoint": "https://example.openai.azure.com",
        "X-LLM-Azure-API-Version": "2025-01-01",
    }
    assert (await generate(client, headers)).status_code == 200
    [(_, config)] = service.generate_calls
    assert config.provider == "azure_openai"
    assert config.azure_endpoint == "https://example.openai.azure.com"
    assert config.azure_api_version == "2025-01-01"


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (CustomerNotFound(9), 404, "customer_not_found"),
        (LLMProviderError("auth"), 502, "llm_auth_failed"),
        (LLMProviderError("rate_limit", "30"), 429, "llm_rate_limited"),
        (LLMProviderError("other"), 502, "llm_provider_error"),
        (OperationalError("SELECT 1", {}, OSError("refused")), 503, "dependency_unavailable"),
        (RuntimeError("unexpected failure"), 500, "internal_error"),
    ],
)
async def test_generation_errors_are_mapped(
    client: httpx.AsyncClient,
    service: FakePitchService,
    error: Exception,
    status: int,
    code: str,
) -> None:
    service.generate_error = error
    response = await generate(client, HEADERS)
    assert response.status_code == status
    body = response.json()["error"]
    assert body["code"] == code
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert "unexpected failure" not in response.text
    if status == 429:
        assert response.headers["Retry-After"] == "30"


async def test_unknown_customer_body_is_validated(client: httpx.AsyncClient) -> None:
    response = await client.post("/pitches/generate", json={"customer_id": 0}, headers=HEADERS)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


async def test_invalid_thread_id_is_not_found(
    client: httpx.AsyncClient,
    service: FakePitchService,
) -> None:
    response = await client.post("/pitches/not-a-uuid/approve", json={})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "thread_not_found"
    assert service.approve_calls == []


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (ThreadNotFound(THREAD), 404, "thread_not_found"),
        (NotAwaitingApproval(THREAD), 409, "not_awaiting_approval"),
    ],
)
async def test_approval_errors_are_mapped(
    client: httpx.AsyncClient,
    service: FakePitchService,
    error: Exception,
    status: int,
    code: str,
) -> None:
    service.approve_error = error
    response = await client.post(f"/pitches/{THREAD}/approve")
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


@pytest.mark.parametrize("edited", ["   ", "x" * 10_001])
async def test_invalid_edits_are_validation_errors_without_echo(
    client: httpx.AsyncClient,
    service: FakePitchService,
    edited: str,
) -> None:
    response = await client.post(f"/pitches/{THREAD}/approve", json={"edited_pitch": edited})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert all(set(detail) == {"loc", "msg", "type"} for detail in error["details"])
    assert "x" * 100 not in response.text
    assert service.approve_calls == []


async def test_a_noncompliant_edit_is_reported(
    client: httpx.AsyncClient,
    service: FakePitchService,
) -> None:
    issue = ComplianceIssue(IssueCode.PROHIBITED_CLAIM, "Contains the prohibited claim 'no risk'.")
    service.approve_error = EditedPitchNotCompliant([issue])
    response = await client.post(f"/pitches/{THREAD}/approve", json={"edited_pitch": "No risk!"})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "edited_pitch_noncompliant"
    assert error["details"] == [issue.to_dict()]


@pytest.mark.parametrize(
    ("payload", "expected"),
    [(None, None), ({}, None), ({"edited_pitch": "Updated text"}, "Updated text")],
)
async def test_approval_is_forwarded(
    client: httpx.AsyncClient,
    service: FakePitchService,
    payload: dict[str, str] | None,
    expected: str | None,
) -> None:
    response = await client.post(f"/pitches/{THREAD}/approve", json=payload)
    assert response.status_code == 200
    assert response.json()["pitch_id"] == 5
    assert service.approve_calls == [(THREAD, expected)]


async def test_health_reports_ok(client: httpx.AsyncClient) -> None:
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "checks": {"postgres": "ok", "pgvector": "ok", "redis": "ok", "embedder": "ok"},
    }


async def test_health_reports_failed_checks(service: FakePitchService) -> None:
    app = make_app(service, database_up=False, redis=UnavailableRedis())
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        response = await http.get("/health")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["checks"]["postgres"] == "unavailable"
    assert body["checks"]["redis"] == "unavailable"
    assert body["checks"]["embedder"] == "ok"


async def test_the_api_key_never_appears_in_logs(
    service: FakePitchService,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("INFO")
    try:
        transport = httpx.ASGITransport(app=make_app(service), raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            await generate(http, HEADERS)
            service.generate_error = LLMProviderError("auth")
            await generate(http, HEADERS)
            await generate(http, {**HEADERS, "X-LLM-Provider": "unknown"})
        output = capsys.readouterr().out
    finally:
        root = logging.getLogger()
        for handler in [h for h in root.handlers if h.get_name() == "smart-pitch-json"]:
            root.removeHandler(handler)
        structlog.reset_defaults()
        reset_secrets()
    assert "http.request.completed" in output
    assert "fake.generate" in output
    assert API_KEY not in output
