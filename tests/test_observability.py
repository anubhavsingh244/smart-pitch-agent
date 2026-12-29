"""Tests for JSON logging, secret redaction, request IDs, and cost estimates (Req 17)."""

import json
import logging
from collections.abc import Iterator
from decimal import Decimal

import httpx
import pytest
import structlog
from fastapi import FastAPI

from app.observability import (
    REDACTED,
    RequestContextMiddleware,
    configure_logging,
    estimate_cost,
    register_secret,
    reset_secrets,
)


@pytest.fixture
def json_logs(capsys: pytest.CaptureFixture[str]) -> Iterator[pytest.CaptureFixture[str]]:
    """Captured stdout for tests that call ``configure_logging`` in their own body.

    pytest replaces the captured stream between the setup and call phases, so a handler
    created during fixture setup would write to a closed stream.
    """
    yield capsys
    root = logging.getLogger()
    for handler in [h for h in root.handlers if h.get_name() == "smart-pitch-json"]:
        root.removeHandler(handler)
    structlog.reset_defaults()
    structlog.contextvars.clear_contextvars()
    reset_secrets()


def lines(capsys: pytest.CaptureFixture[str]) -> list[dict[str, object]]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]


def test_every_line_is_a_json_object(json_logs: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO")
    structlog.contextvars.bind_contextvars(request_id="req-1")
    structlog.get_logger("test").info("demo.event", answer=42)
    logging.getLogger("stdlib").warning("plain stdlib message")
    first, second = lines(json_logs)
    assert first["event"] == "demo.event"
    assert first["level"] == "info"
    assert first["request_id"] == "req-1"
    assert "timestamp" in first
    assert second["event"] == "plain stdlib message"
    assert second["level"] == "warning"


def test_secrets_are_redacted(json_logs: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO")
    register_secret("registered-secret-value")
    try:
        raise RuntimeError("provider said registered-secret-value is invalid")
    except RuntimeError:
        structlog.get_logger("test").exception(
            "call.failed",
            api_key="abc",
            headers={"X-LLM-API-Key": "xyz", "Authorization": "Bearer token"},
            note="echo registered-secret-value and sk-abcdefghijklmnopqrstuv",
            google="AIzaSyA1234567890abcdefghijklmnop",
        )
    output = json_logs.readouterr().out
    for secret in ("registered-secret-value", "abcdefghijklmnopqrstuv", "AIzaSyA1234", "Bearer"):
        assert secret not in output
    [event] = [json.loads(line) for line in output.splitlines()]
    assert event["api_key"] == REDACTED
    assert event["headers"] == {"X-LLM-API-Key": REDACTED, "Authorization": REDACTED}
    assert REDACTED in event["exception"]


async def test_request_ids_are_generated_or_echoed(json_logs: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO")
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)

    @app.get("/ping")
    async def ping() -> dict[str, str | None]:
        return {"request_id": structlog.contextvars.get_contextvars().get("request_id")}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        generated = await client.get("/ping")
        echoed = await client.get("/ping", headers={"X-Request-ID": "abc-123"})
        unsafe = await client.get("/ping", headers={"X-Request-ID": "bad id\twith spaces"})
    assert generated.headers["X-Request-ID"] == generated.json()["request_id"]
    assert len(generated.headers["X-Request-ID"]) == 36
    assert echoed.headers["X-Request-ID"] == "abc-123"
    assert unsafe.headers["X-Request-ID"] != "bad id\twith spaces"
    events = [line for line in lines(json_logs) if line["event"] == "http.request.completed"]
    assert [event["status"] for event in events] == [200, 200, 200]
    assert events[1]["request_id"] == "abc-123"


def test_cost_estimates() -> None:
    cost, known = estimate_cost("openai", "gpt-4o-mini", 1_000_000, 500_000)
    assert known
    assert cost == Decimal("0.15") + Decimal("0.30")
    assert estimate_cost("groq", "unknown-model", 10, 10) == (Decimal("0"), False)
