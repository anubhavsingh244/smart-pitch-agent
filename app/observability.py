"""Structured JSON logging, secret redaction, request IDs, and LLM cost estimates.

Every log line is one JSON object with a timestamp, level, event name, and (inside a request)
the request ID. Values of sensitive keys, any API key registered for the current request, and
strings that look like provider keys are replaced with ``[REDACTED]`` (Requirement 17).
"""

import logging
import re
import sys
import time
import uuid
from collections.abc import MutableMapping
from contextvars import ContextVar
from decimal import Decimal
from typing import Any

import structlog
from starlette.datastructures import MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

REDACTED = "[REDACTED]"
SENSITIVE_KEYS = frozenset(
    {
        "x-llm-api-key",
        "api_key",
        "apikey",
        "llm_api_key",
        "authorization",
        "openai_api_key",
        "groq_api_key",
        "google_api_key",
    },
)
KEY_PATTERN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_\-]{16,}|gsk_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_\-]{20,})",
)
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._\-]{1,64}$")

# USD per million input and output tokens (published list prices; estimates only).
PRICING_USD_PER_MTOK: dict[tuple[str, str], tuple[Decimal, Decimal]] = {
    ("openai", "gpt-4o-mini"): (Decimal("0.15"), Decimal("0.60")),
    ("openai", "gpt-4o"): (Decimal("2.50"), Decimal("10.00")),
    ("openai", "gpt-4.1-mini"): (Decimal("0.40"), Decimal("1.60")),
    ("azure_openai", "gpt-4o-mini"): (Decimal("0.15"), Decimal("0.60")),
    ("azure_openai", "gpt-4o"): (Decimal("2.50"), Decimal("10.00")),
    # The default Groq model in the UI and README; Groq lists it at $0.33 / $0.71.
    ("groq", "openai/gpt-oss-120b"): (Decimal("0.33"), Decimal("0.71")),
    ("groq", "llama-3.3-70b-versatile"): (Decimal("0.59"), Decimal("0.79")),
    ("groq", "llama-3.1-8b-instant"): (Decimal("0.05"), Decimal("0.08")),
    ("google_genai", "gemini-2.0-flash"): (Decimal("0.10"), Decimal("0.40")),
    ("google_genai", "gemini-2.5-flash"): (Decimal("0.30"), Decimal("2.50")),
    # The default Gemini model. Google's paid-tier list price from 1 January 2027; it is
    # $0.75 / $3.75 through 31 December 2026, and the free tier is free of charge.
    ("google_genai", "gemini-3.8-flash"): (Decimal("1.50"), Decimal("7.50")),
}

_registered_secrets: ContextVar[tuple[str, ...]] = ContextVar("registered_secrets", default=())
log = structlog.get_logger(__name__)


def register_secret(value: str | None) -> None:
    """Redact ``value`` from every log line written in the current request context."""
    if value and len(value) >= 4 and value not in _registered_secrets.get():
        _registered_secrets.set((*_registered_secrets.get(), value))


def reset_secrets() -> None:
    _registered_secrets.set(())


def redact_text(text: str) -> str:
    for secret in _registered_secrets.get():
        text = text.replace(secret, REDACTED)
    return KEY_PATTERN.sub(REDACTED, text)


def _redact(value: Any, key: str | None = None) -> Any:
    if key is not None and key.lower() in SENSITIVE_KEYS:
        return REDACTED
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {item_key: _redact(item, str(item_key)) for item_key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_redact(item) for item in value]
    return value


def redact_secrets(
    logger: Any,
    method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """structlog processor that removes secrets from every field of an event."""
    return {key: _redact(value, key) for key, value in event_dict.items()}


_json_renderer = structlog.processors.JSONRenderer()


def render_json(logger: Any, method_name: str, event_dict: MutableMapping[str, Any]) -> str:
    """Render JSON, then redact again in case an object's repr contained a secret."""
    return redact_text(str(_json_renderer(logger, method_name, event_dict)))


SHARED_PROCESSORS: list[Any] = [
    structlog.contextvars.merge_contextvars,
    structlog.processors.add_log_level,
    structlog.processors.TimeStamper(fmt="iso", utc=True),
    structlog.processors.format_exc_info,
    redact_secrets,
]


def configure_logging(level: str = "INFO") -> None:
    """Route structlog and standard-library logs through one JSON handler on stdout."""
    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=SHARED_PROCESSORS,
        processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, render_json],
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.set_name("smart-pitch-json")
    root = logging.getLogger()
    for existing in [h for h in root.handlers if h.get_name() == "smart-pitch-json"]:
        root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(level.upper())
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers = []
        uvicorn_logger.propagate = True
    structlog.configure(
        processors=[*SHARED_PROCESSORS, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )


def estimate_cost(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> tuple[Decimal, bool]:
    """Return (cost in USD, pricing_known); unknown models cost 0 with pricing_known False."""
    prices = PRICING_USD_PER_MTOK.get((provider, model))
    if prices is None:
        return Decimal("0"), False
    input_price, output_price = prices
    total = Decimal(input_tokens) * input_price + Decimal(output_tokens) * output_price
    return total / Decimal(1_000_000), True


def current_request_id() -> str | None:
    return structlog.contextvars.get_contextvars().get("request_id")


class RequestContextMiddleware:
    """Bind a request ID to every log event and echo it in the ``X-Request-ID`` header.

    Unhandled exceptions become a 500 JSON error here, while the request context is still
    bound, so that response carries the request ID too. Starlette's own last-resort handler
    runs outside this middleware and would lose it.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = dict(scope.get("headers") or []).get(b"x-request-id", b"").decode("latin-1")
        request_id = incoming if REQUEST_ID_PATTERN.match(incoming) else str(uuid.uuid4())
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        reset_secrets()
        started = time.perf_counter()
        status_code = 500
        response_started = False

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = message["status"]
                MutableHeaders(scope=message).append("X-Request-ID", request_id)
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception as exc:
            if response_started:
                raise
            log.error("http.unhandled_error", error_type=type(exc).__name__, exc_info=exc)
            body = {
                "error": {
                    "code": "internal_error",
                    "message": "Internal server error.",
                    "request_id": request_id,
                },
            }
            await JSONResponse(body, status_code=500)(scope, receive, send_with_request_id)
        finally:
            log.info(
                "http.request.completed",
                method=scope.get("method"),
                path=scope.get("path"),
                status=status_code,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            structlog.contextvars.clear_contextvars()
            reset_secrets()
