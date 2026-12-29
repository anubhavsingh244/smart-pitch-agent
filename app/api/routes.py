"""REST endpoints: generate a pitch, approve it, and report service health (Requirement 14)."""

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import JSONResponse
from pydantic import SecretStr
from sqlalchemy import text

from app.agent.llm import (
    SUPPORTED_PROVIDERS,
    LLMRequestConfig,
    UnsupportedProviderError,
    normalize_provider,
)
from app.observability import register_secret
from app.pitch_service import (
    CustomerNotFound,
    EditedPitchNotCompliant,
    LLMProviderError,
    NotAwaitingApproval,
    ThreadNotFound,
)
from app.schemas import (
    ApproveRequest,
    ApproveResponse,
    ErrorResponse,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
)

router = APIRouter()

HEALTH_TIMEOUT_SECONDS = 2.0
VECTOR_EXTENSION_SQL = "SELECT count(*) FROM pg_extension WHERE extname = 'vector'"
API_KEY_DOC = "Provider API key. Used for this request only; never stored or logged."
PROVIDER_DOC = "groq, google_genai (alias gemini), openai, or azure_openai (alias azure)."
MODEL_DOC = "Model name, or the deployment name for Azure OpenAI."
AZURE_ENDPOINT_DOC = "Required when the provider is azure_openai."
AZURE_VERSION_DOC = "Optional Azure OpenAI API version."
ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    status: {"model": ErrorResponse} for status in (400, 404, 409, 422, 429, 500, 502, 503)
}


class ApiError(Exception):
    """An error with an HTTP status and a stable machine-readable code."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        details: list[Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details
        self.headers = headers


def _present(value: str | None) -> bool:
    return bool(value and value.strip())


async def llm_request_config(
    api_key: Annotated[str | None, Header(alias="X-LLM-API-Key", description=API_KEY_DOC)] = None,
    provider: Annotated[
        str | None,
        Header(alias="X-LLM-Provider", description=PROVIDER_DOC),
    ] = None,
    model: Annotated[str | None, Header(alias="X-LLM-Model", description=MODEL_DOC)] = None,
    azure_endpoint: Annotated[
        str | None,
        Header(alias="X-LLM-Azure-Endpoint", description=AZURE_ENDPOINT_DOC),
    ] = None,
    azure_api_version: Annotated[
        str | None,
        Header(alias="X-LLM-Azure-API-Version", description=AZURE_VERSION_DOC),
    ] = None,
) -> LLMRequestConfig:
    """Read the runtime LLM headers; the key is registered for log redaction first."""
    register_secret(api_key.strip() if api_key else None)
    supplied = {"X-LLM-API-Key": api_key, "X-LLM-Provider": provider, "X-LLM-Model": model}
    missing = [name for name, value in supplied.items() if not _present(value)]
    if missing:
        message = f"Missing required headers: {', '.join(missing)}."
        raise ApiError(400, "missing_llm_headers", message, details=missing)
    assert api_key is not None and provider is not None and model is not None
    try:
        normalized = normalize_provider(provider)
    except UnsupportedProviderError as exc:
        details = list(SUPPORTED_PROVIDERS)
        raise ApiError(400, "unsupported_llm_provider", str(exc), details=details) from exc
    if normalized == "azure_openai" and not _present(azure_endpoint):
        message = "Missing required headers: X-LLM-Azure-Endpoint."
        raise ApiError(400, "missing_llm_headers", message, details=["X-LLM-Azure-Endpoint"])
    return LLMRequestConfig(
        provider=normalized,
        model=model.strip(),
        api_key=SecretStr(api_key.strip()),
        azure_endpoint=azure_endpoint.strip() if azure_endpoint else None,
        azure_api_version=azure_api_version.strip() if azure_api_version else None,
    )


def _provider_error(exc: LLMProviderError) -> ApiError:
    if exc.kind == "auth":
        return ApiError(502, "llm_auth_failed", "The LLM provider rejected the credentials.")
    if exc.kind == "rate_limit":
        headers = {"Retry-After": exc.retry_after} if exc.retry_after else None
        message = "The LLM provider rate-limited the request."
        return ApiError(429, "llm_rate_limited", message, headers=headers)
    return ApiError(502, "llm_provider_error", "The LLM provider call failed.")


@router.post(
    "/pitches/generate",
    response_model=GenerateResponse,
    responses=ERROR_RESPONSES,
    tags=["pitches"],
    summary="Generate a compliant pitch draft for a customer",
)
async def generate_pitch(
    payload: GenerateRequest,
    request: Request,
    llm: Annotated[LLMRequestConfig, Depends(llm_request_config)],
) -> dict[str, Any]:
    service = request.app.state.services.pitch_service
    try:
        return await service.generate(payload.customer_id, llm)
    except CustomerNotFound as exc:
        raise ApiError(404, "customer_not_found", "Customer not found.") from exc
    except LLMProviderError as exc:
        raise _provider_error(exc) from exc


@router.post(
    "/pitches/{thread_id}/approve",
    response_model=ApproveResponse,
    responses=ERROR_RESPONSES,
    tags=["pitches"],
    summary="Approve a paused pitch, optionally with advisor edits",
)
async def approve_pitch(
    thread_id: str,
    request: Request,
    payload: ApproveRequest | None = None,
) -> dict[str, Any]:
    try:
        normalized_id = str(uuid.UUID(thread_id))
    except ValueError as exc:
        raise ApiError(404, "thread_not_found", "Thread not found.") from exc
    service = request.app.state.services.pitch_service
    edited = payload.edited_pitch if payload else None
    try:
        return await service.approve(normalized_id, edited)
    except ThreadNotFound as exc:
        raise ApiError(404, "thread_not_found", "Thread not found.") from exc
    except NotAwaitingApproval as exc:
        message = "The thread is not awaiting approval."
        raise ApiError(409, "not_awaiting_approval", message) from exc
    except EditedPitchNotCompliant as exc:
        details = [issue.to_dict() for issue in exc.issues]
        message = "The edited pitch failed compliance checks."
        raise ApiError(422, "edited_pitch_noncompliant", message, details=details) from exc


async def _timed_check(check: Callable[[], Awaitable[str]]) -> str:
    try:
        return await asyncio.wait_for(check(), timeout=HEALTH_TIMEOUT_SECONDS)
    except Exception:
        return "unavailable"


async def run_health_checks(services: Any) -> dict[str, str]:
    async def postgres() -> str:
        async with services.session_factory() as session:
            await session.execute(text("SELECT 1"))
        return "ok"

    async def pgvector() -> str:
        async with services.session_factory() as session:
            installed = await session.scalar(text(VECTOR_EXTENSION_SQL))
        return "ok" if installed else "missing"

    async def redis() -> str:
        await services.redis.ping()
        return "ok"

    async def embedder() -> str:
        return "ok" if services.embedder is not None else "unavailable"

    checks = {"postgres": postgres, "pgvector": pgvector, "redis": redis, "embedder": embedder}
    results = await asyncio.gather(*(_timed_check(check) for check in checks.values()))
    return dict(zip(checks, results, strict=True))


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
    tags=["ops"],
    summary="Check PostgreSQL, pgvector, Redis, and the embedder",
)
async def health(request: Request) -> JSONResponse:
    checks = await run_health_checks(request.app.state.services)
    healthy = all(value == "ok" for value in checks.values())
    body = {"status": "ok" if healthy else "degraded", "checks": checks}
    return JSONResponse(body, status_code=200 if healthy else 503)
