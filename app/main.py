"""FastAPI application: REST endpoints, GraphQL at /graphql, JSON logging, error handlers."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError
from sqlalchemy import text
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.agent.checkpoint import redis_checkpointer
from app.agent.graph import build_graph
from app.api.routes import ApiError, router
from app.config import Settings, get_settings
from app.database import create_engine, create_session_factory
from app.graphql.schema import create_graphql_router
from app.models import EMBEDDING_DIM
from app.observability import RequestContextMiddleware, configure_logging, current_request_id
from app.pitch_service import PitchService
from app.rag.embeddings import Embedder

log = structlog.get_logger(__name__)

EMBEDDING_COLUMN_SQL = (
    "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
    "WHERE attrelid = 'document_chunks'::regclass AND attname = 'embedding'"
)
DEPENDENCY_ERRORS = (
    OperationalError,
    InterfaceError,
    ConnectionRefusedError,
    RedisConnectionError,
    RedisTimeoutError,
)


@dataclass
class AppServices:
    settings: Settings
    session_factory: async_sessionmaker[AsyncSession]
    redis: Any
    embedder: Any
    pitch_service: Any


async def verify_embedding_dimension(engine: AsyncEngine, embedder: Embedder) -> None:
    """Refuse to start when the model and the vector column disagree (Requirement 5.3)."""
    dimension = await asyncio.to_thread(lambda: embedder.dim)
    if dimension != EMBEDDING_DIM:
        message = f"Embedding model returns {dimension} dimensions, expected {EMBEDDING_DIM}"
        raise RuntimeError(message)
    async with engine.connect() as conn:
        column_type = await conn.scalar(text(EMBEDDING_COLUMN_SQL))
    if column_type != f"vector({dimension})":
        message = f"document_chunks.embedding is {column_type}, expected vector({dimension})"
        raise RuntimeError(message)


@asynccontextmanager
async def build_services(settings: Settings) -> AsyncIterator[AppServices]:
    engine = create_engine(settings.database_url)
    redis = Redis.from_url(settings.redis_url)
    try:
        embedder = await asyncio.to_thread(
            Embedder,
            settings.embedding_model,
            settings.fastembed_cache_path,
            redis,
            settings.embedding_cache_ttl_seconds,
        )
        await verify_embedding_dimension(engine, embedder)
        async with redis_checkpointer(settings.redis_url) as checkpointer:
            session_factory = create_session_factory(engine)
            service = PitchService(
                graph=build_graph(checkpointer),
                session_factory=session_factory,
                embedder=embedder,
                settings=settings,
            )
            log.info("app.started", embedding_model=settings.embedding_model)
            yield AppServices(settings, session_factory, redis, embedder, service)
    finally:
        await redis.aclose()
        await engine.dispose()


def error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    details: list[Any] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body: dict[str, Any] = {"code": code, "message": message, "request_id": current_request_id()}
    if details is not None:
        body["details"] = details
    return JSONResponse({"error": body}, status_code=status_code, headers=headers)


async def handle_api_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ApiError)
    return error_response(
        exc.status_code,
        exc.code,
        exc.message,
        details=exc.details,
        headers=exc.headers,
    )


async def handle_validation_error(request: Request, exc: Exception) -> JSONResponse:
    """Report field locations and messages without echoing the submitted values."""
    assert isinstance(exc, RequestValidationError)
    details = [
        {"loc": list(error.get("loc", ())), "msg": error.get("msg"), "type": error.get("type")}
        for error in exc.errors()
    ]
    return error_response(422, "validation_error", "Request validation failed.", details=details)


async def handle_dependency_error(request: Request, exc: Exception) -> JSONResponse:
    log.error("dependency.unavailable", error_type=type(exc).__name__)
    message = "A backing service (PostgreSQL or Redis) is unavailable."
    return error_response(503, "dependency_unavailable", message)


async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    log.error("http.unhandled_error", error_type=type(exc).__name__, exc_info=exc)
    return error_response(500, "internal_error", "Internal server error.")


def create_app(services: AppServices | None = None) -> FastAPI:
    """Build the app; tests pass ready-made services instead of running the lifespan."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = services.settings if services is not None else get_settings()
        configure_logging(settings.log_level)
        if services is not None:
            yield
            return
        async with build_services(settings) as built:
            app.state.services = built
            yield

    app = FastAPI(
        title="Smart Pitch Agent",
        version="0.2.0",
        description=(
            "Compliant, cited product pitches. Generation requires the X-LLM-API-Key, "
            "X-LLM-Provider, and X-LLM-Model headers; keys are never stored or logged."
        ),
        lifespan=lifespan,
    )
    if services is not None:
        app.state.services = services
    app.add_middleware(RequestContextMiddleware)
    app.include_router(router)
    app.include_router(create_graphql_router(), prefix="/graphql")
    app.add_exception_handler(ApiError, handle_api_error)
    app.add_exception_handler(RequestValidationError, handle_validation_error)
    for error_type in DEPENDENCY_ERRORS:
        app.add_exception_handler(error_type, handle_dependency_error)
    app.add_exception_handler(Exception, handle_unexpected_error)
    return app


app = create_app()
