"""FastAPI application entry point.

This first version serves only ``GET /health`` so the Compose stack can start, migrate, and
seed. The pitch endpoints, GraphQL, the workflow, and structured request logging are added in
task group 12.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.config import get_settings
from app.database import create_engine

VECTOR_EXTENSION_SQL = "SELECT count(*) FROM pg_extension WHERE extname = 'vector'"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    app.state.engine = create_engine(settings.database_url)
    app.state.redis = Redis.from_url(settings.redis_url)
    yield
    await app.state.redis.aclose()
    await app.state.engine.dispose()


app = FastAPI(title="Smart Pitch Agent", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health() -> JSONResponse:
    """Report PostgreSQL, pgvector, and Redis status; 503 when any check fails."""
    checks: dict[str, str] = {}
    try:
        async with app.state.engine.connect() as conn:
            installed = await conn.scalar(text(VECTOR_EXTENSION_SQL))
        checks["postgres"] = "ok"
        checks["pgvector"] = "ok" if installed else "missing"
    except (SQLAlchemyError, OSError):
        checks["postgres"] = "unavailable"
        checks["pgvector"] = "unknown"
    try:
        await app.state.redis.ping()
        checks["redis"] = "ok"
    except (RedisError, OSError):
        checks["redis"] = "unavailable"
    healthy = all(value == "ok" for value in checks.values())
    body = {"status": "ok" if healthy else "degraded", "checks": checks}
    return JSONResponse(body, status_code=200 if healthy else 503)
