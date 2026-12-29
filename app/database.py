"""Async SQLAlchemy engine and session factory."""

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import get_settings


def create_engine(database_url: str | None = None) -> AsyncEngine:
    """Create an asyncpg engine that checks connections before use."""
    return create_async_engine(database_url or get_settings().database_url, pool_pre_ping=True)


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create the session factory used by the API, the workflow, and the scripts."""
    return async_sessionmaker(engine, expire_on_commit=False)
