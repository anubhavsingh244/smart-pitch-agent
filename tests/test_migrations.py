"""Migration tests against PostgreSQL with pgvector (Requirement 2)."""

import asyncio

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.models import EMBEDDING_DIM

pytestmark = pytest.mark.db

EXPECTED_TABLES = {"advisors", "customers", "products", "policies", "pitches", "document_chunks"}
TABLES_SQL = "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"


async def _scalars(engine: AsyncEngine, sql: str) -> list[object]:
    async with engine.connect() as conn:
        return list((await conn.execute(text(sql))).scalars())


async def _table_names(database_url: str) -> set[str]:
    engine = create_async_engine(database_url)
    try:
        return {str(name) for name in await _scalars(engine, TABLES_SQL)}
    finally:
        await engine.dispose()


async def test_upgrade_creates_tables_extension_and_indexes(engine: AsyncEngine) -> None:
    assert EXPECTED_TABLES <= set(await _scalars(engine, TABLES_SQL))
    extension_sql = "SELECT extname FROM pg_extension WHERE extname = 'vector'"
    assert await _scalars(engine, extension_sql) == ["vector"]
    index_sql = (
        "SELECT indexdef FROM pg_indexes "
        "WHERE indexname = 'ix_document_chunks_embedding_hnsw'"
    )
    [definition] = await _scalars(engine, index_sql)
    assert "USING hnsw" in str(definition)
    assert "vector_cosine_ops" in str(definition)
    column_sql = (
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
        "WHERE attrelid = 'document_chunks'::regclass AND attname = 'embedding'"
    )
    assert await _scalars(engine, column_sql) == [f"vector({EMBEDDING_DIM})"]


async def test_approved_pitch_requires_final_text(engine: AsyncEngine) -> None:
    constraint_sql = (
        "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
        "WHERE conname = 'ck_pitches_approved_has_final_text'"
    )
    [definition] = await _scalars(engine, constraint_sql)
    assert "final_text IS NOT NULL" in str(definition)


def test_downgrade_then_upgrade_round_trip(alembic_cfg: Config, migrated_database: str) -> None:
    command.downgrade(alembic_cfg, "base")
    assert not EXPECTED_TABLES & asyncio.run(_table_names(migrated_database))
    command.upgrade(alembic_cfg, "head")
    assert EXPECTED_TABLES <= asyncio.run(_table_names(migrated_database))
