"""Shared fixtures.

Tests that need PostgreSQL read TEST_DATABASE_URL and tests that need Redis Stack read
TEST_REDIS_URL; each is skipped when its variable is unset, so the unit tests run anywhere
without services or API keys (Requirement 19).
"""

import os
import shutil
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from scripts.generate_synthetic_data import generate, write_dataset
from scripts.seed_db import load_seed_input, seed
from tests.fakes import FakeEmbedder

ROOT = Path(__file__).resolve().parents[1]
APP_TABLES = ("pitches", "document_chunks", "policies", "customers", "products", "advisors")


@pytest.fixture(scope="session")
def database_url() -> str:
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set; skipping tests that need PostgreSQL")
    return url


@pytest.fixture(scope="session")
def redis_url() -> str:
    url = os.environ.get("TEST_REDIS_URL")
    if not url:
        pytest.skip("TEST_REDIS_URL is not set; skipping tests that need Redis Stack")
    return url


@pytest.fixture(scope="session")
def alembic_cfg(database_url: str) -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "alembic"))
    config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    return config


@pytest.fixture(scope="session")
def migrated_database(alembic_cfg: Config, database_url: str) -> str:
    command.upgrade(alembic_cfg, "head")
    return database_url


@pytest.fixture
async def engine(migrated_database: str) -> AsyncIterator[AsyncEngine]:
    db_engine = create_async_engine(migrated_database)
    yield db_engine
    await db_engine.dispose()


@pytest.fixture
async def clean_engine(engine: AsyncEngine) -> AsyncIterator[AsyncEngine]:
    """An engine whose application tables are empty before and after the test."""
    await truncate_all(engine)
    yield engine
    await truncate_all(engine)


async def truncate_all(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.execute(text(f"TRUNCATE {', '.join(APP_TABLES)} RESTART IDENTITY CASCADE"))


@pytest.fixture(scope="session")
def generated_data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("generated")
    write_dataset(generate(), out)
    return out


@pytest.fixture
def data_dir(generated_data_dir: Path, tmp_path: Path) -> Path:
    """A private copy of the generated dataset that a test may modify."""
    target = tmp_path / "data"
    shutil.copytree(generated_data_dir, target)
    return target


@pytest.fixture
async def seeded_engine(clean_engine: AsyncEngine, data_dir: Path) -> AsyncEngine:
    """An engine over a database seeded with the full synthetic dataset."""
    await seed(clean_engine, load_seed_input(data_dir), FakeEmbedder())
    return clean_engine


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()
