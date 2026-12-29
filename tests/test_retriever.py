"""Retriever tests against PostgreSQL with pgvector (Requirement 8)."""

import math
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.database import create_session_factory
from app.models import EMBEDDING_DIM
from app.rag.embeddings import vector_literal
from app.rag.retriever import build_retrieval_query, retrieve

INSERT_PRODUCT = text(
    "INSERT INTO products (code, name, category, risk_tier, min_age, max_age, "
    "min_annual_income, summary, brochure_file) VALUES (:code, :name, 'health', 'LOW', "
    "18, 65, 0, 'Test product.', :file) RETURNING id"
)
INSERT_CHUNK = text(
    "INSERT INTO document_chunks (chunk_key, product_id, source_file, section, chunk_index, "
    "content, content_hash, embedding) VALUES (:key, :product_id, 'test.md', 'Overview', 0, "
    ":content, 'hash', CAST(CAST(:embedding AS text) AS vector)) RETURNING id"
)


def angled(degrees: float) -> list[float]:
    """A unit vector at ``degrees`` from the query direction (the first axis)."""
    vector = [0.0] * EMBEDDING_DIM
    vector[0] = math.cos(math.radians(degrees))
    vector[1] = math.sin(math.radians(degrees))
    return vector


QUERY = angled(0)


async def insert_catalog(engine: AsyncEngine) -> dict[str, Any]:
    """Product A has chunks at 10, 30, 50, and 70 degrees; product B has an exact match."""
    ids: dict[str, Any] = {"chunks": {}}
    async with engine.begin() as conn:
        for code in ("PRODUCT-A", "PRODUCT-B"):
            params = {"code": code, "name": f"{code} plan", "file": f"{code}.md"}
            ids[code] = (await conn.execute(INSERT_PRODUCT, params)).scalar_one()
        layout = [("PRODUCT-A", 10), ("PRODUCT-A", 30), ("PRODUCT-A", 50), ("PRODUCT-A", 70)]
        for code, degrees in [*layout, ("PRODUCT-B", 0)]:
            params = {
                "key": f"{code}:{degrees}",
                "product_id": ids[code],
                "content": f"{code} clause at {degrees} degrees",
                "embedding": vector_literal(angled(degrees)),
            }
            ids["chunks"][f"{code}:{degrees}"] = (
                await conn.execute(INSERT_CHUNK, params)
            ).scalar_one()
    return ids


@pytest.mark.db
async def test_only_eligible_products_are_searched(clean_engine: AsyncEngine) -> None:
    ids = await insert_catalog(clean_engine)
    async with create_session_factory(clean_engine)() as session:
        chunks = await retrieve(session, QUERY, [ids["PRODUCT-A"]], top_k=3)
    assert [chunk.chunk_key for chunk in chunks] == ["PRODUCT-A:10", "PRODUCT-A:30", "PRODUCT-A:50"]
    assert {chunk.product_code for chunk in chunks} == {"PRODUCT-A"}
    assert chunks[0].score == pytest.approx(math.cos(math.radians(10)), abs=1e-5)
    assert chunks[0].product_name == "PRODUCT-A plan"


@pytest.mark.db
async def test_closest_chunk_wins_when_both_products_are_eligible(
    clean_engine: AsyncEngine,
) -> None:
    ids = await insert_catalog(clean_engine)
    async with create_session_factory(clean_engine)() as session:
        chunks = await retrieve(session, QUERY, [ids["PRODUCT-B"], ids["PRODUCT-A"]], top_k=2)
    assert [chunk.chunk_key for chunk in chunks] == ["PRODUCT-B:0", "PRODUCT-A:10"]
    assert chunks[0].score == pytest.approx(1.0, abs=1e-5)


@pytest.mark.db
async def test_top_k_caps_results(clean_engine: AsyncEngine) -> None:
    ids = await insert_catalog(clean_engine)
    async with create_session_factory(clean_engine)() as session:
        everything = await retrieve(session, QUERY, [ids["PRODUCT-A"]], top_k=20)
        one = await retrieve(session, QUERY, [ids["PRODUCT-A"]], top_k=1)
    assert len(everything) == 4
    assert [chunk.chunk_key for chunk in one] == ["PRODUCT-A:10"]


@pytest.mark.db
async def test_ties_are_broken_by_chunk_id(clean_engine: AsyncEngine) -> None:
    ids = await insert_catalog(clean_engine)
    async with clean_engine.begin() as conn:
        params = {
            "key": "PRODUCT-A:10-copy",
            "product_id": ids["PRODUCT-A"],
            "content": "identical vector",
            "embedding": vector_literal(angled(10)),
        }
        copy_id = (await conn.execute(INSERT_CHUNK, params)).scalar_one()
    async with create_session_factory(clean_engine)() as session:
        chunks = await retrieve(session, QUERY, [ids["PRODUCT-A"]], top_k=2)
    assert [chunk.chunk_id for chunk in chunks] == [ids["chunks"]["PRODUCT-A:10"], copy_id]


class ExplodingSession:
    async def execute(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("no SQL may run for an empty eligible set")


async def test_empty_eligible_set_runs_no_sql() -> None:
    assert await retrieve(ExplodingSession(), QUERY, [], top_k=5) == []  # type: ignore[arg-type]


@pytest.mark.parametrize("top_k", [0, 21])
async def test_top_k_is_validated(top_k: int) -> None:
    with pytest.raises(ValueError, match="top_k"):
        await retrieve(ExplodingSession(), QUERY, [1], top_k=top_k)  # type: ignore[arg-type]


def test_retrieval_query_has_no_name_or_contact_details() -> None:
    profile = {
        "first_name": "Zeynep",
        "full_name": "Zeynep Quint",
        "email": "zeynep.quint@example.test",
        "age": 41,
        "marital_status": "married",
        "dependents": 2,
        "risk_tier": "MEDIUM",
        "financial_goals": ["protect family income", "save for children's education"],
    }
    query = build_retrieval_query(profile, ["term_life", "health"])
    assert "term life" in query
    assert "Zeynep" not in query
    assert "example.test" not in query
    assert "protect family income" in query
    assert "age 41" in query
