"""pgvector similarity search restricted to eligible products (Requirement 8).

The eligibility filter sits in the WHERE clause of the same SQL statement that ranks chunks by
cosine distance, so brochure text for ineligible products never leaves the database.
"""

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.embeddings import vector_literal

MIN_TOP_K = 1
MAX_TOP_K = 20

# pgvector 0.8+: keep scanning the HNSW index until LIMIT rows pass the WHERE filter.
ITERATIVE_SCAN_SQL = "SET LOCAL hnsw.iterative_scan = strict_order"
# The inner query keeps the ORDER BY distance LIMIT k shape that the HNSW index can serve;
# the outer query adds the chunk-ID tie-break.
RETRIEVE_SQL = """
SELECT t.id, t.chunk_key, t.product_id, p.code AS product_code, p.name AS product_name,
       t.section, t.content, 1 - t.distance AS score
FROM (
    SELECT c.id, c.chunk_key, c.product_id, c.section, c.content,
           c.embedding <=> CAST(CAST(:query_vector AS text) AS vector) AS distance
    FROM document_chunks AS c
    WHERE c.product_id = ANY(:product_ids)
    ORDER BY distance
    LIMIT :top_k
) AS t
JOIN products AS p ON p.id = t.product_id
ORDER BY t.distance, t.id
"""


class RetrievedChunk(BaseModel):
    chunk_id: int
    chunk_key: str
    product_id: int
    product_code: str
    product_name: str
    section: str
    content: str
    score: float


def build_retrieval_query(profile: dict[str, Any], categories: Sequence[str]) -> str:
    """Describe the customer's needs without their name or contact details (Req 8.6)."""
    goals = "; ".join(profile.get("financial_goals") or []) or "general financial protection"
    dependents = int(profile.get("dependents") or 0)
    plural = "" if dependents == 1 else "s"
    labels = ", ".join(sorted({category.replace("_", " ") for category in categories}))
    return (
        f"Financial goals: {goals}. "
        f"Customer: age {profile['age']}, {profile['marital_status']}, "
        f"{dependents} dependent{plural}, {str(profile['risk_tier']).lower()} risk tolerance. "
        f"Relevant product categories: {labels}."
    )


async def retrieve(
    session: AsyncSession,
    query_vector: Sequence[float],
    product_ids: Sequence[int],
    top_k: int,
) -> list[RetrievedChunk]:
    """Return the ``top_k`` chunks closest to the query among the eligible products only."""
    if not MIN_TOP_K <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between {MIN_TOP_K} and {MAX_TOP_K}")
    eligible_ids = sorted(set(product_ids))
    if not eligible_ids:
        return []
    await session.execute(text(ITERATIVE_SCAN_SQL))
    params = {
        "query_vector": vector_literal(query_vector),
        "product_ids": eligible_ids,
        "top_k": top_k,
    }
    result = await session.execute(text(RETRIEVE_SQL), params)
    return [
        RetrievedChunk(
            chunk_id=row.id,
            chunk_key=row.chunk_key,
            product_id=row.product_id,
            product_code=row.product_code,
            product_name=row.product_name,
            section=row.section,
            content=row.content,
            score=float(row.score),
        )
        for row in result
    ]
