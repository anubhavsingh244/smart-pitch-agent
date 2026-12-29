"""LangGraph workflow state, structured model output, and runtime context.

State holds only JSON-serializable values because it is checkpointed to Redis. Everything that
must not be persisted, above all the chat model that holds the provider API key, travels in
``PitchRunContext`` through LangGraph's runtime context instead (Requirement 9.6).
"""

import operator
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Protocol, TypedDict

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings


class QueryEmbedder(Protocol):
    async def embed_query(self, text: str) -> list[float]: ...


class DraftCitation(BaseModel):
    chunk_id: int = Field(description="The chunk_id of the cited source.")
    quote: str = Field(
        min_length=1,
        max_length=600,
        description="At least 20 characters copied exactly from that source.",
    )


class PitchDraft(BaseModel):
    """A personalized pitch grounded in the supplied sources."""

    headline: str = Field(min_length=1, max_length=200, description="One-line headline.")
    body: str = Field(
        min_length=1,
        max_length=6000,
        description="Pitch text with [n] markers; marker n refers to citations entry n.",
    )
    recommended_product_ids: list[int] = Field(
        min_length=1,
        max_length=3,
        description="One to three IDs from the eligible product list.",
    )
    citations: list[DraftCitation] = Field(
        default_factory=list,
        max_length=12,
        description="Sources for the statements in the body, in marker order.",
    )


def add_usage(current: dict[str, Any] | None, update: dict[str, Any] | None) -> dict[str, Any]:
    """Reducer that sums token counts and cost across model calls."""
    total = dict(current or {})
    for key, value in (update or {}).items():
        if key == "pricing_known":
            total[key] = bool(total.get(key, True)) and bool(value)
        else:
            total[key] = total.get(key, 0) + value
    return total


class PitchState(TypedDict, total=False):
    # Inputs
    thread_id: str
    customer_id: int
    as_of: str
    max_attempts: int
    llm_provider: str
    llm_model: str
    # Profile (contact details are never loaded into state)
    run_started_at: float
    customer: dict[str, Any]
    policies: list[dict[str, Any]]
    # Eligibility and retrieval
    eligibility: dict[str, Any]
    eligible_products: list[dict[str, Any]]
    retrieval_query: str
    retrieved_chunks: list[dict[str, Any]]
    # Generation and compliance
    draft: dict[str, Any] | None
    draft_error: str | None
    attempts: int
    compliance_history: Annotated[list[dict[str, Any]], operator.add]
    usage: Annotated[dict[str, Any], add_usage]
    # Outcome
    status: str
    drafted_at: str | None
    generation_latency_ms: int
    final_text: str | None
    advisor_edited: bool
    pitch_id: int | None


@dataclass
class PitchRunContext:
    """Per-run dependencies passed with ``context=``; never checkpointed."""

    session_factory: async_sessionmaker[AsyncSession]
    embedder: QueryEmbedder
    settings: Settings
    llm: BaseChatModel | None = None
    clock: Callable[[], float] = time.time
    persist: bool = True
