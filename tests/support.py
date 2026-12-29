"""Helpers shared by the workflow, API, and GraphQL tests."""

import time
from collections.abc import Callable
from datetime import date
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.agent.graph import build_graph
from app.agent.llm import LLMRequestConfig
from app.config import Settings
from app.database import create_session_factory
from app.pitch_service import PitchService
from tests.fakes import FakeEmbedder, ScriptedChatModel

TEST_API_KEY = "sk-test-0123456789abcdefghij"
AS_OF = date(2025, 1, 1)


def make_settings() -> Settings:
    return Settings(eligibility_as_of=AS_OF)


def llm_config(api_key: str = TEST_API_KEY, provider: str = "groq") -> LLMRequestConfig:
    return LLMRequestConfig(
        provider=provider,
        model="llama-3.3-70b-versatile",
        api_key=SecretStr(api_key),
    )


def build_service(
    engine: AsyncEngine,
    model: Any = None,
    *,
    checkpointer: Any = None,
    clock: Callable[[], float] = time.time,
    embedder: FakeEmbedder | None = None,
) -> PitchService:
    """A PitchService with an in-memory checkpointer and a scripted chat model."""
    chat_model = model if model is not None else ScriptedChatModel()
    return PitchService(
        graph=build_graph(checkpointer if checkpointer is not None else InMemorySaver()),
        session_factory=create_session_factory(engine),
        embedder=embedder or FakeEmbedder(),
        settings=make_settings(),
        model_factory=lambda config, settings: chat_model,
        clock=clock,
    )


async def customer_id(engine: AsyncEngine, customer_ref: str) -> int:
    async with engine.connect() as conn:
        query = text("SELECT id FROM customers WHERE customer_ref = :ref")
        return (await conn.execute(query, {"ref": customer_ref})).scalar_one()


async def pitch_rows(engine: AsyncEngine) -> list[Any]:
    async with engine.connect() as conn:
        result = await conn.execute(text("SELECT * FROM pitches ORDER BY id"))
        return list(result.mappings())
