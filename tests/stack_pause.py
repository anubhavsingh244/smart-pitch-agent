"""Pause a pitch thread on a running Docker Compose stack, for the stack smoke test (task 16.4).

The scripted chat model from the test suite drafts the pitch, so no LLM key is needed. The
checkpoint goes to the stack's Redis; scripts/stack_smoke.sh then restarts the API container
and approves the thread over HTTP, which proves that a paused thread survives a restart.

Usage (from the repository root, with .env pointing at the stack):
    uv run python -m tests.stack_pause CUST-0037
"""

import asyncio
import json
import sys
from typing import Any

import structlog
from sqlalchemy import text

from app.agent.checkpoint import redis_checkpointer
from app.agent.graph import build_graph
from app.config import get_settings
from app.database import create_engine, create_session_factory
from app.pitch_service import PitchService
from tests.fakes import FakeEmbedder, ScriptedChatModel, figure_free_draft
from tests.support import llm_config


async def pause_thread(customer_ref: str) -> dict[str, Any]:
    settings = get_settings()
    engine = create_engine(settings.database_url)
    try:
        session_factory = create_session_factory(engine)
        async with session_factory() as session:
            query = text("SELECT id FROM customers WHERE customer_ref = :ref")
            customer_id = (await session.execute(query, {"ref": customer_ref})).scalar_one()
        model = ScriptedChatModel(figure_free_draft)
        async with redis_checkpointer(settings.redis_url) as saver:
            service = PitchService(
                graph=build_graph(saver),
                session_factory=session_factory,
                embedder=FakeEmbedder(),
                settings=settings,
                model_factory=lambda _config, _settings: model,
            )
            result = await service.generate(customer_id, llm_config())
    finally:
        await engine.dispose()
    return {
        "customer_id": customer_id,
        "thread_id": result["thread_id"],
        "status": result["status"],
    }


if __name__ == "__main__":
    # Logs go to stderr so stdout carries only the JSON result.
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(file=sys.stderr))
    reference = sys.argv[1] if len(sys.argv) > 1 else "CUST-0037"
    print(json.dumps(asyncio.run(pause_thread(reference))))
