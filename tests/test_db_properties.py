"""Property-based tests against PostgreSQL: retrieval filtering and workflow guarantees.

Properties 6, 14, 15, and 16. Each test seeds the database once, and Hypothesis runs its
examples against that data; tests whose runs write Pitch_Records clear them between examples.
"""

import json
import re
import string

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine
from structlog.testing import capture_logs

from app.database import create_session_factory
from app.rag.retriever import retrieve
from tests.fakes import (
    ScriptedChatModel,
    figure_free_draft,
    malformed_output,
    prohibited_draft,
    unit_vector,
)
from tests.support import build_service, customer_id, llm_config, pitch_rows

pytestmark = pytest.mark.db

DB_SETTINGS = settings(
    max_examples=15,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)
OUTCOMES = {
    "pass": figure_free_draft,
    "prohibited": prohibited_draft,
    "malformed": malformed_output,
}
KEY_ALPHABET = string.ascii_letters + string.digits
ELIGIBLE_CUSTOMER = "CUST-0037"
CHUNK_COUNTS = text(
    "SELECT p.id, count(c.id) FROM products AS p "
    "LEFT JOIN document_chunks AS c ON c.product_id = p.id GROUP BY p.id"
)
CONTACT_DETAILS = text(
    "SELECT email, phone, date_of_birth, full_name FROM customers WHERE customer_ref = :ref"
)


async def clear_pitches(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.execute(text("DELETE FROM pitches"))


@DB_SETTINGS
@given(data=st.data())
async def test_property_retrieval_never_leaks_ineligible_chunks(
    seeded_engine: AsyncEngine,
    data: st.DataObject,
) -> None:
    """Property 6: results come only from the eligible set, fill top_k, and are ranked."""
    async with seeded_engine.connect() as conn:
        counts = {product_id: count for product_id, count in await conn.execute(CHUNK_COUNTS)}
    eligible = data.draw(st.lists(st.sampled_from(sorted(counts)), unique=True))
    top_k = data.draw(st.integers(min_value=1, max_value=20))
    query = unit_vector(data.draw(st.text(max_size=40)))
    async with create_session_factory(seeded_engine)() as session:
        chunks = await retrieve(session, query, eligible, top_k)
    assert {chunk.product_id for chunk in chunks} <= set(eligible)
    assert len(chunks) == min(top_k, sum(counts[product_id] for product_id in eligible))
    scores = [chunk.score for chunk in chunks]
    assert scores == sorted(scores, reverse=True)


@DB_SETTINGS
@given(script=st.lists(st.sampled_from(sorted(OUTCOMES)), min_size=1, max_size=5))
async def test_property_retries_are_bounded_and_every_outcome_is_recorded(
    seeded_engine: AsyncEngine,
    script: list[str],
) -> None:
    """Property 14: at most 3 attempts; a run pauses on the first pass or records a rejection."""
    await clear_pitches(seeded_engine)
    model = ScriptedChatModel(*(OUTCOMES[name] for name in script))
    service = build_service(seeded_engine, model)
    result = await service.generate(
        await customer_id(seeded_engine, ELIGIBLE_CUSTOMER), llm_config()
    )
    # The scripted model repeats its last outcome, and the workflow allows 3 attempts.
    attempts = [*script, *[script[-1]] * 3][:3]
    rows = await pitch_rows(seeded_engine)
    if "pass" in attempts:
        first_pass = attempts.index("pass") + 1
        assert result["status"] == "awaiting_approval"
        assert result["compliance"]["attempts"] == first_pass
        assert len(model.prompts) == first_pass
        assert rows == []
    else:
        assert result["status"] == "rejected_compliance"
        assert len(model.prompts) == 3
        [row] = rows
        assert (row["status"], row["compliance_attempts"]) == ("rejected_compliance", 3)
        assert len(row["compliance_history"]) == 3


@DB_SETTINGS
@given(number=st.integers(min_value=1, max_value=60))
async def test_property_only_eligible_data_reaches_the_model(
    seeded_engine: AsyncEngine,
    number: int,
) -> None:
    """Property 15: prompts carry no ineligible product and no contact details."""
    reference = f"CUST-{number:04d}"
    model = ScriptedChatModel(figure_free_draft)
    service = build_service(seeded_engine, model)
    result = await service.generate(await customer_id(seeded_engine, reference), llm_config())
    await clear_pitches(seeded_engine)
    async with seeded_engine.connect() as conn:
        customer = (await conn.execute(CONTACT_DETAILS, {"ref": reference})).mappings().one()
    prompts = "\n".join(model.prompts)
    if not result["eligibility"]["eligible"]:
        assert prompts == ""
    for product in result["eligibility"]["ineligible"]:
        assert product["name"] not in prompts
        assert product["code"] not in prompts
    for value in (customer["email"], customer["phone"], customer["date_of_birth"].isoformat()):
        assert value not in prompts
    last_name = customer["full_name"].split()[-1]
    assert re.search(rf"\b{re.escape(last_name)}\b", prompts) is None


@DB_SETTINGS
@given(
    prefix=st.sampled_from(["sk-", "gsk_", "AIza", "key-"]),
    body=st.text(KEY_ALPHABET, min_size=20, max_size=40),
)
async def test_property_credentials_are_never_persisted_or_logged(
    seeded_engine: AsyncEngine,
    prefix: str,
    body: str,
) -> None:
    """Property 16: the key never reaches state, checkpoints, records, responses, or logs."""
    await clear_pitches(seeded_engine)
    key = prefix + body
    saver = InMemorySaver()
    model = ScriptedChatModel(figure_free_draft, api_key=key)
    service = build_service(seeded_engine, model, checkpointer=saver)
    target = await customer_id(seeded_engine, ELIGIBLE_CUSTOMER)
    with capture_logs() as events:
        result = await service.generate(target, llm_config(key))
        approved = await service.approve(result["thread_id"], None)
    config = {"configurable": {"thread_id": result["thread_id"]}}
    checkpoints = [repr(item) async for item in saver.alist(config)]
    snapshot = await service.graph.aget_state(config)
    rows = [dict(row) for row in await pitch_rows(seeded_engine)]
    assert approved["status"] == "approved"
    assert checkpoints
    assert all(key not in checkpoint for checkpoint in checkpoints)
    assert key not in json.dumps(snapshot.values, default=str)
    assert key not in json.dumps(rows, default=str)
    assert key not in json.dumps([result, approved], default=str)
    assert key not in repr(events)
