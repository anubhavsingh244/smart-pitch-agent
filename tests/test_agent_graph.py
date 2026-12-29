"""Workflow tests with a scripted fake chat model (Requirements 7, 9, 10, 11, 12, and 19.5)."""

import asyncio
import itertools
import json
import uuid
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.agent.checkpoint import redis_checkpointer
from app.agent.graph import build_graph
from app.agent.state import PitchRunContext
from app.database import create_session_factory
from app.pitch_service import (
    EditedPitchNotCompliant,
    LLMProviderError,
    NotAwaitingApproval,
    PitchService,
    ThreadNotFound,
)
from tests.fakes import (
    FailingChatModel,
    FakeEmbedder,
    ScriptedChatModel,
    compliant_draft,
    malformed_output,
    prohibited_draft,
)
from tests.support import (
    AS_OF,
    TEST_API_KEY,
    build_service,
    customer_id,
    llm_config,
    make_settings,
    pitch_rows,
)

pytestmark = pytest.mark.db

ELIGIBLE_CUSTOMER = "CUST-0037"  # age 30, LOW risk tolerance, no policies
NO_ELIGIBLE_CUSTOMER = "CUST-0001"  # age 17, below every minimum age


def thread_config(result: dict[str, Any]) -> dict[str, Any]:
    return {"configurable": {"thread_id": result["thread_id"]}}


async def generate(
    engine: AsyncEngine,
    model: Any = None,
    customer: str = ELIGIBLE_CUSTOMER,
    **kwargs: Any,
) -> tuple[PitchService, dict[str, Any]]:
    service = build_service(engine, model, **kwargs)
    result = await service.generate(await customer_id(engine, customer), llm_config())
    return service, result


async def test_success_path_pauses_for_approval_without_a_record(
    seeded_engine: AsyncEngine,
) -> None:
    service, result = await generate(seeded_engine)
    assert result["status"] == "awaiting_approval"
    assert result["pitch_id"] is None
    assert result["compliance"]["passed"] is True
    assert result["compliance"]["attempts"] == 1
    assert result["metrics"]["input_tokens"] == 120
    assert result["metrics"]["output_tokens"] == 80
    assert result["draft"]["citations"]
    eligible_ids = {item["product_id"] for item in result["eligibility"]["eligible"]}
    assert result["sources"]
    assert {source["product_id"] for source in result["sources"]} <= eligible_ids
    assert await pitch_rows(seeded_engine) == []
    snapshot = await service.graph.aget_state(thread_config(result))
    assert snapshot.next == ("human_approval",)


async def test_a_failed_draft_is_retried_with_its_issues(seeded_engine: AsyncEngine) -> None:
    model = ScriptedChatModel(prohibited_draft, compliant_draft)
    _, result = await generate(seeded_engine, model)
    assert result["status"] == "awaiting_approval"
    assert result["compliance"]["attempts"] == 2
    first = result["compliance"]["history"][0]
    assert first["passed"] is False
    assert first["issues"][0]["code"] == "PROHIBITED_CLAIM"
    assert "PROHIBITED_CLAIM" not in model.prompts[0]
    assert "PROHIBITED_CLAIM" in model.prompts[1]
    assert result["metrics"]["llm_calls"] == 2
    assert result["metrics"]["input_tokens"] == 240


async def test_three_failures_are_recorded_as_rejected(seeded_engine: AsyncEngine) -> None:
    model = ScriptedChatModel(prohibited_draft)
    _, result = await generate(seeded_engine, model)
    assert result["status"] == "rejected_compliance"
    assert len(model.prompts) == 3
    [row] = await pitch_rows(seeded_engine)
    assert row["id"] == result["pitch_id"]
    assert row["status"] == "rejected_compliance"
    assert row["compliance_attempts"] == 3
    assert len(row["compliance_history"]) == 3
    assert row["draft_text"]
    assert row["final_text"] is None
    assert row["approved_at"] is None


async def test_malformed_output_counts_as_an_attempt(seeded_engine: AsyncEngine) -> None:
    model = ScriptedChatModel(malformed_output, compliant_draft)
    _, result = await generate(seeded_engine, model)
    assert result["status"] == "awaiting_approval"
    assert result["compliance"]["history"][0]["issues"][0]["code"] == "MALFORMED_OUTPUT"


async def test_no_eligible_products_is_recorded_without_model_or_retrieval(
    seeded_engine: AsyncEngine,
) -> None:
    model = ScriptedChatModel()
    embedder = FakeEmbedder()
    _, result = await generate(seeded_engine, model, NO_ELIGIBLE_CUSTOMER, embedder=embedder)
    assert result["status"] == "no_eligible_products"
    assert model.prompts == []
    assert embedder.calls == []
    [row] = await pitch_rows(seeded_engine)
    assert row["id"] == result["pitch_id"]
    assert row["status"] == "no_eligible_products"
    assert row["compliance_attempts"] == 0
    assert row["eligibility_result"]["eligible"] == []
    assert len(row["eligibility_result"]["ineligible"]) == 12


async def test_approval_without_edits(seeded_engine: AsyncEngine) -> None:
    service, result = await generate(seeded_engine)
    approved = await service.approve(result["thread_id"], None)
    assert approved["status"] == "approved"
    assert approved["advisor_edited"] is False
    assert approved["final_text"] == result["draft"]["body"]
    [row] = await pitch_rows(seeded_engine)
    assert row["status"] == "approved"
    assert row["final_text"] == result["draft"]["body"]
    assert row["advisor_edit_diff"] is None
    assert row["approved_at"] is not None
    assert row["citations"][0]["chunk_id"] == result["draft"]["citations"][0]["chunk_id"]
    assert row["llm_provider"] == "groq"


async def test_approval_with_a_compliant_edit(seeded_engine: AsyncEngine) -> None:
    service, result = await generate(seeded_engine)
    edited = result["draft"]["body"] + " Call me any time with questions."
    approved = await service.approve(result["thread_id"], edited)
    assert approved["advisor_edited"] is True
    [row] = await pitch_rows(seeded_engine)
    assert row["status"] == "approved"
    assert row["final_text"] == edited
    assert row["draft_text"] == result["draft"]["body"]
    assert "+" in row["advisor_edit_diff"]
    assert "Call me any time" in row["advisor_edit_diff"]


async def test_a_noncompliant_edit_is_rejected_and_the_thread_stays_paused(
    seeded_engine: AsyncEngine,
) -> None:
    service, result = await generate(seeded_engine)
    edited = result["draft"]["body"] + " These are guaranteed returns."
    with pytest.raises(EditedPitchNotCompliant) as error:
        await service.approve(result["thread_id"], edited)
    assert [issue.code for issue in error.value.issues] == ["PROHIBITED_CLAIM"]
    assert await pitch_rows(seeded_engine) == []
    snapshot = await service.graph.aget_state(thread_config(result))
    assert snapshot.next == ("human_approval",)
    approved = await service.approve(result["thread_id"], None)
    assert approved["status"] == "approved"


async def test_a_second_approval_is_refused_and_one_record_remains(
    seeded_engine: AsyncEngine,
) -> None:
    service, result = await generate(seeded_engine)
    await service.approve(result["thread_id"], None)
    with pytest.raises(NotAwaitingApproval):
        await service.approve(result["thread_id"], None)
    assert len(await pitch_rows(seeded_engine)) == 1


async def test_concurrent_approvals_write_one_record(seeded_engine: AsyncEngine) -> None:
    service, result = await generate(seeded_engine)
    outcomes = await asyncio.gather(
        service.approve(result["thread_id"], None),
        service.approve(result["thread_id"], None),
        return_exceptions=True,
    )
    approved = [outcome for outcome in outcomes if isinstance(outcome, dict)]
    assert approved
    assert all(isinstance(o, dict | NotAwaitingApproval) for o in outcomes)
    [row] = await pitch_rows(seeded_engine)
    assert {outcome["pitch_id"] for outcome in approved} == {row["id"]}


async def test_unknown_thread_is_reported(seeded_engine: AsyncEngine) -> None:
    with pytest.raises(ThreadNotFound):
        await build_service(seeded_engine).approve(str(uuid.uuid4()), None)


async def test_latency_excludes_the_approval_wait(seeded_engine: AsyncEngine) -> None:
    ticks = itertools.count(1_000.0, 0.25)
    service, result = await generate(seeded_engine, clock=lambda: next(ticks))
    latency = result["metrics"]["generation_latency_ms"]
    for _ in range(10_000):
        next(ticks)
    await service.approve(result["thread_id"], None)
    [row] = await pitch_rows(seeded_engine)
    assert row["generation_latency_ms"] == latency
    assert 0 < latency < 10_000


async def test_a_provider_failure_stops_the_run_without_a_record(
    seeded_engine: AsyncEngine,
) -> None:
    service = build_service(seeded_engine, FailingChatModel(401))
    with pytest.raises(LLMProviderError) as error:
        await service.generate(await customer_id(seeded_engine, ELIGIBLE_CUSTOMER), llm_config())
    assert error.value.kind == "auth"
    assert await pitch_rows(seeded_engine) == []


async def test_persist_false_writes_nothing(seeded_engine: AsyncEngine) -> None:
    thread_id = str(uuid.uuid4())
    context = PitchRunContext(
        session_factory=create_session_factory(seeded_engine),
        embedder=FakeEmbedder(),
        settings=make_settings(),
        persist=False,
    )
    inputs = {
        "thread_id": thread_id,
        "customer_id": await customer_id(seeded_engine, NO_ELIGIBLE_CUSTOMER),
        "as_of": AS_OF.isoformat(),
        "max_attempts": 3,
        "status": "running",
        "attempts": 0,
    }
    graph = build_graph(InMemorySaver())
    await graph.ainvoke(inputs, {"configurable": {"thread_id": thread_id}}, context=context)
    assert await pitch_rows(seeded_engine) == []


async def test_prompts_carry_only_eligible_products_and_no_contact_details(
    seeded_engine: AsyncEngine,
) -> None:
    model = ScriptedChatModel()
    _, result = await generate(seeded_engine, model)
    prompt = model.prompts[0]
    for product in result["eligibility"]["ineligible"]:
        assert product["name"] not in prompt
        assert product["code"] not in prompt
    async with seeded_engine.connect() as conn:
        query = text("SELECT * FROM customers WHERE customer_ref = :ref")
        customer = (await conn.execute(query, {"ref": ELIGIBLE_CUSTOMER})).mappings().one()
    for value in (customer["email"], customer["phone"], customer["date_of_birth"].isoformat()):
        assert value not in prompt
    assert customer["full_name"].split()[-1] not in prompt
    assert f"First name: {customer['full_name'].split()[0]}" in prompt


async def test_the_api_key_never_reaches_state_checkpoints_or_records(
    seeded_engine: AsyncEngine,
) -> None:
    saver = InMemorySaver()
    model = ScriptedChatModel(api_key=TEST_API_KEY)
    service = build_service(seeded_engine, model, checkpointer=saver)
    target = await customer_id(seeded_engine, ELIGIBLE_CUSTOMER)
    result = await service.generate(target, llm_config(TEST_API_KEY))
    await service.approve(result["thread_id"], None)
    checkpoints = [repr(item) async for item in saver.alist(thread_config(result))]
    assert checkpoints
    assert all(TEST_API_KEY not in checkpoint for checkpoint in checkpoints)
    snapshot = await service.graph.aget_state(thread_config(result))
    assert TEST_API_KEY not in json.dumps(snapshot.values, default=str)
    rows = [dict(row) for row in await pitch_rows(seeded_engine)]
    assert TEST_API_KEY not in json.dumps(rows, default=str)


async def _read_key(client: Redis, key: bytes) -> bytes:
    kind = (await client.type(key)).decode()
    if kind == "string":
        value: Any = await client.get(key)
    elif kind == "hash":
        value = await client.hgetall(key)
    elif kind == "list":
        value = await client.lrange(key, 0, -1)
    elif kind == "set":
        value = await client.smembers(key)
    elif kind == "zset":
        value = await client.zrange(key, 0, -1)
    elif kind == "ReJSON-RL":
        value = await client.execute_command("JSON.GET", key)
    else:
        value = await client.dump(key)
    return repr(value).encode()


@pytest.mark.redis
async def test_a_paused_thread_survives_a_restart_with_redis(
    seeded_engine: AsyncEngine,
    redis_url: str,
) -> None:
    model = ScriptedChatModel(api_key=TEST_API_KEY)
    target = await customer_id(seeded_engine, ELIGIBLE_CUSTOMER)
    async with redis_checkpointer(redis_url) as saver:
        service = build_service(seeded_engine, model, checkpointer=saver)
        result = await service.generate(target, llm_config(TEST_API_KEY))
    assert result["status"] == "awaiting_approval"
    async with redis_checkpointer(redis_url) as saver:
        restarted = build_service(seeded_engine, model, checkpointer=saver)
        approved = await restarted.approve(result["thread_id"], None)
    assert approved["status"] == "approved"
    client = Redis.from_url(redis_url)
    try:
        keys = [key async for key in client.scan_iter(count=500)]
        assert keys
        for key in keys:
            assert TEST_API_KEY.encode() not in await _read_key(client, key)
    finally:
        await client.aclose()
