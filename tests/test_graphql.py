"""GraphQL tests against a seeded database (Requirement 15)."""

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import structlog
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncEngine

from app.graphql import resolvers
from app.graphql.schema import MAX_QUERY_DEPTH
from app.main import AppServices, create_app
from app.observability import configure_logging
from app.pitch_service import PitchService
from tests.fakes import ScriptedChatModel, prohibited_draft
from tests.support import build_service, customer_id, llm_config

pytestmark = pytest.mark.db

CUSTOMER = "query($id: ID!) { customer(id: $id) { id } }"
APPROVE = (
    "mutation($thread: ID!, $edit: String) { approvePitch(threadId: $thread, editedPitch: $edit) "
    "{ status advisorEdited finalText advisorEditDiff } }"
)


class GraphQLClient:
    def __init__(self, http: httpx.AsyncClient, service: PitchService, engine: AsyncEngine) -> None:
        self.http = http
        self.service = service
        self.engine = engine

    async def execute(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = {"query": query, "variables": variables or {}}
        response = await self.http.post("/graphql", json=payload)
        return response.json()

    async def paused_pitch(self, customer_ref: str = "CUST-0037") -> dict[str, Any]:
        target = await customer_id(self.engine, customer_ref)
        return await self.service.generate(target, llm_config())


@pytest.fixture
async def gql(seeded_engine: AsyncEngine) -> AsyncIterator[GraphQLClient]:
    service = build_service(seeded_engine, ScriptedChatModel())
    services = AppServices(
        settings=service.settings,
        session_factory=service.session_factory,
        redis=None,
        embedder=None,
        pitch_service=service,
    )
    transport = httpx.ASGITransport(app=create_app(services), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield GraphQLClient(http, service, seeded_engine)


def error_code(result: dict[str, Any]) -> str:
    return result["errors"][0]["extensions"]["code"]


async def test_customers_are_listed_in_id_order(gql: GraphQLClient) -> None:
    result = await gql.execute("{ customers(limit: 5) { customerRef age riskTier } }")
    rows = result["data"]["customers"]
    assert [row["customerRef"] for row in rows] == [f"CUST-000{n}" for n in range(1, 6)]
    assert rows[0]["age"] == 17
    assert rows[0]["riskTier"] == "LOW"


async def test_customer_profile_with_advisor_and_policies(gql: GraphQLClient) -> None:
    query = (
        "query($id: ID!) { customer(id: $id) { customerRef annualIncome "
        "advisor { advisorCode } policies { status product { code } } } }"
    )
    target = await customer_id(gql.engine, "CUST-0027")
    customer = (await gql.execute(query, {"id": str(target)}))["data"]["customer"]
    assert customer["customerRef"] == "CUST-0027"
    assert customer["annualIncome"] == "90000.00"
    assert customer["advisor"] == {"advisorCode": "ADV-003"}
    assert customer["policies"] == [{"status": "ACTIVE", "product": {"code": "TERM-SHIELD"}}]


@pytest.mark.parametrize(
    ("raw_id", "code"),
    [("999999", "NOT_FOUND"), ("abc", "BAD_USER_INPUT"), ("-3", "BAD_USER_INPUT")],
)
async def test_customer_lookup_errors(gql: GraphQLClient, raw_id: str, code: str) -> None:
    result = await gql.execute(CUSTOMER, {"id": raw_id})
    assert result["data"] == {"customer": None}
    assert error_code(result) == code


@pytest.mark.parametrize("limit", [0, 101])
async def test_limits_are_validated(gql: GraphQLClient, limit: int) -> None:
    result = await gql.execute("query($n: Int!) { customers(limit: $n) { id } }", {"n": limit})
    assert error_code(result) == "BAD_USER_INPUT"


async def test_recommended_products_come_from_the_rules_engine(gql: GraphQLClient) -> None:
    query = (
        "query($id: ID!) { recommendedProducts(customerId: $id) { asOf eligible { code } "
        "ineligible { product { code } failures { code message } } } }"
    )
    target = await customer_id(gql.engine, "CUST-0027")
    recommendation = (await gql.execute(query, {"id": str(target)}))["data"]["recommendedProducts"]
    assert recommendation["asOf"] == "2025-01-01"
    failures = {
        item["product"]["code"]: [failure["code"] for failure in item["failures"]]
        for item in recommendation["ineligible"]
    }
    assert failures["TERM-SHIELD"] == ["ALREADY_HOLDS", "POLICY_CONFLICT"]
    assert failures["FAMILY-TERM"] == ["POLICY_CONFLICT"]
    assert "HEALTH-BASIC" in [product["code"] for product in recommendation["eligible"]]


async def test_pitch_history_lists_every_outcome_newest_first(gql: GraphQLClient) -> None:
    target = await customer_id(gql.engine, "CUST-0037")
    rejecting = build_service(gql.engine, ScriptedChatModel(prohibited_draft))
    await rejecting.generate(target, llm_config())
    paused = await gql.paused_pitch()
    await gql.service.approve(paused["thread_id"], None)
    query = (
        "query($id: ID!) { pitchHistory(customerId: $id) { status complianceAttempts "
        "complianceIssues advisorEdited products { code } citations { quote } } }"
    )
    history = (await gql.execute(query, {"id": str(target)}))["data"]["pitchHistory"]
    assert [item["status"] for item in history] == ["APPROVED", "REJECTED_COMPLIANCE"]
    assert history[1]["complianceAttempts"] == 3
    assert history[1]["complianceIssues"] == ["PROHIBITED_CLAIM"]
    assert history[0]["products"]
    assert history[0]["citations"]


async def test_approve_pitch_mutation(gql: GraphQLClient) -> None:
    paused = await gql.paused_pitch()
    edit = paused["draft"]["body"] + " Talk soon."
    result = await gql.execute(APPROVE, {"thread": paused["thread_id"], "edit": edit})
    pitch = result["data"]["approvePitch"]
    assert pitch["status"] == "APPROVED"
    assert pitch["advisorEdited"] is True
    assert pitch["finalText"] == edit
    assert "Talk soon." in pitch["advisorEditDiff"]
    again = await gql.execute(APPROVE, {"thread": paused["thread_id"]})
    assert error_code(again) == "CONFLICT"


async def test_a_noncompliant_edit_is_rejected(gql: GraphQLClient) -> None:
    paused = await gql.paused_pitch()
    edit = paused["draft"]["body"] + " It is risk-free."
    result = await gql.execute(APPROVE, {"thread": paused["thread_id"], "edit": edit})
    assert result["data"] == {"approvePitch": None}
    assert error_code(result) == "BAD_USER_INPUT"
    assert result["errors"][0]["extensions"]["issues"][0]["code"] == "PROHIBITED_CLAIM"


@pytest.mark.parametrize(
    ("thread", "code"),
    [("not-a-uuid", "BAD_USER_INPUT"), ("6f1c2b9e-1a2b-4c3d-8e9f-0123456789ab", "NOT_FOUND")],
)
async def test_approve_pitch_errors(gql: GraphQLClient, thread: str, code: str) -> None:
    result = await gql.execute(APPROVE, {"thread": thread})
    assert error_code(result) == code


async def test_unexpected_errors_are_masked_and_logged(
    gql: GraphQLClient,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def explode(self: resolvers.Loaders, ids: list[int]) -> list[Any]:
        raise RuntimeError("database exploded: secret detail")

    monkeypatch.setattr(resolvers.Loaders, "_advisors", explode)
    target = await customer_id(gql.engine, "CUST-0002")
    query = "query($id: ID!) { customer(id: $id) { advisor { advisorCode } } }"
    configure_logging("INFO")
    try:
        result = await gql.execute(query, {"id": str(target)})
        output = capsys.readouterr().out
    finally:
        root = logging.getLogger()
        for handler in [h for h in root.handlers if h.get_name() == "smart-pitch-json"]:
            root.removeHandler(handler)
        structlog.reset_defaults()
    error = result["errors"][0]
    assert error["message"] == "Internal server error"
    assert error["extensions"]["code"] == "INTERNAL_SERVER_ERROR"
    assert "secret detail" not in json.dumps(result)
    events = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    [logged] = [item for item in events if item["event"] == "graphql.unexpected_error"]
    assert logged["error_type"] == "RuntimeError"
    assert logged["request_id"]
    assert "database exploded" in logged["exception"]


async def test_queries_deeper_than_the_limit_are_rejected(gql: GraphQLClient) -> None:
    selection = "id"
    for _ in range(MAX_QUERY_DEPTH // 2 + 1):
        selection = f"advisor {{ customers {{ {selection} }} }}"
    result = await gql.execute(f"{{ customers(limit: 1) {{ {selection} }} }}")
    assert result.get("data") is None
    assert "depth" in result["errors"][0]["message"].lower()


async def test_nested_fields_use_a_constant_number_of_queries(gql: GraphQLClient) -> None:
    statements: list[str] = []

    def record(*args: Any) -> None:
        statements.append(str(args[2]))

    query = (
        "query($n: Int!) { customers(limit: $n) { advisor { advisorCode } "
        "policies { product { code } } } }"
    )
    counts: list[int] = []
    event.listen(gql.engine.sync_engine, "before_cursor_execute", record)
    try:
        # Both pages include customers with policies, so every nested level is loaded.
        for size in (30, 60):
            statements.clear()
            result = await gql.execute(query, {"n": size})
            assert any(row["policies"] for row in result["data"]["customers"])
            counts.append(len(statements))
    finally:
        event.remove(gql.engine.sync_engine, "before_cursor_execute", record)
    # One query each for customers, advisors, policies, and products.
    assert counts[0] == counts[1] <= 4
