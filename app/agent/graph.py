"""LangGraph pitch workflow: eligibility, retrieval, generation, compliance, and approval.

The chat model arrives through LangGraph's runtime context (``PitchRunContext.llm``), so the
provider API key never enters workflow state, checkpoints, or ``config["configurable"]``.
Every finished run writes one audit row: ``approved`` from ``human_approval``, and
``rejected_compliance`` or ``no_eligible_products`` from ``record_outcome``.
"""

import difflib
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

import structlog
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.agent.compliance import check_draft
from app.agent.llm import LLMCallError, classify_provider_error, retry_after
from app.agent.prompts import build_messages
from app.agent.state import PitchDraft, PitchRunContext, PitchState
from app.eligibility import CustomerFacts, PolicyFacts, PolicyStatus, RiskTier, age_on, evaluate
from app.models import Customer, Pitch, Policy, Product
from app.observability import estimate_cost
from app.rag.retriever import build_retrieval_query, retrieve

log = structlog.get_logger(__name__)


@contextmanager
def node_timer(name: str, state: Mapping[str, Any]) -> Iterator[None]:
    started = time.perf_counter()
    try:
        yield
    finally:
        log.info(
            "workflow.node.completed",
            node=name,
            thread_id=state.get("thread_id"),
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
        )


def _elapsed_ms(state: Mapping[str, Any], now: float) -> int:
    return max(0, int((now - float(state.get("run_started_at") or now)) * 1000))


def active_categories(state: Mapping[str, Any]) -> list[str]:
    policies = state.get("policies") or []
    return sorted({p["category"] for p in policies if p["status"] == PolicyStatus.ACTIVE})


def ineligible_products(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    return list((state.get("eligibility") or {}).get("ineligible") or [])


async def analyze_profile(state: PitchState, runtime: Runtime[PitchRunContext]) -> dict[str, Any]:
    """Load the customer profile and policies; contact details stay in the database."""
    with node_timer("analyze_profile", state):
        ctx = runtime.context
        started = ctx.clock()
        async with ctx.session_factory() as session:
            customer = await session.get(Customer, state["customer_id"])
            if customer is None:
                raise LookupError(f"customer {state['customer_id']} not found")
            query = select(Policy.product_id, Policy.status, Product.category)
            query = query.join(Product, Product.id == Policy.product_id)
            query = query.where(Policy.customer_id == customer.id).order_by(Policy.id)
            rows = (await session.execute(query)).all()
        as_of = date.fromisoformat(state["as_of"])
        profile = {
            "id": customer.id,
            "customer_ref": customer.customer_ref,
            "advisor_id": customer.advisor_id,
            "first_name": customer.full_name.split()[0],
            "date_of_birth": customer.date_of_birth.isoformat(),
            "age": age_on(customer.date_of_birth, as_of),
            "occupation": customer.occupation,
            "marital_status": customer.marital_status,
            "dependents": customer.dependents,
            "annual_income": str(customer.annual_income),
            "risk_tier": customer.risk_tier,
            "financial_goals": list(customer.financial_goals),
        }
        policies = [
            {"product_id": row.product_id, "status": row.status, "category": row.category}
            for row in rows
        ]
    return {"run_started_at": started, "customer": profile, "policies": policies}


async def check_eligibility(state: PitchState, runtime: Runtime[PitchRunContext]) -> dict[str, Any]:
    """Apply the deterministic rules engine; the model never decides eligibility."""
    with node_timer("check_eligibility", state):
        async with runtime.context.session_factory() as session:
            products = (await session.scalars(select(Product).order_by(Product.code))).all()
            rules = [product.to_rules() for product in products]
        customer = state["customer"]
        facts = CustomerFacts(
            customer_id=customer["id"],
            date_of_birth=date.fromisoformat(customer["date_of_birth"]),
            annual_income=Decimal(customer["annual_income"]),
            risk_tier=RiskTier[customer["risk_tier"]],
        )
        policies = [
            PolicyFacts(policy["product_id"], policy["category"], PolicyStatus(policy["status"]))
            for policy in state.get("policies") or []
        ]
        report = evaluate(facts, policies, rules, date.fromisoformat(state["as_of"]))
        eligible = [
            {
                "id": decision.product_id,
                "code": decision.code,
                "name": decision.name,
                "category": decision.category,
                "risk_tier": decision.risk_tier.name,
            }
            for decision in report.eligible
        ]
        update: dict[str, Any] = {"eligibility": report.to_dict(), "eligible_products": eligible}
        if not eligible:
            update["status"] = "no_eligible_products"
    return update


async def retrieve_clauses(state: PitchState, runtime: Runtime[PitchRunContext]) -> dict[str, Any]:
    """Search brochure chunks of eligible products only, filtered inside the SQL query."""
    with node_timer("retrieve_clauses", state):
        ctx = runtime.context
        eligible = state["eligible_products"]
        query = build_retrieval_query(state["customer"], [p["category"] for p in eligible])
        vector = await ctx.embedder.embed_query(query)
        product_ids = [product["id"] for product in eligible]
        async with ctx.session_factory() as session:
            chunks = await retrieve(session, vector, product_ids, ctx.settings.retrieval_top_k)
    return {"retrieval_query": query, "retrieved_chunks": [c.model_dump() for c in chunks]}


async def generate_pitch(state: PitchState, runtime: Runtime[PitchRunContext]) -> dict[str, Any]:
    """Ask the runtime chat model for a structured, cited draft."""
    with node_timer("generate_pitch", state):
        ctx = runtime.context
        if ctx.llm is None:
            raise RuntimeError("generate_pitch needs a chat model in the runtime context")
        provider = state.get("llm_provider", "")
        model = state.get("llm_model", "")
        messages = build_messages(
            state["customer"],
            active_categories(state),
            state["eligible_products"],
            state.get("retrieved_chunks") or [],
            state.get("compliance_history") or [],
        )
        structured = ctx.llm.with_structured_output(PitchDraft, include_raw=True)
        started = time.perf_counter()
        try:
            result = await structured.ainvoke(messages)
        except Exception as exc:
            kind = classify_provider_error(exc)
            log.warning(
                "llm.call.failed",
                provider=provider,
                model=model,
                kind=kind,
                error_type=type(exc).__name__,
            )
            raise LLMCallError(kind, retry_after(exc)) from exc
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        output = result if isinstance(result, dict) else {"parsed": result}
        draft, error = _as_draft(output.get("parsed"), output.get("parsing_error"))
        usage_metadata = getattr(output.get("raw"), "usage_metadata", None) or {}
        input_tokens = int(usage_metadata.get("input_tokens") or 0)
        output_tokens = int(usage_metadata.get("output_tokens") or 0)
        cost, pricing_known = estimate_cost(provider, model, input_tokens, output_tokens)
        log.info(
            "llm.call.completed",
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=float(cost),
            pricing_known=pricing_known,
            parsed=draft is not None,
        )
    return {
        "draft": draft,
        "draft_error": error,
        "attempts": int(state.get("attempts") or 0) + 1,
        "usage": {
            "llm_calls": 1,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "estimated_cost_usd": float(cost),
            "pricing_known": pricing_known,
        },
    }


def _as_draft(parsed: Any, error: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(parsed, PitchDraft):
        return parsed.model_dump(), None
    if isinstance(parsed, dict):
        try:
            return PitchDraft.model_validate(parsed).model_dump(), None
        except ValidationError as exc:
            error = exc
    message = str(error) if error else "The model returned no structured output."
    return None, message[:500]


async def compliance_check(state: PitchState, runtime: Runtime[PitchRunContext]) -> dict[str, Any]:
    """Run the deterministic checks and decide between approval, retry, and rejection."""
    with node_timer("compliance_check", state):
        ctx = runtime.context
        raw_draft = state.get("draft")
        result = check_draft(
            PitchDraft.model_validate(raw_draft) if raw_draft else None,
            chunks=state.get("retrieved_chunks") or [],
            eligible=state.get("eligible_products") or [],
            ineligible=ineligible_products(state),
            profile_figures=[state["customer"]["annual_income"]],
            draft_error=state.get("draft_error"),
        )
        attempt = int(state.get("attempts") or 0)
        update: dict[str, Any] = {"compliance_history": [{"attempt": attempt, **result.to_dict()}]}
        now = ctx.clock()
        if result.passed:
            update["status"] = "awaiting_approval"
            update["drafted_at"] = datetime.fromtimestamp(now, UTC).isoformat()
            update["generation_latency_ms"] = _elapsed_ms(state, now)
        elif attempt >= int(state.get("max_attempts") or 3):
            update["status"] = "rejected_compliance"
            update["generation_latency_ms"] = _elapsed_ms(state, now)
        log.info(
            "compliance.check.completed",
            thread_id=state.get("thread_id"),
            attempt=attempt,
            passed=result.passed,
            issues=[issue.code.value for issue in result.issues],
        )
    return update


def approval_payload(state: Mapping[str, Any]) -> dict[str, Any]:
    """What the advisor reviews while the run is paused (Requirement 12.1)."""
    usage = state.get("usage") or {}
    return {
        "thread_id": state.get("thread_id"),
        "draft": state.get("draft"),
        "citations": citation_records(state.get("draft") or {}, state.get("retrieved_chunks")),
        "compliance_attempts": state.get("attempts"),
        "metrics": {
            "generation_latency_ms": state.get("generation_latency_ms"),
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "estimated_cost_usd": usage.get("estimated_cost_usd", 0.0),
        },
    }


def citation_records(
    draft: Mapping[str, Any],
    chunks: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    by_id = {chunk["chunk_id"]: chunk for chunk in chunks or []}
    records = []
    for index, citation in enumerate(draft.get("citations") or [], start=1):
        chunk = by_id.get(citation["chunk_id"], {})
        records.append(
            {
                "n": index,
                "chunk_id": citation["chunk_id"],
                "chunk_key": chunk.get("chunk_key"),
                "product_id": chunk.get("product_id"),
                "product_code": chunk.get("product_code"),
                "section": chunk.get("section"),
                "quote": citation["quote"],
            }
        )
    return records


def edit_diff(original: str, edited: str) -> str:
    lines = difflib.unified_diff(
        original.splitlines(),
        edited.splitlines(),
        fromfile="draft",
        tofile="approved",
        lineterm="",
    )
    return "\n".join(lines)


async def human_approval(state: PitchState, runtime: Runtime[PitchRunContext]) -> dict[str, Any]:
    """Pause for the advisor, then write the approved Pitch_Record.

    LangGraph re-runs this node from the top on resume, so nothing happens before interrupt().
    The PitchService has already passed any edit through the Compliance_Checker.
    """
    with node_timer("human_approval", state):
        decision = interrupt(approval_payload(state))
        ctx = runtime.context
        body = str((state.get("draft") or {}).get("body", ""))
        edited = decision.get("edited_pitch") if isinstance(decision, dict) else None
        final_text = body
        advisor_edited = False
        diff = None
        if isinstance(edited, str) and edited.strip() and edited.strip() != body.strip():
            final_text = edited.strip()
            advisor_edited = True
            diff = edit_diff(body, final_text)
        pitch_id = await save_pitch(
            ctx,
            state,
            status="approved",
            final_text=final_text,
            advisor_edited=advisor_edited,
            advisor_edit_diff=diff,
            approved_at=datetime.fromtimestamp(ctx.clock(), UTC),
        )
    return {
        "status": "approved",
        "final_text": final_text,
        "advisor_edited": advisor_edited,
        "pitch_id": pitch_id,
    }


async def record_outcome(state: PitchState, runtime: Runtime[PitchRunContext]) -> dict[str, Any]:
    """Write the audit row for runs that end without approval (Requirement 12)."""
    with node_timer("record_outcome", state):
        ctx = runtime.context
        latency = state.get("generation_latency_ms")
        if latency is None:
            latency = _elapsed_ms(state, ctx.clock())
        pitch_id = await save_pitch(
            ctx,
            {**state, "generation_latency_ms": latency},
            status=str(state.get("status") or "rejected_compliance"),
            final_text=None,
            advisor_edited=False,
            advisor_edit_diff=None,
            approved_at=None,
        )
    return {"pitch_id": pitch_id, "generation_latency_ms": latency}


async def save_pitch(
    ctx: PitchRunContext,
    state: Mapping[str, Any],
    *,
    status: str,
    final_text: str | None,
    advisor_edited: bool,
    advisor_edit_diff: str | None,
    approved_at: datetime | None,
) -> int | None:
    """Insert the run's Pitch_Record once; repeated calls return the existing row's ID."""
    if not ctx.persist:
        return None
    draft = state.get("draft") or {}
    usage = state.get("usage") or {}
    drafted_at = state.get("drafted_at")
    thread_id = uuid.UUID(str(state["thread_id"]))
    values = {
        "thread_id": thread_id,
        "customer_id": state["customer_id"],
        "advisor_id": state["customer"]["advisor_id"],
        "status": status,
        "as_of": date.fromisoformat(state["as_of"]),
        "eligibility_result": state.get("eligibility") or {},
        "headline": draft.get("headline"),
        "draft_text": draft.get("body"),
        "final_text": final_text,
        "advisor_edited": advisor_edited,
        "advisor_edit_diff": advisor_edit_diff,
        "recommended_product_ids": list(draft.get("recommended_product_ids") or []),
        "citations": citation_records(draft, state.get("retrieved_chunks")),
        "compliance_attempts": int(state.get("attempts") or 0),
        "compliance_history": list(state.get("compliance_history") or []),
        "generation_latency_ms": int(state.get("generation_latency_ms") or 0),
        "input_tokens": int(usage.get("input_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or 0),
        "estimated_cost_usd": Decimal(str(round(usage.get("estimated_cost_usd") or 0, 6))),
        "pricing_known": bool(usage.get("pricing_known", False)),
        "llm_provider": state.get("llm_provider"),
        "llm_model": state.get("llm_model"),
        "drafted_at": datetime.fromisoformat(drafted_at) if drafted_at else None,
        "approved_at": approved_at,
    }
    statement = pg_insert(Pitch).values(**values)
    statement = statement.on_conflict_do_nothing(index_elements=[Pitch.thread_id])
    statement = statement.returning(Pitch.id)
    async with ctx.session_factory() as session:
        pitch_id = (await session.execute(statement)).scalar_one_or_none()
        if pitch_id is None:
            existing = select(Pitch.id).where(Pitch.thread_id == thread_id)
            pitch_id = (await session.execute(existing)).scalar_one()
        await session.commit()
    log.info("pitch.saved", thread_id=str(thread_id), pitch_id=pitch_id, status=status)
    return int(pitch_id)


def route_after_eligibility(state: PitchState) -> str:
    return "retrieve_clauses" if state.get("eligible_products") else "record_outcome"


def route_after_compliance(state: PitchState) -> str:
    history = state.get("compliance_history") or []
    if history and history[-1]["passed"]:
        return "human_approval"
    if int(state.get("attempts") or 0) < int(state.get("max_attempts") or 3):
        return "generate_pitch"
    return "record_outcome"


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> Any:
    """Compile the workflow; production passes the Redis checkpointer."""
    builder = StateGraph(PitchState, context_schema=PitchRunContext)
    builder.add_node("analyze_profile", analyze_profile)
    builder.add_node("check_eligibility", check_eligibility)
    builder.add_node("retrieve_clauses", retrieve_clauses)
    builder.add_node("generate_pitch", generate_pitch)
    builder.add_node("compliance_check", compliance_check)
    builder.add_node("human_approval", human_approval)
    builder.add_node("record_outcome", record_outcome)
    builder.add_edge(START, "analyze_profile")
    builder.add_edge("analyze_profile", "check_eligibility")
    builder.add_conditional_edges(
        "check_eligibility",
        route_after_eligibility,
        ["retrieve_clauses", "record_outcome"],
    )
    builder.add_edge("retrieve_clauses", "generate_pitch")
    builder.add_edge("generate_pitch", "compliance_check")
    builder.add_conditional_edges(
        "compliance_check",
        route_after_compliance,
        ["human_approval", "generate_pitch", "record_outcome"],
    )
    builder.add_edge("human_approval", END)
    builder.add_edge("record_outcome", END)
    return builder.compile(checkpointer=checkpointer)
