"""Generate and approve pitches; shared by the REST endpoints and the GraphQL mutation."""

import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import structlog
from langchain_core.language_models import BaseChatModel
from langgraph.types import Command
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.compliance import ComplianceIssue, check_edit
from app.agent.graph import ineligible_products
from app.agent.llm import LLMCallError, LLMRequestConfig, build_chat_model
from app.agent.state import PitchDraft, PitchRunContext, QueryEmbedder
from app.config import Settings
from app.models import Customer

log = structlog.get_logger(__name__)

ModelFactory = Callable[[LLMRequestConfig, Settings], BaseChatModel]


class CustomerNotFound(LookupError):
    pass


class ThreadNotFound(LookupError):
    pass


class NotAwaitingApproval(RuntimeError):
    pass


class EditedPitchNotCompliant(ValueError):
    def __init__(self, issues: Sequence[ComplianceIssue]) -> None:
        super().__init__("The edited pitch failed compliance checks.")
        self.issues = tuple(issues)


class LLMProviderError(RuntimeError):
    def __init__(self, kind: str, retry_after: str | None = None) -> None:
        super().__init__(f"LLM provider error ({kind})")
        self.kind = kind
        self.retry_after = retry_after


@dataclass
class PitchService:
    graph: Any
    session_factory: async_sessionmaker[AsyncSession]
    embedder: QueryEmbedder
    settings: Settings
    model_factory: ModelFactory = build_chat_model
    clock: Callable[[], float] = time.time
    persist: bool = True

    def _context(self, llm: BaseChatModel | None) -> PitchRunContext:
        return PitchRunContext(
            session_factory=self.session_factory,
            embedder=self.embedder,
            settings=self.settings,
            llm=llm,
            clock=self.clock,
            persist=self.persist,
        )

    async def generate(self, customer_id: int, llm_config: LLMRequestConfig) -> dict[str, Any]:
        """Run the workflow until it pauses for approval or ends."""
        async with self.session_factory() as session:
            customer = await session.get(Customer, customer_id)
        if customer is None:
            raise CustomerNotFound(customer_id)
        thread_id = str(uuid.uuid4())
        structlog.contextvars.bind_contextvars(thread_id=thread_id)
        as_of = self.settings.eligibility_as_of or datetime.now(UTC).date()
        model = self.model_factory(llm_config, self.settings)
        inputs = {
            "thread_id": thread_id,
            "customer_id": customer_id,
            "as_of": as_of.isoformat(),
            "max_attempts": self.settings.max_compliance_retries + 1,
            "llm_provider": llm_config.provider,
            "llm_model": llm_config.model,
            "status": "running",
            "attempts": 0,
        }
        config = {"configurable": {"thread_id": thread_id}}
        try:
            await self.graph.ainvoke(inputs, config, context=self._context(model))
        except LLMCallError as exc:
            raise LLMProviderError(exc.kind, exc.retry_after) from exc
        snapshot = await self.graph.aget_state(config)
        response = generation_response(thread_id, snapshot)
        _log_summary(response)
        return response

    async def approve(self, thread_id: str, edited_pitch: str | None) -> dict[str, Any]:
        """Resume a paused thread after re-checking any advisor edit (Requirement 12)."""
        structlog.contextvars.bind_contextvars(thread_id=thread_id)
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = await self.graph.aget_state(config)
        values = snapshot.values or {}
        if not values and not snapshot.next:
            raise ThreadNotFound(thread_id)
        if "human_approval" not in (snapshot.next or ()):
            raise NotAwaitingApproval(thread_id)
        draft = PitchDraft.model_validate(values["draft"])
        if edited_pitch is not None and edited_pitch.strip() != draft.body.strip():
            result = check_edit(
                draft,
                edited_pitch.strip(),
                chunks=values.get("retrieved_chunks") or [],
                eligible=values.get("eligible_products") or [],
                ineligible=ineligible_products(values),
                profile_figures=[values["customer"]["annual_income"]],
            )
            if not result.passed:
                log.info(
                    "pitch.edit.rejected",
                    issues=[issue.code.value for issue in result.issues],
                )
                raise EditedPitchNotCompliant(result.issues)
        command = Command(resume={"edited_pitch": edited_pitch})
        await self.graph.ainvoke(command, config, context=self._context(None))
        snapshot = await self.graph.aget_state(config)
        values = snapshot.values or {}
        response = {
            "thread_id": thread_id,
            "pitch_id": values.get("pitch_id"),
            "status": values.get("status"),
            "advisor_edited": bool(values.get("advisor_edited")),
            "final_text": values.get("final_text"),
            "sources": values.get("retrieved_chunks") or [],
            "generation_latency_ms": values.get("generation_latency_ms"),
        }
        _log_summary({**response, "compliance": {"attempts": values.get("attempts")}})
        return response


def generation_response(thread_id: str, snapshot: Any) -> dict[str, Any]:
    values: Mapping[str, Any] = snapshot.values or {}
    paused = "human_approval" in (snapshot.next or ())
    history = list(values.get("compliance_history") or [])
    usage = values.get("usage") or {}
    return {
        "thread_id": thread_id,
        "status": "awaiting_approval" if paused else values.get("status"),
        "pitch_id": values.get("pitch_id"),
        "eligibility": values.get("eligibility") or {},
        "draft": values.get("draft"),
        "sources": values.get("retrieved_chunks") or [],
        "compliance": {
            "passed": bool(history and history[-1].get("passed")),
            "attempts": int(values.get("attempts") or 0),
            "history": history,
        },
        "metrics": {
            "generation_latency_ms": values.get("generation_latency_ms"),
            "llm_calls": int(usage.get("llm_calls") or 0),
            "input_tokens": int(usage.get("input_tokens") or 0),
            "output_tokens": int(usage.get("output_tokens") or 0),
            "estimated_cost_usd": float(usage.get("estimated_cost_usd") or 0.0),
            "pricing_known": bool(usage.get("pricing_known", False)),
        },
    }


def _log_summary(response: Mapping[str, Any]) -> None:
    metrics = response.get("metrics") or {}
    log.info(
        "workflow.run.summary",
        status=response.get("status"),
        pitch_id=response.get("pitch_id"),
        compliance_attempts=(response.get("compliance") or {}).get("attempts"),
        generation_latency_ms=response.get("generation_latency_ms")
        or metrics.get("generation_latency_ms"),
        input_tokens=metrics.get("input_tokens"),
        output_tokens=metrics.get("output_tokens"),
        estimated_cost_usd=metrics.get("estimated_cost_usd"),
    )
