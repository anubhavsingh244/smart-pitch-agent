"""Pydantic request and response models for the REST API."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

MAX_EDIT_CHARS = 10_000


class GenerateRequest(BaseModel):
    customer_id: int = Field(gt=0, description="ID of the customer to pitch to.")


class ApproveRequest(BaseModel):
    edited_pitch: str | None = Field(
        default=None,
        max_length=MAX_EDIT_CHARS,
        description="Advisor's edited pitch text. Omit or send null to approve the draft as is.",
    )

    @field_validator("edited_pitch")
    @classmethod
    def _not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("edited_pitch must not be empty")
        return value


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str | None = None
    details: list[Any] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class ComplianceSummary(BaseModel):
    passed: bool
    attempts: int
    history: list[dict[str, Any]]


class RunMetrics(BaseModel):
    generation_latency_ms: int | None = None
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    pricing_known: bool = False


class GenerateResponse(BaseModel):
    thread_id: str
    status: Literal["awaiting_approval", "rejected_compliance", "no_eligible_products"]
    pitch_id: int | None = Field(default=None, description="Set when the run ended.")
    eligibility: dict[str, Any]
    draft: dict[str, Any] | None = None
    sources: list[dict[str, Any]]
    compliance: ComplianceSummary
    metrics: RunMetrics


class ApproveResponse(BaseModel):
    thread_id: str
    pitch_id: int | None
    status: Literal["approved"]
    advisor_edited: bool
    final_text: str
    sources: list[dict[str, Any]]
    generation_latency_ms: int | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    checks: dict[str, str]
