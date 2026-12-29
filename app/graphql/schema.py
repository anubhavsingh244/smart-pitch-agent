"""Strawberry GraphQL schema: customers, recommendations, pitch history, and approval."""

from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any

import strawberry
import structlog
from graphql import GraphQLError
from strawberry.extensions import MaskErrors, QueryDepthLimiter
from strawberry.fastapi import GraphQLRouter
from strawberry.types import ExecutionContext, Info

from app import models
from app.eligibility import age_on
from app.graphql.resolvers import (
    EXPECTED_ERRORS,
    BadUserInputError,
    ConflictError,
    GraphQLContext,
    NotFoundError,
    check_limit,
    eligibility_for,
    get_context,
    load_customer,
    load_pitch,
    parse_id,
    parse_thread_id,
    pitch_history,
)
from app.pitch_service import EditedPitchNotCompliant, NotAwaitingApproval, ThreadNotFound
from app.schemas import MAX_EDIT_CHARS

log = structlog.get_logger(__name__)

INTERNAL_ERROR_MESSAGE = "Internal server error"
MAX_QUERY_DEPTH = 10
ContextInfo = Info[GraphQLContext, None]


@strawberry.enum(name="RiskTier")
class RiskTierEnum(Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


@strawberry.enum(name="PolicyStatus")
class PolicyStatusEnum(Enum):
    ACTIVE = "ACTIVE"
    LAPSED = "LAPSED"
    CANCELLED = "CANCELLED"
    MATURED = "MATURED"


@strawberry.enum
class PitchStatus(Enum):
    APPROVED = "approved"
    REJECTED_COMPLIANCE = "rejected_compliance"
    NO_ELIGIBLE_PRODUCTS = "no_eligible_products"


@strawberry.type
class Product:
    id: strawberry.ID
    code: str
    name: str
    category: str
    risk_tier: RiskTierEnum
    min_age: int
    max_age: int
    min_annual_income: Decimal
    summary: str


@strawberry.type
class Policy:
    id: strawberry.ID
    policy_number: str
    status: PolicyStatusEnum
    start_date: date
    end_date: date | None
    sum_assured: Decimal
    annual_premium: Decimal
    product_id: strawberry.Private[int]

    @strawberry.field
    async def product(self, info: ContextInfo) -> Product:
        row = await info.context.loaders.product_by_id.load(self.product_id)
        return product_type(row)


@strawberry.type
class Advisor:
    id: strawberry.ID
    advisor_code: str
    full_name: str
    region: str

    @strawberry.field
    async def customers(self, info: ContextInfo) -> list["Customer"]:
        rows = await info.context.loaders.customers_by_advisor_id.load(int(self.id))
        return [customer_type(row, info.context.as_of) for row in rows]


@strawberry.type
class Customer:
    id: strawberry.ID
    customer_ref: str
    full_name: str
    age: int
    occupation: str
    marital_status: str
    dependents: int
    annual_income: Decimal
    risk_tier: RiskTierEnum
    financial_goals: list[str]
    advisor_id: strawberry.Private[int]

    @strawberry.field
    async def advisor(self, info: ContextInfo) -> Advisor:
        row = await info.context.loaders.advisor_by_id.load(self.advisor_id)
        return advisor_type(row)

    @strawberry.field
    async def policies(self, info: ContextInfo) -> list[Policy]:
        rows = await info.context.loaders.policies_by_customer_id.load(int(self.id))
        return [policy_type(row) for row in rows]


@strawberry.type
class RuleFailure:
    code: str
    message: str


@strawberry.type
class IneligibleProduct:
    product: Product
    failures: list[RuleFailure]


@strawberry.type
class Recommendation:
    customer_id: strawberry.ID
    as_of: date
    eligible: list[Product]
    ineligible: list[IneligibleProduct]


@strawberry.type
class PitchCitation:
    chunk_id: strawberry.ID
    product_code: str | None
    section: str | None
    quote: str


@strawberry.type
class Pitch:
    id: strawberry.ID
    thread_id: strawberry.ID
    status: PitchStatus
    as_of: date
    headline: str | None
    draft_text: str | None
    final_text: str | None
    advisor_edited: bool
    advisor_edit_diff: str | None
    citations: list[PitchCitation]
    compliance_attempts: int
    compliance_issues: list[str]
    generation_latency_ms: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: Decimal
    llm_provider: str | None
    llm_model: str | None
    created_at: datetime
    drafted_at: datetime | None
    approved_at: datetime | None
    product_ids: strawberry.Private[list[int]]

    @strawberry.field
    async def products(self, info: ContextInfo) -> list[Product]:
        rows = await info.context.loaders.product_by_id.load_many(self.product_ids)
        return [product_type(row) for row in rows if row is not None]


def product_type(row: models.Product) -> Product:
    return Product(
        id=strawberry.ID(str(row.id)),
        code=row.code,
        name=row.name,
        category=row.category,
        risk_tier=RiskTierEnum(row.risk_tier),
        min_age=row.min_age,
        max_age=row.max_age,
        min_annual_income=row.min_annual_income,
        summary=row.summary,
    )


def policy_type(row: models.Policy) -> Policy:
    return Policy(
        id=strawberry.ID(str(row.id)),
        policy_number=row.policy_number,
        status=PolicyStatusEnum(row.status),
        start_date=row.start_date,
        end_date=row.end_date,
        sum_assured=row.sum_assured,
        annual_premium=row.annual_premium,
        product_id=row.product_id,
    )


def advisor_type(row: models.Advisor) -> Advisor:
    return Advisor(
        id=strawberry.ID(str(row.id)),
        advisor_code=row.advisor_code,
        full_name=row.full_name,
        region=row.region,
    )


def customer_type(row: models.Customer, as_of: date) -> Customer:
    return Customer(
        id=strawberry.ID(str(row.id)),
        customer_ref=row.customer_ref,
        full_name=row.full_name,
        age=age_on(row.date_of_birth, as_of),
        occupation=row.occupation,
        marital_status=row.marital_status,
        dependents=row.dependents,
        annual_income=row.annual_income,
        risk_tier=RiskTierEnum(row.risk_tier),
        financial_goals=list(row.financial_goals),
        advisor_id=row.advisor_id,
    )


def pitch_type(row: models.Pitch) -> Pitch:
    issue_codes: list[str] = []
    for attempt in row.compliance_history or []:
        for issue in attempt.get("issues", []):
            if issue["code"] not in issue_codes:
                issue_codes.append(issue["code"])
    citations = [
        PitchCitation(
            chunk_id=strawberry.ID(str(citation.get("chunk_id"))),
            product_code=citation.get("product_code"),
            section=citation.get("section"),
            quote=str(citation.get("quote", "")),
        )
        for citation in row.citations or []
    ]
    return Pitch(
        id=strawberry.ID(str(row.id)),
        thread_id=strawberry.ID(str(row.thread_id)),
        status=PitchStatus(row.status),
        as_of=row.as_of,
        headline=row.headline,
        draft_text=row.draft_text,
        final_text=row.final_text,
        advisor_edited=row.advisor_edited,
        advisor_edit_diff=row.advisor_edit_diff,
        citations=citations,
        compliance_attempts=row.compliance_attempts,
        compliance_issues=issue_codes,
        generation_latency_ms=row.generation_latency_ms,
        input_tokens=row.input_tokens,
        output_tokens=row.output_tokens,
        estimated_cost_usd=row.estimated_cost_usd,
        llm_provider=row.llm_provider,
        llm_model=row.llm_model,
        created_at=row.created_at,
        drafted_at=row.drafted_at,
        approved_at=row.approved_at,
        product_ids=list(row.recommended_product_ids or []),
    )


@strawberry.type
class Query:
    @strawberry.field(description="Customers for the advisor UI selector, ordered by ID.")
    async def customers(
        self,
        info: ContextInfo,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Customer]:
        check_limit(limit)
        if offset < 0:
            raise BadUserInputError("offset must not be negative.")
        statement = models.Customer.__table__.select().with_only_columns(models.Customer.id)
        statement = statement.order_by(models.Customer.id).limit(limit).offset(offset)
        ids = [row.id for row in await info.context.db.rows(statement)]
        rows = [await load_customer(info.context.db, customer_id) for customer_id in ids]
        return [customer_type(row, info.context.as_of) for row in rows]

    @strawberry.field(description="One customer's profile, advisor, and policies.")
    async def customer(self, info: ContextInfo, id: strawberry.ID) -> Customer | None:
        row = await load_customer(info.context.db, parse_id(id))
        return customer_type(row, info.context.as_of)

    @strawberry.field(description="Eligible and ineligible products from the rules engine.")
    async def recommended_products(
        self,
        info: ContextInfo,
        customer_id: strawberry.ID,
    ) -> Recommendation | None:
        customer = await load_customer(info.context.db, parse_id(customer_id, "customerId"))
        report, products = await eligibility_for(info.context.db, customer, info.context.as_of)
        return Recommendation(
            customer_id=strawberry.ID(str(customer.id)),
            as_of=report.as_of,
            eligible=[product_type(products[item.product_id]) for item in report.eligible],
            ineligible=[
                IneligibleProduct(
                    product=product_type(products[item.product_id]),
                    failures=[
                        RuleFailure(code=failure.code.value, message=failure.message)
                        for failure in item.failures
                    ],
                )
                for item in report.ineligible
            ],
        )

    @strawberry.field(description="Audit records of every outcome, newest first.")
    async def pitch_history(
        self,
        info: ContextInfo,
        customer_id: strawberry.ID,
        limit: int = 20,
    ) -> list[Pitch] | None:
        check_limit(limit)
        customer = await load_customer(info.context.db, parse_id(customer_id, "customerId"))
        rows = await pitch_history(info.context.db, customer.id, limit)
        return [pitch_type(row) for row in rows]


@strawberry.type
class Mutation:
    @strawberry.mutation(description="Approve a paused pitch, optionally with advisor edits.")
    async def approve_pitch(
        self,
        info: ContextInfo,
        thread_id: strawberry.ID,
        edited_pitch: str | None = None,
    ) -> Pitch | None:
        thread = parse_thread_id(thread_id)
        if edited_pitch is not None and not 1 <= len(edited_pitch.strip()) <= MAX_EDIT_CHARS:
            raise BadUserInputError(f"editedPitch must be 1 to {MAX_EDIT_CHARS} characters.")
        try:
            result = await info.context.pitch_service.approve(thread, edited_pitch)
        except ThreadNotFound as exc:
            raise NotFoundError("Thread not found.") from exc
        except NotAwaitingApproval as exc:
            raise ConflictError("The thread is not awaiting approval.") from exc
        except EditedPitchNotCompliant as exc:
            issues = [issue.to_dict() for issue in exc.issues]
            message = "The edited pitch failed compliance checks."
            raise BadUserInputError(message, issues=issues) from exc
        row = await load_pitch(info.context.db, int(result["pitch_id"]))
        return pitch_type(row) if row is not None else None


def is_unexpected(error: GraphQLError) -> bool:
    """Errors raised on purpose and validation errors keep their message; others are masked."""
    original = error.original_error
    return original is not None and not isinstance(original, EXPECTED_ERRORS)


class MaskUnexpectedErrors(MaskErrors):
    """Log the original exception, then replace it with a generic INTERNAL_SERVER_ERROR."""

    def anonymise_error(self, error: GraphQLError) -> GraphQLError:
        original = error.original_error
        log.error(
            "graphql.unexpected_error",
            path=list(error.path or []),
            error_type=type(original).__name__ if original else None,
            exc_info=original,
        )
        return GraphQLError(
            INTERNAL_ERROR_MESSAGE,
            nodes=error.nodes,
            source=error.source,
            positions=error.positions,
            path=error.path,
            extensions={"code": "INTERNAL_SERVER_ERROR"},
        )


class PitchSchema(strawberry.Schema):
    def process_errors(
        self,
        errors: list[GraphQLError],
        execution_context: ExecutionContext | None = None,
    ) -> None:
        """Unexpected errors are logged by MaskUnexpectedErrors; expected ones are not noise."""


schema = PitchSchema(
    query=Query,
    mutation=Mutation,
    extensions=[
        QueryDepthLimiter(max_depth=MAX_QUERY_DEPTH),
        MaskUnexpectedErrors(should_mask_error=is_unexpected, error_message=INTERNAL_ERROR_MESSAGE),
    ],
)


def create_graphql_router() -> GraphQLRouter[Any, Any]:
    return GraphQLRouter(schema, context_getter=get_context, graphql_ide="graphiql")
