"""ORM models for advisors, customers, products, policies, pitches, and brochure chunks.

The schema itself is created by Alembic migrations (alembic/versions); these classes mirror it.
"""

import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Numeric,
    SmallInteger,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app import eligibility

# Output dimension of the default FastEmbed model, BAAI/bge-small-en-v1.5.
EMBEDDING_DIM = 384

RISK_TIERS = ("LOW", "MEDIUM", "HIGH")
MARITAL_STATUSES = ("single", "married", "divorced", "widowed")
POLICY_STATUSES = ("ACTIVE", "LAPSED", "CANCELLED", "MATURED")
RECORD_STATUSES = ("approved", "rejected_compliance", "no_eligible_products")

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


def _one_of(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(value) for value in values)})"


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class Row(Base):
    """Abstract base with a bigint primary key and audit timestamps."""

    __abstract__ = True

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )


class Advisor(Row):
    __tablename__ = "advisors"

    advisor_code: Mapped[str] = mapped_column(String(20), unique=True)
    full_name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str] = mapped_column(String(200))
    region: Mapped[str] = mapped_column(String(40))

    customers: Mapped[list["Customer"]] = relationship(back_populates="advisor", lazy="raise")


class Customer(Row):
    __tablename__ = "customers"
    __table_args__ = (
        CheckConstraint("dependents >= 0", name="dependents_non_negative"),
        CheckConstraint("annual_income >= 0", name="income_non_negative"),
        CheckConstraint(_one_of("risk_tier", RISK_TIERS), name="risk_tier"),
        CheckConstraint(_one_of("marital_status", MARITAL_STATUSES), name="marital_status"),
    )

    customer_ref: Mapped[str] = mapped_column(String(20), unique=True)
    advisor_id: Mapped[int] = mapped_column(ForeignKey("advisors.id"), index=True)
    full_name: Mapped[str] = mapped_column(String(120))
    date_of_birth: Mapped[date] = mapped_column(Date)
    # Contact details are synthetic and never sent to the LLM (Requirement 10.4).
    email: Mapped[str] = mapped_column(String(200))
    phone: Mapped[str] = mapped_column(String(40))
    city: Mapped[str] = mapped_column(String(80))
    occupation: Mapped[str] = mapped_column(String(80))
    marital_status: Mapped[str] = mapped_column(String(20))
    dependents: Mapped[int] = mapped_column(SmallInteger)
    annual_income: Mapped[Decimal] = mapped_column(Numeric(14, 2))
    risk_tier: Mapped[str] = mapped_column(String(10))
    financial_goals: Mapped[list[str]] = mapped_column(
        ARRAY(Text),
        server_default=text("'{}'"),
    )

    advisor: Mapped["Advisor"] = relationship(back_populates="customers", lazy="raise")
    policies: Mapped[list["Policy"]] = relationship(back_populates="customer", lazy="raise")

    def to_facts(self) -> eligibility.CustomerFacts:
        return eligibility.CustomerFacts(
            customer_id=self.id,
            date_of_birth=self.date_of_birth,
            annual_income=Decimal(self.annual_income),
            risk_tier=eligibility.RiskTier[self.risk_tier],
        )


class Product(Row):
    __tablename__ = "products"
    __table_args__ = (
        CheckConstraint(
            "min_age >= 0 AND min_age <= max_age AND max_age <= 120",
            name="age_range",
        ),
        CheckConstraint("min_annual_income >= 0", name="income_non_negative"),
        CheckConstraint(_one_of("risk_tier", RISK_TIERS), name="risk_tier"),
    )

    code: Mapped[str] = mapped_column(String(40), unique=True)
    name: Mapped[str] = mapped_column(String(120), unique=True)
    category: Mapped[str] = mapped_column(String(40))
    risk_tier: Mapped[str] = mapped_column(String(10))
    min_age: Mapped[int] = mapped_column(SmallInteger)
    max_age: Mapped[int] = mapped_column(SmallInteger)
    min_annual_income: Mapped[Decimal] = mapped_column(Numeric(14, 2))
    conflicting_categories: Mapped[list[str]] = mapped_column(
        ARRAY(Text),
        server_default=text("'{}'"),
    )
    summary: Mapped[str] = mapped_column(Text)
    brochure_file: Mapped[str] = mapped_column(String(200))

    def to_rules(self) -> eligibility.ProductRules:
        return eligibility.ProductRules(
            product_id=self.id,
            code=self.code,
            name=self.name,
            category=self.category,
            min_age=self.min_age,
            max_age=self.max_age,
            min_annual_income=Decimal(self.min_annual_income),
            risk_tier=eligibility.RiskTier[self.risk_tier],
            conflicting_categories=frozenset(self.conflicting_categories),
        )


class Policy(Row):
    __tablename__ = "policies"
    __table_args__ = (
        CheckConstraint(_one_of("status", POLICY_STATUSES), name="status"),
        CheckConstraint(
            "sum_assured >= 0 AND annual_premium >= 0",
            name="amounts_non_negative",
        ),
    )

    policy_number: Mapped[str] = mapped_column(String(30), unique=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id"), index=True)
    status: Mapped[str] = mapped_column(String(12))
    start_date: Mapped[date] = mapped_column(Date)
    end_date: Mapped[date | None] = mapped_column(Date)
    sum_assured: Mapped[Decimal] = mapped_column(Numeric(14, 2))
    annual_premium: Mapped[Decimal] = mapped_column(Numeric(12, 2))

    customer: Mapped["Customer"] = relationship(back_populates="policies", lazy="raise")
    product: Mapped["Product"] = relationship(lazy="raise")

    def to_facts(self, product_category: str) -> eligibility.PolicyFacts:
        return eligibility.PolicyFacts(
            product_id=self.product_id,
            product_category=product_category,
            status=eligibility.PolicyStatus(self.status),
        )


class Pitch(Row):
    """Audit record of one finished Pitch_Workflow run (Requirement 12).

    ``status`` is ``approved``, ``rejected_compliance``, or ``no_eligible_products``. Draft and
    approval fields are null when they do not apply to the outcome. No credential is stored.
    """

    __tablename__ = "pitches"
    __table_args__ = (
        CheckConstraint(_one_of("status", RECORD_STATUSES), name="status"),
        CheckConstraint(
            "status <> 'approved' OR (final_text IS NOT NULL AND approved_at IS NOT NULL)",
            name="approved_has_final_text",
        ),
        CheckConstraint("compliance_attempts >= 0", name="attempts_non_negative"),
    )

    thread_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), unique=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"))
    advisor_id: Mapped[int] = mapped_column(ForeignKey("advisors.id"), index=True)
    status: Mapped[str] = mapped_column(String(30))
    as_of: Mapped[date] = mapped_column(Date)
    eligibility_result: Mapped[dict[str, Any]] = mapped_column(JSONB)
    headline: Mapped[str | None] = mapped_column(Text)
    draft_text: Mapped[str | None] = mapped_column(Text)
    final_text: Mapped[str | None] = mapped_column(Text)
    advisor_edited: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    advisor_edit_diff: Mapped[str | None] = mapped_column(Text)
    recommended_product_ids: Mapped[list[int]] = mapped_column(
        ARRAY(BigInteger),
        server_default=text("'{}'"),
    )
    citations: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB,
        server_default=text("'[]'::jsonb"),
    )
    compliance_attempts: Mapped[int] = mapped_column(SmallInteger, server_default=text("0"))
    compliance_history: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB,
        server_default=text("'[]'::jsonb"),
    )
    generation_latency_ms: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    input_tokens: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    output_tokens: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    estimated_cost_usd: Mapped[Decimal] = mapped_column(Numeric(12, 6), server_default=text("0"))
    pricing_known: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    llm_provider: Mapped[str | None] = mapped_column(String(40))
    llm_model: Mapped[str | None] = mapped_column(String(120))
    drafted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class DocumentChunk(Row):
    __tablename__ = "document_chunks"

    chunk_key: Mapped[str] = mapped_column(String(200), unique=True)
    product_id: Mapped[int] = mapped_column(
        ForeignKey("products.id", ondelete="CASCADE"),
        index=True,
    )
    source_file: Mapped[str] = mapped_column(String(200))
    section: Mapped[str] = mapped_column(String(120))
    chunk_index: Mapped[int] = mapped_column(SmallInteger)
    content: Mapped[str] = mapped_column(Text)
    # SHA-256 of the embedding model name and the embedded text (Requirement 4.5).
    content_hash: Mapped[str] = mapped_column(String(64))
    embedding: Mapped[Any] = mapped_column(Vector(EMBEDDING_DIM))


Index("ix_pitches_customer_id_created_at", Pitch.customer_id, Pitch.created_at.desc())
Index(
    "ix_document_chunks_embedding_hnsw",
    DocumentChunk.embedding,
    postgresql_using="hnsw",
    postgresql_with={"m": 16, "ef_construction": 64},
    postgresql_ops={"embedding": "vector_cosine_ops"},
)
