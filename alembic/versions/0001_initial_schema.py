"""Initial schema: pgvector extension, application tables, and indexes.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-29
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Must equal app.models.EMBEDDING_DIM. Migrations do not import application code.
EMBEDDING_DIM = 384
RISK_TIER_CHECK = "risk_tier IN ('LOW', 'MEDIUM', 'HIGH')"


def _timestamps() -> list[sa.Column]:
    return [
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    ]


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "advisors",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("advisor_code", sa.String(20), nullable=False),
        sa.Column("full_name", sa.String(120), nullable=False),
        sa.Column("email", sa.String(200), nullable=False),
        sa.Column("region", sa.String(40), nullable=False),
        *_timestamps(),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_advisors")),
        sa.UniqueConstraint("advisor_code", name=op.f("uq_advisors_advisor_code")),
    )

    op.create_table(
        "products",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("code", sa.String(40), nullable=False),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("category", sa.String(40), nullable=False),
        sa.Column("risk_tier", sa.String(10), nullable=False),
        sa.Column("min_age", sa.SmallInteger(), nullable=False),
        sa.Column("max_age", sa.SmallInteger(), nullable=False),
        sa.Column("min_annual_income", sa.Numeric(14, 2), nullable=False),
        sa.Column(
            "conflicting_categories",
            postgresql.ARRAY(sa.Text()),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("brochure_file", sa.String(200), nullable=False),
        *_timestamps(),
        sa.CheckConstraint(
            "min_age >= 0 AND min_age <= max_age AND max_age <= 120",
            name=op.f("ck_products_age_range"),
        ),
        sa.CheckConstraint(
            "min_annual_income >= 0",
            name=op.f("ck_products_income_non_negative"),
        ),
        sa.CheckConstraint(RISK_TIER_CHECK, name=op.f("ck_products_risk_tier")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_products")),
        sa.UniqueConstraint("code", name=op.f("uq_products_code")),
        sa.UniqueConstraint("name", name=op.f("uq_products_name")),
    )

    op.create_table(
        "customers",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("customer_ref", sa.String(20), nullable=False),
        sa.Column("advisor_id", sa.BigInteger(), nullable=False),
        sa.Column("full_name", sa.String(120), nullable=False),
        sa.Column("date_of_birth", sa.Date(), nullable=False),
        sa.Column("email", sa.String(200), nullable=False),
        sa.Column("phone", sa.String(40), nullable=False),
        sa.Column("city", sa.String(80), nullable=False),
        sa.Column("occupation", sa.String(80), nullable=False),
        sa.Column("marital_status", sa.String(20), nullable=False),
        sa.Column("dependents", sa.SmallInteger(), nullable=False),
        sa.Column("annual_income", sa.Numeric(14, 2), nullable=False),
        sa.Column("risk_tier", sa.String(10), nullable=False),
        sa.Column(
            "financial_goals",
            postgresql.ARRAY(sa.Text()),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
        *_timestamps(),
        sa.CheckConstraint(
            "dependents >= 0",
            name=op.f("ck_customers_dependents_non_negative"),
        ),
        sa.CheckConstraint(
            "annual_income >= 0",
            name=op.f("ck_customers_income_non_negative"),
        ),
        sa.CheckConstraint(RISK_TIER_CHECK, name=op.f("ck_customers_risk_tier")),
        sa.CheckConstraint(
            "marital_status IN ('single', 'married', 'divorced', 'widowed')",
            name=op.f("ck_customers_marital_status"),
        ),
        sa.ForeignKeyConstraint(
            ["advisor_id"],
            ["advisors.id"],
            name=op.f("fk_customers_advisor_id_advisors"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_customers")),
        sa.UniqueConstraint("customer_ref", name=op.f("uq_customers_customer_ref")),
    )
    op.create_index(op.f("ix_customers_advisor_id"), "customers", ["advisor_id"])

    op.create_table(
        "policies",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("policy_number", sa.String(30), nullable=False),
        sa.Column("customer_id", sa.BigInteger(), nullable=False),
        sa.Column("product_id", sa.BigInteger(), nullable=False),
        sa.Column("status", sa.String(12), nullable=False),
        sa.Column("start_date", sa.Date(), nullable=False),
        sa.Column("end_date", sa.Date(), nullable=True),
        sa.Column("sum_assured", sa.Numeric(14, 2), nullable=False),
        sa.Column("annual_premium", sa.Numeric(12, 2), nullable=False),
        *_timestamps(),
        sa.CheckConstraint(
            "status IN ('ACTIVE', 'LAPSED', 'CANCELLED', 'MATURED')",
            name=op.f("ck_policies_status"),
        ),
        sa.CheckConstraint(
            "sum_assured >= 0 AND annual_premium >= 0",
            name=op.f("ck_policies_amounts_non_negative"),
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.id"],
            name=op.f("fk_policies_customer_id_customers"),
        ),
        sa.ForeignKeyConstraint(
            ["product_id"],
            ["products.id"],
            name=op.f("fk_policies_product_id_products"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_policies")),
        sa.UniqueConstraint("policy_number", name=op.f("uq_policies_policy_number")),
    )
    op.create_index(op.f("ix_policies_customer_id"), "policies", ["customer_id"])
    op.create_index(op.f("ix_policies_product_id"), "policies", ["product_id"])

    op.create_table(
        "pitches",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("thread_id", sa.Uuid(), nullable=False),
        sa.Column("customer_id", sa.BigInteger(), nullable=False),
        sa.Column("advisor_id", sa.BigInteger(), nullable=False),
        sa.Column("status", sa.String(30), nullable=False),
        sa.Column("as_of", sa.Date(), nullable=False),
        sa.Column("eligibility_result", postgresql.JSONB(), nullable=False),
        sa.Column("headline", sa.Text(), nullable=True),
        sa.Column("draft_text", sa.Text(), nullable=True),
        sa.Column("final_text", sa.Text(), nullable=True),
        sa.Column(
            "advisor_edited",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column("advisor_edit_diff", sa.Text(), nullable=True),
        sa.Column(
            "recommended_product_ids",
            postgresql.ARRAY(sa.BigInteger()),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
        sa.Column(
            "citations",
            postgresql.JSONB(),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "compliance_attempts",
            sa.SmallInteger(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "compliance_history",
            postgresql.JSONB(),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "generation_latency_ms",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column("input_tokens", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("output_tokens", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column(
            "estimated_cost_usd",
            sa.Numeric(12, 6),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "pricing_known",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column("llm_provider", sa.String(40), nullable=True),
        sa.Column("llm_model", sa.String(120), nullable=True),
        sa.Column("drafted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True),
        *_timestamps(),
        sa.CheckConstraint(
            "status IN ('approved', 'rejected_compliance', 'no_eligible_products')",
            name=op.f("ck_pitches_status"),
        ),
        sa.CheckConstraint(
            "status <> 'approved' OR (final_text IS NOT NULL AND approved_at IS NOT NULL)",
            name=op.f("ck_pitches_approved_has_final_text"),
        ),
        sa.CheckConstraint(
            "compliance_attempts >= 0",
            name=op.f("ck_pitches_attempts_non_negative"),
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.id"],
            name=op.f("fk_pitches_customer_id_customers"),
        ),
        sa.ForeignKeyConstraint(
            ["advisor_id"],
            ["advisors.id"],
            name=op.f("fk_pitches_advisor_id_advisors"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_pitches")),
        sa.UniqueConstraint("thread_id", name=op.f("uq_pitches_thread_id")),
    )
    op.create_index(op.f("ix_pitches_advisor_id"), "pitches", ["advisor_id"])
    op.create_index(
        op.f("ix_pitches_customer_id_created_at"),
        "pitches",
        ["customer_id", sa.text("created_at DESC")],
    )

    op.create_table(
        "document_chunks",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("chunk_key", sa.String(200), nullable=False),
        sa.Column("product_id", sa.BigInteger(), nullable=False),
        sa.Column("source_file", sa.String(200), nullable=False),
        sa.Column("section", sa.String(120), nullable=False),
        sa.Column("chunk_index", sa.SmallInteger(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=False),
        *_timestamps(),
        sa.ForeignKeyConstraint(
            ["product_id"],
            ["products.id"],
            name=op.f("fk_document_chunks_product_id_products"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_document_chunks")),
        sa.UniqueConstraint("chunk_key", name=op.f("uq_document_chunks_chunk_key")),
    )
    op.create_index(
        op.f("ix_document_chunks_product_id"),
        "document_chunks",
        ["product_id"],
    )
    op.create_index(
        op.f("ix_document_chunks_embedding_hnsw"),
        "document_chunks",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    # Dropping a table drops its indexes. The vector extension is left installed.
    op.drop_table("document_chunks")
    op.drop_table("pitches")
    op.drop_table("policies")
    op.drop_table("customers")
    op.drop_table("products")
    op.drop_table("advisors")
