"""GraphQL request context, per-request DataLoaders, errors, and data access."""

import asyncio
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime
from typing import Any

from fastapi import Request
from graphql import GraphQLError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from strawberry.dataloader import DataLoader
from strawberry.fastapi import BaseContext

from app import models
from app.config import Settings
from app.eligibility import EligibilityReport, evaluate
from app.pitch_service import PitchService

MAX_LIMIT = 100


class NotFoundError(GraphQLError):
    def __init__(self, message: str) -> None:
        super().__init__(message, extensions={"code": "NOT_FOUND"})


class BadUserInputError(GraphQLError):
    def __init__(self, message: str, issues: list[dict[str, str]] | None = None) -> None:
        extensions: dict[str, Any] = {"code": "BAD_USER_INPUT"}
        if issues is not None:
            extensions["issues"] = issues
        super().__init__(message, extensions=extensions)


class ConflictError(GraphQLError):
    def __init__(self, message: str) -> None:
        super().__init__(message, extensions={"code": "CONFLICT"})


EXPECTED_ERRORS = (NotFoundError, BadUserInputError, ConflictError)


def parse_id(raw: object, name: str = "id") -> int:
    try:
        value = int(str(raw))
    except ValueError:
        value = 0
    if value <= 0:
        raise BadUserInputError(f"{name} must be a positive integer.")
    return value


def parse_thread_id(raw: object) -> str:
    try:
        return str(uuid.UUID(str(raw)))
    except ValueError as exc:
        raise BadUserInputError("threadId must be a UUID.") from exc


def check_limit(limit: int) -> int:
    if not 1 <= limit <= MAX_LIMIT:
        raise BadUserInputError(f"limit must be between 1 and {MAX_LIMIT}.")
    return limit


class Database:
    """Serializes queries on the request's single session; resolvers run concurrently."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self._lock = asyncio.Lock()

    async def scalars(self, statement: Any) -> list[Any]:
        async with self._lock:
            result = await self.session.scalars(statement)
            return list(result.all())

    async def rows(self, statement: Any) -> list[Any]:
        async with self._lock:
            result = await self.session.execute(statement)
            return list(result.all())


class Loaders:
    """Batch related-entity lookups so nested fields cost one query per level."""

    def __init__(self, db: Database) -> None:
        self._db = db
        self.advisor_by_id = DataLoader(load_fn=self._advisors)
        self.product_by_id = DataLoader(load_fn=self._products)
        self.policies_by_customer_id = DataLoader(load_fn=self._policies)
        self.customers_by_advisor_id = DataLoader(load_fn=self._customers)

    async def _advisors(self, ids: list[int]) -> list[models.Advisor | None]:
        rows = await self._db.scalars(select(models.Advisor).where(models.Advisor.id.in_(ids)))
        by_id = {row.id: row for row in rows}
        return [by_id.get(key) for key in ids]

    async def _products(self, ids: list[int]) -> list[models.Product | None]:
        rows = await self._db.scalars(select(models.Product).where(models.Product.id.in_(ids)))
        by_id = {row.id: row for row in rows}
        return [by_id.get(key) for key in ids]

    async def _policies(self, customer_ids: list[int]) -> list[list[models.Policy]]:
        statement = select(models.Policy).where(models.Policy.customer_id.in_(customer_ids))
        rows = await self._db.scalars(statement.order_by(models.Policy.id))
        grouped: dict[int, list[models.Policy]] = defaultdict(list)
        for row in rows:
            grouped[row.customer_id].append(row)
        return [grouped.get(key, []) for key in customer_ids]

    async def _customers(self, advisor_ids: list[int]) -> list[list[models.Customer]]:
        statement = select(models.Customer).where(models.Customer.advisor_id.in_(advisor_ids))
        rows = await self._db.scalars(statement.order_by(models.Customer.id))
        grouped: dict[int, list[models.Customer]] = defaultdict(list)
        for row in rows:
            grouped[row.advisor_id].append(row)
        return [grouped.get(key, []) for key in advisor_ids]


class GraphQLContext(BaseContext):
    def __init__(self, db: Database, settings: Settings, pitch_service: PitchService) -> None:
        super().__init__()
        self.db = db
        self.loaders = Loaders(db)
        self.settings = settings
        self.pitch_service = pitch_service

    @property
    def as_of(self) -> date:
        return self.settings.eligibility_as_of or datetime.now(UTC).date()


async def get_context(request: Request) -> AsyncIterator[GraphQLContext]:
    services = request.app.state.services
    async with services.session_factory() as session:
        yield GraphQLContext(Database(session), services.settings, services.pitch_service)


async def list_customers(db: Database, limit: int, offset: int) -> list[models.Customer]:
    statement = select(models.Customer).order_by(models.Customer.id)
    return await db.scalars(statement.limit(limit).offset(offset))


async def load_customer(db: Database, customer_id: int) -> models.Customer:
    rows = await db.scalars(select(models.Customer).where(models.Customer.id == customer_id))
    if not rows:
        raise NotFoundError("Customer not found.")
    return rows[0]


async def eligibility_for(
    db: Database,
    customer: models.Customer,
    as_of: date,
) -> tuple[EligibilityReport, dict[int, models.Product]]:
    """Run the deterministic engine; resolvers never re-implement a rule (Req 6.12)."""
    products = await db.scalars(select(models.Product).order_by(models.Product.code))
    statement = select(models.Policy, models.Product.category)
    statement = statement.join(models.Product, models.Product.id == models.Policy.product_id)
    rows = await db.rows(statement.where(models.Policy.customer_id == customer.id))
    policies = [policy.to_facts(category) for policy, category in rows]
    rules = [product.to_rules() for product in products]
    report = evaluate(customer.to_facts(), policies, rules, as_of)
    return report, {product.id: product for product in products}


async def pitch_history(db: Database, customer_id: int, limit: int) -> list[models.Pitch]:
    statement = select(models.Pitch).where(models.Pitch.customer_id == customer_id)
    statement = statement.order_by(models.Pitch.created_at.desc(), models.Pitch.id.desc())
    return await db.scalars(statement.limit(limit))


async def load_pitch(db: Database, pitch_id: int) -> models.Pitch | None:
    rows = await db.scalars(select(models.Pitch).where(models.Pitch.id == pitch_id))
    return rows[0] if rows else None
