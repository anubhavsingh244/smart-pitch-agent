"""Deterministic product eligibility rules.

This module is the only place where eligibility is decided (Requirement 6). It imports only the
standard library, performs no I/O, never reads the clock, and never calls an LLM, so the same
inputs always produce the same report.

Rules, evaluated for every product in this order:

1. ``AGE_BELOW_MIN`` / ``AGE_ABOVE_MAX``: age in completed years is outside ``[min_age, max_age]``.
2. ``INCOME_BELOW_MIN``: annual income is strictly below the product minimum.
3. ``ALREADY_HOLDS``: the customer has an ACTIVE policy for the same product.
4. ``POLICY_CONFLICT``: an ACTIVE policy's category is in the product's conflicting categories.
5. ``RISK_TIER_MISMATCH``: the product's risk tier is higher than the customer's.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import IntEnum, StrEnum
from typing import Any


class RiskTier(IntEnum):
    """Ordered risk classification; a product's tier must not exceed the customer's tier."""

    LOW = 1
    MEDIUM = 2
    HIGH = 3


class PolicyStatus(StrEnum):
    ACTIVE = "ACTIVE"
    LAPSED = "LAPSED"
    CANCELLED = "CANCELLED"
    MATURED = "MATURED"


class RuleCode(StrEnum):
    AGE_BELOW_MIN = "AGE_BELOW_MIN"
    AGE_ABOVE_MAX = "AGE_ABOVE_MAX"
    INCOME_BELOW_MIN = "INCOME_BELOW_MIN"
    ALREADY_HOLDS = "ALREADY_HOLDS"
    POLICY_CONFLICT = "POLICY_CONFLICT"
    RISK_TIER_MISMATCH = "RISK_TIER_MISMATCH"


class EligibilityInputError(ValueError):
    """Raised when inputs cannot be evaluated, such as a birth date after the as-of date."""


@dataclass(frozen=True, slots=True)
class CustomerFacts:
    customer_id: int
    date_of_birth: date
    annual_income: Decimal
    risk_tier: RiskTier


@dataclass(frozen=True, slots=True)
class PolicyFacts:
    product_id: int
    product_category: str
    status: PolicyStatus


@dataclass(frozen=True, slots=True)
class ProductRules:
    product_id: int
    code: str
    name: str
    category: str
    min_age: int
    max_age: int
    min_annual_income: Decimal
    risk_tier: RiskTier
    conflicting_categories: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class RuleFailure:
    code: RuleCode
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code.value, "message": self.message}


@dataclass(frozen=True, slots=True)
class ProductDecision:
    product_id: int
    code: str
    name: str
    category: str
    risk_tier: RiskTier
    eligible: bool
    failures: tuple[RuleFailure, ...] = ()

    @property
    def failed_codes(self) -> list[str]:
        return [failure.code.value for failure in self.failures]

    def to_dict(self) -> dict[str, Any]:
        return {
            "product_id": self.product_id,
            "code": self.code,
            "name": self.name,
            "category": self.category,
            "risk_tier": self.risk_tier.name,
            "eligible": self.eligible,
            "failures": [failure.to_dict() for failure in self.failures],
        }


@dataclass(frozen=True, slots=True)
class EligibilityReport:
    customer_id: int
    as_of: date
    age: int
    eligible: tuple[ProductDecision, ...]
    ineligible: tuple[ProductDecision, ...]

    @property
    def eligible_product_ids(self) -> list[int]:
        return [decision.product_id for decision in self.eligible]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable form for workflow state, API responses, and audit rows."""
        return {
            "customer_id": self.customer_id,
            "as_of": self.as_of.isoformat(),
            "age": self.age,
            "eligible": [decision.to_dict() for decision in self.eligible],
            "ineligible": [decision.to_dict() for decision in self.ineligible],
        }


def age_on(date_of_birth: date, as_of: date) -> int:
    """Return completed years on ``as_of``.

    A birthday on ``as_of`` counts. A 29 February birthday is reached on 1 March in non-leap
    years, because (3, 1) is not earlier than (2, 29).
    """
    if date_of_birth > as_of:
        raise EligibilityInputError("date_of_birth must not be after the as-of date")
    before_birthday = (as_of.month, as_of.day) < (date_of_birth.month, date_of_birth.day)
    return as_of.year - date_of_birth.year - int(before_birthday)


def evaluate(
    customer: CustomerFacts,
    policies: Iterable[PolicyFacts],
    products: Iterable[ProductRules],
    as_of: date,
) -> EligibilityReport:
    """Evaluate every rule for every product and return decisions sorted by product code."""
    _validate_income(customer.annual_income)
    age = age_on(customer.date_of_birth, as_of)
    active = [policy for policy in policies if policy.status == PolicyStatus.ACTIVE]
    held_product_ids = frozenset(policy.product_id for policy in active)
    held_categories = frozenset(policy.product_category for policy in active)
    ordered = sorted(products, key=lambda product: (product.code, product.product_id))
    decisions = [
        _decide(product, customer, age, held_product_ids, held_categories) for product in ordered
    ]
    return EligibilityReport(
        customer_id=customer.customer_id,
        as_of=as_of,
        age=age,
        eligible=tuple(decision for decision in decisions if decision.eligible),
        ineligible=tuple(decision for decision in decisions if not decision.eligible),
    )


def _validate_income(annual_income: object) -> None:
    if not isinstance(annual_income, Decimal) or not annual_income.is_finite():
        raise EligibilityInputError("annual_income must be a finite Decimal")
    if annual_income < 0:
        raise EligibilityInputError("annual_income must not be negative")


def _decide(
    product: ProductRules,
    customer: CustomerFacts,
    age: int,
    held_product_ids: frozenset[int],
    held_categories: frozenset[str],
) -> ProductDecision:
    failures: list[RuleFailure] = []
    if age < product.min_age:
        message = f"Age {age} is below the minimum entry age of {product.min_age}."
        failures.append(RuleFailure(RuleCode.AGE_BELOW_MIN, message))
    if age > product.max_age:
        message = f"Age {age} is above the maximum entry age of {product.max_age}."
        failures.append(RuleFailure(RuleCode.AGE_ABOVE_MAX, message))
    if customer.annual_income < product.min_annual_income:
        income = _money(customer.annual_income)
        minimum = _money(product.min_annual_income)
        message = f"Annual income {income} is below the minimum of {minimum}."
        failures.append(RuleFailure(RuleCode.INCOME_BELOW_MIN, message))
    if product.product_id in held_product_ids:
        message = "The customer already holds an active policy for this product."
        failures.append(RuleFailure(RuleCode.ALREADY_HOLDS, message))
    conflicts = sorted(held_categories & frozenset(product.conflicting_categories))
    if conflicts:
        message = f"An active policy in a conflicting category exists: {', '.join(conflicts)}."
        failures.append(RuleFailure(RuleCode.POLICY_CONFLICT, message))
    if product.risk_tier > customer.risk_tier:
        product_tier = RiskTier(product.risk_tier).name
        customer_tier = RiskTier(customer.risk_tier).name
        message = f"Product risk {product_tier} exceeds the customer's risk tolerance {customer_tier}."
        failures.append(RuleFailure(RuleCode.RISK_TIER_MISMATCH, message))
    return ProductDecision(
        product_id=product.product_id,
        code=product.code,
        name=product.name,
        category=product.category,
        risk_tier=RiskTier(product.risk_tier),
        eligible=not failures,
        failures=tuple(failures),
    )


def _money(value: Decimal) -> str:
    return f"${value:,.2f}"
