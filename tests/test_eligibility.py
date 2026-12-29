"""Unit and property tests for the deterministic eligibility engine (Requirement 6)."""

import json
from dataclasses import replace
from datetime import date
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.eligibility import (
    CustomerFacts,
    EligibilityInputError,
    PolicyFacts,
    PolicyStatus,
    ProductRules,
    RiskTier,
    age_on,
    evaluate,
)
from scripts.generate_synthetic_data import generate

AS_OF = date(2025, 1, 1)
CATEGORIES = ("health", "term_life", "ulip", "annuity")


def make_product(
    code: str = "TERM",
    *,
    product_id: int = 1,
    category: str = "term_life",
    min_age: int = 18,
    max_age: int = 65,
    min_income: str = "25000.00",
    risk: RiskTier = RiskTier.LOW,
    conflicts: tuple[str, ...] = ("term_life",),
) -> ProductRules:
    return ProductRules(
        product_id=product_id,
        code=code,
        name=f"{code} plan",
        category=category,
        min_age=min_age,
        max_age=max_age,
        min_annual_income=Decimal(min_income),
        risk_tier=risk,
        conflicting_categories=frozenset(conflicts),
    )


def make_customer(
    age: int = 35,
    *,
    income: str = "50000.00",
    risk: RiskTier = RiskTier.MEDIUM,
) -> CustomerFacts:
    """A customer whose birthday falls on AS_OF, so they turn ``age`` that day."""
    return CustomerFacts(
        customer_id=1,
        date_of_birth=AS_OF.replace(year=AS_OF.year - age),
        annual_income=Decimal(income),
        risk_tier=risk,
    )


def failed_codes(
    customer: CustomerFacts,
    product: ProductRules,
    policies: tuple[PolicyFacts, ...] = (),
    as_of: date = AS_OF,
) -> list[str]:
    """Failed rule codes for one product, or an empty list when it is eligible."""
    report = evaluate(customer, policies, [product], as_of)
    return report.ineligible[0].failed_codes if report.ineligible else []


@pytest.mark.parametrize(
    ("born", "as_of", "expected"),
    [
        (date(2000, 6, 15), date(2025, 6, 14), 24),
        (date(2000, 6, 15), date(2025, 6, 15), 25),
        (date(2000, 6, 15), date(2025, 6, 16), 25),
        (date(2000, 2, 29), date(2025, 2, 28), 24),
        (date(2000, 2, 29), date(2025, 3, 1), 25),
        (date(2000, 2, 29), date(2024, 2, 29), 24),
        (date(2025, 1, 1), date(2025, 1, 1), 0),
    ],
)
def test_age_counts_completed_years(born: date, as_of: date, expected: int) -> None:
    assert age_on(born, as_of) == expected


def test_age_rejects_birth_after_as_of() -> None:
    with pytest.raises(EligibilityInputError):
        age_on(date(2025, 1, 2), date(2025, 1, 1))


@pytest.mark.parametrize(
    ("age", "expected"),
    [
        (17, ["AGE_BELOW_MIN"]),
        (18, []),
        (19, []),
        (64, []),
        (65, []),
        (66, ["AGE_ABOVE_MAX"]),
    ],
)
def test_age_limits_are_inclusive(age: int, expected: list[str]) -> None:
    assert failed_codes(make_customer(age), make_product()) == expected


def test_birthday_on_as_of_counts_the_new_year() -> None:
    customer = make_customer(18)
    assert customer.date_of_birth == date(2007, 1, 1)
    assert failed_codes(customer, make_product(min_age=18)) == []
    assert failed_codes(customer, make_product(min_age=19)) == ["AGE_BELOW_MIN"]


@pytest.mark.parametrize(
    ("as_of", "expected"),
    [
        (date(2025, 2, 28), ["AGE_BELOW_MIN"]),
        (date(2025, 3, 1), []),
    ],
)
def test_leap_day_birthday_rolls_over_on_first_of_march(as_of: date, expected: list[str]) -> None:
    customer = CustomerFacts(1, date(1980, 2, 29), Decimal("70000.00"), RiskTier.LOW)
    product = make_product(min_age=45, max_age=75)
    assert failed_codes(customer, product, as_of=as_of) == expected


@pytest.mark.parametrize(
    ("income", "expected"),
    [
        ("25000.00", []),
        ("25000.01", []),
        ("24999.99", ["INCOME_BELOW_MIN"]),
        ("0.00", ["INCOME_BELOW_MIN"]),
    ],
)
def test_income_threshold_is_inclusive(income: str, expected: list[str]) -> None:
    assert failed_codes(make_customer(income=income), make_product()) == expected


def test_active_policy_for_same_product_reports_holds_and_conflict() -> None:
    product = make_product()
    policy = PolicyFacts(product.product_id, "term_life", PolicyStatus.ACTIVE)
    result = failed_codes(make_customer(), product, (policy,))
    assert result == ["ALREADY_HOLDS", "POLICY_CONFLICT"]


def test_already_holds_without_conflicting_category() -> None:
    product = make_product("EDU", category="endowment", conflicts=())
    policy = PolicyFacts(product.product_id, "endowment", PolicyStatus.ACTIVE)
    assert failed_codes(make_customer(), product, (policy,)) == ["ALREADY_HOLDS"]


def test_active_policy_in_conflicting_category() -> None:
    product = make_product(
        "WEALTH",
        product_id=2,
        category="investment",
        conflicts=("investment", "ulip"),
    )
    policy = PolicyFacts(9, "ulip", PolicyStatus.ACTIVE)
    customer = make_customer(risk=RiskTier.HIGH)
    assert failed_codes(customer, product, (policy,)) == ["POLICY_CONFLICT"]


@pytest.mark.parametrize(
    "status",
    [PolicyStatus.LAPSED, PolicyStatus.CANCELLED, PolicyStatus.MATURED],
)
def test_non_active_policies_are_ignored(status: PolicyStatus) -> None:
    product = make_product()
    policies = (
        PolicyFacts(product.product_id, "term_life", status),
        PolicyFacts(5, "term_life", status),
    )
    assert failed_codes(make_customer(), product, policies) == []


@pytest.mark.parametrize("customer_tier", list(RiskTier))
@pytest.mark.parametrize("product_tier", list(RiskTier))
def test_risk_tier_matrix(customer_tier: RiskTier, product_tier: RiskTier) -> None:
    result = failed_codes(make_customer(risk=customer_tier), make_product(risk=product_tier))
    expected = ["RISK_TIER_MISMATCH"] if product_tier > customer_tier else []
    assert result == expected


def test_all_failures_are_reported_in_rule_order() -> None:
    product = make_product(min_age=21, risk=RiskTier.HIGH)
    customer = make_customer(19, income="1000.00", risk=RiskTier.LOW)
    policy = PolicyFacts(product.product_id, "term_life", PolicyStatus.ACTIVE)
    decision = evaluate(customer, [policy], [product], AS_OF).ineligible[0]
    assert decision.failed_codes == [
        "AGE_BELOW_MIN",
        "INCOME_BELOW_MIN",
        "ALREADY_HOLDS",
        "POLICY_CONFLICT",
        "RISK_TIER_MISMATCH",
    ]
    assert decision.failures[0].message == "Age 19 is below the minimum entry age of 21."
    assert "$1,000.00" in decision.failures[1].message
    assert "term_life" in decision.failures[3].message
    assert "HIGH" in decision.failures[4].message


def test_age_above_max_message() -> None:
    decision = evaluate(make_customer(70), [], [make_product()], AS_OF).ineligible[0]
    assert decision.failures[0].message == "Age 70 is above the maximum entry age of 65."


def test_results_are_sorted_by_code_regardless_of_input_order() -> None:
    products = [
        make_product("ZETA", product_id=3),
        make_product("ALPHA", product_id=1, min_age=70, max_age=80),
        make_product("MID", product_id=2),
    ]
    forward = evaluate(make_customer(), [], products, AS_OF)
    backward = evaluate(make_customer(), [], list(reversed(products)), AS_OF)
    assert forward == backward
    assert [decision.code for decision in forward.eligible] == ["MID", "ZETA"]
    assert [decision.code for decision in forward.ineligible] == ["ALPHA"]
    assert forward.eligible_product_ids == [2, 3]


@pytest.mark.parametrize(
    "income",
    [Decimal("-0.01"), Decimal("NaN"), Decimal("Infinity"), 50000.0, 50000],
)
def test_invalid_income_is_rejected(income: object) -> None:
    customer = CustomerFacts(1, date(1990, 1, 1), income, RiskTier.LOW)  # type: ignore[arg-type]
    with pytest.raises(EligibilityInputError):
        evaluate(customer, [], [make_product()], AS_OF)


def test_birth_date_after_as_of_is_rejected() -> None:
    customer = CustomerFacts(1, date(2030, 1, 1), Decimal("1.00"), RiskTier.LOW)
    with pytest.raises(EligibilityInputError):
        evaluate(customer, [], [make_product()], AS_OF)


def test_report_serializes_to_json() -> None:
    products = [make_product(), make_product("EDU", product_id=2, min_age=10)]
    report = evaluate(make_customer(17), [], products, AS_OF)
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["as_of"] == "2025-01-01"
    assert payload["age"] == 17
    assert payload["eligible"][0]["code"] == "EDU"
    assert payload["ineligible"][0]["failures"][0]["code"] == "AGE_BELOW_MIN"
    assert payload["ineligible"][0]["risk_tier"] == "LOW"


def test_empty_catalog_gives_empty_report() -> None:
    report = evaluate(make_customer(), [], [], AS_OF)
    assert report.eligible == ()
    assert report.ineligible == ()


def test_engine_agrees_with_reference_oracle_on_eval_dataset() -> None:
    """The generator's independent oracle and the engine must agree on all 50 cases."""
    dataset = generate()
    seed_data = dataset.seed_data
    products = [
        ProductRules(
            product_id=index,
            code=item["code"],
            name=item["name"],
            category=item["category"],
            min_age=item["min_age"],
            max_age=item["max_age"],
            min_annual_income=Decimal(item["min_annual_income"]),
            risk_tier=RiskTier[item["risk_tier"]],
            conflicting_categories=frozenset(item["conflicting_categories"]),
        )
        for index, item in enumerate(seed_data["products"], start=1)
    ]
    by_code = {product.code: product for product in products}
    customers = {item["customer_ref"]: item for item in seed_data["customers"]}
    for case in dataset.eval_dataset["cases"]:
        customer = customers[case["customer_ref"]]
        facts = CustomerFacts(
            customer_id=1,
            date_of_birth=date.fromisoformat(customer["date_of_birth"]),
            annual_income=Decimal(customer["annual_income"]),
            risk_tier=RiskTier[customer["risk_tier"]],
        )
        policies = [
            PolicyFacts(
                by_code[policy["product_code"]].product_id,
                by_code[policy["product_code"]].category,
                PolicyStatus(policy["status"]),
            )
            for policy in seed_data["policies"]
            if policy["customer_ref"] == case["customer_ref"]
        ]
        report = evaluate(facts, policies, products, date.fromisoformat(case["as_of"]))
        eligible = [decision.code for decision in report.eligible]
        ineligible = {decision.code: decision.failed_codes for decision in report.ineligible}
        assert report.age == case["age"], case["case_id"]
        assert eligible == case["expected_eligible"], case["case_id"]
        assert ineligible == case["expected_ineligible"], case["case_id"]


@st.composite
def catalogs(draw: st.DrawFn) -> list[ProductRules]:
    products = []
    for index in range(draw(st.integers(min_value=1, max_value=6))):
        min_age = draw(st.integers(min_value=0, max_value=70))
        max_age = draw(st.integers(min_value=min_age, max_value=100))
        income = Decimal(draw(st.integers(min_value=0, max_value=20_000_000))) / 100
        conflicts = draw(st.lists(st.sampled_from(CATEGORIES), max_size=2))
        product = ProductRules(
            product_id=index + 1,
            code=f"P{index:02d}",
            name=f"Product {index}",
            category=draw(st.sampled_from(CATEGORIES)),
            min_age=min_age,
            max_age=max_age,
            min_annual_income=income,
            risk_tier=draw(st.sampled_from(list(RiskTier))),
            conflicting_categories=frozenset(conflicts),
        )
        products.append(product)
    return products


customers = st.builds(
    CustomerFacts,
    customer_id=st.just(1),
    date_of_birth=st.dates(min_value=date(1930, 1, 1), max_value=AS_OF),
    annual_income=st.integers(min_value=0, max_value=30_000_000).map(lambda c: Decimal(c) / 100),
    risk_tier=st.sampled_from(list(RiskTier)),
)
policy_lists = st.lists(
    st.builds(
        PolicyFacts,
        product_id=st.integers(min_value=1, max_value=6),
        product_category=st.sampled_from(CATEGORIES),
        status=st.sampled_from(list(PolicyStatus)),
    ),
    max_size=4,
)


@settings(max_examples=100, deadline=None)
@given(customer=customers, policies=policy_lists, products=catalogs())
def test_property_deterministic_and_order_independent(
    customer: CustomerFacts,
    policies: list[PolicyFacts],
    products: list[ProductRules],
) -> None:
    expected = evaluate(customer, policies, products, AS_OF)
    shuffled = evaluate(customer, list(reversed(policies)), list(reversed(products)), AS_OF)
    assert shuffled == expected
    eligible_codes = [decision.code for decision in expected.eligible]
    assert eligible_codes == sorted(eligible_codes)


@settings(max_examples=100, deadline=None)
@given(customer=customers, policies=policy_lists, products=catalogs())
def test_property_non_active_policies_never_matter(
    customer: CustomerFacts,
    policies: list[PolicyFacts],
    products: list[ProductRules],
) -> None:
    active = [policy for policy in policies if policy.status == PolicyStatus.ACTIVE]
    with_history = evaluate(customer, policies, products, AS_OF)
    assert with_history == evaluate(customer, active, products, AS_OF)


@settings(max_examples=100, deadline=None)
@given(
    customer=customers,
    policies=policy_lists,
    products=catalogs(),
    raise_cents=st.integers(min_value=0, max_value=10_000_000),
)
def test_property_more_income_never_removes_eligibility(
    customer: CustomerFacts,
    policies: list[PolicyFacts],
    products: list[ProductRules],
    raise_cents: int,
) -> None:
    richer = replace(customer, annual_income=customer.annual_income + Decimal(raise_cents) / 100)
    before = set(evaluate(customer, policies, products, AS_OF).eligible_product_ids)
    after = set(evaluate(richer, policies, products, AS_OF).eligible_product_ids)
    assert before <= after
