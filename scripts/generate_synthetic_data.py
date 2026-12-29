"""Generate the synthetic dataset: advisors, customers, products, policies, brochures, evals.

Everything is synthetic and deterministic for a given seed (Requirement 3). The script uses only
the standard library and never imports the ``app`` package: expected eligibility in the
evaluation dataset comes from ``reference_oracle``, an independent implementation of the rules,
so the dataset is not derived from the code it evaluates.

Usage:
    python scripts/generate_synthetic_data.py --seed 42 --as-of 2025-01-01 --out data
"""

import argparse
import json
import random
import re
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

DEFAULT_SEED = 42
DEFAULT_AS_OF = date(2025, 1, 1)
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data"
GENERATOR_VERSION = 1
BROCHURE_VERSION = "1.0"

RULE_ORDER = (
    "AGE_BELOW_MIN",
    "AGE_ABOVE_MAX",
    "INCOME_BELOW_MIN",
    "ALREADY_HOLDS",
    "POLICY_CONFLICT",
    "RISK_TIER_MISMATCH",
)
RISK_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}

# Brochures must never contain these claims. app/agent/compliance.py owns the runtime list;
# this copy keeps the generator free of application imports.
PROHIBITED_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bguaranteed\s+returns?\b",
        r"\bguaranteed\s+profits?\b",
        r"\brisk[\s-]*free\b",
        r"\bno\s+risk\b",
        r"\bcan(?:not|'t|\s+not)\s+lose\b",
        r"\bassured\s+returns?\b",
        r"\bdouble\s+your\s+money\b",
        r"\b100\s*%\s*safe\b",
    )
)

SYNTHETIC_BANNER = (
    "Synthetic document for demonstration purposes only. It does not describe a real product."
)

CATEGORY_LABELS = {
    "annuity": "annuity",
    "critical_illness": "critical illness",
    "disability": "disability income",
    "endowment": "endowment",
    "health": "health insurance",
    "investment": "market-linked investment",
    "term_life": "term life",
    "ulip": "unit-linked (ULIP)",
    "whole_life": "whole life",
}

MARKET_RISK_NOTE = (
    "Unit prices can go down as well as up, and you may get back less than you invested.",
    "Past performance is not a reliable guide to future performance.",
    "Returns are not guaranteed.",
)
INSURANCE_NOTE = (
    "Cover depends on accurate disclosure of health and lifestyle information.",
    "Premiums shown are examples for healthy applicants and may differ after underwriting.",
)


@dataclass(frozen=True)
class ProductSpec:
    code: str
    name: str
    category: str
    risk_tier: str
    min_age: int
    max_age: int
    min_income: int
    conflicts: tuple[str, ...]
    summary: str
    audience: str
    benefits: tuple[str, ...]
    premiums: tuple[str, ...]
    exclusions: tuple[str, ...]
    claims: tuple[str, ...]
    disclosure: tuple[str, ...]


PRODUCTS = (
    ProductSpec(
        code="BALANCED-ULIP",
        name="Balanced Growth ULIP",
        category="ulip",
        risk_tier="MEDIUM",
        min_age=21,
        max_age=60,
        min_income=40_000,
        conflicts=("ulip", "investment"),
        summary="Balanced Growth ULIP combines life cover with a fund of equities and bonds.",
        audience="It suits savers with a horizon of at least ten years and moderate risk appetite.",
        benefits=(
            "Choice of Balanced (50% equity), Conservative (25% equity), and Bond funds.",
            "Life cover of 10 times the annual premium.",
            "Up to four free fund switches each policy year.",
            "Partial withdrawals allowed after the fifth policy year.",
        ),
        premiums=(
            "The minimum annual premium is $1,200.",
            "A premium allocation charge of 3% applies in the first policy year.",
            "A fund management charge of 1.35% per year is deducted from the fund.",
            "A monthly mortality charge pays for the life cover.",
        ),
        exclusions=(
            "Withdrawals are not allowed in the first five policy years.",
            "On suicide within the first 12 months, only the fund value is paid.",
            "Falls in fund value are not compensated.",
        ),
        claims=(
            "On death, the higher of the fund value and the sum assured is paid to the nominee.",
            "Submit the death certificate and the policy number to the claims team.",
            "Fund units are redeemed at the next valuation date.",
        ),
        disclosure=("Unit-linked plans are subject to market risk.", *MARKET_RISK_NOTE),
    ),
    ProductSpec(
        code="CHILD-EDU",
        name="BrightFuture Education Plan",
        category="endowment",
        risk_tier="MEDIUM",
        min_age=21,
        max_age=50,
        min_income=25_000,
        conflicts=(),
        summary="BrightFuture Education Plan is a savings plan with life cover for a parent.",
        audience="It pays out in stages as a child reaches key education milestones.",
        benefits=(
            "Payouts of 20% of the sum assured at ages 15, 16, and 17, and 40% at age 18.",
            "If the parent dies during the term, future premiums are waived.",
            "Sum assured from $20,000 to $200,000.",
            "Policy terms from 10 to 21 years.",
        ),
        premiums=(
            "A 32-year-old parent pays from $115 per month for a $50,000 sum assured.",
            "Part of each premium is invested in a balanced fund.",
            "The final value can be higher or lower than the illustration.",
        ),
        exclusions=(
            "Payouts are reduced if premiums stop and the plan becomes paid-up.",
            "Suicide of the policyholder within the first 12 months is excluded.",
            "Withdrawals before the first scheduled payout are not allowed.",
        ),
        claims=(
            "Scheduled payouts are made automatically to the registered bank account.",
            "For a death claim, submit the death certificate and the policy number.",
            "The premium waiver starts once the death claim is accepted.",
        ),
        disclosure=("Part of the premium is invested, so values can fall.", *MARKET_RISK_NOTE),
    ),
    ProductSpec(
        code="CRITICAL-CARE",
        name="CriticalCare Shield",
        category="critical_illness",
        risk_tier="LOW",
        min_age=25,
        max_age=65,
        min_income=25_000,
        conflicts=("critical_illness",),
        summary="CriticalCare Shield pays a lump sum on diagnosis of one of 36 covered illnesses.",
        audience="It helps with treatment costs and lost income during a serious illness.",
        benefits=(
            "Lump sum from $25,000 to $300,000 for cancer, heart attack, stroke, and more.",
            "Early-stage conditions pay 25% of the sum assured.",
            "Cover continues for the remaining amount after an early-stage payment.",
            "Free second medical opinion service.",
        ),
        premiums=(
            "A non-smoker aged 35 pays from $21 per month for $100,000 of cover to age 70.",
            "Premiums are reviewed every 5 years and may change.",
        ),
        exclusions=(
            "Illnesses diagnosed in the first 90 days of cover.",
            "Conditions related to alcohol or drug misuse.",
            "Illnesses that do not meet the policy definitions.",
        ),
        claims=(
            "Submit the claim form with a specialist's diagnosis report.",
            "The insured person must survive 14 days after diagnosis.",
            "Most claims are decided within 21 days of receiving complete documents.",
        ),
        disclosure=INSURANCE_NOTE,
    ),
    ProductSpec(
        code="EQUITY-ULIP",
        name="Equity Growth ULIP",
        category="ulip",
        risk_tier="HIGH",
        min_age=21,
        max_age=50,
        min_income=60_000,
        conflicts=("ulip", "investment"),
        summary="Equity Growth ULIP is a unit-linked plan that invests mainly in equities.",
        audience="It suits long-term investors who accept large swings in value.",
        benefits=(
            "Choice of a Large Cap fund or a Mid Cap fund, each at least 80% in equities.",
            "Life cover of 10 times the annual premium.",
            "Loyalty additions of 1% of the fund value at the end of years 10 and 15.",
            "Free switches to a Bond fund as goals approach.",
        ),
        premiums=(
            "The minimum annual premium is $2,400.",
            "A premium allocation charge of 4% applies in the first policy year.",
            "A fund management charge of 1.5% per year is deducted from the fund.",
            "A monthly mortality charge pays for the life cover.",
        ),
        exclusions=(
            "Withdrawals are not allowed in the first five policy years.",
            "On suicide within the first 12 months, only the fund value is paid.",
            "Losses from market falls are not compensated.",
        ),
        claims=(
            "On death, the higher of the fund value and the sum assured is paid to the nominee.",
            "Submit the death certificate and the policy number to the claims team.",
            "Fund units are redeemed at the next valuation date.",
        ),
        disclosure=("This is a high-risk product.", *MARKET_RISK_NOTE),
    ),
    ProductSpec(
        code="FAMILY-TERM",
        name="FamilyGuard Term Plus",
        category="term_life",
        risk_tier="LOW",
        min_age=21,
        max_age=60,
        min_income=40_000,
        conflicts=("term_life",),
        summary="FamilyGuard Term Plus combines life cover with a monthly family income.",
        audience="It keeps a regular household income if the policyholder dies during the term.",
        benefits=(
            "Lump-sum death benefit from $250,000 to $2,000,000.",
            "Monthly family income of 1% of the sum assured for 10 years after a claim.",
            "Future premiums are waived after permanent disability.",
            "Cover can rise by up to 25% on marriage or a birth without new medical checks.",
        ),
        premiums=(
            "A healthy 35-year-old non-smoker pays from $32 per month for $500,000 of cover.",
            "Premiums are fixed for the whole term.",
            "Annual payment earns a 4% discount.",
        ),
        exclusions=(
            "Suicide within the first 12 months of cover.",
            "Death from war or civil unrest.",
            "Claims arising from undisclosed pre-existing conditions.",
        ),
        claims=(
            "Nominees submit the death certificate and the policy number.",
            "The lump sum is paid first, and the monthly income starts the following month.",
            "Most claims are decided within 30 days.",
        ),
        disclosure=INSURANCE_NOTE,
    ),
    ProductSpec(
        code="HEALTH-BASIC",
        name="CareFirst Health Basic",
        category="health",
        risk_tier="LOW",
        min_age=18,
        max_age=65,
        min_income=15_000,
        conflicts=("health",),
        summary="CareFirst Health Basic pays for hospital stays and day-care procedures.",
        audience="It covers one adult with an annual cover limit of $50,000.",
        benefits=(
            "Hospital room, nursing, and surgeon fees up to the annual limit of $50,000.",
            "Pre-hospital costs for 30 days and post-hospital costs for 60 days.",
            "Cashless treatment at more than 4,000 network hospitals.",
            "The cover limit rises by 10% for each claim-free year, up to 50%.",
        ),
        premiums=(
            "Annual premiums start at $240 for a 25-year-old.",
            "Premiums rise with age at entry and are reviewed every year.",
            "Annual payment earns a 5% discount.",
        ),
        exclusions=(
            "Pre-existing conditions during the first 24 months of cover.",
            "Cosmetic and elective procedures.",
            "Claims in the first 30 days, except for accidents.",
        ),
        claims=(
            "For cashless treatment, show your member card at a network hospital.",
            "For reimbursement, submit bills and the discharge summary within 30 days.",
            "Most complete claims are settled within 15 working days.",
        ),
        disclosure=INSURANCE_NOTE,
    ),
    ProductSpec(
        code="HEALTH-PREMIER",
        name="CareFirst Health Premier",
        category="health",
        risk_tier="LOW",
        min_age=18,
        max_age=60,
        min_income=40_000,
        conflicts=("health",),
        summary="CareFirst Health Premier is a family health plan for up to four members.",
        audience="The family shares an annual cover limit of $250,000.",
        benefits=(
            "Cover up to $250,000 per year for hospital stays, surgery, and intensive care.",
            "Outpatient consultations up to $1,500 per year.",
            "Maternity cover up to $5,000 after a 9-month waiting period.",
            "Annual health check-up for every insured adult.",
        ),
        premiums=(
            "Annual premiums start at $1,150 for two adults aged under 40.",
            "Each child adds about $180 per year.",
            "Annual payment earns a 5% discount, and premiums are reviewed every year.",
        ),
        exclusions=(
            "Pre-existing conditions during the first 36 months of cover.",
            "Experimental treatments and non-prescribed supplements.",
            "Injuries from hazardous sports listed in the policy terms.",
        ),
        claims=(
            "Use cashless treatment at network hospitals or claim within 30 days of discharge.",
            "Tell the claims team about planned admissions 72 hours in advance.",
            "Most complete claims are settled within 15 working days.",
        ),
        disclosure=INSURANCE_NOTE,
    ),
    ProductSpec(
        code="INCOME-SHIELD",
        name="IncomeShield Disability Cover",
        category="disability",
        risk_tier="LOW",
        min_age=18,
        max_age=60,
        min_income=25_000,
        conflicts=("disability",),
        summary="IncomeShield Disability Cover replaces part of your income if you cannot work.",
        audience="It suits employed and self-employed people who rely on their earnings.",
        benefits=(
            "Monthly benefit of up to 60% of gross monthly income.",
            "Benefits are paid until you return to work or reach age 65.",
            "Choice of a 4-week, 13-week, or 26-week waiting period.",
            "Rehabilitation support to help you return to work.",
        ),
        premiums=(
            "An office worker aged 30 pays from $22 per month for a $2,000 monthly benefit.",
            "Premiums depend on age, occupation, and the waiting period.",
            "Longer waiting periods lower the premium.",
        ),
        exclusions=(
            "Disability caused by self-inflicted injury.",
            "Normal pregnancy and childbirth.",
            "Known conditions that were not accepted at underwriting.",
        ),
        claims=(
            "Tell the claims team as soon as you stop working.",
            "Submit a medical certificate and proof of income.",
            "Payments start after the waiting period and are made monthly in arrears.",
        ),
        disclosure=INSURANCE_NOTE,
    ),
    ProductSpec(
        code="RETIRE-INCOME",
        name="GoldenYears Retirement Income",
        category="annuity",
        risk_tier="LOW",
        min_age=45,
        max_age=75,
        min_income=40_000,
        conflicts=("annuity",),
        summary="GoldenYears Retirement Income turns a lump sum into a regular income for life.",
        audience="It suits people planning a predictable income in retirement.",
        benefits=(
            "Lifelong monthly income from a single premium of at least $25,000.",
            "Choice of a level income or an income that rises by 3% each year.",
            "Option to continue 50% of the income to a surviving spouse.",
            "Income can start up to 10 years after purchase.",
        ),
        premiums=(
            "A single premium of $100,000 at age 65 buys about $520 per month at current rates.",
            "Income rates are fixed at purchase and depend on age and interest rates.",
        ),
        exclusions=(
            "The plan cannot be surrendered for cash once income payments start.",
            "Income stops on death unless the spouse option was chosen.",
            "Enhanced income rates require medical underwriting.",
        ),
        claims=(
            "Income is paid monthly to your bank account.",
            "Send a life certificate once a year.",
            "On death, the spouse or estate sends the death certificate to the claims team.",
        ),
        disclosure=("Income levels depend on interest rates at the time of purchase.",),
    ),
    ProductSpec(
        code="TERM-SHIELD",
        name="TermShield Life Cover",
        category="term_life",
        risk_tier="LOW",
        min_age=18,
        max_age=65,
        min_income=25_000,
        conflicts=("term_life",),
        summary="TermShield Life Cover pays a lump sum if you die during the policy term.",
        audience="It suits people with dependents or debts who want affordable protection.",
        benefits=(
            "Death benefit from $100,000 to $1,000,000, chosen at the start.",
            "Policy terms from 10 to 30 years, ending no later than age 75.",
            "Optional accidental death rider that pays an extra 50% of the sum assured.",
            "The sum assured is paid early on diagnosis of a terminal illness.",
        ),
        premiums=(
            "A healthy 30-year-old non-smoker pays from $18 per month for $250,000 of cover.",
            "Premiums are fixed for the whole term.",
            "There is no cash value at the end of the term.",
        ),
        exclusions=(
            "Suicide within the first 12 months of cover.",
            "Death caused by taking part in a criminal act.",
            "Non-disclosure of material health information.",
        ),
        claims=(
            "Nominees submit the death certificate, the policy number, and proof of identity.",
            "Claims are usually decided within 30 days of receiving all documents.",
        ),
        disclosure=INSURANCE_NOTE,
    ),
    ProductSpec(
        code="WEALTH-PLUS",
        name="WealthPlus Market-Linked Plan",
        category="investment",
        risk_tier="HIGH",
        min_age=25,
        max_age=60,
        min_income=100_000,
        conflicts=("investment", "ulip"),
        summary="WealthPlus Market-Linked Plan is a managed portfolio of equity and bond funds.",
        audience="It suits experienced investors with a horizon of at least five years.",
        benefits=(
            "Portfolio built from more than 20 funds and rebalanced every quarter.",
            "Choice of growth, balanced, or income portfolio profiles.",
            "Online statements and a dedicated portfolio manager.",
            "Withdrawals of up to 10% of the portfolio value each year after year three.",
        ),
        premiums=(
            "The minimum initial investment is $25,000, with top-ups from $1,000.",
            "An annual management charge of 1.25% applies.",
            "Underlying fund costs are about 0.4% per year.",
        ),
        exclusions=(
            "Not suitable for money you may need within five years.",
            "The plan includes no life cover.",
            "Withdrawals in the first three years incur a 2% charge.",
        ),
        claims=(
            "Request withdrawals online or through your advisor.",
            "Payments are made within 5 working days at the next unit price.",
        ),
        disclosure=("Investments can go down as well as up.", *MARKET_RISK_NOTE[1:]),
    ),
    ProductSpec(
        code="WHOLE-LIFE",
        name="Heritage Whole Life",
        category="whole_life",
        risk_tier="LOW",
        min_age=25,
        max_age=75,
        min_income=60_000,
        conflicts=("whole_life",),
        summary="Heritage Whole Life provides life cover for life and builds a cash value.",
        audience="It suits people who want lasting cover and a legacy for their family.",
        benefits=(
            "Death benefit from $50,000 to $1,000,000 while premiums are paid.",
            "Cash value grows each year and can be borrowed against up to 80% of its value.",
            "Premiums can stop after age 85 with a reduced level of cover.",
            "Annual bonuses may be added at the insurer's discretion.",
        ),
        premiums=(
            "Premiums stay level for life.",
            "A 40-year-old pays from $95 per month for $150,000 of cover.",
            "Surrendering in the first 10 years usually returns less than the premiums paid.",
        ),
        exclusions=(
            "Suicide within the first 12 months of cover.",
            "Non-disclosure of material information.",
            "Outstanding policy loans and interest are deducted from any payment.",
        ),
        claims=(
            "Beneficiaries submit the death certificate and the policy documents.",
            "Claims are usually decided within 30 days.",
        ),
        disclosure=("Bonuses are not guaranteed.", *INSURANCE_NOTE),
    ),
)
PRODUCTS_BY_CODE = {product.code: product for product in PRODUCTS}

ADVISORS = (
    {"advisor_code": "ADV-001", "full_name": "Priya Raman", "region": "North"},
    {"advisor_code": "ADV-002", "full_name": "Daniel Okafor", "region": "South"},
    {"advisor_code": "ADV-003", "full_name": "Mei Lin Chen", "region": "East"},
    {"advisor_code": "ADV-004", "full_name": "Lucas Moreau", "region": "West"},
)

FIRST_NAMES = (
    "Aarav", "Amara", "Bianca", "Caleb", "Chloe", "Dev", "Elena", "Farah", "Felix", "Grace",
    "Hana", "Isaac", "Ivy", "Jonah", "Kavya", "Leo", "Lina", "Mateo", "Maya", "Nadia",
    "Noah", "Omar", "Priya", "Quinn", "Rafael", "Sara", "Tariq", "Uma", "Victor", "Zara",
)  # fmt: skip
LAST_NAMES = (
    "Abbott", "Bennett", "Castillo", "Dawson", "Ellis", "Fischer", "Garcia", "Hughes",
    "Iyer", "Jensen", "Kapoor", "Lambert", "Mendes", "Nakamura", "Osei", "Patel", "Quint",
    "Russo", "Silva", "Tanaka", "Usman", "Varga", "Walsh", "Yilmaz", "Zhang",
)  # fmt: skip
CITIES = ("Riverton", "Lakeside", "Maple Grove", "Harborview", "Pinecrest", "Stonebridge")
OCCUPATIONS = (
    "accountant", "civil engineer", "graphic designer", "nurse", "pharmacist", "retail manager",
    "schoolteacher", "software developer", "small business owner", "electrician", "chef",
    "logistics coordinator",
)  # fmt: skip
GOALS_BY_BAND = {
    "young": (
        "build an emergency fund",
        "protect income if unable to work",
        "start long-term investing",
        "cover hospital costs",
    ),
    "family": (
        "protect family income",
        "save for children's education",
        "grow long-term wealth",
        "cover major medical costs",
    ),
    "pre_retirement": (
        "plan retirement income",
        "cover major medical costs",
        "leave a legacy",
        "protect family income",
    ),
    "retired": ("secure retirement income", "cover medical costs", "leave a legacy"),
}


@dataclass(frozen=True)
class Scenario:
    """One evaluation case: a customer profile chosen to hit specific rule boundaries."""

    age: int | None
    income: str
    risk: str
    tags: tuple[str, ...]
    policies: tuple[tuple[str, str], ...] = ()
    birthday_on_as_of: bool = False
    dob: date | None = None
    as_of: date | None = None


LEAP_DOB = date(1980, 2, 29)

SCENARIOS = (
    # Age boundaries: one year below, at, and one year above every distinct limit.
    Scenario(17, "30000.00", "LOW", ("age_17", "below_min_18")),
    Scenario(18, "30000.00", "LOW", ("age_18", "at_min_18"), birthday_on_as_of=True),
    Scenario(19, "15000.00", "LOW", ("age_19", "above_min_18", "income_at_15000")),
    Scenario(20, "14999.99", "LOW", ("age_20", "below_min_21", "income_below_15000")),
    Scenario(21, "52000.00", "MEDIUM", ("age_21", "at_min_21")),
    Scenario(22, "25000.00", "MEDIUM", ("age_22", "above_min_21", "income_at_25000")),
    Scenario(24, "24999.99", "MEDIUM", ("age_24", "below_min_25", "income_below_25000")),
    Scenario(25, "100000.00", "HIGH", ("age_25", "at_min_25", "income_at_100000")),
    Scenario(26, "99999.99", "HIGH", ("age_26", "above_min_25", "income_below_100000")),
    Scenario(44, "85000.00", "MEDIUM", ("age_44", "below_min_45")),
    Scenario(45, "40000.00", "LOW", ("age_45", "at_min_45", "income_at_40000")),
    Scenario(46, "60000.00", "HIGH", ("age_46", "above_min_45", "income_at_60000")),
    Scenario(49, "59999.99", "HIGH", ("age_49", "below_max_50", "income_below_60000")),
    Scenario(50, "75000.00", "HIGH", ("age_50", "at_max_50")),
    Scenario(51, "39999.99", "MEDIUM", ("age_51", "above_max_50", "income_below_40000")),
    Scenario(59, "150000.00", "HIGH", ("age_59", "below_max_60")),
    Scenario(60, "95000.00", "MEDIUM", ("age_60", "at_max_60")),
    Scenario(61, "95000.00", "MEDIUM", ("age_61", "above_max_60")),
    Scenario(64, "70000.00", "LOW", ("age_64", "below_max_65")),
    Scenario(65, "80000.00", "MEDIUM", ("age_65", "at_max_65"), birthday_on_as_of=True),
    Scenario(66, "80000.00", "LOW", ("age_66", "above_max_65")),
    Scenario(74, "65000.00", "LOW", ("age_74", "below_max_75")),
    Scenario(75, "65000.00", "LOW", ("age_75", "at_max_75")),
    Scenario(76, "65000.00", "LOW", ("age_76", "above_max_75")),
    # A 29 February birthday reaches the next age on 1 March in a non-leap year.
    Scenario(
        None,
        "70000.00",
        "LOW",
        ("leap_day_birthday", "as_of_feb_28"),
        dob=LEAP_DOB,
        as_of=date(2025, 2, 28),
    ),
    Scenario(
        None,
        "70000.00",
        "LOW",
        ("leap_day_birthday", "as_of_mar_01"),
        dob=LEAP_DOB,
        as_of=date(2025, 3, 1),
    ),
    # Existing policies: active versus lapsed, cancelled, and matured.
    Scenario(35, "90000.00", "LOW", ("holds_term_active",), (("TERM-SHIELD", "ACTIVE"),)),
    Scenario(35, "90000.00", "LOW", ("holds_term_lapsed",), (("TERM-SHIELD", "LAPSED"),)),
    Scenario(40, "55000.00", "MEDIUM", ("holds_health_active",), (("HEALTH-BASIC", "ACTIVE"),)),
    Scenario(
        40,
        "55000.00",
        "MEDIUM",
        ("holds_health_cancelled",),
        (("HEALTH-BASIC", "CANCELLED"),),
    ),
    Scenario(33, "130000.00", "HIGH", ("holds_ulip_active",), (("BALANCED-ULIP", "ACTIVE"),)),
    Scenario(
        33,
        "130000.00",
        "HIGH",
        ("holds_ulip_lapsed", "holds_wealth_cancelled"),
        (("BALANCED-ULIP", "LAPSED"), ("WEALTH-PLUS", "CANCELLED")),
    ),
    Scenario(38, "48000.00", "MEDIUM", ("holds_no_conflict_product",), (("CHILD-EDU", "ACTIVE"),)),
    Scenario(
        68,
        "72000.00",
        "LOW",
        ("holds_annuity_active", "holds_matured"),
        (("RETIRE-INCOME", "ACTIVE"), ("WHOLE-LIFE", "MATURED")),
    ),
    Scenario(
        52,
        "66000.00",
        "LOW",
        ("holds_whole_life_active", "holds_critical_lapsed"),
        (("WHOLE-LIFE", "ACTIVE"), ("CRITICAL-CARE", "LAPSED")),
    ),
    Scenario(
        29,
        "45000.00",
        "MEDIUM",
        ("multiple_active_policies",),
        (("INCOME-SHIELD", "ACTIVE"), ("TERM-SHIELD", "ACTIVE")),
    ),
    # Risk tiers: the same profile at each tolerance.
    Scenario(30, "120000.00", "LOW", ("risk_low",)),
    Scenario(30, "120000.00", "MEDIUM", ("risk_medium",)),
    Scenario(30, "120000.00", "HIGH", ("risk_high",)),
    Scenario(55, "110000.00", "HIGH", ("risk_high", "over_50")),
    # Mixed profiles with several simultaneous failures.
    Scenario(62, "20000.00", "LOW", ("low_income_senior",)),
    Scenario(23, "18000.00", "HIGH", ("young_low_income",)),
    Scenario(70, "30000.00", "HIGH", ("senior_lapsed_health",), (("HEALTH-BASIC", "LAPSED"),)),
    Scenario(48, "61000.00", "MEDIUM", ("holds_family_term",), (("FAMILY-TERM", "ACTIVE"),)),
    Scenario(
        57,
        "250000.00",
        "MEDIUM",
        ("holds_premier_active", "holds_equity_cancelled"),
        (("EQUITY-ULIP", "CANCELLED"), ("HEALTH-PREMIER", "ACTIVE")),
    ),
    Scenario(27, "33000.00", "LOW", ("typical_young_saver",)),
    Scenario(36, "72000.00", "MEDIUM", ("typical_family",)),
    Scenario(
        42,
        "105000.00",
        "HIGH",
        ("multiple_active_policies",),
        (("TERM-SHIELD", "ACTIVE"), ("HEALTH-PREMIER", "ACTIVE")),
    ),
    Scenario(63, "58000.00", "LOW", ("holds_critical_active",), (("CRITICAL-CARE", "ACTIVE"),)),
    Scenario(
        31,
        "64000.00",
        "MEDIUM",
        ("holds_lapsed_and_cancelled",),
        (("HEALTH-BASIC", "LAPSED"), ("TERM-SHIELD", "CANCELLED")),
    ),
)
DEMO_CUSTOMERS = 10


@dataclass(frozen=True)
class Dataset:
    seed_data: dict[str, Any]
    brochures: dict[str, str]
    eval_dataset: dict[str, Any]


def completed_years(date_of_birth: date, as_of: date) -> int:
    """Count birthdays in (date_of_birth, as_of]; 29 February is celebrated on 1 March."""
    if date_of_birth > as_of:
        raise ValueError("date_of_birth is after as_of")
    years = 0
    for year in range(date_of_birth.year + 1, as_of.year + 1):
        if _birthday_in(date_of_birth, year) <= as_of:
            years += 1
    return years


def _birthday_in(date_of_birth: date, year: int) -> date:
    try:
        return date_of_birth.replace(year=year)
    except ValueError:
        return date(year, 3, 1)


def reference_oracle(
    customer: dict[str, Any],
    policies: list[dict[str, Any]],
    as_of: date,
) -> tuple[list[str], dict[str, list[str]]]:
    """Return expected eligible product codes and failed rule codes per ineligible product."""
    age = completed_years(date.fromisoformat(customer["date_of_birth"]), as_of)
    income = Decimal(customer["annual_income"])
    active = [policy for policy in policies if policy["status"] == "ACTIVE"]
    held_codes = {policy["product_code"] for policy in active}
    held_categories = {PRODUCTS_BY_CODE[policy["product_code"]].category for policy in active}
    customer_rank = RISK_RANK[customer["risk_tier"]]
    eligible: list[str] = []
    ineligible: dict[str, list[str]] = {}
    for product in sorted(PRODUCTS, key=lambda item: item.code):
        failed = {
            "AGE_BELOW_MIN": age < product.min_age,
            "AGE_ABOVE_MAX": age > product.max_age,
            "INCOME_BELOW_MIN": income < Decimal(product.min_income),
            "ALREADY_HOLDS": product.code in held_codes,
            "POLICY_CONFLICT": bool(held_categories.intersection(product.conflicts)),
            "RISK_TIER_MISMATCH": RISK_RANK[product.risk_tier] > customer_rank,
        }
        codes = [rule for rule in RULE_ORDER if failed[rule]]
        if codes:
            ineligible[product.code] = codes
        else:
            eligible.append(product.code)
    return eligible, ineligible


def render_brochure(product: ProductSpec) -> str:
    """Render one Markdown brochure with front matter and the seven required sections."""
    eligibility = [
        f"Entry age: {product.min_age} to {product.max_age} years.",
        f"Minimum annual income: ${product.min_income:,}.",
        f"Risk level: {product.risk_tier.title()}.",
    ]
    if product.conflicts:
        labels = " or ".join(CATEGORY_LABELS[category] for category in product.conflicts)
        eligibility.append(f"Not available while you hold an active {labels} policy.")
    disclosures = (
        "This brochure is a synthetic document created for demonstration purposes only.",
        f"{product.name} is not a real product, and nothing here is an offer or advice.",
        "Full terms, conditions, and exclusions are set out in the policy document.",
        *product.disclosure,
    )
    sections = (
        ("Overview", " ".join((product.summary, product.audience))),
        ("Key Benefits", _bullets(product.benefits)),
        ("Eligibility", _bullets(eligibility)),
        ("Premiums and Charges", " ".join(product.premiums)),
        ("Exclusions", _bullets(product.exclusions)),
        ("Claims Process", " ".join(product.claims)),
        ("Important Disclosures", " ".join(disclosures)),
    )
    lines = [
        "---",
        f"product_code: {product.code}",
        f"product_name: {product.name}",
        f"version: {BROCHURE_VERSION}",
        "---",
        "",
        f"# {product.name}",
        "",
        f"> {SYNTHETIC_BANNER}",
    ]
    for title, body in sections:
        lines.extend(("", f"## {title}", "", body))
    text = "\n".join(lines) + "\n"
    for pattern in PROHIBITED_PATTERNS:
        if pattern.search(text):
            raise ValueError(f"{product.code} brochure matches prohibited claim {pattern.pattern}")
    return text


def _bullets(items: tuple[str, ...] | list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def birth_date(age: int, as_of: date, birthday_on_as_of: bool) -> date:
    """Return a birth date giving ``age`` on ``as_of``, away from the birthday unless asked."""
    if birthday_on_as_of:
        return as_of.replace(year=as_of.year - age)
    month, day = (7, 15) if as_of.month <= 6 else (1, 15)
    birthday_pending = (month, day) > (as_of.month, as_of.day)
    return date(as_of.year - age - int(birthday_pending), month, day)


def _band(age: int) -> str:
    if age < 30:
        return "young"
    if age < 50:
        return "family"
    if age < 65:
        return "pre_retirement"
    return "retired"


def _customer(
    rng: random.Random,
    index: int,
    date_of_birth: date,
    income: str,
    risk: str,
    as_of: date,
) -> dict[str, Any]:
    age = completed_years(date_of_birth, as_of)
    first = rng.choice(FIRST_NAMES)
    last = rng.choice(LAST_NAMES)
    if age < 25:
        marital = rng.choice(("single", "single", "married"))
    elif age < 60:
        marital = rng.choice(("single", "married", "married", "divorced"))
    else:
        marital = rng.choice(("married", "married", "widowed", "divorced"))
    dependents = rng.randint(1, 3) if marital == "married" and age < 60 else rng.randint(0, 1)
    return {
        "customer_ref": f"CUST-{index:04d}",
        "advisor_code": ADVISORS[(index - 1) % len(ADVISORS)]["advisor_code"],
        "full_name": f"{first} {last}",
        "date_of_birth": date_of_birth.isoformat(),
        "email": f"{first}.{last}.{index:04d}@example.test".lower(),
        "phone": f"+1-555-01{index % 100:02d}",
        "city": rng.choice(CITIES),
        "occupation": rng.choice(OCCUPATIONS),
        "marital_status": marital,
        "dependents": dependents,
        "annual_income": income,
        "risk_tier": risk,
        "financial_goals": rng.sample(GOALS_BY_BAND[_band(age)], 2),
    }


def _policy(
    rng: random.Random,
    number: int,
    customer: dict[str, Any],
    product_code: str,
    status: str,
    as_of: date,
) -> dict[str, Any]:
    age = completed_years(date.fromisoformat(customer["date_of_birth"]), as_of)
    years_ago = rng.randint(1, max(1, min(8, age - 18)))
    start = date(as_of.year - years_ago, rng.randint(1, 12), 1)
    end: date | None = None
    if status in ("LAPSED", "CANCELLED"):
        end = min(date(start.year + 1, start.month, 1), as_of)
    elif status == "MATURED":
        end = as_of - timedelta(days=30)
    return {
        "policy_number": f"POL-{number:06d}",
        "customer_ref": customer["customer_ref"],
        "product_code": product_code,
        "status": status,
        "start_date": start.isoformat(),
        "end_date": end.isoformat() if end else None,
        "sum_assured": f"{rng.randrange(50_000, 500_001, 25_000)}.00",
        "annual_premium": f"{rng.randrange(300, 6_001, 50)}.00",
    }


def _describe(customer: dict[str, Any], policies: list[dict[str, Any]], age: int) -> str:
    income = Decimal(customer["annual_income"])
    held = ", ".join(f"{p['product_code']} ({p['status']})" for p in policies) or "none"
    return (
        f"{customer['risk_tier'].title()}-risk customer aged {age} with annual income "
        f"${income:,.2f}; existing policies: {held}."
    )


def _outcome_tags(eligible: list[str], ineligible: dict[str, list[str]]) -> list[str]:
    tags = {f"rule_{code.lower()}" for codes in ineligible.values() for code in codes}
    if not eligible:
        tags.add("no_eligible_products")
    if any(len(codes) > 1 for codes in ineligible.values()):
        tags.add("multiple_failures")
    return sorted(tags)


def generate(seed: int = DEFAULT_SEED, as_of: date = DEFAULT_AS_OF) -> Dataset:
    """Build the complete dataset in memory; identical inputs give identical output."""
    rng = random.Random(seed)
    customers: list[dict[str, Any]] = []
    policies: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    for index, scenario in enumerate(SCENARIOS, start=1):
        case_as_of = scenario.as_of or as_of
        if scenario.dob is not None:
            dob = scenario.dob
        else:
            assert scenario.age is not None
            dob = birth_date(scenario.age, case_as_of, scenario.birthday_on_as_of)
        customer = _customer(rng, index, dob, scenario.income, scenario.risk, case_as_of)
        held = [
            _policy(rng, len(policies) + offset, customer, code, status, case_as_of)
            for offset, (code, status) in enumerate(scenario.policies, start=1)
        ]
        customers.append(customer)
        policies.extend(held)
        expected_eligible, expected_ineligible = reference_oracle(customer, held, case_as_of)
        age = completed_years(dob, case_as_of)
        tags = sorted({*scenario.tags, *_outcome_tags(expected_eligible, expected_ineligible)})
        cases.append(
            {
                "case_id": f"EVAL-{index:03d}",
                "customer_ref": customer["customer_ref"],
                "as_of": case_as_of.isoformat(),
                "age": age,
                "description": _describe(customer, held, age),
                "tags": tags,
                "expected_eligible": expected_eligible,
                "expected_ineligible": expected_ineligible,
            }
        )
    for index in range(len(SCENARIOS) + 1, len(SCENARIOS) + DEMO_CUSTOMERS + 1):
        age = rng.randint(18, 80)
        dob = date(as_of.year - age - 1, rng.randint(1, 12), rng.randint(1, 28))
        income = f"{rng.randrange(18_000, 220_001, 500)}.00"
        risk = rng.choice(("LOW", "MEDIUM", "HIGH"))
        customer = _customer(rng, index, dob, income, risk, as_of)
        customers.append(customer)
        for code in rng.sample(sorted(PRODUCTS_BY_CODE), rng.randint(0, 2)):
            status = rng.choice(("ACTIVE", "ACTIVE", "LAPSED", "CANCELLED"))
            policies.append(_policy(rng, len(policies) + 1, customer, code, status, as_of))
    check_coverage(cases, customers, policies)
    advisors = [
        {**advisor, "email": f"{advisor['advisor_code'].lower()}@advisors.example.test"}
        for advisor in ADVISORS
    ]
    products = [
        {
            "code": product.code,
            "name": product.name,
            "category": product.category,
            "risk_tier": product.risk_tier,
            "min_age": product.min_age,
            "max_age": product.max_age,
            "min_annual_income": f"{product.min_income}.00",
            "conflicting_categories": list(product.conflicts),
            "summary": product.summary,
            "brochure_file": f"{product.code}.md",
        }
        for product in sorted(PRODUCTS, key=lambda item: item.code)
    ]
    meta = {"generator_version": GENERATOR_VERSION, "seed": seed, "as_of": as_of.isoformat()}
    return Dataset(
        seed_data={
            "meta": meta,
            "advisors": advisors,
            "products": products,
            "customers": customers,
            "policies": policies,
        },
        brochures={f"{product.code}.md": render_brochure(product) for product in PRODUCTS},
        eval_dataset={"meta": meta, "cases": cases},
    )


def check_coverage(
    cases: list[dict[str, Any]],
    customers: list[dict[str, Any]],
    policies: list[dict[str, Any]],
) -> None:
    """Fail unless the cases cover every boundary listed in Requirement 3.9."""
    by_ref = {customer["customer_ref"]: customer for customer in customers}
    problems: list[str] = []
    ages = {case["age"] for case in cases}
    for limit in sorted({p.min_age for p in PRODUCTS} | {p.max_age for p in PRODUCTS}):
        missing = [age for age in (limit - 1, limit, limit + 1) if age not in ages]
        if missing:
            problems.append(f"no case with age {missing} around limit {limit}")
    incomes = {Decimal(by_ref[case["customer_ref"]]["annual_income"]) for case in cases}
    for threshold in sorted({Decimal(p.min_income) for p in PRODUCTS}):
        for value in (threshold, threshold - Decimal("0.01")):
            if value not in incomes:
                problems.append(f"no case with income {value}")
    birthdays = set()
    for case in cases:
        dob = date.fromisoformat(by_ref[case["customer_ref"]]["date_of_birth"])
        as_of = date.fromisoformat(case["as_of"])
        if (dob.month, dob.day) == (2, 29):
            birthdays.add(("leap", as_of.month, as_of.day))
        elif (dob.month, dob.day) == (as_of.month, as_of.day):
            birthdays.add(("on_as_of",))
    for required in (("on_as_of",), ("leap", 2, 28), ("leap", 3, 1)):
        if required not in birthdays:
            problems.append(f"no birthday case {required}")
    case_refs = {case["customer_ref"] for case in cases}
    conflict_categories = {category for p in PRODUCTS for category in p.conflicts}
    lapsed_conflict = any(
        policy["status"] == "LAPSED"
        and policy["customer_ref"] in case_refs
        and PRODUCTS_BY_CODE[policy["product_code"]].category in conflict_categories
        for policy in policies
    )
    if not lapsed_conflict:
        problems.append("no case with a lapsed policy in a conflicting category")
    seen_rules = {code for case in cases for codes in case["expected_ineligible"].values()}
    seen_rules = {rule for case in cases for c in case["expected_ineligible"].values() for rule in c}
    for rule in RULE_ORDER:
        if rule not in seen_rules:
            problems.append(f"no case fails rule {rule}")
    tiers = {by_ref[case["customer_ref"]]["risk_tier"] for case in cases}
    if tiers != set(RISK_RANK) or {p.risk_tier for p in PRODUCTS} != set(RISK_RANK):
        problems.append("customers and products must cover every risk tier")
    if not any(not case["expected_eligible"] for case in cases):
        problems.append("no case without eligible products")
    if len(cases) != 50:
        problems.append(f"expected 50 cases, found {len(cases)}")
    if problems:
        raise ValueError("Evaluation coverage is incomplete: " + "; ".join(problems))


def write_dataset(dataset: Dataset, out_dir: Path) -> None:
    """Write seed data, brochures, and evaluation cases with stable formatting."""
    brochure_dir = out_dir / "seed_brochures"
    brochure_dir.mkdir(parents=True, exist_ok=True)
    for stale in brochure_dir.glob("*.md"):
        if stale.name not in dataset.brochures:
            stale.unlink()
    for name, text in sorted(dataset.brochures.items()):
        (brochure_dir / name).write_text(text, encoding="utf-8", newline="\n")
    _write_json(out_dir / "seed_data.json", dataset.seed_data)
    _write_json(out_dir / "eval_dataset.json", dataset.eval_dataset)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the synthetic Smart Pitch dataset.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--as-of", type=date.fromisoformat, default=DEFAULT_AS_OF)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    dataset = generate(args.seed, args.as_of)
    write_dataset(dataset, args.out)
    counts = {key: len(value) for key, value in dataset.seed_data.items() if key != "meta"}
    print(
        f"Wrote {counts}, {len(dataset.brochures)} brochures, and "
        f"{len(dataset.eval_dataset['cases'])} evaluation cases to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
