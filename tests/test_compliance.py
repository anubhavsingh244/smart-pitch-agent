"""Tests for the deterministic compliance checks (Requirements 7.3, 7.4, 11, and 12.4)."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.agent.compliance import (
    PROHIBITED_PATTERNS,
    IssueCode,
    check_draft,
    check_edit,
    extract_figures,
    normalize_text,
)
from app.agent.state import DraftCitation, PitchDraft
from scripts import generate_synthetic_data as generator

TERM_TEXT = (
    "TermShield Life Cover pays a lump sum if you die during the policy term. "
    "A healthy 30-year-old pays from $18 per month for $250,000 of cover."
)
HEALTH_TEXT = (
    "Hospital fees are covered up to $50,000 per year. Annual payment earns a 5% discount."
)
CHUNKS = [
    {"chunk_id": 1, "product_id": 10, "content": TERM_TEXT},
    {"chunk_id": 2, "product_id": 11, "content": HEALTH_TEXT},
]
ELIGIBLE = [
    {"id": 10, "code": "TERM-SHIELD", "name": "TermShield Life Cover"},
    {"id": 11, "code": "HEALTH-BASIC", "name": "CareFirst Health Basic"},
]
INELIGIBLE = [{"product_id": 12, "code": "WEALTH-PLUS", "name": "WealthPlus Market-Linked Plan"}]
QUOTE = "pays a lump sum if you die during the policy term"
BODY = "Hi Maya, TermShield Life Cover pays a lump sum if your family loses you [1]."


def make_draft(
    body: str = BODY,
    *,
    headline: str = "Cover that fits your family",
    products: tuple[int, ...] = (10,),
    citations: tuple[tuple[int, str], ...] = ((1, QUOTE),),
) -> PitchDraft:
    return PitchDraft(
        headline=headline,
        body=body,
        recommended_product_ids=list(products),
        citations=[DraftCitation(chunk_id=chunk, quote=quote) for chunk, quote in citations],
    )


def codes(draft: PitchDraft | None) -> list[IssueCode]:
    result = check_draft(
        draft,
        chunks=CHUNKS,
        eligible=ELIGIBLE,
        ineligible=INELIGIBLE,
        profile_figures=["85000.00"],
    )
    assert result.passed == (not result.issues)
    return [issue.code for issue in result.issues]


def test_clean_draft_passes() -> None:
    assert codes(make_draft()) == []


def test_unparseable_output_is_malformed() -> None:
    assert codes(None) == [IssueCode.MALFORMED_OUTPUT]


@pytest.mark.parametrize(
    "phrase",
    [
        "Guaranteed  Returns",
        "a guaranteed profit",
        "risk-free",
        "risk free",
        "no risk",
        "you cannot lose",
        "you can\u2019t lose",
        "you can not lose",
        "assured returns",
        "double your money",
        "100% safe",
    ],
)
def test_prohibited_claims_are_rejected(phrase: str) -> None:
    assert IssueCode.PROHIBITED_CLAIM in codes(make_draft(f"{BODY} It is {phrase}."))


def test_prohibited_claim_in_headline_is_rejected() -> None:
    assert codes(make_draft(headline="Risk-Free cover")) == [IssueCode.PROHIBITED_CLAIM]


def test_guaranteed_death_benefit_is_allowed() -> None:
    assert codes(make_draft(f"{BODY} The death benefit is guaranteed once cover starts.")) == []


def test_missing_citations() -> None:
    draft = make_draft("Hi Maya, this cover pays out to your family.", citations=())
    assert codes(draft) == [IssueCode.NO_CITATIONS, IssueCode.UNCITED_PRODUCT]


def test_unknown_source() -> None:
    draft = make_draft(citations=((1, QUOTE), (99, "a quote from a chunk nobody retrieved")))
    assert codes(draft) == [IssueCode.UNKNOWN_SOURCE]


@pytest.mark.parametrize("quote", ["pays a lump sum if you win the lottery", "pays a lump sum"])
def test_quotes_must_be_verbatim_and_long_enough(quote: str) -> None:
    assert codes(make_draft(citations=((1, quote),))) == [IssueCode.QUOTE_NOT_FOUND]


def test_quotes_match_despite_curly_quotes_case_and_spacing() -> None:
    chunks = [
        {"chunk_id": 1, "product_id": 10, "content": "It\u2019s paid  to your FAMILY in full."}
    ]
    draft = make_draft(citations=((1, "it's paid to your family in full"),))
    result = check_draft(draft, chunks=chunks, eligible=ELIGIBLE, ineligible=INELIGIBLE)
    assert result.passed


def test_dangling_marker() -> None:
    assert codes(make_draft(f"{BODY} More details [2].")) == [IssueCode.DANGLING_MARKER]


def test_recommended_product_needs_its_own_citation() -> None:
    assert codes(make_draft(products=(10, 11))) == [IssueCode.UNCITED_PRODUCT]


def test_recommending_an_ineligible_product_is_rejected() -> None:
    result = codes(make_draft(products=(12,)))
    assert result == [IssueCode.UNCITED_PRODUCT, IssueCode.INELIGIBLE_PRODUCT]


@pytest.mark.parametrize("mention", ["WealthPlus  Market-Linked Plan", "wealth-plus"])
def test_naming_an_ineligible_product_is_rejected(mention: str) -> None:
    assert codes(make_draft(f"{BODY} Unlike {mention}, it is simple.")) == [
        IssueCode.INELIGIBLE_PRODUCT
    ]


def test_ineligible_issue_details_never_name_the_product() -> None:
    draft = make_draft(f"{BODY} Unlike WealthPlus Market-Linked Plan, it is simple.")
    result = check_draft(draft, chunks=CHUNKS, eligible=ELIGIBLE, ineligible=INELIGIBLE)
    assert all("WealthPlus" not in issue.detail for issue in result.issues)


@pytest.mark.parametrize(
    ("sentence", "grounded"),
    [
        ("Cover reaches $250,000.", True),
        ("Cover reaches $250k.", True),
        ("Cover reaches USD 250,000.", True),
        ("You earn about $85,000 a year.", True),
        ("Cover reaches $75,000.", False),
        ("Premiums fall by 12% this year.", False),
    ],
)
def test_figures_must_come_from_sources_or_profile(sentence: str, grounded: bool) -> None:
    expected = [] if grounded else [IssueCode.UNGROUNDED_FIGURE]
    assert codes(make_draft(f"{BODY} {sentence}")) == expected


def test_issues_follow_check_order_and_are_deterministic() -> None:
    draft = make_draft(
        "Guaranteed returns and $9,999 of value [3].",
        products=(12,),
        citations=((99, "nothing like this was retrieved"),),
    )
    first = check_draft(draft, chunks=CHUNKS, eligible=ELIGIBLE, ineligible=INELIGIBLE)
    second = check_draft(draft, chunks=CHUNKS, eligible=ELIGIBLE, ineligible=INELIGIBLE)
    assert first == second
    assert [issue.code for issue in first.issues] == [
        IssueCode.PROHIBITED_CLAIM,
        IssueCode.UNKNOWN_SOURCE,
        IssueCode.DANGLING_MARKER,
        IssueCode.UNCITED_PRODUCT,
        IssueCode.INELIGIBLE_PRODUCT,
        IssueCode.UNGROUNDED_FIGURE,
    ]


@pytest.mark.parametrize(
    ("edit", "expected"),
    [
        (f"{BODY} Please call me with questions.", []),
        (f"{BODY} These are guaranteed returns.", [IssueCode.PROHIBITED_CLAIM]),
        (f"{BODY} You will receive $1,000,000.", [IssueCode.UNGROUNDED_FIGURE]),
        (f"{BODY} WealthPlus Market-Linked Plan is next.", [IssueCode.INELIGIBLE_PRODUCT]),
    ],
)
def test_advisor_edits_are_held_to_the_same_rules(edit: str, expected: list[IssueCode]) -> None:
    result = check_edit(make_draft(), edit, chunks=CHUNKS, eligible=ELIGIBLE, ineligible=INELIGIBLE)
    assert [issue.code for issue in result.issues] == expected


def test_generator_scans_brochures_with_the_same_patterns() -> None:
    generator_patterns = [pattern.pattern for pattern in generator.PROHIBITED_PATTERNS]
    assert generator_patterns == [pattern for _, pattern in PROHIBITED_PATTERNS]


def test_figures_are_canonicalized() -> None:
    found = {(kind, value) for kind, value, _ in extract_figures("$50k, $50,000, 1.5 % and 1.50%")}
    assert found == {("currency", 50_000), ("percent", 1.5)}


def test_normalize_text() -> None:
    assert normalize_text("  It\u2019s   GREAT\u2014really ") == "it's great-really"


words = st.text(alphabet="abcdefghijklmnop ", min_size=0, max_size=30)


@settings(max_examples=100, deadline=None)
@given(
    before=words,
    after=words,
    index=st.integers(min_value=0, max_value=len(PROHIBITED_PATTERNS) - 1),
    upper=st.booleans(),
)
def test_property_prohibited_claims_are_always_caught(
    before: str,
    after: str,
    index: int,
    upper: bool,
) -> None:
    label = PROHIBITED_PATTERNS[index][0].replace(" ", "   ")
    claim = label.upper() if upper else label
    draft = make_draft(f"{BODY} {before} {claim} {after}")
    assert IssueCode.PROHIBITED_CLAIM in codes(draft)


@settings(max_examples=100, deadline=None)
@given(
    start=st.integers(min_value=0, max_value=len(TERM_TEXT) - 20),
    length=st.integers(min_value=20, max_value=60),
)
def test_property_verbatim_quotes_pass(start: int, length: int) -> None:
    quote = TERM_TEXT[start : start + length]
    if len(normalize_text(quote)) < 20 or "$" in quote:
        return
    draft = make_draft(citations=((1, quote.upper()),))
    assert IssueCode.QUOTE_NOT_FOUND not in codes(draft)
