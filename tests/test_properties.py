"""Property-based tests for compliance, redaction, and cost estimation.

Properties 10 (fabricated quotes), 11, 12, and 13 for the Compliance_Checker, and Properties 20
and 21 for log redaction and cost estimates. Property 9 and the verbatim half of Property 10
live in tests/test_compliance.py.
"""

import copy
import string
from decimal import Decimal
from fractions import Fraction

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from app.agent.compliance import IssueCode, check_draft
from app.agent.state import DraftCitation, PitchDraft
from app.observability import (
    PRICING_USD_PER_MTOK,
    REDACTED,
    SENSITIVE_KEYS,
    estimate_cost,
    redact_secrets,
    redact_text,
    register_secret,
    render_json,
    reset_secrets,
)
from tests.test_compliance import BODY, CHUNKS, ELIGIBLE, INELIGIBLE, codes, make_draft

# Every figure in CHUNKS or the profile; anything else in a draft is ungrounded.
KNOWN_AMOUNTS = {18, 50_000, 85_000, 250_000}
# Each word has a letter (q, x, z, or j) that never occurs in the chunk texts.
FABRICATED_WORDS = ("quiz", "jazz", "zephyr", "jinx", "qux", "fizz", "xylo")
# Secrets cannot share characters with "[REDACTED]", so a replacement never recreates one.
SECRET_ALPHABET = string.ascii_lowercase + string.digits + "-_"
KEY_ALPHABET = string.ascii_letters + string.digits
CHECK_ARGS = {"eligible": ELIGIBLE, "ineligible": INELIGIBLE, "profile_figures": ["85000.00"]}

visible_text = st.text(min_size=1, max_size=80).filter(str.strip)
drafts = st.builds(
    PitchDraft,
    headline=visible_text,
    body=st.text(min_size=1, max_size=300).filter(str.strip),
    recommended_product_ids=st.lists(
        st.sampled_from([10, 11, 12]),
        min_size=1,
        max_size=3,
        unique=True,
    ),
    citations=st.lists(
        st.builds(DraftCitation, chunk_id=st.sampled_from([1, 2, 99]), quote=visible_text),
        max_size=4,
    ),
)


@settings(max_examples=100, deadline=None)
@given(words=st.lists(st.sampled_from(FABRICATED_WORDS), min_size=4, max_size=10))
def test_property_fabricated_quotes_fail(words: list[str]) -> None:
    """Property 10, second half: a quote that is not in the cited chunk is rejected."""
    draft = make_draft(citations=((1, " ".join(words)),))
    assert IssueCode.QUOTE_NOT_FOUND in codes(draft)


@settings(max_examples=100, deadline=None)
@given(
    mention=st.sampled_from(["WealthPlus Market-Linked Plan", "WEALTH-PLUS"]),
    casing=st.sampled_from([str.lower, str.upper, str.title]),
    template=st.sampled_from(
        [
            "{mention} is not for you. {body}",
            "{body} Unlike {mention}, it is simple.",
            "{body} Compare it with {mention} later.",
        ],
    ),
)
def test_property_naming_an_ineligible_product_is_rejected(
    mention: str,
    casing: object,
    template: str,
) -> None:
    """Property 11: an ineligible product's name or code anywhere in the body fails."""
    body = template.format(mention=casing(mention), body=BODY)  # type: ignore[operator]
    assert IssueCode.INELIGIBLE_PRODUCT in codes(make_draft(body))


@settings(max_examples=50, deadline=None)
@given(others=st.lists(st.sampled_from([10, 11]), max_size=2, unique=True))
def test_property_recommending_an_ineligible_product_is_rejected(others: list[int]) -> None:
    """Property 11: recommending an ineligible product ID fails, whatever else is recommended."""
    assert IssueCode.INELIGIBLE_PRODUCT in codes(make_draft(products=(*others, 12)))


@settings(max_examples=200, deadline=None)
@given(amount=st.integers(min_value=1, max_value=9_999_999), usd=st.booleans())
def test_property_ungrounded_amounts_are_rejected(amount: int, usd: bool) -> None:
    """Property 12: a currency amount absent from the sources and profile fails."""
    assume(amount not in KNOWN_AMOUNTS)
    figure = f"USD {amount:,}" if usd else f"${amount:,}"
    draft = make_draft(f"{BODY} It can pay {figure} a year.")
    assert IssueCode.UNGROUNDED_FIGURE in codes(draft)


@settings(max_examples=100, deadline=None)
@given(
    whole=st.integers(min_value=0, max_value=99),
    fraction=st.sampled_from(["", ".5", ".25"]),
)
def test_property_ungrounded_percentages_are_rejected(whole: int, fraction: str) -> None:
    """Property 12: a percentage absent from the sources fails."""
    assume(f"{whole}{fraction}" != "5")
    draft = make_draft(f"{BODY} Premiums fall by {whole}{fraction}% next year.")
    assert IssueCode.UNGROUNDED_FIGURE in codes(draft)


@settings(max_examples=200, deadline=None)
@given(draft=drafts)
def test_property_compliance_checking_is_deterministic(draft: PitchDraft) -> None:
    """Property 13: the same draft and sources always give the same result."""
    first = check_draft(draft, chunks=CHUNKS, **CHECK_ARGS)
    copied = PitchDraft.model_validate(draft.model_dump())
    again = check_draft(copied, chunks=copy.deepcopy(CHUNKS), **CHECK_ARGS)
    assert first == again
    assert first.passed == (not first.issues)


@settings(max_examples=200, deadline=None)
@given(
    secret=st.text(SECRET_ALPHABET, min_size=11, max_size=40),
    before=st.text(max_size=30),
    after=st.text(max_size=30),
)
def test_property_registered_secrets_never_survive_redaction(
    secret: str,
    before: str,
    after: str,
) -> None:
    """Property 20: a registered secret is removed from every field, however it is nested."""
    reset_secrets()
    register_secret(secret)
    try:
        event = {
            "event": "provider.call.failed",
            "detail": f"{before}{secret}{after}",
            "nested": {"items": [secret, {"deep": f"{after}{secret}{before}"}]},
        }
        rendered = render_json(None, "info", redact_secrets(None, "info", event))
    finally:
        reset_secrets()
    assert secret not in rendered


@settings(max_examples=200, deadline=None)
@given(
    prefix=st.sampled_from(["sk-", "gsk_", "AIza"]),
    body=st.text(KEY_ALPHABET, min_size=24, max_size=48),
    before=st.text(max_size=20),
    after=st.text(max_size=20),
)
def test_property_key_shaped_strings_are_redacted(
    prefix: str,
    body: str,
    before: str,
    after: str,
) -> None:
    """Property 20: provider key formats are removed even when nobody registered them."""
    key = prefix + body
    assert key not in redact_text(f"{before} {key} {after}")


@settings(max_examples=100, deadline=None)
@given(
    key=st.sampled_from(sorted(SENSITIVE_KEYS)),
    upper=st.booleans(),
    value=st.text(max_size=40),
)
def test_property_sensitive_keys_are_always_masked(key: str, upper: bool, value: str) -> None:
    """Property 20: values under sensitive keys are masked at any depth and in any case."""
    name = key.upper() if upper else key
    redacted = redact_secrets(None, "info", {"event": "x", name: value, "nested": {name: [value]}})
    assert redacted[name] == REDACTED
    assert redacted["nested"][name] == REDACTED


@settings(max_examples=200, deadline=None)
@given(
    pair=st.sampled_from(sorted(PRICING_USD_PER_MTOK)),
    input_tokens=st.integers(min_value=0, max_value=10**9),
    output_tokens=st.integers(min_value=0, max_value=10**9),
)
def test_property_cost_is_exact_and_additive(
    pair: tuple[str, str],
    input_tokens: int,
    output_tokens: int,
) -> None:
    """Property 21: the estimate equals exact rational arithmetic and splits by token type."""
    provider, model = pair
    input_price, output_price = PRICING_USD_PER_MTOK[pair]
    cost, known = estimate_cost(provider, model, input_tokens, output_tokens)
    exact = (input_tokens * Fraction(input_price) + output_tokens * Fraction(output_price)) / 10**6
    assert known
    assert Fraction(cost) == exact
    input_only = estimate_cost(provider, model, input_tokens, 0)[0]
    output_only = estimate_cost(provider, model, 0, output_tokens)[0]
    assert input_only + output_only == cost


@settings(max_examples=100, deadline=None)
@given(model=st.text(min_size=1, max_size=40), tokens=st.integers(min_value=0, max_value=10**6))
def test_property_unknown_models_cost_nothing(model: str, tokens: int) -> None:
    """Property 21: a model missing from the price table costs 0 with pricing_known false."""
    assume(("groq", model) not in PRICING_USD_PER_MTOK)
    assert estimate_cost("groq", model, tokens, tokens) == (Decimal("0"), False)


def test_the_default_ui_models_have_known_prices() -> None:
    assert estimate_cost("groq", "openai/gpt-oss-120b", 1_000_000, 1_000_000) == (
        Decimal("1.04"),
        True,
    )
    assert estimate_cost("google_genai", "gemini-3.8-flash", 1_000_000, 0) == (
        Decimal("1.50"),
        True,
    )
