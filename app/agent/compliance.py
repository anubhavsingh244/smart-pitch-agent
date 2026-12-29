"""Deterministic compliance checks for generated drafts and advisor edits (Requirement 11).

Every check runs on every draft and the issues come back in a fixed order, so the same inputs
always give the same result. No model is involved, and issue details never name ineligible
products, because they are fed back into the retry prompt.
"""

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Any

from app.agent.state import PitchDraft

MIN_QUOTE_CHARS = 20

# Label and pattern. scripts/generate_synthetic_data.py keeps an identical pattern list.
PROHIBITED_PATTERNS: tuple[tuple[str, str], ...] = (
    ("guaranteed returns", r"\bguaranteed\s+returns?\b"),
    ("guaranteed profit", r"\bguaranteed\s+profits?\b"),
    ("risk-free", r"\brisk[\s-]*free\b"),
    ("no risk", r"\bno\s+risk\b"),
    ("cannot lose", r"\bcan(?:not|'t|\s+not)\s+lose\b"),
    ("assured returns", r"\bassured\s+returns?\b"),
    ("double your money", r"\bdouble\s+your\s+money\b"),
    ("100% safe", r"\b100\s*%\s*safe\b"),
)
_PROHIBITED = tuple(
    (label, re.compile(pattern, re.IGNORECASE)) for label, pattern in PROHIBITED_PATTERNS
)
_MARKER = re.compile(r"\[(\d+)\]")
_PERCENT = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:%|percent\b)")
_CURRENCY = re.compile(
    r"(?:\$|\busd\s?)\s*(\d[\d,]*(?:\.\d+)?)(?:\s*(k|thousand|mn|m|million|bn|billion)\b)?",
    re.IGNORECASE,
)
_MULTIPLIERS = {
    "k": 1_000,
    "thousand": 1_000,
    "m": 1_000_000,
    "mn": 1_000_000,
    "million": 1_000_000,
    "bn": 1_000_000_000,
    "billion": 1_000_000_000,
}
_CHARACTER_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
    },
)


class IssueCode(StrEnum):
    MALFORMED_OUTPUT = "MALFORMED_OUTPUT"
    PROHIBITED_CLAIM = "PROHIBITED_CLAIM"
    NO_CITATIONS = "NO_CITATIONS"
    UNKNOWN_SOURCE = "UNKNOWN_SOURCE"
    QUOTE_NOT_FOUND = "QUOTE_NOT_FOUND"
    DANGLING_MARKER = "DANGLING_MARKER"
    UNCITED_PRODUCT = "UNCITED_PRODUCT"
    INELIGIBLE_PRODUCT = "INELIGIBLE_PRODUCT"
    UNGROUNDED_FIGURE = "UNGROUNDED_FIGURE"


@dataclass(frozen=True)
class ComplianceIssue:
    code: IssueCode
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code.value, "detail": self.detail}


@dataclass(frozen=True)
class ComplianceResult:
    passed: bool
    issues: tuple[ComplianceIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "issues": [issue.to_dict() for issue in self.issues]}


def normalize_text(text: str) -> str:
    """NFKC, straight quotes and dashes, collapsed whitespace, and case folding."""
    text = unicodedata.normalize("NFKC", text).translate(_CHARACTER_MAP)
    return re.sub(r"\s+", " ", text).strip().casefold()


def extract_figures(text: str) -> list[tuple[str, Decimal, str]]:
    """Return (kind, canonical value, raw text) for each percentage and currency amount."""
    figures: list[tuple[str, Decimal, str]] = []
    for match in _PERCENT.finditer(text):
        figures.append(("percent", Decimal(match.group(1)), match.group(0).strip()))
    for match in _CURRENCY.finditer(text):
        number = match.group(1).rstrip(",").replace(",", "")
        try:
            value = Decimal(number)
        except InvalidOperation:
            continue
        multiplier = _MULTIPLIERS.get((match.group(2) or "").lower(), 1)
        figures.append(("currency", value * multiplier, match.group(0).strip().rstrip(",")))
    return figures


def check_draft(
    draft: PitchDraft | None,
    *,
    chunks: Sequence[Mapping[str, Any]],
    eligible: Sequence[Mapping[str, Any]],
    ineligible: Sequence[Mapping[str, Any]],
    profile_figures: Iterable[str] = (),
    draft_error: str | None = None,
) -> ComplianceResult:
    """Run all checks; ``chunks`` are the chunks retrieved in this run."""
    if draft is None:
        detail = "The model output could not be parsed into a pitch draft."
        if draft_error:
            detail = f"{detail} {draft_error[:200]}"
        issue = ComplianceIssue(IssueCode.MALFORMED_OUTPUT, detail)
        return ComplianceResult(passed=False, issues=(issue,))
    text = normalize_text(f"{draft.headline}\n{draft.body}")
    by_id = {int(chunk["chunk_id"]): chunk for chunk in chunks}
    eligible_ids = {int(product["id"]) for product in eligible}
    groups = (
        _prohibited_claims(text),
        _missing_citations(draft),
        _unknown_sources(draft, by_id),
        _unverified_quotes(draft, by_id),
        _dangling_markers(draft),
        _uncited_products(draft, by_id),
        _ineligible_products(draft, text, eligible_ids, ineligible),
        _ungrounded_figures(text, by_id, profile_figures),
    )
    issues = tuple(
        issue for group in groups for issue in sorted(group, key=lambda item: item.detail)
    )
    return ComplianceResult(passed=not issues, issues=issues)


def check_edit(
    draft: PitchDraft,
    edited_text: str,
    *,
    chunks: Sequence[Mapping[str, Any]],
    eligible: Sequence[Mapping[str, Any]],
    ineligible: Sequence[Mapping[str, Any]],
    profile_figures: Iterable[str] = (),
) -> ComplianceResult:
    """Hold an advisor's edited body to the same rules as a generated draft (Req 12.4)."""
    edited = draft.model_copy(update={"body": edited_text})
    return check_draft(
        edited,
        chunks=chunks,
        eligible=eligible,
        ineligible=ineligible,
        profile_figures=profile_figures,
    )


def _issue(code: IssueCode, detail: str) -> ComplianceIssue:
    return ComplianceIssue(code, detail)


def _prohibited_claims(text: str) -> list[ComplianceIssue]:
    return [
        _issue(IssueCode.PROHIBITED_CLAIM, f"Contains the prohibited claim '{label}'.")
        for label, pattern in _PROHIBITED
        if pattern.search(text)
    ]


def _missing_citations(draft: PitchDraft) -> list[ComplianceIssue]:
    if draft.citations:
        return []
    return [_issue(IssueCode.NO_CITATIONS, "The draft cites no sources.")]


def _unknown_sources(draft: PitchDraft, by_id: Mapping[int, Any]) -> list[ComplianceIssue]:
    return [
        _issue(
            IssueCode.UNKNOWN_SOURCE,
            f"Citation [{index}] refers to chunk {citation.chunk_id}, which was not retrieved.",
        )
        for index, citation in enumerate(draft.citations, start=1)
        if citation.chunk_id not in by_id
    ]


def _unverified_quotes(draft: PitchDraft, by_id: Mapping[int, Any]) -> list[ComplianceIssue]:
    issues = []
    for index, citation in enumerate(draft.citations, start=1):
        chunk = by_id.get(citation.chunk_id)
        if chunk is None:
            continue
        quote = normalize_text(citation.quote)
        if len(quote) < MIN_QUOTE_CHARS:
            detail = f"Citation [{index}] quotes fewer than {MIN_QUOTE_CHARS} characters."
            issues.append(_issue(IssueCode.QUOTE_NOT_FOUND, detail))
        elif quote not in normalize_text(str(chunk["content"])):
            detail = f"Citation [{index}] is not a verbatim quote from chunk {citation.chunk_id}."
            issues.append(_issue(IssueCode.QUOTE_NOT_FOUND, detail))
    return issues


def _dangling_markers(draft: PitchDraft) -> list[ComplianceIssue]:
    markers = sorted({int(number) for number in _MARKER.findall(draft.body)})
    return [
        _issue(IssueCode.DANGLING_MARKER, f"Marker [{marker}] has no matching citation.")
        for marker in markers
        if not 1 <= marker <= len(draft.citations)
    ]


def _uncited_products(draft: PitchDraft, by_id: Mapping[int, Any]) -> list[ComplianceIssue]:
    cited = {
        int(by_id[citation.chunk_id]["product_id"])
        for citation in draft.citations
        if citation.chunk_id in by_id
    }
    return [
        _issue(
            IssueCode.UNCITED_PRODUCT,
            f"Recommended product {product_id} has no citation from its own brochure.",
        )
        for product_id in sorted(set(draft.recommended_product_ids))
        if product_id not in cited
    ]


def _ineligible_products(
    draft: PitchDraft,
    text: str,
    eligible_ids: set[int],
    ineligible: Sequence[Mapping[str, Any]],
) -> list[ComplianceIssue]:
    issues = [
        _issue(
            IssueCode.INELIGIBLE_PRODUCT,
            f"Recommended product {product_id} is not eligible for this customer.",
        )
        for product_id in sorted(set(draft.recommended_product_ids))
        if product_id not in eligible_ids
    ]
    if any(
        _mentions(text, str(product.get(field, "")))
        for product in ineligible
        for field in ("name", "code")
    ):
        detail = "The text names a product that is not eligible for this customer."
        issues.append(_issue(IssueCode.INELIGIBLE_PRODUCT, detail))
    return issues


def _mentions(text: str, phrase: str) -> bool:
    words = normalize_text(phrase).split()
    if not words:
        return False
    pattern = r"(?<![\w-])" + r"\s+".join(re.escape(word) for word in words) + r"(?![\w-])"
    return re.search(pattern, text) is not None


def _ungrounded_figures(
    text: str,
    by_id: Mapping[int, Any],
    profile_figures: Iterable[str],
) -> list[ComplianceIssue]:
    allowed = {
        (kind, value)
        for chunk in by_id.values()
        for kind, value, _ in extract_figures(normalize_text(str(chunk["content"])))
    }
    for figure in profile_figures:
        try:
            allowed.add(("currency", Decimal(str(figure))))
        except InvalidOperation:
            continue
    seen: set[str] = set()
    issues = []
    for kind, value, raw in extract_figures(text):
        if (kind, value) in allowed or raw in seen:
            continue
        seen.add(raw)
        detail = f"The figure '{raw}' does not appear in the retrieved sources or the profile."
        issues.append(_issue(IssueCode.UNGROUNDED_FIGURE, detail))
    return issues
