"""Advisor UI tests with Streamlit's AppTest and a fake API client (Requirement 16)."""

import ast
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from ui import api_client  # noqa: E402
from ui.api_client import ApiError  # noqa: E402

UI_DIR = Path(__file__).resolve().parents[1] / "ui"
KEY = "gsk_streamlit_test_key_0123456789"
THREAD = "6f1c2b9e-1a2b-4c3d-8e9f-0123456789ab"
QUOTE = "pays a lump sum if you die during the policy term"
BODY = f'Hi Maya, TermShield Life Cover "{QUOTE}" [1].'
CUSTOMERS = [
    {"id": "37", "customerRef": "CUST-0037", "fullName": "Maya Chen", "age": 30, "riskTier": "LOW"},
    {"id": "1", "customerRef": "CUST-0001", "fullName": "Leo Park", "age": 17, "riskTier": "LOW"},
]
DETAILS = {
    "customer": {
        "id": "37",
        "customerRef": "CUST-0037",
        "fullName": "Maya Chen",
        "age": 30,
        "occupation": "Teacher",
        "maritalStatus": "married",
        "dependents": 1,
        "annualIncome": "85000.00",
        "riskTier": "LOW",
        "financialGoals": ["protect family income"],
        "advisor": {"advisorCode": "ADV-001", "fullName": "Ana Ruiz", "region": "North"},
        "policies": [],
    },
    "recommendedProducts": {
        "asOf": "2025-01-01",
        "eligible": [
            {
                "code": "TERM-SHIELD",
                "name": "TermShield Life Cover",
                "category": "term_life",
                "riskTier": "LOW",
            },
        ],
        "ineligible": [
            {
                "product": {"code": "WEALTH-PLUS", "name": "WealthPlus", "category": "ulip"},
                "failures": [{"code": "RISK_TIER_MISMATCH", "message": "Risk tier too high."}],
            },
        ],
    },
}
SOURCE = {
    "chunk_id": 11,
    "chunk_key": "TERM-SHIELD:overview:0",
    "product_id": 3,
    "product_code": "TERM-SHIELD",
    "product_name": "TermShield Life Cover",
    "section": "Overview",
    "content": f"TermShield Life Cover {QUOTE}.",
    "score": 0.8123,
}
APPROVAL = {
    "thread_id": THREAD,
    "pitch_id": 12,
    "status": "approved",
    "advisor_edited": False,
    "final_text": BODY,
    "sources": [SOURCE],
}


def generated(status: str = "awaiting_approval", **overrides: Any) -> dict[str, Any]:
    pitch = {
        "thread_id": THREAD,
        "status": status,
        "pitch_id": None,
        "eligibility": {"eligible": [], "ineligible": []},
        "draft": {
            "headline": "Cover for your family",
            "body": BODY,
            "recommended_product_ids": [3],
            "citations": [{"chunk_id": 11, "quote": QUOTE}],
        },
        "sources": [SOURCE],
        "compliance": {
            "passed": True,
            "attempts": 1,
            "history": [{"attempt": 1, "passed": True, "issues": []}],
        },
        "metrics": {
            "generation_latency_ms": 840,
            "llm_calls": 1,
            "input_tokens": 1200,
            "output_tokens": 300,
            "estimated_cost_usd": 0.0,
            "pricing_known": False,
        },
    }
    pitch.update(overrides)
    return pitch


def record(record_id: int, status: str) -> dict[str, Any]:
    return {
        "id": str(record_id),
        "status": status,
        "headline": "Cover for your family",
        "draftText": BODY,
        "finalText": BODY if status == "APPROVED" else None,
        "advisorEdited": False,
        "advisorEditDiff": None,
        "complianceAttempts": 1 if status == "APPROVED" else 3,
        "complianceIssues": [] if status == "APPROVED" else ["PROHIBITED_CLAIM"],
        "generationLatencyMs": 900,
        "llmProvider": "groq",
        "llmModel": "openai/gpt-oss-120b",
        "createdAt": f"2025-01-0{record_id}T10:00:00+00:00",
        "approvedAt": None,
        "products": [{"code": "TERM-SHIELD", "name": "TermShield Life Cover"}],
    }


class FakeApi:
    """Replaces ApiClient; each test scripts the outcomes and inspects the calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.generate_outcome: dict[str, Any] | ApiError = generated()
        self.approve_outcomes: list[dict[str, Any] | ApiError] = [APPROVAL]
        self.history: list[dict[str, Any]] = []

    def customers(self, limit: int = 100) -> list[dict[str, Any]]:
        return CUSTOMERS

    def customer_details(self, customer_id: str) -> dict[str, Any]:
        return DETAILS

    def pitch_history(self, customer_id: str) -> list[dict[str, Any]]:
        return self.history

    def generate(self, customer_id: int, llm: Any) -> dict[str, Any]:
        self.calls.append(("generate", customer_id, llm.headers()))
        return self._result(self.generate_outcome)

    def approve(self, thread_id: str, edited_pitch: str | None) -> dict[str, Any]:
        self.calls.append(("approve", thread_id, edited_pitch))
        return self._result(self.approve_outcomes.pop(0))

    @staticmethod
    def _result(outcome: dict[str, Any] | ApiError) -> dict[str, Any]:
        if isinstance(outcome, ApiError):
            raise outcome
        return outcome


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    fake = FakeApi()
    monkeypatch.setattr(api_client, "ApiClient", lambda *args, **kwargs: fake)
    return fake


def start() -> AppTest:
    app = AppTest.from_file(str(UI_DIR / "app.py"), default_timeout=60)
    return app.run()


def generate(app: AppTest) -> AppTest:
    app.sidebar.text_input(key="llm_api_key").input(KEY).run()
    return app.button(key="generate").click().run()


def texts(elements: Any) -> str:
    return "\n".join(str(element.value) for element in elements)


def test_profile_and_eligibility_are_shown(api: FakeApi) -> None:
    app = start()
    assert not app.exception
    assert app.selectbox(key="customer_id").value == "37"
    tables = "\n".join(table.value.to_string() for table in app.dataframe)
    assert "TERM-SHIELD" in tables
    assert "RISK_TIER_MISMATCH" in tables


def test_generation_waits_for_the_llm_settings(api: FakeApi) -> None:
    app = start()
    assert app.button(key="generate").disabled
    assert "API key" in texts(app.info)
    assert api.calls == []


def test_generate_shows_the_draft_sources_and_metrics(api: FakeApi) -> None:
    app = generate(start())
    assert not app.exception
    [(name, customer_id, headers)] = api.calls
    assert (name, customer_id) == ("generate", 37)
    assert headers == {
        "X-LLM-Provider": "groq",
        "X-LLM-Model": "openai/gpt-oss-120b",
        "X-LLM-API-Key": KEY,
    }
    assert app.text_area(key="pitch_editor").value == BODY
    assert any("TERM-SHIELD" in expander.label for expander in app.expander)
    assert not app.button(key="approve").disabled
    assert "840 ms" in texts(app.metric)


def test_a_noncompliant_edit_lists_issues_and_keeps_the_text(api: FakeApi) -> None:
    issue = {"code": "PROHIBITED_CLAIM", "detail": "Contains the prohibited claim 'no risk'."}
    rejection = ApiError(
        "edited_pitch_noncompliant",
        "The edited pitch failed compliance checks.",
        status=422,
        details=[issue],
    )
    api.approve_outcomes = [rejection, APPROVAL]
    app = generate(start())
    edited = BODY + " There is no risk."
    app.text_area(key="pitch_editor").input(edited).run()
    app.button(key="approve").click().run()
    assert not app.exception
    assert api.calls[-1] == ("approve", THREAD, edited)
    assert "failed the compliance checks" in texts(app.error)
    assert "PROHIBITED_CLAIM" in texts(app.markdown)
    assert app.text_area(key="pitch_editor").value == edited
    assert len(app.success) == 0
    app.text_area(key="pitch_editor").input(BODY).run()
    app.button(key="approve").click().run()
    assert api.calls[-1] == ("approve", THREAD, None)
    assert "Pitch record #12" in texts(app.success)
    assert "failed the compliance checks" not in texts(app.error)
    assert app.button(key="approve").disabled


def test_a_rejected_run_disables_approval_and_shows_the_issues(api: FakeApi) -> None:
    issue = {"code": "PROHIBITED_CLAIM", "detail": "Contains the prohibited claim 'no risk'."}
    history = [{"attempt": n, "passed": False, "issues": [issue]} for n in (1, 2, 3)]
    compliance = {"passed": False, "attempts": 3, "history": history}
    api.generate_outcome = generated("rejected_compliance", pitch_id=4, compliance=compliance)
    app = generate(start())
    assert not app.exception
    assert app.button(key="approve").disabled
    assert "after 3 attempts" in texts(app.error)
    assert "PROHIBITED_CLAIM" in texts(app.markdown)


def test_no_eligible_products_disables_approval_and_shows_the_reasons(api: FakeApi) -> None:
    reason = {"code": "AGE_BELOW_MIN", "message": "Age 17 is below the minimum age of 18."}
    ineligible = [{"code": "TERM-SHIELD", "name": "TermShield", "failures": [reason]}]
    api.generate_outcome = generated(
        "no_eligible_products",
        pitch_id=5,
        draft=None,
        sources=[],
        compliance={"passed": False, "attempts": 0, "history": []},
        eligibility={"eligible": [], "ineligible": ineligible},
    )
    app = generate(start())
    assert not app.exception
    assert app.button(key="approve").disabled
    assert "No product is eligible" in texts(app.warning)
    assert "below the minimum age" in texts(app.markdown)


def test_api_errors_show_the_code_and_message(api: FakeApi) -> None:
    api.generate_outcome = ApiError(
        "llm_auth_failed",
        "The LLM provider rejected the credentials.",
        status=502,
    )
    app = generate(start())
    assert not app.exception
    assert "llm_auth_failed" in texts(app.error)
    assert "rejected the credentials" in texts(app.error)


def test_history_lists_every_outcome(api: FakeApi) -> None:
    api.history = [record(2, "APPROVED"), record(1, "REJECTED_COMPLIANCE")]
    app = start()
    assert not app.exception
    table = app.dataframe[-1].value.to_string()
    assert "approved" in table
    assert "rejected by compliance" in table


def test_the_key_is_never_rendered_or_cached(api: FakeApi) -> None:
    app = generate(start())
    groups = (app.markdown, app.caption, app.text, app.info, app.error, app.success, app.metric)
    assert all(KEY not in texts(group) for group in groups)
    cached = {"cache_data", "cache_resource"}
    for path in UI_DIR.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        assert not attributes & cached, path.name
