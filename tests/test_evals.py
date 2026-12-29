"""Evaluation harness tests (Requirement 18)."""

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine

from app.database import create_session_factory
from scripts import run_evals
from tests.fakes import FakeEmbedder, ScriptedChatModel, figure_free_draft
from tests.support import make_settings, pitch_rows

CASE = {
    "case_id": "EVAL-900",
    "customer_ref": "CUST-0900",
    "as_of": "2025-01-01",
    "age": 40,
    "expected_eligible": ["HEALTH-BASIC", "TERM-SHIELD"],
    "expected_ineligible": {"WEALTH-PLUS": ["INCOME_BELOW_MIN", "RISK_TIER_MISMATCH"]},
}


def decision(code: str, *failures: str) -> dict[str, Any]:
    return {
        "code": code,
        "failures": [{"code": failure, "message": failure} for failure in failures],
    }


def chunk(code: str) -> dict[str, Any]:
    return {"chunk_key": f"{code}:overview:0", "product_code": code, "score": 0.5}


def load_cases(data_dir: Path) -> list[dict[str, Any]]:
    return json.loads((data_dir / "eval_dataset.json").read_text(encoding="utf-8"))["cases"]


def test_nearest_rank_percentiles() -> None:
    values = [float(value) for value in range(1, 21)]
    assert run_evals.nearest_rank(values, 50) == 10
    assert run_evals.nearest_rank(values, 95) == 19
    assert run_evals.nearest_rank(values, 100) == 20
    assert run_evals.nearest_rank([7.5], 95) == 7.5
    assert run_evals.nearest_rank([], 50) is None
    assert run_evals.latency_summary([]) == {"count": 0, "mean": None, "p50": None, "p95": None}


def test_matching_decisions_have_no_mismatches() -> None:
    eligibility = {
        "eligible": [decision("HEALTH-BASIC"), decision("TERM-SHIELD")],
        "ineligible": [decision("WEALTH-PLUS", "INCOME_BELOW_MIN", "RISK_TIER_MISMATCH")],
    }
    assert run_evals.eligibility_mismatches(CASE, eligibility) == []


def test_each_difference_is_reported() -> None:
    eligibility = {
        "eligible": [decision("HEALTH-BASIC")],
        "ineligible": [
            decision("TERM-SHIELD", "AGE_ABOVE_MAX"),
            decision("WEALTH-PLUS", "INCOME_BELOW_MIN"),
        ],
    }
    mismatches = run_evals.eligibility_mismatches(CASE, eligibility)
    assert len(mismatches) == 3
    assert mismatches[0].startswith("eligible products")
    assert [mismatch.split(":")[0] for mismatch in mismatches[1:]] == ["TERM-SHIELD", "WEALTH-PLUS"]


def test_retrieval_precision_and_leaked_chunks() -> None:
    chunks = [
        chunk("HEALTH-BASIC"),
        chunk("TERM-SHIELD"),
        chunk("WEALTH-PLUS"),
        chunk("TERM-SHIELD"),
    ]
    result = run_evals.retrieval_result(CASE, chunks)
    assert (result["precision"], result["leaked"], result["retrieved"]) == (0.75, 1, 4)
    assert run_evals.retrieval_result(CASE, [])["precision"] == 0.0
    no_eligible = {**CASE, "expected_eligible": []}
    assert run_evals.retrieval_result(no_eligible, [])["precision"] is None


def test_exit_code_needs_full_accuracy_and_no_leaks() -> None:
    assert run_evals.exit_code({"eligibility_accuracy": 1.0, "leaked_chunks": 0}) == 0
    assert run_evals.exit_code({"eligibility_accuracy": 0.98, "leaked_chunks": 0}) == 1
    assert run_evals.exit_code({"eligibility_accuracy": 1.0, "leaked_chunks": 2}) == 1


def test_the_api_key_is_never_an_argument() -> None:
    parser = run_evals.build_parser()
    options = {option for action in parser._actions for option in action.option_strings}
    assert not [option for option in options if "key" in option]
    with pytest.raises(SystemExit):
        parser.parse_args(["--api-key", "sk-never-accepted-0123456789"])


@pytest.mark.db
async def test_an_offline_run_scores_every_case_and_writes_no_records(
    seeded_engine: AsyncEngine,
    data_dir: Path,
    tmp_path: Path,
) -> None:
    cases = load_cases(data_dir)
    report = await run_evals.evaluate_dataset(
        cases,
        session_factory=create_session_factory(seeded_engine),
        embedder=FakeEmbedder(),
        settings=make_settings(),
    )
    metrics = report["metrics"]
    assert metrics["cases"] == 50
    assert metrics["eligibility_accuracy"] == 1.0
    assert report["mismatches"] == []
    assert metrics["leaked_chunks"] == 0
    assert metrics["retrieval_precision"] == 1.0
    assert metrics["retrieval_cases"] == sum(1 for case in cases if case["expected_eligible"])
    assert metrics["run_latency_ms"]["count"] == 50
    assert metrics["llm"]["status"] == "skipped"
    assert all(case["generation"] is None for case in report["cases"])
    assert await pitch_rows(seeded_engine) == []
    json_path, markdown_path = run_evals.write_reports(report, tmp_path / "reports")
    assert json.loads(json_path.read_text())["metrics"]["eligibility_accuracy"] == 1.0
    markdown = markdown_path.read_text()
    assert "| Eligibility accuracy | 100.0% (50/50) |" in markdown
    assert "| LLM metrics | skipped:" in markdown
    assert run_evals.exit_code(metrics) == 0


@pytest.mark.db
async def test_an_llm_run_reports_compliance_without_writing_records(
    seeded_engine: AsyncEngine,
    data_dir: Path,
) -> None:
    cases = load_cases(data_dir)[:12]
    eligible_cases = [case for case in cases if case["expected_eligible"]]
    model = ScriptedChatModel(figure_free_draft)
    report = await run_evals.evaluate_dataset(
        cases,
        session_factory=create_session_factory(seeded_engine),
        embedder=FakeEmbedder(),
        settings=make_settings(),
        llm=run_evals.LLMTarget("groq", "scripted-model", model),
    )
    llm = report["metrics"]["llm"]
    assert llm["status"] == "completed"
    assert (llm["runs"], llm["errors"]) == (len(eligible_cases), 0)
    assert llm["compliance_pass_rate"] == 1.0
    assert llm["first_attempt_pass_rate"] == 1.0
    assert llm["generation_latency_ms"]["count"] == len(eligible_cases)
    assert llm["input_tokens"] == 120 * len(eligible_cases)
    assert len(model.prompts) == len(eligible_cases)
    assert report["llm"] == {"provider": "groq", "model": "scripted-model"}
    assert "Compliance pass rate | 100.0%" in run_evals.render_markdown(report)
    assert await pitch_rows(seeded_engine) == []
