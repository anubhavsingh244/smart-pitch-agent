"""Evaluate eligibility, retrieval, and optionally generation on the Eval_Dataset (Req. 18).

Usage:
    python -m scripts.run_evals [--dataset data/eval_dataset.json] [--out reports]
        [--top-k K] [--limit N] [--delay SECONDS]
        [--provider P --model M [--azure-endpoint URL] [--azure-api-version V]]

Offline (without --provider and --model) the run measures eligibility accuracy, retrieval
precision, retrieved chunks of ineligible products, goal-topic coverage, and run latency, and
marks the LLM metrics as skipped. Retrieval precision checks the eligibility filter. Goal-topic
coverage checks relevance: for each customer goal that an eligible product's brochure
addresses, whether a top-k chunk contains one of the goal's keywords (GOAL_KEYWORDS). With a
provider and model, the API key comes from the LLM_API_KEY environment variable or a hidden
prompt, never from the command line, and every case with an eligible product runs the workflow
up to human approval. Runs use an in-memory checkpointer and persist=False, so they never write
Pitch_Records. The exit status is 1 when eligibility accuracy is below 100% or any retrieved
chunk belongs to an ineligible product; goal-topic coverage is reported but never fails a run.
"""

import argparse
import asyncio
import getpass
import json
import math
import os
import re
import time
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.graph import build_graph
from app.agent.llm import (
    LLMCallError,
    LLMRequestConfig,
    UnsupportedProviderError,
    build_chat_model,
    normalize_provider,
)
from app.agent.state import PitchRunContext, QueryEmbedder
from app.config import Settings, get_settings
from app.database import create_engine, create_session_factory
from app.models import Customer, DocumentChunk, Product
from app.observability import configure_logging, register_secret
from app.rag.embeddings import Embedder

REPORT_NAME = "eval_report"
GENERATION_NODE = "generate_pitch"
SKIPPED_REASON = "no LLM provider, model, and API key were supplied"
NO_MISSED_GOALS = "None: a top-k chunk covered every goal that an eligible brochure addresses."

# Topic and clause keywords for each financial goal in the synthetic data, as regular
# expressions matched case-insensitively at the start of a word ("fund" does not match
# "refund"). A chunk's own product name is removed before matching, so a disclosure that only
# names "IncomeShield Disability Cover" does not count as disability content.
MEDICAL_COST_KEYWORDS = (
    "hospital",
    "surg",
    "intensive care",
    "treatment",
    "illness",
    "diagnos",
    "cancer",
    "heart attack",
    "stroke",
)
RETIREMENT_INCOME_KEYWORDS = (
    "retire",
    "annuit",
    "pension",
    "lifelong",
    "income for life",
    "regular income",
)
GOAL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "build an emergency fund": (
        "withdraw",
        "saving",
        "saver",
        "cash value",
        "surrender",
        "borrow",
        "loan",
    ),
    "protect income if unable to work": (
        "disabilit",
        "cannot work",
        "stop working",
        "return to work",
        "lost income",
        "monthly benefit",
    ),
    "start long-term investing": (
        "invest",
        "equit",
        "portfolio",
        r"funds?\b",
        "unit-linked",
        "horizon",
        "long-term",
    ),
    "grow long-term wealth": (
        "invest",
        "equit",
        "portfolio",
        r"funds?\b",
        "grow",
        "bonus",
        "loyalty addition",
    ),
    "cover hospital costs": ("hospital", "surg", "intensive care", "day-care", "treatment"),
    "cover major medical costs": MEDICAL_COST_KEYWORDS,
    "cover medical costs": (*MEDICAL_COST_KEYWORDS, "outpatient", "health check"),
    "protect family income": (
        "family income",
        "household income",
        "death benefit",
        "life cover",
        "dependents",
        r"dies?\b",
    ),
    "save for children's education": ("education", "milestone", "parent", "payout"),
    "plan retirement income": RETIREMENT_INCOME_KEYWORDS,
    "secure retirement income": RETIREMENT_INCOME_KEYWORDS,
    "leave a legacy": (
        "legacy",
        "estate",
        "beneficiar",
        "death benefit",
        "nominee",
        "inherit",
        "surviving",
    ),
}
GOAL_PATTERNS = {
    goal: re.compile(r"\b(?:" + "|".join(keywords) + ")", re.IGNORECASE)
    for goal, keywords in GOAL_KEYWORDS.items()
}


@dataclass(frozen=True)
class LLMTarget:
    """The chat model under evaluation: a provider model, or a test double in the tests."""

    provider: str
    model_name: str
    model: Any


def nearest_rank(values: Sequence[float], percentile: float) -> float | None:
    """Nearest-rank percentile: the smallest value with ``percentile`` % of values at or below."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile / 100 * len(ordered)))
    return ordered[rank - 1]


def latency_summary(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None}
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 1),
        "p50": nearest_rank(values, 50),
        "p95": nearest_rank(values, 95),
    }


def eligibility_mismatches(case: Mapping[str, Any], eligibility: Mapping[str, Any]) -> list[str]:
    """Differences from the expected eligible codes and per-product failed rules (Req. 18.2)."""
    actual_eligible = [item["code"] for item in eligibility.get("eligible") or []]
    actual_failures = {
        item["code"]: [failure["code"] for failure in item.get("failures") or []]
        for item in eligibility.get("ineligible") or []
    }
    expected_failures = case["expected_ineligible"]
    mismatches = []
    if actual_eligible != case["expected_eligible"]:
        expected = case["expected_eligible"]
        mismatches.append(f"eligible products {actual_eligible} != expected {expected}")
    for code in sorted(set(actual_failures) | set(expected_failures)):
        actual, expected = actual_failures.get(code), expected_failures.get(code)
        if actual != expected:
            mismatches.append(f"{code}: failed rules {actual} != expected {expected}")
    return mismatches


def retrieval_result(
    case: Mapping[str, Any],
    chunks: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Precision against the expected eligible products, and leaked chunks (Req. 18.3)."""
    expected = set(case["expected_eligible"])
    ineligible = set(case["expected_ineligible"])
    relevant = sum(1 for chunk in chunks if chunk["product_code"] in expected)
    leaked = sum(1 for chunk in chunks if chunk["product_code"] in ineligible)
    precision = None
    if expected:
        precision = relevant / len(chunks) if chunks else 0.0
    return {
        "retrieved": len(chunks),
        "relevant": relevant,
        "leaked": leaked,
        "precision": precision,
        "chunks": [
            {
                "chunk_key": chunk["chunk_key"],
                "product_code": chunk["product_code"],
                "score": round(float(chunk["score"]), 4),
            }
            for chunk in chunks
        ],
    }


def topic_text(content: str, product_name: str) -> str:
    """Chunk text without its own product name, which would otherwise match goal keywords."""
    if not product_name:
        return content
    return re.sub(re.escape(product_name), " ", content, flags=re.IGNORECASE)


def topic_result(
    goals: Sequence[str],
    retrieved: Sequence[str],
    available: Sequence[str],
) -> dict[str, Any]:
    """Score each goal against the top-k chunk texts and every eligible chunk text.

    A goal is covered when a retrieved chunk matches its keywords, missed when only other
    chunks of the eligible products match, unaddressed when none do, and unscored when it has
    no GOAL_KEYWORDS entry. Coverage counts covered goals over covered and missed ones.
    """
    entries: list[dict[str, Any]] = []
    for goal in goals:
        pattern = GOAL_PATTERNS.get(goal)
        if pattern is None:
            entries.append({"goal": goal, "status": "unscored", "keywords": []})
            continue
        found = {match.group(0).lower() for text in retrieved for match in pattern.finditer(text)}
        if found:
            status = "covered"
        elif any(pattern.search(text) for text in available):
            status = "missed"
        else:
            status = "unaddressed"
        entries.append({"goal": goal, "status": status, "keywords": sorted(found)})
    statuses = Counter(entry["status"] for entry in entries)
    addressed = statuses["covered"] + statuses["missed"]
    return {
        "goals": entries,
        "covered": statuses["covered"],
        "addressed": addressed,
        "coverage": statuses["covered"] / addressed if addressed else None,
    }


def goal_topics(
    values: Mapping[str, Any],
    corpus: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Goal-topic coverage of one run: the customer's goals against its top-k chunks."""
    retrieved = [
        topic_text(chunk["content"], chunk["product_name"])
        for chunk in values.get("retrieved_chunks") or []
    ]
    available = [
        text
        for product in values.get("eligible_products") or []
        for text in corpus.get(product["code"], ())
    ]
    goals = (values.get("customer") or {}).get("financial_goals") or []
    return topic_result(goals, retrieved, available)


def generation_result(values: Mapping[str, Any]) -> dict[str, Any]:
    history = list(values.get("compliance_history") or [])
    usage = values.get("usage") or {}
    issues = {issue["code"] for entry in history for issue in entry.get("issues") or []}
    return {
        "status": values.get("status"),
        "passed": bool(history and history[-1].get("passed")),
        "first_attempt_passed": bool(history and history[0].get("passed")),
        "attempts": int(values.get("attempts") or 0),
        "issues": sorted(issues),
        "generation_latency_ms": values.get("generation_latency_ms"),
        "input_tokens": int(usage.get("input_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or 0),
        "estimated_cost_usd": float(usage.get("estimated_cost_usd") or 0.0),
    }


async def evaluate_case(
    graph: Any,
    case: Mapping[str, Any],
    customer_id: int | None,
    context: PitchRunContext,
    llm: LLMTarget | None,
    corpus: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Run one case through the real workflow; offline runs stop before the model is called.

    ``corpus`` maps product codes to their chunk texts (see ``topic_text``) for goal topics.
    """
    result: dict[str, Any] = {
        "case_id": case["case_id"],
        "customer_ref": case["customer_ref"],
        "as_of": case["as_of"],
        "expected_eligible": list(case["expected_eligible"]),
        "actual_eligible": [],
        "run_ms": None,
        "generation": None,
        "topics": None,
    }
    if customer_id is None:
        result["mismatches"] = [f"customer {case['customer_ref']} is not in the database"]
        result["eligibility_match"] = False
        result["retrieval"] = retrieval_result(case, [])
        return result
    thread_id = str(uuid.uuid4())
    inputs = {
        "thread_id": thread_id,
        "customer_id": customer_id,
        "as_of": case["as_of"],
        "max_attempts": context.settings.max_compliance_retries + 1,
        "llm_provider": llm.provider if llm else "",
        "llm_model": llm.model_name if llm else "",
        "status": "running",
        "attempts": 0,
    }
    config = {"configurable": {"thread_id": thread_id}}
    interrupt_before = None if llm else [GENERATION_NODE]
    error = None
    started = time.perf_counter()
    try:
        await graph.ainvoke(inputs, config, context=context, interrupt_before=interrupt_before)
    except LLMCallError as exc:
        error = exc.kind
    result["run_ms"] = round((time.perf_counter() - started) * 1000, 1)
    values = (await graph.aget_state(config)).values or {}
    eligibility = values.get("eligibility") or {}
    mismatches = eligibility_mismatches(case, eligibility)
    result["mismatches"] = mismatches
    result["eligibility_match"] = not mismatches
    result["actual_eligible"] = [item["code"] for item in eligibility.get("eligible") or []]
    result["retrieval"] = retrieval_result(case, values.get("retrieved_chunks") or [])
    if values.get("eligible_products"):
        result["topics"] = goal_topics(values, corpus)
    if llm and values.get("eligible_products"):
        if error is None:
            result["generation"] = generation_result(values)
        else:
            result["generation"] = {"status": "error", "error": error}
    return result


def llm_metrics(results: Sequence[Mapping[str, Any]], llm: LLMTarget | None) -> dict[str, Any]:
    if llm is None:
        return {"status": "skipped", "reason": SKIPPED_REASON}
    runs = [result["generation"] for result in results if result["generation"] is not None]
    completed = [run for run in runs if run["status"] != "error"]
    latencies = [
        float(run["generation_latency_ms"])
        for run in completed
        if run["generation_latency_ms"] is not None
    ]
    passed = sum(1 for run in completed if run["passed"])
    first_attempt = sum(1 for run in completed if run["first_attempt_passed"])
    return {
        "status": "completed",
        "runs": len(runs),
        "errors": len(runs) - len(completed),
        "compliance_pass_rate": passed / len(completed) if completed else None,
        "first_attempt_pass_rate": first_attempt / len(completed) if completed else None,
        "generation_latency_ms": latency_summary(latencies),
        "input_tokens": sum(run["input_tokens"] for run in completed),
        "output_tokens": sum(run["output_tokens"] for run in completed),
        "estimated_cost_usd": round(sum(run["estimated_cost_usd"] for run in completed), 6),
    }


def topic_metrics(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Goal-topic coverage over every case with an eligible product (see GOAL_KEYWORDS)."""
    scored = [result["topics"] for result in results if result.get("topics")]
    statuses = Counter(entry["status"] for topics in scored for entry in topics["goals"])
    addressed = statuses["covered"] + statuses["missed"]
    cases = [topics for topics in scored if topics["addressed"]]
    full = sum(1 for topics in cases if topics["covered"] == topics["addressed"])
    return {
        "coverage": statuses["covered"] / addressed if addressed else None,
        "goals_covered": statuses["covered"],
        "goals_addressed": addressed,
        "goals_unaddressed": statuses["unaddressed"],
        "goals_unscored": statuses["unscored"],
        "cases": len(cases),
        "fully_covered_cases": full,
    }


def build_report(
    results: Sequence[Mapping[str, Any]],
    *,
    settings: Settings,
    llm: LLMTarget | None,
) -> dict[str, Any]:
    matched = sum(1 for result in results if result["eligibility_match"])
    precisions = [
        result["retrieval"]["precision"]
        for result in results
        if result["retrieval"]["precision"] is not None
    ]
    run_times = [result["run_ms"] for result in results if result["run_ms"] is not None]
    metrics = {
        "cases": len(results),
        "eligibility_accuracy": matched / len(results) if results else 0.0,
        "eligibility_matches": matched,
        "retrieval_precision": sum(precisions) / len(precisions) if precisions else None,
        "retrieval_cases": len(precisions),
        "retrieved_chunks": sum(result["retrieval"]["retrieved"] for result in results),
        "leaked_chunks": sum(result["retrieval"]["leaked"] for result in results),
        "goal_topics": topic_metrics(results),
        "run_latency_ms": latency_summary(run_times),
        "llm": llm_metrics(results, llm),
    }
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "settings": {
            "top_k": settings.retrieval_top_k,
            "embedding_model": settings.embedding_model,
            "max_compliance_retries": settings.max_compliance_retries,
        },
        "llm": {"provider": llm.provider, "model": llm.model_name} if llm else None,
        "metrics": metrics,
        "mismatches": [
            {"case_id": result["case_id"], "mismatches": result["mismatches"]}
            for result in results
            if result["mismatches"]
        ],
        "cases": list(results),
    }


async def load_corpus(session: AsyncSession) -> dict[str, list[str]]:
    """Every chunk's text by product code, with the product's own name removed."""
    query = select(Product.code, Product.name, DocumentChunk.content).select_from(DocumentChunk)
    query = query.join(Product, Product.id == DocumentChunk.product_id)
    corpus: dict[str, list[str]] = {}
    for code, name, content in await session.execute(query.order_by(DocumentChunk.id)):
        corpus.setdefault(code, []).append(topic_text(content, name))
    return corpus


async def evaluate_dataset(
    cases: Sequence[Mapping[str, Any]],
    *,
    session_factory: async_sessionmaker[AsyncSession],
    embedder: QueryEmbedder,
    settings: Settings,
    llm: LLMTarget | None = None,
    delay_seconds: float = 0.0,
) -> dict[str, Any]:
    """Evaluate every case against the seeded database without writing Pitch_Records."""
    async with session_factory() as session:
        rows = (await session.execute(select(Customer.customer_ref, Customer.id))).all()
        corpus = await load_corpus(session)
    customer_ids = {ref: customer_id for ref, customer_id in rows}
    graph = build_graph(InMemorySaver())
    context = PitchRunContext(
        session_factory=session_factory,
        embedder=embedder,
        settings=settings,
        llm=llm.model if llm else None,
        persist=False,
    )
    results = []
    for index, case in enumerate(cases):
        if llm and delay_seconds and index:
            await asyncio.sleep(delay_seconds)
        customer_id = customer_ids.get(case["customer_ref"])
        results.append(await evaluate_case(graph, case, customer_id, context, llm, corpus))
    return build_report(results, settings=settings, llm=llm)


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def latency_text(summary: Mapping[str, Any]) -> str:
    if not summary["count"]:
        return "n/a"
    return f"{summary['mean']:.1f} / {summary['p50']:.1f} / {summary['p95']:.1f} ms"


def summary_rows(report: Mapping[str, Any]) -> list[tuple[str, str]]:
    metrics = report["metrics"]
    accuracy = percent(metrics["eligibility_accuracy"])
    precision = percent(metrics["retrieval_precision"])
    topics = metrics["goal_topics"]
    goals = f"{topics['goals_covered']}/{topics['goals_addressed']} goals"
    rows = [
        (
            "Eligibility accuracy",
            f"{accuracy} ({metrics['eligibility_matches']}/{metrics['cases']})",
        ),
        ("Retrieval precision", f"{precision} over {metrics['retrieval_cases']} cases"),
        (
            "Retrieved chunks from ineligible products",
            f"{metrics['leaked_chunks']} of {metrics['retrieved_chunks']}",
        ),
        (
            "Goal-topic coverage in the top-k chunks",
            f"{percent(topics['coverage'])} ({goals} over {topics['cases']} cases)",
        ),
        (
            "Cases with every addressed goal covered",
            f"{topics['fully_covered_cases']} of {topics['cases']}",
        ),
        ("Run latency, mean / p50 / p95", latency_text(metrics["run_latency_ms"])),
    ]
    llm = metrics["llm"]
    if llm["status"] == "skipped":
        rows.append(("LLM metrics", f"skipped: {llm['reason']}"))
        return rows
    target = report["llm"]
    completed = llm["runs"] - llm["errors"]
    rows += [
        ("Model", f"{target['provider']} / {target['model']}"),
        ("Compliance pass rate", f"{percent(llm['compliance_pass_rate'])} of {completed} runs"),
        ("First-attempt pass rate", percent(llm["first_attempt_pass_rate"])),
        ("Generation latency, mean / p50 / p95", latency_text(llm["generation_latency_ms"])),
        ("Tokens in / out", f"{llm['input_tokens']} / {llm['output_tokens']}"),
        ("Estimated cost (USD)", f"{llm['estimated_cost_usd']:.6f}"),
        ("Provider errors", str(llm["errors"])),
    ]
    return rows


def table_row(cells: Sequence[Any]) -> str:
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def generation_text(generation: Mapping[str, Any] | None) -> str:
    if generation is None:
        return "-"
    if generation["status"] == "error":
        return f"error ({generation['error']})"
    outcome = "passed" if generation["passed"] else "failed"
    return f"{outcome} in {generation['attempts']} attempt(s)"


def render_markdown(report: Mapping[str, Any]) -> str:
    settings = report["settings"]
    unaddressed = report["metrics"]["goal_topics"]["goals_unaddressed"]
    lines = [
        "# Evaluation report",
        "",
        f"Generated {report['generated_at']} over {report['metrics']['cases']} cases, with "
        f"top_k {settings['top_k']} and the embedding model `{settings['embedding_model']}`.",
        "",
        table_row(["Metric", "Value"]),
        table_row(["---", "---"]),
        *(table_row(row) for row in summary_rows(report)),
        "",
        "Run latency is the wall time of each workflow run: profile, eligibility, query embedding, "
        "and retrieval offline, plus generation and compliance checks when an LLM is used.",
        "",
        "Retrieval precision checks the eligibility filter, and goal-topic coverage checks "
        "relevance: a customer goal is covered when a top-k chunk contains one of its topic "
        "or clause keywords (`GOAL_KEYWORDS` in `scripts/run_evals.py`), matched at word "
        "starts after removing the chunk's own product name. Goals that no eligible brochure "
        f"addresses are left out ({unaddressed} in this run).",
        "",
        "## Mismatches",
        "",
    ]
    if report["mismatches"]:
        for item in report["mismatches"]:
            lines += [f"- {item['case_id']}: {detail}" for detail in item["mismatches"]]
    else:
        lines.append("None: every case matched the expected eligibility decisions.")
    missed = [
        f"- {case['case_id']} ({case['customer_ref']}): {entry['goal']}"
        for case in report["cases"]
        if case.get("topics")
        for entry in case["topics"]["goals"]
        if entry["status"] == "missed"
    ]
    lines += ["", "## Goals the top-k chunks missed", "", *(missed or [NO_MISSED_GOALS])]
    header = ["Case", "Customer", "Eligible", "Match", "Retrieved", "Precision", "Leaked"]
    lines += ["", "## Cases", "", table_row([*header, "Goals covered", "Run ms", "Generation"])]
    lines.append(table_row(["---"] * (len(header) + 3)))
    for case in report["cases"]:
        retrieval = case["retrieval"]
        precision = "n/a" if retrieval["precision"] is None else percent(retrieval["precision"])
        topics = case.get("topics") or {}
        goals = "n/a"
        if topics.get("addressed"):
            goals = f"{topics['covered']}/{topics['addressed']}"
        cells = [
            case["case_id"],
            case["customer_ref"],
            ", ".join(case["actual_eligible"]) or "none",
            "yes" if case["eligibility_match"] else "**no**",
            retrieval["retrieved"],
            precision,
            retrieval["leaked"],
            goals,
            "n/a" if case["run_ms"] is None else f"{case['run_ms']:.1f}",
            generation_text(case["generation"]),
        ]
        lines.append(table_row(cells))
    return "\n".join(lines) + "\n"


def write_reports(report: Mapping[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{REPORT_NAME}.json"
    markdown_path = out_dir / f"{REPORT_NAME}.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def exit_code(metrics: Mapping[str, Any]) -> int:
    """Fail unless eligibility is fully accurate and no ineligible chunk was retrieved."""
    return 0 if metrics["eligibility_accuracy"] == 1.0 and metrics["leaked_chunks"] == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the Smart Pitch Agent on the Eval_Dataset. The LLM API key is read from "
            "LLM_API_KEY or a hidden prompt and is never accepted as an argument."
        ),
    )
    parser.add_argument("--dataset", type=Path, default=Path("data/eval_dataset.json"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--top-k", type=int, default=None, help="Default: RETRIEVAL_TOP_K.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate the first N cases.")
    parser.add_argument("--provider", default=None, help="groq, gemini, openai, or azure.")
    parser.add_argument("--model", default=None, help="Model, or Azure deployment, name.")
    parser.add_argument("--azure-endpoint", default=None)
    parser.add_argument("--azure-api-version", default=None)
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Seconds to wait between LLM cases, to stay under free-tier rate limits.",
    )
    return parser


def resolve_llm(args: argparse.Namespace, settings: Settings) -> LLMTarget | None:
    if not args.provider and not args.model:
        return None
    if not (args.provider and args.model):
        raise SystemExit("Pass both --provider and --model, or neither for an offline run.")
    try:
        provider = normalize_provider(args.provider)
    except UnsupportedProviderError as exc:
        raise SystemExit(str(exc)) from exc
    api_key = (os.environ.get("LLM_API_KEY") or getpass.getpass("LLM API key: ")).strip()
    if not api_key:
        raise SystemExit("No API key: set LLM_API_KEY or enter the key at the prompt.")
    register_secret(api_key)
    config = LLMRequestConfig(
        provider=provider,
        model=args.model.strip(),
        api_key=SecretStr(api_key),
        azure_endpoint=args.azure_endpoint,
        azure_api_version=args.azure_api_version,
    )
    return LLMTarget(provider, config.model, build_chat_model(config, settings))


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    if args.top_k is not None:
        settings = settings.model_copy(update={"retrieval_top_k": args.top_k})
    llm = resolve_llm(args, settings)
    cases = json.loads(args.dataset.read_text(encoding="utf-8"))["cases"]
    if args.limit is not None:
        cases = cases[: args.limit]
    embedder = Embedder(settings.embedding_model, settings.fastembed_cache_path)
    await embedder.embed_query("warm-up query")  # load the ONNX session before timing
    engine = create_engine(settings.database_url)
    try:
        report = await evaluate_dataset(
            cases,
            session_factory=create_session_factory(engine),
            embedder=embedder,
            settings=settings,
            llm=llm,
            delay_seconds=args.delay,
        )
    finally:
        await engine.dispose()
    json_path, markdown_path = write_reports(report, args.out)
    for label, value in summary_rows(report):
        print(f"{label}: {value}")
    print(f"Reports: {markdown_path} and {json_path}")
    return exit_code(report["metrics"])


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.top_k is not None and not 1 <= args.top_k <= 20:
        parser.error("--top-k must be between 1 and 20")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    configure_logging("WARNING")
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
