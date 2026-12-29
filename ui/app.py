"""Streamlit Advisor UI: pick a customer, generate a cited pitch, review sources, and approve.

LLM settings stay in Streamlit session state and reach the API only as X-LLM-* headers on the
generate request. Nothing that receives the API key is cached, because Streamlit caches function
arguments (Requirement 16.3).
"""

import os
from typing import Any

import streamlit as st

try:
    from ui.api_client import (
        MAX_EDIT_CHARS,
        MODEL_SUGGESTIONS,
        PROVIDERS,
        ApiClient,
        ApiError,
        LLMSettings,
    )
except ModuleNotFoundError:  # `streamlit run ui/app.py` puts ui/, not the repo root, on sys.path
    from api_client import (  # type: ignore[no-redef]
        MAX_EDIT_CHARS,
        MODEL_SUGGESTIONS,
        PROVIDERS,
        ApiClient,
        ApiError,
        LLMSettings,
    )

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")
PITCH_STATE_KEYS = ("pitch", "pitch_editor", "edit_issues", "approval", "action_error")
STATUS_LABELS = {
    "APPROVED": "approved",
    "REJECTED_COMPLIANCE": "rejected by compliance",
    "NO_ELIGIBLE_PRODUCTS": "no eligible products",
}


def md(text: Any) -> str:
    """Escape characters that Streamlit markdown would render as math or emphasis."""
    escaped = str(text).replace("\\", "\\\\").replace("$", "\\$")
    return escaped.replace("*", "\\*").replace("_", "\\_")


def show_error(code: str, message: str) -> None:
    st.error(f"**{code}**: {md(message)}")


def reset_pitch() -> None:
    """Forget the current draft, for example when another customer is selected."""
    for key in PITCH_STATE_KEYS:
        st.session_state.pop(key, None)


def on_generate(client: ApiClient, customer_id: int, llm: LLMSettings) -> None:
    reset_pitch()
    try:
        pitch = client.generate(customer_id, llm)
    except ApiError as exc:
        st.session_state["action_error"] = {"code": exc.code, "message": exc.message}
        return
    st.session_state["pitch"] = pitch
    st.session_state["pitch_editor"] = str((pitch.get("draft") or {}).get("body") or "")


def on_approve(client: ApiClient, thread_id: str, draft_body: str) -> None:
    state = st.session_state
    state.pop("edit_issues", None)
    state.pop("action_error", None)
    text = str(state.get("pitch_editor") or "")
    edited = None if text.strip() == draft_body.strip() else text
    try:
        state["approval"] = client.approve(thread_id, edited)
    except ApiError as exc:
        if exc.code == "edited_pitch_noncompliant":
            state["edit_issues"] = exc.details or [{"code": exc.code, "detail": exc.message}]
        else:
            state["action_error"] = {"code": exc.code, "message": exc.message}


def sidebar_settings() -> LLMSettings:
    with st.sidebar:
        st.header("LLM settings")
        provider = st.selectbox(
            "Provider",
            list(PROVIDERS),
            format_func=PROVIDERS.__getitem__,
            key="llm_provider",
        )
        label = "Deployment name" if provider == "azure_openai" else "Model"
        model = st.text_input(label, value=MODEL_SUGGESTIONS[provider], key=f"llm_model_{provider}")
        api_key = st.text_input(
            "API key",
            type="password",
            key="llm_api_key",
            help="Sent only with generate requests and kept in this browser session.",
        )
        endpoint = version = ""
        if provider == "azure_openai":
            endpoint = st.text_input(
                "Azure endpoint",
                key="llm_azure_endpoint",
                placeholder="https://<resource>.openai.azure.com",
            )
            version = st.text_input("Azure API version (optional)", key="llm_azure_api_version")
        st.caption(f"API: {API_BASE_URL}")
    return LLMSettings(
        provider=provider,
        model=model,
        api_key=api_key,
        azure_endpoint=endpoint,
        azure_api_version=version,
    )


def customer_label(customer: dict[str, Any]) -> str:
    risk = str(customer.get("riskTier", "")).lower()
    name = customer.get("fullName")
    return f"{customer.get('customerRef')} · {name} · age {customer.get('age')} · {risk} risk"


def choose_customer(client: ApiClient) -> dict[str, Any] | None:
    try:
        customers = client.customers()
    except ApiError as exc:
        show_error(exc.code, exc.message)
        return None
    if not customers:
        st.warning("No customers found. Has the database been seeded?")
        return None
    by_id = {str(customer["id"]): customer for customer in customers}
    selected = st.selectbox(
        "Customer",
        list(by_id),
        format_func=lambda customer_id: customer_label(by_id[customer_id]),
        key="customer_id",
        on_change=reset_pitch,
    )
    return by_id[selected]


def render_profile(details: dict[str, Any]) -> None:
    customer = details.get("customer") or {}
    recommendation = details.get("recommendedProducts") or {}
    advisor = customer.get("advisor") or {}
    st.subheader(f"{customer.get('fullName')} · {customer.get('customerRef')}")
    income = float(customer.get("annualIncome") or 0)
    risk = str(customer.get("riskTier", "")).lower()
    st.markdown(
        f"Age **{customer.get('age')}** · {md(customer.get('occupation'))} · "
        f"{md(customer.get('maritalStatus'))} · {customer.get('dependents')} dependent(s) · "
        f"income **\\${income:,.2f}** · risk tolerance **{risk}**"
    )
    goals = ", ".join(customer.get("financialGoals") or []) or "none recorded"
    st.markdown(f"Goals: {md(goals)}")
    st.caption(
        f"Advisor: {advisor.get('fullName')} ({advisor.get('advisorCode')}, "
        f"{advisor.get('region')})"
    )
    st.markdown("**Policies**")
    policies = customer.get("policies") or []
    if policies:
        rows = [
            {
                "Policy": policy.get("policyNumber"),
                "Product": (policy.get("product") or {}).get("code"),
                "Category": (policy.get("product") or {}).get("category"),
                "Status": policy.get("status"),
                "Start": policy.get("startDate"),
                "Sum assured": policy.get("sumAssured"),
                "Annual premium": policy.get("annualPremium"),
            }
            for policy in policies
        ]
        st.dataframe(rows, hide_index=True)
    else:
        st.caption("No policies on record.")
    st.markdown(f"**Eligible products** as of {recommendation.get('asOf')}")
    eligible = recommendation.get("eligible") or []
    if eligible:
        rows = [
            {
                "Code": product.get("code"),
                "Name": product.get("name"),
                "Category": product.get("category"),
                "Risk tier": product.get("riskTier"),
            }
            for product in eligible
        ]
        st.dataframe(rows, hide_index=True)
    else:
        st.warning("No product is eligible for this customer.")
    ineligible = recommendation.get("ineligible") or []
    if ineligible:
        st.markdown("**Ineligible products**")
        rows = [
            {
                "Code": item["product"].get("code"),
                "Name": item["product"].get("name"),
                "Rules": ", ".join(failure["code"] for failure in item.get("failures") or []),
                "Reasons": "; ".join(failure["message"] for failure in item.get("failures") or []),
            }
            for item in ineligible
        ]
        st.dataframe(rows, hide_index=True)


def render_citations(draft: dict[str, Any], sources: list[dict[str, Any]]) -> None:
    by_id = {source.get("chunk_id"): source for source in sources}
    citations = draft.get("citations") or []
    if citations:
        st.markdown("**Citations**")
    for number, citation in enumerate(citations, start=1):
        source = by_id.get(citation.get("chunk_id"), {})
        score = float(source.get("score") or 0.0)
        label = (
            f"[{number}] {source.get('product_code', 'unknown source')} · "
            f"{source.get('section', '')} · similarity {score:.3f}"
        )
        with st.expander(label):
            st.markdown(f"> {md(citation.get('quote', ''))}")
            st.caption(f"{source.get('product_name', '')} · {source.get('chunk_key', '')}")
            st.text(str(source.get("content") or "The source text is not available."))
    if sources:
        with st.expander(f"All {len(sources)} retrieved source clauses"):
            for source in sources:
                score = float(source.get("score") or 0.0)
                heading = f"{source.get('product_code')} · {md(source.get('section'))}"
                st.markdown(f"**{heading}** · similarity {score:.3f}")
                st.text(str(source.get("content") or ""))


def render_compliance(compliance: dict[str, Any], *, expanded: bool) -> None:
    history = compliance.get("history") or []
    if not history:
        return
    outcome = "passed" if compliance.get("passed") else "did not pass"
    attempts = compliance.get("attempts", len(history))
    with st.expander(f"Compliance checks: {attempts} attempt(s), {outcome}", expanded=expanded):
        for entry in history:
            result = "passed" if entry.get("passed") else "failed"
            st.markdown(f"**Attempt {entry.get('attempt')}**: {result}")
            for issue in entry.get("issues") or []:
                st.markdown(f"- **{issue.get('code')}**: {md(issue.get('detail', ''))}")


def render_metrics(metrics: dict[str, Any]) -> None:
    cost = float(metrics.get("estimated_cost_usd") or 0.0)
    tokens = f"{metrics.get('input_tokens', 0)} / {metrics.get('output_tokens', 0)}"
    columns = st.columns(4)
    columns[0].metric("Generation latency", f"{metrics.get('generation_latency_ms') or 0} ms")
    columns[1].metric("LLM calls", str(metrics.get("llm_calls", 0)))
    columns[2].metric("Tokens in / out", tokens)
    columns[3].metric("Estimated cost", f"${cost:.6f}" if metrics.get("pricing_known") else "n/a")


def render_outcome(client: ApiClient, pitch: dict[str, Any]) -> None:
    status = str(pitch.get("status"))
    draft = pitch.get("draft") or {}
    compliance = pitch.get("compliance") or {}
    approval = st.session_state.get("approval")
    if status == "no_eligible_products":
        st.warning(
            "No product is eligible for this customer, so no pitch was drafted and approval "
            "is disabled. The run is saved in the history."
        )
        for item in (pitch.get("eligibility") or {}).get("ineligible") or []:
            reasons = "; ".join(failure["message"] for failure in item.get("failures") or [])
            st.markdown(f"- **{item.get('code')}** ({md(item.get('name'))}): {md(reasons)}")
    elif status == "rejected_compliance":
        st.error(
            f"The draft failed the compliance checks after {compliance.get('attempts', 0)} "
            "attempts, so approval is disabled. The run is saved in the history."
        )
    locked = status != "awaiting_approval" or approval is not None
    if draft:
        st.subheader(draft.get("headline") or "Draft")
        st.text_area(
            "Pitch text (edit before approving)",
            key="pitch_editor",
            height=220,
            max_chars=MAX_EDIT_CHARS,
            disabled=locked,
        )
        issues = st.session_state.get("edit_issues")
        if issues:
            st.error(
                "The edited pitch failed the compliance checks and was not approved. Your text "
                "is kept above: fix these issues, then approve again."
            )
            for issue in issues:
                st.markdown(f"- **{issue.get('code')}**: {md(issue.get('detail', ''))}")
    st.button(
        "Approve",
        key="approve",
        type="primary",
        disabled=locked,
        on_click=on_approve,
        args=(client, str(pitch.get("thread_id")), str(draft.get("body") or "")),
    )
    if approval:
        how = "with your edits" if approval.get("advisor_edited") else "as drafted"
        st.success(
            f"Approved {how}. Pitch record #{approval.get('pitch_id')} saved with status "
            f"{approval.get('status')}."
        )
    render_citations(draft, pitch.get("sources") or [])
    render_compliance(compliance, expanded=status == "rejected_compliance")
    if status != "no_eligible_products":
        render_metrics(pitch.get("metrics") or {})


def render_pitch(client: ApiClient, customer: dict[str, Any], llm: LLMSettings) -> None:
    missing = llm.missing()
    if missing:
        st.info(f"Enter the {', '.join(missing)} in the sidebar to generate a pitch.")
    st.button(
        "Generate pitch",
        key="generate",
        type="primary",
        disabled=bool(missing),
        on_click=on_generate,
        args=(client, int(customer["id"]), llm),
    )
    error = st.session_state.get("action_error")
    if error:
        show_error(error["code"], error["message"])
    pitch = st.session_state.get("pitch")
    if pitch:
        render_outcome(client, pitch)


def render_history(client: ApiClient, customer_id: str) -> None:
    try:
        history = client.pitch_history(customer_id)
    except ApiError as exc:
        show_error(exc.code, exc.message)
        return
    if not history:
        st.info(
            "No pitch records for this customer yet. Approved, rejected, and "
            "no-eligible-product runs all appear here."
        )
        return
    rows = [
        {
            "Record": item.get("id"),
            "Created": item.get("createdAt"),
            "Status": STATUS_LABELS.get(str(item.get("status")), str(item.get("status"))),
            "Attempts": item.get("complianceAttempts"),
            "Issues": ", ".join(item.get("complianceIssues") or []) or "none",
            "Edited": "yes" if item.get("advisorEdited") else "no",
            "Products": ", ".join(p.get("code", "") for p in item.get("products") or []) or "none",
        }
        for item in history
    ]
    st.dataframe(rows, hide_index=True)
    for item in history:
        status = STATUS_LABELS.get(str(item.get("status")), str(item.get("status")))
        with st.expander(f"Record #{item.get('id')} · {status} · {item.get('createdAt')}"):
            text = item.get("finalText") or item.get("draftText")
            st.text(text or "No pitch text: no draft was produced.")
            if item.get("advisorEditDiff"):
                st.code(item["advisorEditDiff"], language="diff")


def main() -> None:
    st.set_page_config(page_title="Smart Pitch Agent", layout="wide")
    st.title("Smart Pitch Agent")
    st.caption("Compliant, cited product pitches for advisors. All customer data is synthetic.")
    llm = sidebar_settings()
    client = ApiClient(API_BASE_URL)
    customer = choose_customer(client)
    if customer is None:
        return
    profile_tab, pitch_tab, history_tab = st.tabs(["Profile and eligibility", "Pitch", "History"])
    with profile_tab:
        try:
            details = client.customer_details(str(customer["id"]))
        except ApiError as exc:
            show_error(exc.code, exc.message)
        else:
            render_profile(details)
    with pitch_tab:
        render_pitch(client, customer, llm)
    with history_tab:
        render_history(client, str(customer["id"]))


main()
