"""HTTP client for the Advisor UI: REST for generation and approval, GraphQL for reads.

The API key travels only in the ``X-LLM-API-Key`` header of generate requests. ``LLMSettings``
holds it for one script run and leaves it out of its ``repr``, so it cannot leak through error
displays or logs.
"""

from dataclasses import dataclass, field
from typing import Any

import httpx

READ_TIMEOUT_SECONDS = 30.0
GENERATE_TIMEOUT_SECONDS = 180.0
MAX_EDIT_CHARS = 10_000
PROVIDERS: dict[str, str] = {
    "groq": "Groq",
    "google_genai": "Google Gemini",
    "openai": "OpenAI",
    "azure_openai": "Azure OpenAI",
}
# Editable suggestions; Azure OpenAI expects the deployment name instead of a model name.
MODEL_SUGGESTIONS: dict[str, str] = {
    "groq": "openai/gpt-oss-120b",
    "google_genai": "gemini-3.8-flash",
    "openai": "gpt-4.1-mini",
    "azure_openai": "",
}

CUSTOMERS_QUERY = """
query Customers($limit: Int!) {
  customers(limit: $limit) { id customerRef fullName age riskTier }
}
"""
CUSTOMER_QUERY = """
query Customer($id: ID!) {
  customer(id: $id) {
    id customerRef fullName age occupation maritalStatus dependents annualIncome riskTier
    financialGoals
    advisor { advisorCode fullName region }
    policies {
      policyNumber status startDate endDate sumAssured annualPremium
      product { code name category }
    }
  }
  recommendedProducts(customerId: $id) {
    asOf
    eligible { code name category riskTier }
    ineligible { product { code name category } failures { code message } }
  }
}
"""
HISTORY_QUERY = """
query History($id: ID!) {
  pitchHistory(customerId: $id, limit: 20) {
    id status headline draftText finalText advisorEdited advisorEditDiff
    complianceAttempts complianceIssues generationLatencyMs llmProvider llmModel
    createdAt approvedAt
    products { code name }
  }
}
"""


class ApiError(Exception):
    """A failed API call with the error code and message from the response."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status: int | None = None,
        details: list[Any] | None = None,
    ) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.status = status
        self.details = details or []


@dataclass(frozen=True)
class LLMSettings:
    """The runtime LLM choice for one generate request."""

    provider: str
    model: str
    api_key: str = field(repr=False)
    azure_endpoint: str = ""
    azure_api_version: str = ""

    def missing(self) -> list[str]:
        """Names of required settings that are still blank."""
        required = {"model": self.model, "API key": self.api_key}
        if self.provider == "azure_openai":
            required["Azure endpoint"] = self.azure_endpoint
        return [name for name, value in required.items() if not value.strip()]

    def headers(self) -> dict[str, str]:
        headers = {
            "X-LLM-Provider": self.provider,
            "X-LLM-Model": self.model.strip(),
            "X-LLM-API-Key": self.api_key.strip(),
        }
        if self.provider == "azure_openai":
            headers["X-LLM-Azure-Endpoint"] = self.azure_endpoint.strip()
            if self.azure_api_version.strip():
                headers["X-LLM-Azure-API-Version"] = self.azure_api_version.strip()
        return headers


def error_from_body(status: int, body: Any) -> ApiError:
    """Build an ApiError from the API's uniform error shape, or from the status alone."""
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        details = error.get("details")
        return ApiError(
            str(error.get("code") or f"http_{status}"),
            str(error.get("message") or "The request failed."),
            status=status,
            details=list(details) if isinstance(details, list) else [],
        )
    return ApiError(f"http_{status}", f"The API returned HTTP {status}.", status=status)


class ApiClient:
    """Calls the Smart Pitch Agent API; every failure becomes an ``ApiError``."""

    def __init__(self, base_url: str, *, transport: httpx.BaseTransport | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._transport = transport

    def _send(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
        timeout: float = READ_TIMEOUT_SECONDS,
    ) -> tuple[int, Any]:
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=timeout,
                transport=self._transport,
            ) as client:
                response = client.post(path, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise ApiError("api_timeout", "The API did not respond in time.") from exc
        except httpx.HTTPError as exc:
            message = f"Cannot reach the API at {self.base_url}."
            raise ApiError("api_unreachable", message) from exc
        try:
            body = response.json()
        except ValueError:
            body = None
        return response.status_code, body

    def _rest(self, path: str, payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        status, body = self._send(path, payload, **kwargs)
        if status >= 400:
            raise error_from_body(status, body)
        if not isinstance(body, dict):
            message = "The API returned an unexpected response."
            raise ApiError("invalid_response", message, status=status)
        return body

    def graphql(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        status, body = self._send("/graphql", {"query": query, "variables": variables or {}})
        if isinstance(body, dict) and body.get("errors"):
            first = body["errors"][0]
            extensions = first.get("extensions") or {}
            raise ApiError(
                str(extensions.get("code") or "GRAPHQL_ERROR"),
                str(first.get("message") or "The GraphQL request failed."),
                status=status,
                details=list(extensions.get("issues") or []),
            )
        if status >= 400 or not isinstance(body, dict):
            raise error_from_body(status, body)
        return body.get("data") or {}

    def customers(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.graphql(CUSTOMERS_QUERY, {"limit": limit}).get("customers") or []

    def customer_details(self, customer_id: str) -> dict[str, Any]:
        """Profile, policies, and the rules engine's eligibility decisions."""
        return self.graphql(CUSTOMER_QUERY, {"id": customer_id})

    def pitch_history(self, customer_id: str) -> list[dict[str, Any]]:
        return self.graphql(HISTORY_QUERY, {"id": customer_id}).get("pitchHistory") or []

    def generate(self, customer_id: int, llm: LLMSettings) -> dict[str, Any]:
        return self._rest(
            "/pitches/generate",
            {"customer_id": customer_id},
            headers=llm.headers(),
            timeout=GENERATE_TIMEOUT_SECONDS,
        )

    def approve(self, thread_id: str, edited_pitch: str | None) -> dict[str, Any]:
        return self._rest(f"/pitches/{thread_id}/approve", {"edited_pitch": edited_pitch})
