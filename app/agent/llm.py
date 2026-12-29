"""Runtime chat-model factory: each request brings its own provider, model, and API key.

The key travels from the request header into ``build_chat_model`` and then lives only inside the
returned model object, which the workflow receives through LangGraph's runtime context. It is
never placed in workflow state or ``config["configurable"]`` (Requirement 13).
"""

from dataclasses import dataclass
from typing import Any, Literal

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from app.config import Settings

SUPPORTED_PROVIDERS = ("groq", "google_genai", "openai", "azure_openai")
PROVIDER_ALIASES = {"gemini": "google_genai", "google": "google_genai", "azure": "azure_openai"}
AUTH_ERROR_NAMES = frozenset(
    {"AuthenticationError", "PermissionDeniedError", "Unauthenticated", "PermissionDenied"},
)
RATE_LIMIT_ERROR_NAMES = frozenset({"RateLimitError", "ResourceExhausted", "TooManyRequests"})

ProviderErrorKind = Literal["auth", "rate_limit", "other"]


class UnsupportedProviderError(ValueError):
    """Raised for a provider outside SUPPORTED_PROVIDERS; the message never echoes input."""

    def __init__(self) -> None:
        supported = ", ".join(SUPPORTED_PROVIDERS)
        super().__init__(f"Unsupported LLM provider. Supported providers: {supported}.")


class LLMCallError(RuntimeError):
    """A provider call failed after the SDK's own retries. Carries no provider message."""

    def __init__(self, kind: ProviderErrorKind, retry_after: str | None = None) -> None:
        super().__init__(f"LLM provider call failed ({kind})")
        self.kind = kind
        self.retry_after = retry_after


@dataclass(frozen=True)
class LLMRequestConfig:
    provider: str
    model: str
    api_key: SecretStr
    azure_endpoint: str | None = None
    azure_api_version: str | None = None


def normalize_provider(raw: str) -> str:
    """Match provider names case-insensitively and resolve aliases such as ``gemini``."""
    value = raw.strip().lower()
    value = PROVIDER_ALIASES.get(value, value)
    if value not in SUPPORTED_PROVIDERS:
        raise UnsupportedProviderError
    return value


def build_chat_model(config: LLMRequestConfig, settings: Settings) -> BaseChatModel:
    """Create a new chat model for one request; instances are never cached or shared."""
    provider = normalize_provider(config.provider)
    kwargs: dict[str, Any] = {
        "model": config.model,
        "model_provider": provider,
        # Passed explicitly so provider SDKs never fall back to environment variables.
        "api_key": config.api_key.get_secret_value(),
        "temperature": settings.llm_temperature,
        "max_retries": settings.llm_max_retries,
        "timeout": settings.llm_timeout_seconds,
    }
    if provider == "azure_openai":
        if not config.azure_endpoint:
            raise ValueError("azure_openai requires an Azure endpoint")
        version = config.azure_api_version or settings.azure_openai_default_api_version
        kwargs["azure_endpoint"] = config.azure_endpoint
        kwargs["azure_deployment"] = config.model
        kwargs["api_version"] = version
    return init_chat_model(**kwargs)


def classify_provider_error(exc: BaseException) -> ProviderErrorKind:
    """Map provider SDK exceptions to auth, rate-limit, or other failures."""
    status = _status_code(exc)
    if status in (401, 403):
        return "auth"
    if status == 429:
        return "rate_limit"
    name = type(exc).__name__
    if name in AUTH_ERROR_NAMES:
        return "auth"
    if name in RATE_LIMIT_ERROR_NAMES:
        return "rate_limit"
    return "other"


def retry_after(exc: BaseException) -> str | None:
    """Return the provider's Retry-After value in seconds, when it sent one."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    value = headers.get("retry-after") if headers is not None else None
    return value if isinstance(value, str) and value.isdigit() else None


def _status_code(exc: BaseException) -> int | None:
    candidates = (
        getattr(exc, "status_code", None),
        getattr(exc, "code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
    )
    for candidate in candidates:
        if isinstance(candidate, int):
            return candidate
    return None
