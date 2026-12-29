"""Test doubles that keep the suite offline: no model downloads and no LLM calls."""

import hashlib
import math
import random
import re
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from langchain_core.messages import AIMessage
from redis.exceptions import ConnectionError as RedisConnectionError

from app.agent.state import DraftCitation, PitchDraft
from app.models import EMBEDDING_DIM

SOURCE_LINE = re.compile(
    r"^\[chunk_id=(\d+)\] product_id=(\d+) (\S+) / ([^:]+): (.+)$",
    re.MULTILINE,
)
FIRST_NAME = re.compile(r"^- First name: (\S+)$", re.MULTILINE)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
FIGURE_CHARACTERS = re.compile(r"[\d$%]")
TOKEN_USAGE = {"input_tokens": 120, "output_tokens": 80, "total_tokens": 200}

Outcome = Callable[[str], PitchDraft | None]


def unit_vector(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Return a deterministic unit vector derived from a hash of ``text``."""
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
    rng = random.Random(seed)
    values = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(value * value for value in values))
    return [value / norm for value in values]


class FakeEmbedder:
    """Embedder with hash-seeded vectors; ``fixed`` maps texts to chosen vectors."""

    def __init__(self, dim: int = EMBEDDING_DIM, model_name: str = "fake-embedder") -> None:
        self.dim = dim
        self.model_name = model_name
        self.calls: list[str] = []
        self.fixed: dict[str, list[float]] = {}

    def vector(self, text: str) -> list[float]:
        return self.fixed.get(text) or unit_vector(text, self.dim)

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.extend(texts)
        return [self.vector(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        return self.vector(text)


class FakeTextModel:
    """Stands in for fastembed.TextEmbedding and records how often it is called."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.passage_calls = 0
        self.query_calls = 0

    def passage_embed(self, texts: Iterable[str]) -> Iterable[list[float]]:
        self.passage_calls += 1
        return [unit_vector("passage:" + text, self.dim) for text in texts]

    def query_embed(self, query: str) -> Iterable[list[float]]:
        self.query_calls += 1
        return iter([unit_vector("query:" + query, self.dim)])


class FakeRedis:
    """Minimal async Redis stand-in for the embedding cache and health checks."""

    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}
        self.expiry: dict[str, int | None] = {}

    async def get(self, key: str) -> bytes | None:
        return self.store.get(key)

    async def set(self, key: str, value: bytes, ex: int | None = None) -> None:
        self.store[key] = value
        self.expiry[key] = ex

    async def ping(self) -> bool:
        return True


class UnavailableRedis:
    """Async Redis stand-in whose every call fails as if the server were down."""

    async def get(self, key: str) -> bytes | None:
        raise RedisConnectionError("redis is down")

    async def set(self, key: str, value: bytes, ex: int | None = None) -> None:
        raise RedisConnectionError("redis is down")

    async def ping(self) -> bool:
        raise RedisConnectionError("redis is down")


def prompt_text(messages: Sequence[Any]) -> str:
    return "\n".join(str(content) for _, content in messages)


def first_name(prompt: str) -> str:
    match = FIRST_NAME.search(prompt)
    return match.group(1) if match else "there"


def compliant_draft(prompt: str) -> PitchDraft:
    """Quote the first retrieved source verbatim and recommend that source's product."""
    source = SOURCE_LINE.search(prompt)
    assert source is not None, "the prompt lists no sources"
    chunk_id, product_id, content = int(source.group(1)), int(source.group(2)), source.group(5)
    quote = content[:80].strip()
    body = (
        f'Hi {first_name(prompt)}, given your goals this option is worth a look: "{quote}" [1]. '
        "Your advisor can walk you through the details."
    )
    return PitchDraft(
        headline="An option that fits your goals",
        body=body,
        recommended_product_ids=[product_id],
        citations=[DraftCitation(chunk_id=chunk_id, quote=quote)],
    )


def figure_free_draft(prompt: str) -> PitchDraft:
    """Quote a whole sentence without figures from the first source that has one.

    Unlike ``compliant_draft``, the quote never cuts a figure in half, so the draft passes the
    checks whichever chunks retrieval returns (used for runs over many customers).
    """
    for source in SOURCE_LINE.finditer(prompt):
        chunk_id, product_id = int(source.group(1)), int(source.group(2))
        for sentence in SENTENCE_END.split(source.group(5)):
            quote = sentence.strip()
            if 25 <= len(quote) <= 240 and not FIGURE_CHARACTERS.search(quote):
                body = (
                    f'Hi {first_name(prompt)}, this plan may suit your goals: "{quote}" [1]. '
                    "Your advisor can walk you through the details."
                )
                return PitchDraft(
                    headline="A plan that fits your goals",
                    body=body,
                    recommended_product_ids=[product_id],
                    citations=[DraftCitation(chunk_id=chunk_id, quote=quote)],
                )
    raise AssertionError("no source has a sentence without figures")


def prohibited_draft(prompt: str) -> PitchDraft:
    draft = compliant_draft(prompt)
    return draft.model_copy(update={"body": draft.body + " It offers guaranteed returns."})


def malformed_output(prompt: str) -> None:
    return None


class ScriptedChatModel:
    """Fake chat model: each call returns the next scripted outcome (the last one repeats).

    Like a real provider model, it holds the API key, which must never reach state, checkpoints,
    the database, or logs.
    """

    def __init__(self, *outcomes: Outcome, api_key: str = "sk-scripted-test-key-000000") -> None:
        self.outcomes: list[Outcome] = list(outcomes) or [compliant_draft]
        self.api_key = api_key
        self.prompts: list[str] = []

    def with_structured_output(self, schema: type, include_raw: bool = False) -> "_Scripted":
        return _Scripted(self)


class _Scripted:
    def __init__(self, model: ScriptedChatModel) -> None:
        self.model = model

    async def ainvoke(self, messages: Sequence[Any]) -> dict[str, Any]:
        prompt = prompt_text(messages)
        outcomes = self.model.outcomes
        outcome = outcomes[min(len(self.model.prompts), len(outcomes) - 1)]
        self.model.prompts.append(prompt)
        draft = outcome(prompt)
        raw = AIMessage(content="", usage_metadata=TOKEN_USAGE)
        if draft is None:
            error = ValueError("the output was not valid JSON")
            return {"raw": raw, "parsed": None, "parsing_error": error}
        return {"raw": raw, "parsed": draft, "parsing_error": None}


class ProviderError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"provider returned HTTP {status_code}")
        self.status_code = status_code


class FailingChatModel:
    """Fake chat model whose calls fail with a provider HTTP status."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code

    def with_structured_output(self, schema: type, include_raw: bool = False) -> "FailingChatModel":
        return self

    async def ainvoke(self, messages: Sequence[Any]) -> dict[str, Any]:
        raise ProviderError(self.status_code)
