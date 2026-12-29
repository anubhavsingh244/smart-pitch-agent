"""Test doubles that keep the suite offline: no model downloads and no LLM calls."""

import hashlib
import math
import random
from collections.abc import Iterable, Sequence

from redis.exceptions import ConnectionError as RedisConnectionError

from app.models import EMBEDDING_DIM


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
    """Minimal async Redis stand-in for the embedding cache."""

    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}
        self.expiry: dict[str, int | None] = {}

    async def get(self, key: str) -> bytes | None:
        return self.store.get(key)

    async def set(self, key: str, value: bytes, ex: int | None = None) -> None:
        self.store[key] = value
        self.expiry[key] = ex


class UnavailableRedis:
    """Async Redis stand-in whose every call fails as if the server were down."""

    async def get(self, key: str) -> bytes | None:
        raise RedisConnectionError("redis is down")

    async def set(self, key: str, value: bytes, ex: int | None = None) -> None:
        raise RedisConnectionError("redis is down")
