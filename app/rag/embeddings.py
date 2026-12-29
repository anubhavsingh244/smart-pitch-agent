"""Local CPU embeddings with FastEmbed and an optional Redis cache for query vectors."""

import asyncio
import hashlib
from array import array
from collections.abc import Iterable, Sequence
from typing import Any, Protocol

import structlog
from redis.exceptions import RedisError

log = structlog.get_logger(__name__)


class PassageEmbedder(Protocol):
    """What the seeder needs from an embedder; the tests provide a fake."""

    model_name: str

    @property
    def dim(self) -> int: ...

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...


class Embedder:
    """FastEmbed wrapper: passage encoding for chunks and query encoding for searches.

    Vectors are computed on CPU with ONNX Runtime; no remote embedding API is called
    (Requirement 5). Query vectors are cached in Redis when a client is given.
    """

    def __init__(
        self,
        model_name: str,
        cache_dir: str | None = None,
        redis: Any | None = None,
        cache_ttl_seconds: int = 604_800,
        model: Any | None = None,
    ) -> None:
        if model is None:
            from fastembed import TextEmbedding

            model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        self.model_name = model_name
        self._model = model
        self._redis = redis
        self._ttl = cache_ttl_seconds
        self._dim: int | None = None

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = len(self.embed_passages(["dimension probe"])[0])
        return self._dim

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [_as_floats(vector) for vector in self._model.passage_embed(list(texts))]

    def embed_query_sync(self, text: str) -> list[float]:
        return _as_floats(next(iter(self._model.query_embed(text))))

    async def embed_query(self, text: str) -> list[float]:
        key = self.cache_key(text)
        cached = await self._cache_get(key)
        if cached is not None:
            return cached
        vector = await asyncio.to_thread(self.embed_query_sync, text)
        await self._cache_set(key, vector)
        return vector

    def cache_key(self, text: str) -> str:
        digest = hashlib.sha256(text.encode()).hexdigest()
        return f"emb:v1:{self.model_name}:{digest}"

    async def _cache_get(self, key: str) -> list[float] | None:
        if self._redis is None:
            return None
        try:
            raw = await self._redis.get(key)
        except (RedisError, OSError) as exc:
            log.warning("embedding.cache_unavailable", operation="get", error=type(exc).__name__)
            return None
        return decode_vector(raw) if raw is not None else None

    async def _cache_set(self, key: str, vector: Sequence[float]) -> None:
        if self._redis is None:
            return
        try:
            await self._redis.set(key, encode_vector(vector), ex=self._ttl or None)
        except (RedisError, OSError) as exc:
            log.warning("embedding.cache_unavailable", operation="set", error=type(exc).__name__)


def _as_floats(vector: Iterable[Any]) -> list[float]:
    return [float(value) for value in vector]


def encode_vector(vector: Sequence[float]) -> bytes:
    return array("f", vector).tobytes()


def decode_vector(raw: bytes) -> list[float]:
    values = array("f")
    values.frombytes(raw)
    return values.tolist()


def vector_literal(vector: Sequence[float]) -> str:
    """Format a vector in pgvector's text syntax, for use with ``CAST(... AS vector)``."""
    return "[" + ",".join(format(float(value), ".8g") for value in vector) + "]"
