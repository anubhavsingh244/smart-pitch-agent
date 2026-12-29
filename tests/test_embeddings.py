"""Tests for the FastEmbed wrapper and its Redis query cache (Requirement 5)."""

from typing import Any

from structlog.testing import capture_logs

from app.rag.embeddings import Embedder, decode_vector, encode_vector, vector_literal
from tests.fakes import FakeRedis, FakeTextModel, UnavailableRedis


def make_embedder(redis: Any = None) -> tuple[Embedder, FakeTextModel]:
    model = FakeTextModel(dim=4)
    embedder = Embedder("fake/model", redis=redis, cache_ttl_seconds=60, model=model)
    return embedder, model


def test_passages_are_embedded_with_the_local_model() -> None:
    embedder, model = make_embedder()
    vectors = embedder.embed_passages(["a", "b"])
    assert len(vectors) == 2
    assert all(len(vector) == 4 for vector in vectors)
    assert embedder.dim == 4
    assert model.passage_calls == 2


async def test_query_vectors_are_cached_in_redis() -> None:
    redis = FakeRedis()
    embedder, model = make_embedder(redis)
    first = await embedder.embed_query("retirement income")
    second = await embedder.embed_query("retirement income")
    assert model.query_calls == 1
    assert second == decode_vector(encode_vector(first))
    key = embedder.cache_key("retirement income")
    assert key.startswith("emb:v1:fake/model:")
    assert redis.expiry[key] == 60


async def test_cache_outage_falls_back_to_computing() -> None:
    embedder, model = make_embedder(UnavailableRedis())
    with capture_logs() as logs:
        vector = await embedder.embed_query("health cover")
    assert len(vector) == 4
    assert model.query_calls == 1
    assert [entry["event"] for entry in logs] == ["embedding.cache_unavailable"] * 2
    assert all(entry["log_level"] == "warning" for entry in logs)


async def test_without_redis_every_query_is_computed() -> None:
    embedder, model = make_embedder()
    await embedder.embed_query("x")
    await embedder.embed_query("x")
    assert model.query_calls == 2


def test_vector_helpers() -> None:
    assert vector_literal([0.5, -1, 2.25]) == "[0.5,-1,2.25]"
    assert decode_vector(encode_vector([0.5, 0.25])) == [0.5, 0.25]
