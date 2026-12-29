"""Redis-backed LangGraph checkpointing.

Redis Stack bundles the RedisJSON and RediSearch modules that ``AsyncRedisSaver`` needs
(Requirement 9.8). RediSearch indexes live in database 0 only.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.redis.aio import AsyncRedisSaver


@asynccontextmanager
async def redis_checkpointer(redis_url: str) -> AsyncIterator[AsyncRedisSaver]:
    """Open an ``AsyncRedisSaver`` and create its indexes if they do not exist yet."""
    async with AsyncRedisSaver.from_conn_string(redis_url) as saver:
        await saver.asetup()
        yield saver
