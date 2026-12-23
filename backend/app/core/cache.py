"""Shared Redis JSON cache. A Redis failure never fails the caller: it reads its own source instead."""

import json
import logging
from collections.abc import Callable

import redis
from pydantic import JsonValue

from app.core.config import settings

logger = logging.getLogger(__name__)

_redis = redis.Redis.from_url(
    settings.REDIS_URL,
    decode_responses=True,
    socket_timeout=settings.CACHE_REDIS_TIMEOUT_SECONDS,
    socket_connect_timeout=settings.CACHE_REDIS_TIMEOUT_SECONDS,
)


def get_or_set_json(
    key: str, ttl_seconds: int, load: Callable[[], JsonValue]
) -> JsonValue:
    """The value cached under ``key``, else ``load()``, cached for ``ttl_seconds``."""
    try:
        cached = _redis.get(key)
        if isinstance(cached, str):
            return json.loads(cached)
    except redis.RedisError:
        # Skip the write too, so an unreachable Redis costs one timeout, not two.
        logger.warning(
            f"[get_or_set_json] Cache read failed, loading from source | key: {key}",
            exc_info=True,
        )
        return load()
    except ValueError:
        logger.warning(
            f"[get_or_set_json] Cached value is not JSON, reloading | key: {key}",
            exc_info=True,
        )

    value = load()
    try:
        _redis.set(key, json.dumps(value), ex=ttl_seconds)
    except redis.RedisError:
        logger.warning(
            f"[get_or_set_json] Cache write failed | key: {key}", exc_info=True
        )
    return value


def delete(*keys: str) -> None:
    """Drop ``keys``; on a Redis error they stay until their TTL runs out."""
    if not keys:
        return
    try:
        _redis.delete(*keys)
    except redis.RedisError:
        logger.warning(
            f"[delete] Cache delete failed, entries expire by TTL | keys: {keys}",
            exc_info=True,
        )
