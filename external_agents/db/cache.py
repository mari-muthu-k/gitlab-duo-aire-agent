"""
Two-tier cache used by the agent tools:
  Tier 1 — Redis   (fast, TTL-based, survives process restarts)
  Tier 2 — In-process dict  (fallback when Redis is unavailable)
"""
from __future__ import annotations

import json
import logging
from typing import Any

from config.settings import settings

logger = logging.getLogger(__name__)

# ── In-process fallback (used when Redis is unreachable) ──────
_mem: dict[str, Any] = {}


_redis = None

def _get_redis():
    global _redis
    if _redis is not None:
        return _redis
    try:
        import redis
        _redis = redis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            password=settings.redis_password or None,
            db=settings.redis_db,
            decode_responses=True,
            socket_timeout=2,
            socket_connect_timeout=2,
        )
        _redis.ping()
        logger.info("db.redis.connected", extra={"host": settings.redis_host})
    except Exception as exc:
        logger.warning("db.redis.unavailable — using in-memory fallback",
                       extra={"error": str(exc)})
        _redis = None
    return _redis


# ── Generic helpers ───────────────────────────────────────────

def _cache_get(key: str) -> dict | None:
    r = _get_redis()
    if r:
        try:
            raw = r.get(key)
            if raw:
                return json.loads(raw)
        except Exception as exc:
            logger.warning("cache.get.redis_error", extra={"key": key, "error": str(exc)})
    return _mem.get(key)


def _cache_set(key: str, data: dict) -> None:
    _mem[key] = data
    r = _get_redis()
    if r:
        try:
            r.setex(key, settings.redis_ttl_seconds, json.dumps(data))
        except Exception as exc:
            logger.warning("cache.set.redis_error", extra={"key": key, "error": str(exc)})


# ── Dataset cache ─────────────────────────────────────────────

def get_dataset(url: str) -> dict | None:
    result = _cache_get(f"dataset:{url}")
    if result:
        logger.debug("cache.dataset.hit", extra={"url": url})
    else:
        logger.debug("cache.dataset.miss", extra={"url": url})
    return result


def set_dataset(url: str, data: dict) -> None:
    _cache_set(f"dataset:{url}", data)
    logger.debug("cache.dataset.set", extra={"url": url})


# ── Dependency cache ──────────────────────────────────────────

def get_dependency(url: str) -> dict | None:
    result = _cache_get(f"dep:{url}")
    if result:
        logger.debug("cache.dep.hit", extra={"url": url})
    else:
        logger.debug("cache.dep.miss", extra={"url": url})
    return result


def set_dependency(url: str, data: dict) -> None:
    _cache_set(f"dep:{url}", data)
    logger.debug("cache.dep.set", extra={"url": url})
