"""
app/memory/cache.py

In-memory LRU cache for deduplication and result caching within a run.

Used by:
    - Research agent: avoid re-fetching/re-summarising the same URL
    - Web search: cache results for identical queries within a session
    - LLM: optional response caching for identical prompts (during dev)

Thread-safe via asyncio locks. Cache entries expire after a configurable TTL.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from app.core.logger import get_logger

logger = get_logger(__name__)

V = TypeVar("V")


@dataclass
class CacheEntry(Generic[V]):
    """A single cache entry with value and expiry."""

    value: V
    expires_at: float  # monotonic time


class AsyncLRUCache(Generic[V]):
    """
    Async-safe LRU cache with TTL-based expiry.

    Args:
        maxsize: Maximum number of entries to store.
        ttl_seconds: Seconds before an entry expires (0 = no expiry).
    """

    def __init__(self, maxsize: int = 256, ttl_seconds: float = 3600.0) -> None:
        self._maxsize = maxsize
        self._ttl = ttl_seconds
        self._store: dict[str, CacheEntry[V]] = {}
        self._access_order: list[str] = []  # LRU tracking
        self._lock = asyncio.Lock()
        self._hits = 0
        self._misses = 0

    async def get(self, key: str) -> V | None:
        """Return cached value or None if missing/expired."""
        async with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None

            if self._ttl > 0 and time.monotonic() > entry.expires_at:
                del self._store[key]
                if key in self._access_order:
                    self._access_order.remove(key)
                self._misses += 1
                return None

            # Move to end (most recently used)
            if key in self._access_order:
                self._access_order.remove(key)
            self._access_order.append(key)

            self._hits += 1
            return entry.value

    async def set(self, key: str, value: V) -> None:
        """Store a value in the cache."""
        async with self._lock:
            if key in self._store:
                self._access_order.remove(key)
            elif len(self._store) >= self._maxsize:
                # Evict the least recently used entry
                oldest_key = self._access_order.pop(0)
                del self._store[oldest_key]

            expires_at = time.monotonic() + self._ttl if self._ttl > 0 else float("inf")
            self._store[key] = CacheEntry(value=value, expires_at=expires_at)
            self._access_order.append(key)

    async def delete(self, key: str) -> bool:
        """Remove an entry from the cache. Returns True if it existed."""
        async with self._lock:
            if key in self._store:
                del self._store[key]
                if key in self._access_order:
                    self._access_order.remove(key)
                return True
            return False

    async def clear(self) -> None:
        """Remove all entries."""
        async with self._lock:
            self._store.clear()
            self._access_order.clear()

    @property
    def stats(self) -> dict[str, Any]:
        """Return cache statistics."""
        total = self._hits + self._misses
        return {
            "size": len(self._store),
            "maxsize": self._maxsize,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 3) if total > 0 else 0.0,
        }


# ── Domain-Specific Caches ────────────────────────────────────────────────────


def _hash_key(*parts: Any) -> str:
    """Create a stable hash key from arbitrary inputs."""
    combined = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(combined.encode()).hexdigest()[:32]


class ResearchCache:
    """
    Caches within a single research workflow run.

    Prevents:
        - Duplicate URL scrapes
        - Duplicate search queries
        - Duplicate LLM summarisation calls for identical content
    """

    def __init__(self) -> None:
        self._url_content: AsyncLRUCache[str] = AsyncLRUCache(maxsize=50, ttl_seconds=3600)
        self._search_results: AsyncLRUCache[list] = AsyncLRUCache(maxsize=30, ttl_seconds=1800)
        self._summaries: AsyncLRUCache[str] = AsyncLRUCache(maxsize=100, ttl_seconds=3600)

    async def get_url_content(self, url: str) -> str | None:
        return await self._url_content.get(_hash_key("url", url))

    async def cache_url_content(self, url: str, content: str) -> None:
        await self._url_content.set(_hash_key("url", url), content)

    async def get_search_results(self, query: str) -> list | None:
        return await self._search_results.get(_hash_key("search", query))

    async def cache_search_results(self, query: str, results: list) -> None:
        await self._search_results.set(_hash_key("search", query), results)

    async def get_summary(self, content_hash: str) -> str | None:
        return await self._summaries.get(content_hash)

    async def cache_summary(self, content_hash: str, summary: str) -> None:
        await self._summaries.set(content_hash, summary)

    def content_hash(self, content: str) -> str:
        return _hash_key("content", content[:500])

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "url_content": self._url_content.stats,
            "search_results": self._search_results.stats,
            "summaries": self._summaries.stats,
        }


# ── Global Cache Registry ─────────────────────────────────────────────────────

_run_caches: dict[str, ResearchCache] = {}
_registry_lock = asyncio.Lock()


async def get_run_cache(run_id: str) -> ResearchCache:
    """Return (or create) the ResearchCache for a specific run."""
    async with _registry_lock:
        if run_id not in _run_caches:
            _run_caches[run_id] = ResearchCache()
            logger.debug("cache_created", run_id=run_id)
        return _run_caches[run_id]


async def evict_run_cache(run_id: str) -> None:
    """Remove the cache for a completed run to free memory."""
    async with _registry_lock:
        if run_id in _run_caches:
            del _run_caches[run_id]
            logger.debug("cache_evicted", run_id=run_id)
