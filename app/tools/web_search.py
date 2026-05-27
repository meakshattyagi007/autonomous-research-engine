"""
app/tools/web_search.py

Async web search tool used by the Research agent.

Strategy:
    1. If SERPAPI_KEY is set, use SerpAPI (more reliable, structured results).
    2. Otherwise, fall back to DuckDuckGo (free, no API key required).

Returns a normalised list of ``SearchResult`` objects regardless of backend.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import httpx
from duckduckgo_search import DDGS

from app.core.config import get_settings
from app.core.logger import get_logger
from app.core.retry import SEARCH_RETRY_CONFIG, TransientError, async_retry

logger = get_logger(__name__)


@dataclass
class SearchResult:
    """A single web search result."""

    title: str
    url: str
    snippet: str
    position: int = 0


class WebSearchTool:
    """
    Async web search tool that normalises results from multiple backends.

    Usage::

        tool = WebSearchTool()
        results = await tool.search("impact of GPT-4 on radiology", max_results=8)
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._serpapi_key = self._settings.serpapi_key

    async def search(
        self, query: str, max_results: int = 8
    ) -> list[SearchResult]:
        """
        Execute a web search and return normalised results.

        Args:
            query:       The search query string.
            max_results: Maximum number of results to return.

        Returns:
            List of ``SearchResult`` objects, ordered by relevance.
        """
        logger.info("web_search_started", query=query[:100], max_results=max_results)

        if self._serpapi_key:
            try:
                return await self._search_serpapi(query, max_results)
            except Exception as exc:
                logger.warning(
                    "serpapi_failed_falling_back",
                    error=str(exc),
                    query=query[:80],
                )

        return await self._search_duckduckgo(query, max_results)

    @async_retry(SEARCH_RETRY_CONFIG)
    async def _search_serpapi(
        self, query: str, max_results: int
    ) -> list[SearchResult]:
        """Search via SerpAPI (Google results)."""
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(
                "https://serpapi.com/search",
                params={
                    "q": query,
                    "api_key": self._serpapi_key,
                    "num": max_results,
                    "hl": "en",
                    "gl": "us",
                },
            )
            if resp.status_code == 429:
                raise TransientError("SerpAPI rate limited")
            resp.raise_for_status()
            data = resp.json()

        results: list[SearchResult] = []
        for i, item in enumerate(data.get("organic_results", [])[:max_results]):
            results.append(
                SearchResult(
                    title=item.get("title", ""),
                    url=item.get("link", ""),
                    snippet=item.get("snippet", ""),
                    position=i + 1,
                )
            )

        logger.info(
            "serpapi_search_completed",
            query=query[:80],
            result_count=len(results),
        )
        return results

    async def _search_duckduckgo(
        self, query: str, max_results: int
    ) -> list[SearchResult]:
        """Search via DuckDuckGo (free, no key required)."""
        loop = asyncio.get_event_loop()

        def _sync_search() -> list[dict[str, Any]]:
            with DDGS() as ddgs:
                return list(ddgs.text(query, max_results=max_results))

        try:
            raw: list[dict[str, Any]] = await loop.run_in_executor(None, _sync_search)
        except Exception as exc:
            logger.error("duckduckgo_search_failed", query=query[:80], error=str(exc))
            return []

        results: list[SearchResult] = []
        for i, item in enumerate(raw):
            results.append(
                SearchResult(
                    title=item.get("title", ""),
                    url=item.get("href", ""),
                    snippet=item.get("body", ""),
                    position=i + 1,
                )
            )

        logger.info(
            "duckduckgo_search_completed",
            query=query[:80],
            result_count=len(results),
        )
        return results

    async def multi_search(
        self, queries: list[str], max_results_per_query: int = 5
    ) -> list[SearchResult]:
        """
        Execute multiple search queries in parallel and deduplicate results.

        Args:
            queries:               List of query strings.
            max_results_per_query: Results per query.

        Returns:
            Deduplicated, merged list of ``SearchResult`` objects.
        """
        tasks = [self.search(q, max_results_per_query) for q in queries]
        all_results_nested = await asyncio.gather(*tasks, return_exceptions=True)

        seen_urls: set[str] = set()
        merged: list[SearchResult] = []

        for result_set in all_results_nested:
            if isinstance(result_set, Exception):
                logger.warning("multi_search_partial_failure", error=str(result_set))
                continue
            for r in result_set:
                if r.url not in seen_urls:
                    seen_urls.add(r.url)
                    merged.append(r)

        logger.info(
            "multi_search_completed",
            query_count=len(queries),
            unique_results=len(merged),
        )
        return merged
