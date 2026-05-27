"""
tests/test_core.py

Unit tests for core infrastructure components.

Tests are written with pytest + pytest-asyncio.
LLM calls are mocked to avoid real API usage during testing.

Run with::

    pytest tests/ -v
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

from app.core.retry import (
    LLM_RETRY_CONFIG,
    RateLimitError,
    RetryConfig,
    TransientError,
    async_retry,
)
from app.core.schemas import (
    CriticVerdict,
    LLMResponse,
    LLMUsage,
    PlannerTask,
    WorkflowState,
    WorkflowStatus,
)
from app.tools.parser import (
    chunk_text,
    estimate_content_quality,
    extract_json_from_text,
    extract_markdown_citations,
    split_markdown_sections,
)
from app.memory.cache import AsyncLRUCache, ResearchCache


# ── Retry Tests ───────────────────────────────────────────────────────────────


class TestAsyncRetry:
    """Tests for the async_retry decorator."""

    @pytest.mark.asyncio
    async def test_successful_call_no_retry(self) -> None:
        """A successful call should not trigger any retries."""
        call_count = 0

        @async_retry(RetryConfig(max_attempts=3))
        async def succeeds() -> str:
            nonlocal call_count
            call_count += 1
            return "success"

        result = await succeeds()
        assert result == "success"
        assert call_count == 1

    @pytest.mark.asyncio
    async def test_retries_on_transient_error(self) -> None:
        """Should retry on TransientError and succeed on 3rd attempt."""
        call_count = 0

        @async_retry(RetryConfig(max_attempts=3, min_wait=0.01, max_wait=0.1, jitter=0.01))
        async def fails_twice() -> str:
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise TransientError("temporary failure")
            return "recovered"

        result = await fails_twice()
        assert result == "recovered"
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_raises_after_max_retries(self) -> None:
        """Should raise the exception after exhausting all retries."""
        config = RetryConfig(max_attempts=2, min_wait=0.01, max_wait=0.05, jitter=0.01)

        @async_retry(config)
        async def always_fails() -> None:
            raise RateLimitError("always rate limited")

        with pytest.raises(RateLimitError):
            await always_fails()

    @pytest.mark.asyncio
    async def test_non_retryable_exception_propagates_immediately(self) -> None:
        """Non-retryable exceptions should propagate without retry."""
        call_count = 0

        @async_retry(RetryConfig(max_attempts=3))
        async def raises_value_error() -> None:
            nonlocal call_count
            call_count += 1
            raise ValueError("not retryable")

        with pytest.raises(ValueError):
            await raises_value_error()

        # Should not retry — ValueError is not in retryable exceptions
        assert call_count == 1


# ── Schema Tests ───────────────────────────────────────────────────────────────


class TestWorkflowState:
    """Tests for WorkflowState domain model."""

    def test_new_state_has_pending_status(self) -> None:
        state = WorkflowState(query="test query")
        assert state.status == WorkflowStatus.PENDING
        assert state.run_id is not None
        assert len(state.run_id) == 36  # UUID format

    def test_fail_transitions_status(self) -> None:
        state = WorkflowState(query="test")
        state.fail("something went wrong")
        assert state.status == WorkflowStatus.FAILED
        assert state.error_message == "something went wrong"
        assert state.completed_at is not None

    def test_complete_stores_report(self) -> None:
        state = WorkflowState(query="test")
        state.complete("# My Report\n\nContent here.")
        assert state.status == WorkflowStatus.COMPLETED
        assert state.final_report_markdown == "# My Report\n\nContent here."
        assert state.completed_at is not None


class TestPlannerTask:
    """Tests for PlannerTask model validation."""

    def test_valid_task(self) -> None:
        task = PlannerTask(
            title="Test Task",
            description="Research this topic",
            search_queries=["query one", "query two"],
        )
        assert task.priority == 1  # default
        assert len(task.id) == 36

    def test_requires_search_queries(self) -> None:
        with pytest.raises(Exception):
            PlannerTask(
                title="Bad Task",
                description="Missing queries",
                search_queries=[],  # Should fail validation
            )


# ── Parser Tests ───────────────────────────────────────────────────────────────


class TestParser:
    """Tests for content parsing utilities."""

    def test_extract_json_from_plain_json(self) -> None:
        text = '{"key": "value", "number": 42}'
        result = extract_json_from_text(text)
        assert result == {"key": "value", "number": 42}

    def test_extract_json_from_markdown_fence(self) -> None:
        text = '```json\n{"key": "value"}\n```'
        result = extract_json_from_text(text)
        assert result == {"key": "value"}

    def test_extract_json_with_preamble(self) -> None:
        text = 'Here is my response:\n{"answer": 42}'
        result = extract_json_from_text(text)
        assert result == {"answer": 42}

    def test_extract_json_raises_on_no_json(self) -> None:
        with pytest.raises(ValueError):
            extract_json_from_text("This is plain text with no JSON.")

    def test_split_markdown_sections(self) -> None:
        md = "# Title\n\nIntro text.\n\n## Section 1\n\nContent 1.\n\n## Section 2\n\nContent 2."
        sections = split_markdown_sections(md)
        assert len(sections) == 3
        assert sections[0].heading == "Title"
        assert sections[1].heading == "Section 1"
        assert "Content 1" in sections[1].content

    def test_extract_markdown_citations(self) -> None:
        md = "See [OpenAI](https://openai.com) and [Google](https://google.com)."
        urls = extract_markdown_citations(md)
        assert "https://openai.com" in urls
        assert "https://google.com" in urls

    def test_chunk_text_short(self) -> None:
        short = "This is a short text."
        chunks = chunk_text(short, chunk_size=1000)
        assert chunks == [short]

    def test_chunk_text_long(self) -> None:
        long_text = ("Word " * 100 + "\n\n") * 5
        chunks = chunk_text(long_text, chunk_size=300, overlap=50)
        assert len(chunks) > 1
        for c in chunks:
            assert len(c) <= 400  # Chunks should be roughly the right size

    def test_estimate_content_quality_empty(self) -> None:
        assert estimate_content_quality("") == 0.0
        assert estimate_content_quality("short") == 0.0

    def test_estimate_content_quality_rich(self) -> None:
        rich = (
            "The study published in 2024 found significant results (p<0.01). "
            * 30
            + "For more information, see https://example.com/study."
        )
        score = estimate_content_quality(rich)
        assert score > 0.3


# ── Cache Tests ────────────────────────────────────────────────────────────────


class TestAsyncLRUCache:
    """Tests for the async LRU cache."""

    @pytest.mark.asyncio
    async def test_set_and_get(self) -> None:
        cache: AsyncLRUCache[str] = AsyncLRUCache(maxsize=10, ttl_seconds=60)
        await cache.set("key1", "value1")
        result = await cache.get("key1")
        assert result == "value1"

    @pytest.mark.asyncio
    async def test_miss_returns_none(self) -> None:
        cache: AsyncLRUCache[str] = AsyncLRUCache(maxsize=10)
        result = await cache.get("nonexistent")
        assert result is None

    @pytest.mark.asyncio
    async def test_ttl_expiry(self) -> None:
        cache: AsyncLRUCache[str] = AsyncLRUCache(maxsize=10, ttl_seconds=0.01)
        await cache.set("key", "value")
        await asyncio.sleep(0.05)  # Wait for TTL to expire
        result = await cache.get("key")
        assert result is None

    @pytest.mark.asyncio
    async def test_lru_eviction(self) -> None:
        cache: AsyncLRUCache[str] = AsyncLRUCache(maxsize=3)
        await cache.set("a", "1")
        await cache.set("b", "2")
        await cache.set("c", "3")
        # Access 'a' to make it recently used
        await cache.get("a")
        # Add 'd' — should evict 'b' (least recently used)
        await cache.set("d", "4")

        assert await cache.get("a") == "1"
        assert await cache.get("b") is None  # Evicted
        assert await cache.get("c") == "3"
        assert await cache.get("d") == "4"

    @pytest.mark.asyncio
    async def test_stats(self) -> None:
        cache: AsyncLRUCache[int] = AsyncLRUCache(maxsize=5)
        await cache.set("x", 1)
        await cache.get("x")  # Hit
        await cache.get("y")  # Miss
        stats = cache.stats
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["hit_rate"] == 0.5
